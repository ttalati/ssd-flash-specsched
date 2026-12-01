"""Run the batch-global priority-boost fairness experiment.

Compares:
  1. Shipped floored auction (SSD_BG_OBJ unset)
  2. Unfloored unweighted auction (SSD_BG_OBJ=unfloored)
  3. Fixed below-median boost (SSD_BG_OBJ=median, beta in {0.05, 0.10, 0.20})
  4. Dynamic ratio scaling (SSD_BG_OBJ=ratio, alpha in {0.05, 0.20, 0.50})
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import statistics
import subprocess
import sys
from time import perf_counter

from profile_draft_budget import balanced_counts, boundary
from theorem12_greedy import attach_trace, first_divergences, verified_tie
from run_theorem12 import (
    ROOT,
    TARGET_TP,
    WORLD_SIZE,
    backup_for,
    draft_timings,
    fingerprint,
    pinned_snapshots,
    prompt_splits,
    require_five_gpus,
    write_json,
)

PRIMARY_CELLS = [
    {"batch": 16, "k": 2, "rows": 21},
    {"batch": 8, "k": 3, "rows": 32},
]

SECONDARY_CELLS = [
    {"batch": 16, "k": 1, "rows": 60},
    {"batch": 8, "k": 4, "rows": 14},
    {"batch": 4, "k": 4, "rows": 22},
    {"batch": 4, "k": 3, "rows": 60},
    {"batch": 2, "k": 4, "rows": 35},
    {"batch": 2, "k": 3, "rows": 120},
    {"batch": 1, "k": 4, "rows": 60},
    {"batch": 1, "k": 3, "rows": 197},
]

ALL_ARMS = [
    {"name": "floored", "group": "floored", "env": {}},
    {"name": "unfloored", "group": "unfloored", "env": {"SSD_BG_OBJ": "unfloored"}},
    {"name": "median_0.05", "group": "median", "env": {"SSD_BG_OBJ": "median", "SSD_BG_BETA": "0.05"}},
    {"name": "median_0.10", "group": "median", "env": {"SSD_BG_OBJ": "median", "SSD_BG_BETA": "0.10"}},
    {"name": "median_0.20", "group": "median", "env": {"SSD_BG_OBJ": "median", "SSD_BG_BETA": "0.20"}},
    {"name": "ratio_0.05", "group": "ratio", "env": {"SSD_BG_OBJ": "ratio", "SSD_BG_ALPHA": "0.05"}},
    {"name": "ratio_0.20", "group": "ratio", "env": {"SSD_BG_OBJ": "ratio", "SSD_BG_ALPHA": "0.20"}},
    {"name": "ratio_0.50", "group": "ratio", "env": {"SSD_BG_OBJ": "ratio", "SSD_BG_ALPHA": "0.50"}},
]


def arm_by_name(name):
    for arm in ALL_ARMS:
        if arm["name"] == name:
            return arm
    raise KeyError(f"Unknown arm {name}")


def _run_probe(llm, job, torch, SamplingParams):
    model_path, draft_path = job["snapshots"]
    batch, rows = job["batch"], job["rows"]
    output_len = job["output_len"]
    dyn_mode = job.get("dynamic_mode", "batch_global")
    flash_ssd = job.get("flash_ssd", True)

    if llm.num_tp_gpus != TARGET_TP or llm.model_runner.draft_rank != TARGET_TP:
        raise RuntimeError("Expected verifier ranks 0-3 and draft rank 4")
    if llm.config.MQ_LEN != rows or llm.config.flash_ssd != flash_ssd or llm.config.dynamic_mode != dyn_mode:
        raise RuntimeError(f"Engine config differs from {dyn_mode} (flash_ssd={flash_ssd}) manifest")
    tokenizer = llm.tokenizer
    warmup = tokenizer(job["warmup"], add_special_tokens=False)["input_ids"]
    prompts = tokenizer(job["prompts"], add_special_tokens=False)["input_ids"]
    if any(not ids or len(ids) + output_len > llm.config.max_model_len for ids in warmup + prompts):
        raise ValueError("Prompt empty or exceeds max_model_len")
    if set(map(tuple, warmup)).intersection(map(tuple, prompts)):
        raise ValueError("Warmup and measured prompts overlap")

    warmup_params = SamplingParams(temperature=0.0, ignore_eos=True, max_new_tokens=16)
    sample_params = SamplingParams(temperature=0.0, ignore_eos=True, max_new_tokens=output_len)
    repeats = math.ceil(batch / len(warmup))
    llm.generate(warmup * repeats, warmup_params, use_tqdm=False)
    trace = attach_trace(llm, job["witnesses"]) if "witnesses" in job else None

    torch.manual_seed(job["seed"])
    torch.cuda.reset_peak_memory_stats(0)
    started = perf_counter()
    outputs, metrics = llm.generate(prompts, sample_params, use_tqdm=False)
    torch.cuda.synchronize(0)
    elapsed = perf_counter() - started

    tokens = [output["token_ids"] for output in outputs]
    if len(tokens) != len(prompts) or any(len(ids) != output_len for ids in tokens):
        raise RuntimeError("Benchmark produced incomplete or overlong output")
    hits = metrics["accepted_suffix_lens_on_hit"]
    misses = metrics["accepted_suffix_lens_on_miss"]
    rounds = len(hits) + len(misses)
    if not rounds or not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError("Invalid benchmark timing or verification count")
    timings = [
        start.elapsed_time(end)
        for size, start, end in metrics["target_verify_cuda_events"]
        if size == batch
    ]
    if not timings or any(not math.isfinite(ms) or ms <= 0 for ms in timings):
        raise RuntimeError("Missing or invalid full-batch verifier timing")

    per_seq = {}
    for sid, hit in metrics.get("per_seq_cache_events", []):
        entry = per_seq.setdefault(sid, [0, 0])
        entry[0] += int(bool(hit))
        entry[1] += 1
    ordered_seq_ids = sorted(per_seq.keys())
    per_req_rates = [
        per_seq[sid][0] / per_seq[sid][1]
        for sid in ordered_seq_ids
        if per_seq[sid][1] > 0
    ]
    per_req_mean = statistics.mean(per_req_rates) if per_req_rates else len(hits) / rounds

    out = {
        "job": {key: value for key, value in job.items() if key not in ("prompts", "warmup")},
        "snapshots": [str(Path(path).resolve()) for path in (model_path, draft_path)],
        "tokenizer": type(tokenizer).__name__,
        "prompt_token_hash": fingerprint(prompts),
        "output_token_hash": fingerprint(tokens),
        "throughput": len(tokens) * output_len / elapsed,
        "wall_seconds": elapsed,
        "tokens": len(tokens) * output_len,
        "branch_rows": llm.config.MQ_LEN,
        "cache_hits": len(hits),
        "eligible_request_rounds": rounds,
        "cache_hit_rate": len(hits) / rounds,
        "per_request_cache_hit_rate_mean": per_req_mean,
        "per_request_cache_hit_rates": per_req_rates,
        "accepted_draft_tokens_per_request_round": sum(n - 1 for n in hits + misses) / rounds,
        "target_verify_host_ms": 1000 * statistics.mean(metrics["target_verify_times"]),
        "target_verify_median_ms": statistics.median(timings),
        "target_full_batch_rounds": len(timings),
        "target_decode_host_ms": 1000 * statistics.mean(metrics["decode_steps"]),
        "target_wait_for_draft_host_ms": 1000 * statistics.mean(metrics["spec_recv_wait_times"]),
        "target_rank0_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "output_tokens": tokens,
    }
    if trace is not None:
        out["greedy_trace"] = trace
    return out


def worker(job_path, result_path):
    sys.path.insert(0, str(ROOT))
    import torch
    from ssd import LLM, SamplingParams

    job = json.loads(job_path.read_text())
    model_path, draft_path = job["snapshots"]
    batch, k, rows = job["batch"], job["k"], job["rows"]
    dyn_mode = job.get("dynamic_mode", "batch_global")
    fan_out = balanced_counts(k, rows, None)
    width = max(fan_out)
    torch.manual_seed(job["seed"])
    require_five_gpus(torch)

    llm = LLM(
        model_path,
        draft=draft_path,
        num_gpus=WORLD_SIZE,
        speculate=True,
        draft_async=True,
        speculate_k=k,
        async_fan_out=width,
        fan_out_list=fan_out,
        jit_speculate=job["backup"] == "jit",
        max_num_seqs=batch,
        max_model_len=8192,
        f_max=None,
        flash_ssd=job.get("flash_ssd", True),
        dynamic_mode=dyn_mode,
    )
    try:
        result = _run_probe(llm, job, torch, SamplingParams)
        warmup_reqs = len(job["warmup"]) * math.ceil(batch / len(job["warmup"]))
        result.update(llm.collect_draft_metrics(warmup_requests=warmup_reqs, seed=job["seed"]))
    finally:
        llm.exit(hard=False)
    write_json(result_path, result)


def sweep_worker(log_path: Path):
    """Persistent worker that loads LLM once and hot-reconfigures across (K, rows) probes."""
    sys.path.insert(0, str(ROOT))
    status_fd = os.dup(1)
    log_file = log_path.open("w")
    os.dup2(log_file.fileno(), 1)
    os.dup2(log_file.fileno(), 2)
    status_out = os.fdopen(status_fd, "w", buffering=1)

    import torch
    from ssd import LLM, SamplingParams

    llm = None
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            job = req["job"]
            stem = Path(req["stem"])
            result_path = Path(f"{stem}.result.json")
            model_path, draft_path = job["snapshots"]
            batch, k, rows = job["batch"], job["k"], job["rows"]
            dyn_mode = job.get("dynamic_mode", "batch_global")
            fan_out = balanced_counts(k, rows, None)
            width = max(fan_out)
            warmup_reqs = len(job["warmup"]) * math.ceil(batch / len(job["warmup"]))
            torch.manual_seed(job["seed"])

            if llm is None:
                require_five_gpus(torch)
                os.environ["SSD_BENCH_WARMUP_REQUESTS"] = str(warmup_reqs)
                os.environ["SSD_DRAFT_RUN_SEED"] = str(job["seed"])
                llm = LLM(
                    model_path,
                    draft=draft_path,
                    num_gpus=WORLD_SIZE,
                    speculate=True,
                    draft_async=True,
                    speculate_k=k,
                    async_fan_out=width,
                    fan_out_list=fan_out,
                    jit_speculate=job["backup"] == "jit",
                    max_num_seqs=batch,
                    max_model_len=8192,
                    f_max=None,
                    flash_ssd=job.get("flash_ssd", True),
                    dynamic_mode=dyn_mode,
                )
            else:
                llm.reconfigure(
                    speculate_k=k,
                    async_fan_out=width,
                    fan_out_list=fan_out,
                    f_max=None,
                    dynamic_mode=dyn_mode,
                    jit_speculate=job["backup"] == "jit",
                    warmup_requests=warmup_reqs,
                    seed=job["seed"],
                )

            result = _run_probe(llm, job, torch, SamplingParams)
            draft_metrics = llm.collect_draft_metrics(warmup_requests=warmup_reqs, seed=job["seed"])
            result.update(draft_metrics)
            write_json(result_path, result)
            status_out.write(json.dumps({"ok": True, "result_path": str(result_path)}) + "\n")
            status_out.flush()
    finally:
        if llm is not None:
            llm.exit(hard=False)
        log_file.close()


def _worker_env(job):
    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
    for key in (
        "LD_LIBRARY_PATH", "NCCL_NET", "NCCL_NET_PLUGIN", "NCCL_TUNER_CONFIG_PATH",
        "NCCL_NET_GDR_LEVEL", "NCCL_IB_TC", "NCCL_IB_FIFO_TC",
        "NCCL_IB_QPS_PER_CONNECTION", "NCCL_IB_ADAPTIVE_ROUTING",
        "NCCL_CROSS_NIC", "NCCL_NVLS_CHUNKSIZE", "NCCL_P2P_NET_CHUNKSIZE",
    ):
        env.pop(key, None)
    env["SSD_RECORD_CACHE_TRANSITIONS"] = "1"
    env["SSD_RECORD_BRANCH_VECTORS"] = "1"
    env["SSD_ALLOC_PRIOR"] = "rawc"
    env["SSD_DRAFT_RUN_SEED"] = str(job["seed"])
    env["SSD_BENCH_WARMUP_REQUESTS"] = str(
        len(job["warmup"]) * math.ceil(job["batch"] / len(job["warmup"]))
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        env["SSD_MASTER_PORT"] = str(sock.getsockname()[1])
    env["SSD_SHM_NAME"] = f"ssd_bg_{os.getpid()}_{env['SSD_MASTER_PORT']}"
    for key in ("SSD_BG_OBJ", "SSD_BG_BETA", "SSD_BG_ALPHA", "SSD_PROFILE", "SSD_PROFILE_DRAFT"):
        env.pop(key, None)
    env.update(job["arm_env"])
    return env


class SweepSession:
    """Lazy persistent worker session for a batch sweep (reuses loaded model weights)."""

    def __init__(self, log_path: Path, timeout: int):
        self.log_path = log_path
        self.timeout = timeout
        self.process = None

    def run(self, stem: Path, job: dict) -> dict:
        job_path = Path(f"{stem}.job.json")
        write_json(job_path, job)
        if self.process is None:
            env = _worker_env(job)
            self.process = subprocess.Popen(
                [sys.executable, "-O", str(Path(__file__).resolve()), "--sweep-worker", str(self.log_path)],
                cwd=ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        self.process.stdin.write(json.dumps({"stem": str(stem), "job": job}) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Sweep worker exited unexpectedly; see {self.log_path}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"Sweep worker probe failed; see {self.log_path}")
        return json.loads(Path(resp["result_path"]).read_text())

    def close(self):
        if self.process is not None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=30)
            except Exception:
                import signal
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait()
                except Exception:
                    pass
            self.process = None


def execute(stem, job, timeout):
    job_path = Path(f"{stem}.job.json")
    result_path = Path(f"{stem}.result.json")
    log_path = Path(f"{stem}.log")
    # Preserve completed measurements when resuming an interrupted block.
    # A result without a readable JSON payload is treated as incomplete and
    # rerun through the normal worker path below.
    if result_path.exists():
        try:
            return json.loads(result_path.read_text())
        except (OSError, json.JSONDecodeError):
            pass
    write_json(job_path, job)

    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
    for key in (
        "LD_LIBRARY_PATH", "NCCL_NET", "NCCL_NET_PLUGIN", "NCCL_TUNER_CONFIG_PATH",
        "NCCL_NET_GDR_LEVEL", "NCCL_IB_TC", "NCCL_IB_FIFO_TC",
        "NCCL_IB_QPS_PER_CONNECTION", "NCCL_IB_ADAPTIVE_ROUTING",
        "NCCL_CROSS_NIC", "NCCL_NVLS_CHUNKSIZE", "NCCL_P2P_NET_CHUNKSIZE",
    ):
        env.pop(key, None)
    env["SSD_RECORD_CACHE_TRANSITIONS"] = "1"
    env["SSD_RECORD_BRANCH_VECTORS"] = "1"
    env["SSD_ALLOC_PRIOR"] = "rawc"
    env["SSD_DRAFT_RUN_SEED"] = str(job["seed"])
    env["SSD_BENCH_WARMUP_REQUESTS"] = str(
        len(job["warmup"]) * math.ceil(job["batch"] / len(job["warmup"]))
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        env["SSD_MASTER_PORT"] = str(sock.getsockname()[1])
    env["SSD_SHM_NAME"] = f"ssd_bg_{os.getpid()}_{env['SSD_MASTER_PORT']}"
    for key in ("SSD_BG_OBJ", "SSD_BG_BETA", "SSD_BG_ALPHA", "SSD_PROFILE", "SSD_PROFILE_DRAFT"):
        env.pop(key, None)
    env.update(job["arm_env"])

    with log_path.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-O", str(Path(__file__).resolve()), "--worker", str(job_path), str(result_path)],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            import signal
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
    if code != 0 or not result_path.exists():
        raise RuntimeError(f"Benchmark failed ({code}); see {log_path}")
    result = json.loads(result_path.read_text())
    result.update(draft_timings(log_path))
    return result


def check_greedy_candidates(base_result, base_job, candidates, directory, timeout,
                            continue_after_failure=False):
    """Replay the baseline once per block, then replay each divergent candidate.

    The baseline's measured result does not contain verifier traces. Build a
    union of all candidate divergence witnesses so one untimed baseline replay
    can supply every baseline trace needed by the independent pairwise gates.
    """
    pending = {}
    union_witnesses = {}
    statuses = {}
    for result, job, gate_dir in candidates:
        arm = job["arm"]
        if base_result["output_token_hash"] == result["output_token_hash"]:
            statuses[arm] = {"status": "exact", "divergences": 0}
            continue
        pair_witnesses = first_divergences(base_result["output_tokens"], result["output_tokens"])
        keyed_witnesses = {}
        for index, witness in pair_witnesses.items():
            # attach_trace groups work by prompt_index, while distinct keys
            # retain per-candidate witnesses when several arms diverge on the
            # same prompt (possibly at different token positions).
            key = f"{arm}:{index}"
            keyed_witnesses[key] = {**witness, "prompt_index": int(index)}
        union_witnesses.update(keyed_witnesses)
        pending[arm] = (result, job, gate_dir, pair_witnesses, keyed_witnesses)

    if not pending:
        return statuses

    baseline_job = {**base_job, "witnesses": union_witnesses}
    # Include the union in the stem so a resumed run can only reuse a replay
    # whose trace set covers this block's complete collection of witnesses.
    union_id = hashlib.sha256(
        json.dumps(union_witnesses, sort_keys=True).encode()
    ).hexdigest()[:12]
    baseline_stem = directory / f"gate-baseline-v2-{union_id}" / "floored-greedy-replay"
    baseline_stem.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"{directory.name}: replaying floored baseline once for "
        f"{len(pending)} divergent arms / {len(union_witnesses)} witnesses",
        flush=True,
    )
    baseline_replay = execute(
        baseline_stem, baseline_job, timeout,
    )
    if any(baseline_replay[key] != base_result[key]
           for key in ("output_token_hash", "prompt_token_hash")):
        raise RuntimeError(f"Greedy output was not reproduced by floored baseline in {directory}")

    for arm, (result, job, gate_dir, pair_witnesses, keyed_witnesses) in pending.items():
        replay = execute(
            gate_dir / f"{arm}-greedy-replay-v2",
            {**job, "witnesses": keyed_witnesses}, timeout,
        )
        if any(replay[key] != result[key] for key in ("output_token_hash", "prompt_token_hash")):
            raise RuntimeError(f"Greedy output was not reproduced by {arm} in {gate_dir}")

        evidence = {}
        for index, witness in pair_witnesses.items():
            key = f"{arm}:{index}"
            left = baseline_replay["greedy_trace"].get(key)
            right = replay["greedy_trace"].get(key)
            passed = left is not None and right is not None and verified_tie(witness, left, right)
            evidence[index] = {
                **witness, "floored": left, arm: right, "verified_tie": passed,
            }
        write_json(gate_dir / "greedy-adjudication.json", evidence)
        failures = sum(not row["verified_tie"] for row in evidence.values())
        if failures:
            status = {"status": "failed", "divergences": len(pair_witnesses), "unexplained": failures}
            if not continue_after_failure:
                raise RuntimeError(f"D10 did not explain {failures} greedy divergences in {gate_dir}")
        else:
            status = {"status": "verified_ties", "divergences": len(pair_witnesses)}
        statuses[arm] = status
    return statuses


def lower_tail_stats(baseline_rates, candidate_rates):
    if not baseline_rates or len(baseline_rates) != len(candidate_rates):
        return None
    n = len(baseline_rates)
    q_count = max(1, n // 4)
    bottom_idx = sorted(range(n), key=lambda i: baseline_rates[i])[:q_count]
    base_lt = statistics.mean(baseline_rates[i] for i in bottom_idx)
    cand_lt = statistics.mean(candidate_rates[i] for i in bottom_idx)
    return {
        "stratum_size": q_count,
        "baseline_lower_tail_hit_rate": base_lt,
        "candidate_lower_tail_hit_rate": cand_lt,
        "lower_tail_delta_pp": 100.0 * (cand_lt - base_lt),
    }


def run_paired_block(directory, tag, cell, prompts, warmup, arms, snapshots, output_len, rep, timeout,
                     continue_after_gate_failure=False):
    block_file = directory / f"{tag}.json"
    existing = json.loads(block_file.read_text()) if block_file.exists() else []
    existing_by_arm = {r["job"]["arm"]: r for r in existing}
    missing_arms = [a for a in arms if a["name"] not in existing_by_arm]
    order = list(missing_arms)
    random.Random(f"{tag}-{rep}").shuffle(order)

    attempt_dir = directory / f"{tag}-runs"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    # Paired-block summaries intentionally drop token arrays to keep them
    # small. When resuming with additional arms, greedy gate comparisons still
    # need the baseline output tokens; hydrate them from the per-arm artifacts
    # already written by the completed runs rather than rerunning those arms.
    for row in existing:
        if "output_tokens" in row:
            continue
        arm = row["job"]["arm"]
        raw_path = attempt_dir / f"{arm}-k{cell['k']}-r{cell['rows']}.result.json"
        if raw_path.exists():
            raw_result = json.loads(raw_path.read_text())
            if raw_result.get("output_token_hash") != row.get("output_token_hash"):
                raise RuntimeError(f"Cached output-token hash differs for {arm} in {tag}")
            if "output_tokens" in raw_result:
                row["output_tokens"] = raw_result["output_tokens"]
    fan_out = balanced_counts(cell["k"], cell["rows"], None)
    width = max(fan_out)

    results = list(existing)
    # Cached block summaries omit large/reconstructible replay inputs.
    jobs = [
        {**r["job"], "prompts": prompts, "warmup": warmup}
        for r in existing
    ]
    base_job = next((r["job"] for r in existing if r["job"]["arm"] == "floored"), None)
    if base_job is None and order:
        base_job = {
            "phase": "evaluation", "batch": cell["batch"], "k": cell["k"],
            "rows": cell["rows"], "width": width, "fan_out": fan_out,
            "f_max": None, "backup": backup_for(cell["batch"]),
            "snapshots": snapshots, "output_len": output_len,
            "seed": 71291 + rep, "prompts": prompts, "warmup": warmup,
        }
    elif base_job is not None:
        # Result payloads omit the potentially large prompt lists from job metadata.
        base_job = {**base_job, "prompts": prompts, "warmup": warmup}
    for arm in order:
        stem = attempt_dir / f"{arm['name']}-k{cell['k']}-r{cell['rows']}"
        job = {**base_job, "arm": arm["name"], "arm_group": arm["group"], "arm_env": arm["env"]}
        print(f"[{tag}] {arm['name']} B={cell['batch']} K={cell['k']} rows={cell['rows']}", flush=True)
        res = execute(stem, job, timeout)
        jobs.append(job)
        results.append(res)

    for key in ("prompt_token_hash", "tokenizer", "torch_version", "cuda_version"):
        if len({r[key] for r in results}) != 1:
            raise RuntimeError(f"{key} differs across arms in {attempt_dir}")

    # Check greedy equivalence against floored baseline
    base_idx = next(i for i, r in enumerate(results) if r["job"]["arm"] == "floored")
    base_res, base_job = results[base_idx], jobs[base_idx]
    gate_results = {
        r["job"]["arm"]: r.get("greedy_gate", {"status": "baseline"})
        for r in existing
    }
    gate_candidates = []
    for i, (res, job) in enumerate(zip(results, jobs)):
        if i == base_idx or res["job"]["arm"] in existing_by_arm:
            continue
        gate_dir = attempt_dir / f"gate-{res['job']['arm']}"
        gate_dir.mkdir(exist_ok=True)
        gate_candidates.append((res, job, gate_dir))
        if res["job"]["arm"] not in existing_by_arm:
            res["lower_tail_vs_floored"] = lower_tail_stats(
                base_res["per_request_cache_hit_rates"], res["per_request_cache_hit_rates"]
            )
    gate_results.update(check_greedy_candidates(
        base_res, base_job, gate_candidates, attempt_dir, timeout,
        continue_after_failure=continue_after_gate_failure,
    ))

    for res in results:
        res.pop("output_tokens", None)
        res["greedy_gate"] = gate_results.get(res["job"]["arm"], {"status": "baseline"})
    statuses = {res["greedy_gate"]["status"] for res in results}
    for res in results:
        res["throughput_qualified"] = statuses <= {"exact", "verified_ties", "baseline"}
    write_json(block_file, results)
    return results


def cell_worker(manifest_path):
    """Run all jobs for a fixed (batch, k, rows) cell on a single reused LLM instance."""
    sys.path.insert(0, str(ROOT))
    import torch
    from ssd import LLM, SamplingParams

    spec = json.loads(manifest_path.read_text())
    model_path, draft_path = spec["snapshots"]
    batch, k, rows = spec["batch"], spec["k"], spec["rows"]
    fan_out = balanced_counts(k, rows, None)
    width = max(fan_out)
    require_five_gpus(torch)

    cfg_path = Path(os.environ["SSD_BG_CONFIG_FILE"])
    write_json(cfg_path, {"obj": None, "beta": 0.0, "alpha": 0.0, "run_id": "warmup"})

    llm = LLM(
        model_path,
        draft=draft_path,
        num_gpus=WORLD_SIZE,
        speculate=True,
        draft_async=True,
        speculate_k=k,
        async_fan_out=width,
        fan_out_list=fan_out,
        jit_speculate=spec["backup"] == "jit",
        max_num_seqs=batch,
        max_model_len=8192,
        f_max=None,
        flash_ssd=True,
        dynamic_mode="batch_global",
    )
    try:
        if llm.num_tp_gpus != TARGET_TP or llm.model_runner.draft_rank != TARGET_TP:
            raise RuntimeError("Expected verifier ranks 0-3 and draft rank 4")
        tokenizer = llm.tokenizer
        warmup_ids = tokenizer(spec["warmup"], add_special_tokens=False)["input_ids"]
        repeats = math.ceil(batch / len(warmup_ids))
        warmup_params = SamplingParams(temperature=0.0, ignore_eos=True, max_new_tokens=16)
        warmup_reqs = len(warmup_ids) * repeats

        for item in spec["jobs"]:
            job = item["job"]
            result_path = Path(item["result_path"])
            if result_path.exists():
                continue
            llm.collect_draft_metrics(warmup_requests=warmup_reqs, seed=job["seed"])
            llm.generate(warmup_ids * repeats, warmup_params, use_tqdm=False)
            arm_env = job["arm_env"]
            write_json(cfg_path, {
                "obj": arm_env.get("SSD_BG_OBJ"),
                "beta": float(arm_env.get("SSD_BG_BETA", "0.0")),
                "alpha": float(arm_env.get("SSD_BG_ALPHA", "0.0")),
                "run_id": item["run_id"],
            })
            prompts = tokenizer(job["prompts"], add_special_tokens=False)["input_ids"]
            output_len = job["output_len"]
            sample_params = SamplingParams(temperature=0.0, ignore_eos=True, max_new_tokens=output_len)
            torch.manual_seed(job["seed"])
            torch.cuda.reset_peak_memory_stats(0)
            started = perf_counter()
            outputs, metrics = llm.generate(prompts, sample_params, use_tqdm=False)
            torch.cuda.synchronize(0)
            elapsed = perf_counter() - started
            draft_metrics = llm.collect_draft_metrics(
                warmup_requests=warmup_reqs, seed=job["seed"]
            )

            tokens = [output["token_ids"] for output in outputs]
            if len(tokens) != len(prompts) or any(len(ids) != output_len for ids in tokens):
                raise RuntimeError("Benchmark produced incomplete or overlong output")
            hits = metrics["accepted_suffix_lens_on_hit"]
            misses = metrics["accepted_suffix_lens_on_miss"]
            rounds = len(hits) + len(misses)
            timings = [
                start.elapsed_time(end)
                for size, start, end in metrics["target_verify_cuda_events"]
                if size == batch
            ]
            per_seq = {}
            for sid, hit in metrics.get("per_seq_cache_events", []):
                entry = per_seq.setdefault(sid, [0, 0])
                entry[0] += int(bool(hit))
                entry[1] += 1
            ordered_seq_ids = sorted(per_seq.keys())
            per_req_rates = [
                per_seq[sid][0] / per_seq[sid][1]
                for sid in ordered_seq_ids
                if per_seq[sid][1] > 0
            ]
            per_req_mean = statistics.mean(per_req_rates) if per_req_rates else len(hits) / rounds

            result = {
                "job": {k2: v2 for k2, v2 in job.items() if k2 not in ("prompts", "warmup")},
                "snapshots": [str(Path(p).resolve()) for p in (model_path, draft_path)],
                "tokenizer": type(tokenizer).__name__,
                "prompt_token_hash": fingerprint(prompts),
                "output_token_hash": fingerprint(tokens),
                "throughput": len(tokens) * output_len / elapsed,
                "wall_seconds": elapsed,
                "tokens": len(tokens) * output_len,
                "branch_rows": llm.config.MQ_LEN,
                "cache_hits": len(hits),
                "eligible_request_rounds": rounds,
                "cache_hit_rate": len(hits) / rounds,
                "per_request_cache_hit_rate_mean": per_req_mean,
                "per_request_cache_hit_rates": per_req_rates,
                "accepted_draft_tokens_per_request_round": sum(n - 1 for n in hits + misses) / rounds,
                "target_verify_host_ms": 1000 * statistics.mean(metrics["target_verify_times"]),
                "target_verify_median_ms": statistics.median(timings),
                "target_full_batch_rounds": len(timings),
                "target_decode_host_ms": 1000 * statistics.mean(metrics["decode_steps"]),
                "target_wait_for_draft_host_ms": 1000 * statistics.mean(metrics["spec_recv_wait_times"]),
                "target_rank0_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "output_tokens": tokens,
            }
            result.update(draft_metrics)
            write_json(result_path, result)
    finally:
        llm.exit(hard=False)


def launch_cell_worker(cell_dir, cell, warmup, snapshots, manifest_jobs, timeout):
    manifest_path = cell_dir / "cell.manifest.json"
    write_json(manifest_path, {
        "batch": cell["batch"], "k": cell["k"], "rows": cell["rows"],
        "backup": backup_for(cell["batch"]), "snapshots": snapshots,
        "warmup": warmup, "jobs": manifest_jobs,
    })
    cfg_path = cell_dir / "bg_policy.json"
    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
    for key in (
        "LD_LIBRARY_PATH", "NCCL_NET", "NCCL_NET_PLUGIN", "NCCL_TUNER_CONFIG_PATH",
        "NCCL_NET_GDR_LEVEL", "NCCL_IB_TC", "NCCL_IB_FIFO_TC", "NCCL_IB_ADAPTIVE_ROUTING",
        "NCCL_CROSS_NIC", "NCCL_NVLS_CHUNKSIZE", "NCCL_P2P_NET_CHUNKSIZE",
        "SSD_BG_OBJ", "SSD_BG_BETA", "SSD_BG_ALPHA", "SSD_PROFILE", "SSD_PROFILE_DRAFT",
    ):
        env.pop(key, None)
    env["SSD_RECORD_CACHE_TRANSITIONS"] = "1"
    env["SSD_ALLOC_PRIOR"] = "rawc"
    env["SSD_BG_CONFIG_FILE"] = str(cfg_path)
    env["SSD_BENCH_WARMUP_REQUESTS"] = str(
        len(warmup) * math.ceil(cell["batch"] / len(warmup))
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        env["SSD_MASTER_PORT"] = str(sock.getsockname()[1])
    env["SSD_SHM_NAME"] = f"ssd_bgc_{os.getpid()}_{env['SSD_MASTER_PORT']}"

    log_path = cell_dir / "cell.log"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-O", str(Path(__file__).resolve()), "--cell-worker", str(manifest_path)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            import signal
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
    if code != 0:
        raise RuntimeError(f"Cell worker failed ({code}); see {log_path}")


def run_cell_reused(directory, cell, block_specs, warmup, arms, snapshots, output_len, timeout,
                    continue_after_gate_failure=False, skip_gates=False):
    """Run all blocks/reps/arms for a single (batch, k, rows) cell on one LLM instance."""
    pending_blocks = []
    for tag, prompts, rep in block_specs:
        block_file = directory / f"{tag}.json"
        existing = json.loads(block_file.read_text()) if block_file.exists() else []
        existing_names = {r["job"]["arm"] for r in existing}
        missing = [arm for arm in arms if arm["name"] not in existing_names]
        if missing:
            pending_blocks.append((tag, prompts, rep, block_file, missing, existing))
    if not pending_blocks:
        return [json.loads((directory / f"{tag}.json").read_text()) for tag, _, _ in block_specs]

    cell_dir = directory / f"cell-b{cell['batch']}-k{cell['k']}-r{cell['rows']}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    fan_out = balanced_counts(cell["k"], cell["rows"], None)
    width = max(fan_out)

    manifest_jobs = []
    block_job_lists = {}
    for tag, prompts, rep, _, _missing, _existing in pending_blocks:
        order = list(arms)
        random.Random(f"{tag}-{rep}").shuffle(order)
        attempt_dir = directory / f"{tag}-runs"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        b_items = []
        for arm in order:
            stem = attempt_dir / f"{arm['name']}-k{cell['k']}-r{cell['rows']}"
            job = {
                "phase": "evaluation",
                "arm": arm["name"],
                "arm_group": arm["group"],
                "arm_env": arm["env"],
                "batch": cell["batch"],
                "k": cell["k"],
                "rows": cell["rows"],
                "width": width,
                "fan_out": fan_out,
                "f_max": None,
                "backup": backup_for(cell["batch"]),
                "snapshots": snapshots,
                "output_len": output_len,
                "seed": 71291 + rep,
                "prompts": prompts,
                "warmup": warmup,
            }
            res_path = Path(f"{stem}.result.json")
            if not res_path.exists():
                manifest_jobs.append({
                    "run_id": f"{tag}-{arm['name']}",
                    "job": job,
                    "result_path": str(res_path),
                })
            b_items.append((job, res_path))
        block_job_lists[tag] = b_items

    manifest_path = cell_dir / "cell.manifest.json"
    write_json(manifest_path, {
        "batch": cell["batch"],
        "k": cell["k"],
        "rows": cell["rows"],
        "backup": backup_for(cell["batch"]),
        "snapshots": snapshots,
        "warmup": warmup,
        "jobs": manifest_jobs,
    })
    cfg_path = cell_dir / "bg_policy.json"

    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
    for key in (
        "LD_LIBRARY_PATH", "NCCL_NET", "NCCL_NET_PLUGIN", "NCCL_TUNER_CONFIG_PATH",
        "NCCL_NET_GDR_LEVEL", "NCCL_IB_TC", "NCCL_IB_FIFO_TC",
        "NCCL_IB_QPS_PER_CONNECTION", "NCCL_IB_ADAPTIVE_ROUTING",
        "NCCL_CROSS_NIC", "NCCL_NVLS_CHUNKSIZE", "NCCL_P2P_NET_CHUNKSIZE",
        "SSD_BG_OBJ", "SSD_BG_BETA", "SSD_BG_ALPHA", "SSD_PROFILE", "SSD_PROFILE_DRAFT",
    ):
        env.pop(key, None)
    env["SSD_RECORD_CACHE_TRANSITIONS"] = "1"
    env["SSD_ALLOC_PRIOR"] = "rawc"
    env["SSD_BG_CONFIG_FILE"] = str(cfg_path)
    env["SSD_BENCH_WARMUP_REQUESTS"] = str(len(warmup) * math.ceil(cell["batch"] / len(warmup)))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        env["SSD_MASTER_PORT"] = str(sock.getsockname()[1])
    env["SSD_SHM_NAME"] = f"ssd_bgc_{os.getpid()}_{env['SSD_MASTER_PORT']}"

    log_path = cell_dir / "cell.log"
    if manifest_jobs:
        with log_path.open("w") as log:
            process = subprocess.Popen(
                [sys.executable, "-O", str(Path(__file__).resolve()), "--cell-worker", str(manifest_path)],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = process.wait(timeout=timeout)
            except BaseException:
                import signal
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise
        if code != 0:
            raise RuntimeError(f"Cell worker failed ({code}); see {log_path}")

    for tag, prompts, rep, block_file, _missing, existing in pending_blocks:
        b_items = block_job_lists[tag]
        results_by_arm = {r["job"]["arm"]: r for r in existing}
        for job, result_path in b_items:
            if job["arm"] not in results_by_arm:
                results_by_arm[job["arm"]] = json.loads(result_path.read_text())
        results = [results_by_arm[a["name"]] for a in arms]
        jobs = []
        for result in results:
            job = dict(result["job"])
            job.update({"prompts": prompts, "warmup": warmup})
            jobs.append(job)
        base_idx = next(i for i, r in enumerate(results) if r["job"]["arm"] == "floored")
        base_res, base_job = results[base_idx], jobs[base_idx]
        existing_names = {r["job"]["arm"] for r in existing}
        gate_results = {
            r["job"]["arm"]: r.get("greedy_gate", {"status": "baseline"})
            for r in existing
        }
        attempt_dir = directory / f"{tag}-runs"
        gate_candidates = []
        for i, (res, job) in enumerate(zip(results, jobs)):
            if i == base_idx or res["job"]["arm"] in existing_names:
                continue
            res["lower_tail_vs_floored"] = lower_tail_stats(
                base_res["per_request_cache_hit_rates"], res["per_request_cache_hit_rates"]
            )
            if skip_gates:
                gate_results[res["job"]["arm"]] = {
                    "status": "skipped_by_request", "divergences": None,
                }
            else:
                gate_dir = attempt_dir / f"gate-{res['job']['arm']}"
                gate_dir.mkdir(exist_ok=True)
                gate_candidates.append((res, job, gate_dir))
        if not skip_gates:
            gate_results.update(check_greedy_candidates(
                base_res, base_job, gate_candidates, attempt_dir, timeout,
                continue_after_failure=continue_after_gate_failure,
            ))
        for res in results:
            res.pop("output_tokens", None)
            res["greedy_gate"] = gate_results.get(res["job"]["arm"], {"status": "baseline"})
            statuses = {item["status"] for item in gate_results.values()}
            res["throughput_qualified"] = (
                None if "skipped_by_request" in statuses
                else statuses <= {"exact", "verified_ties", "baseline"}
            )
        write_json(block_file, results)

    return [json.loads((directory / f"{tag}.json").read_text()) for tag, _, _ in block_specs]


def select_pilot_winners(pilot_blocks):
    by_arm = {}
    for block in pilot_blocks:
        base = next(r for r in block if r["job"]["arm"] == "floored")
        for r in block:
            name = r["job"]["arm"]
            entry = by_arm.setdefault(name, {"ratios": [], "hit_pp": [], "lt_pp": []})
            entry["ratios"].append(r["throughput"] / base["throughput"])
            entry["hit_pp"].append(100.0 * (r["cache_hit_rate"] - base["cache_hit_rate"]))
            if r.get("lower_tail_vs_floored"):
                entry["lt_pp"].append(r["lower_tail_vs_floored"]["lower_tail_delta_pp"])

    def best_in_group(group_prefix):
        candidates = [a["name"] for a in ALL_ARMS if a["group"] == group_prefix]
        # Prefer arms that pass lower-tail >= -1.0 pp, then highest mean throughput ratio
        feasible = [c for c in candidates if statistics.mean(by_arm[c]["lt_pp"]) >= -1.0]
        pool = feasible if feasible else candidates
        return max(pool, key=lambda c: statistics.mean(by_arm[c]["ratios"]))

    return {
        "best_median": best_in_group("median"),
        "best_ratio": best_in_group("ratio"),
        "summary": {
            name: {
                "mean_throughput_ratio": statistics.mean(vals["ratios"]),
                "mean_hit_delta_pp": statistics.mean(vals["hit_pp"]),
                "mean_lower_tail_delta_pp": statistics.mean(vals["lt_pp"]) if vals["lt_pp"] else 0.0,
            }
            for name, vals in by_arm.items()
        },
    }


def profile_b1_batch_global(output_dir, splits, snapshots, timeout):
    """Profile B=1 batch_global budgets for K=2,3,4,5,6 until no config fits."""
    prof_dir = output_dir / "profile-b1"
    prof_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    summary = {}
    initials = {2: 256, 3: 32, 4: 6, 5: 6, 6: 7}

    def measure(k, rows, reps=1):
        estimates = []
        fan_out = balanced_counts(k, rows, None)
        width = max(fan_out)
        for rep in range(reps):
            stem = prof_dir / f"k{k}-rows{rows}-r{rep}"
            prof_file = Path(f"{stem}.profile.json")
            if prof_file.exists():
                est = json.loads(prof_file.read_text())
            else:
                job = {
                    "phase": "profiling",
                    "arm": "floored",
                    "arm_group": "floored",
                    "arm_env": {},
                    "batch": 1,
                    "k": k,
                    "rows": rows,
                    "width": width,
                    "fan_out": fan_out,
                    "f_max": None,
                    "backup": backup_for(1),
                    "snapshots": snapshots,
                    "output_len": 256,
                    "seed": 71291 + rep,
                    "prompts": splits["profiling"],
                    "warmup": splits["warmup"],
                }
                res = execute(stem, job, timeout)
                draft = res["draft_overlap_median_ms"]
                verifier = res["target_verify_median_ms"]
                est = {
                    "draft_ms": draft,
                    "verifier_ms": verifier,
                    "ratio": draft / verifier,
                    "throughput": res["throughput"],
                    "cache_hit_rate": res["cache_hit_rate"],
                }
                write_json(prof_file, est)
            estimates.append(est)
        rep_med = sorted(estimates, key=lambda r: r["ratio"])[len(estimates) // 2]
        out = {**rep_med, "measurements": estimates}
        records[(k, rows)] = out
        print(
            f"[profile-b1] K={k} rows={rows} ratio={out['ratio']:.4f} "
            f"(draft={out['draft_ms']:.3f}ms, ver={out['verifier_ms']:.3f}ms) n={reps}",
            flush=True,
        )
        return out

    def fits(k, rows):
        rec = records.get((k, rows))
        if rec is None:
            rec = measure(k, rows, reps=1)
            if abs(rec["ratio"] - 1.0) <= 0.02:
                rec = measure(k, rows, reps=2)
        return rec["ratio"] < 1.0

    def target_met(k, rows):
        rec = records[(k, rows)]
        return len(rec["measurements"]) >= 2 and 0.99 < rec["ratio"] < 1.0

    for k in (2, 3, 4, 5, 6):
        minimum = k + 1
        fit, fail = boundary(
            lambda r: fits(k, r),
            minimum,
            None,
            initials[k],
            lambda r: target_met(k, r),
        )
        for r in (fit, fail):
            if r is not None and len(records[(k, r)]["measurements"]) < 2:
                measure(k, r, reps=2)
        summary[str(k)] = {
            "fits": fit,
            "fails": fail,
            "fit_record": records[(k, fit)] if fit is not None else None,
            "fail_record": records[(k, fail)] if fail is not None else None,
        }
        if fit is None:
            print(f"[profile-b1] K={k} has no fitting budget; stopping K sweep.", flush=True)
            break

    write_json(output_dir / "b1-profile-summary.json", summary)
    return summary


def profile_flash_sweep(output_dir, splits, snapshots, timeout, dyn_mode="batch_global", batches=(1, 2, 4, 8, 16), lookaheads=(2, 3, 4, 5, 6), flash_ssd=True):
    """Profile budgets across batch sizes for dyn_mode in {batch_global, intra_seq}."""
    initials_by_batch = {
        1: {1: 512, 2: 256, 3: 32, 4: 6, 5: 6, 6: 7},
        2: {1: 256, 2: 128, 3: 16, 4: 5, 5: 6, 6: 7},
        4: {1: 128, 2: 65, 3: 12, 4: 5, 5: 6, 6: 7},
        8: {1: 64, 2: 43, 3: 8, 4: 5, 5: 6, 6: 7},
        16: {1: 32, 2: 15, 3: 4, 4: 5, 5: 6, 6: 7},
    }
    full_summary = {}
    for batch in batches:
        if dyn_mode == "batch_global" and batch == 1 and flash_ssd and tuple(lookaheads) != (1,):
            prof_dir = output_dir / "profile-b1"
        elif not flash_ssd:
            prof_dir = output_dir / f"profile-{dyn_mode}-noflash-b{batch}"
        elif tuple(lookaheads) == (1,):
            prof_dir = output_dir / f"profile-{dyn_mode}-k1-b{batch}"
        else:
            prof_dir = output_dir / f"profile-{dyn_mode}-b{batch}"
        prof_dir.mkdir(parents=True, exist_ok=True)
        prof_prompts = splits["profiling"][:24]
        records = {}
        batch_summary = {}
        sweep_session = SweepSession(prof_dir / "sweep.log", timeout)

        def measure(k, rows, reps=1):
            estimates = []
            fan_out = balanced_counts(k, rows, None)
            width = max(fan_out)
            for rep in range(reps):
                stem = prof_dir / f"k{k}-rows{rows}-r{rep}"
                prof_file = Path(f"{stem}.profile.json")
                if prof_file.exists():
                    est = json.loads(prof_file.read_text())
                else:
                    job = {
                        "phase": "profiling",
                        "arm": "floored" if dyn_mode == "batch_global" else "specsched",
                        "arm_group": "floored" if dyn_mode == "batch_global" else "intra_seq",
                        "arm_env": {},
                        "dynamic_mode": dyn_mode,
                        "flash_ssd": flash_ssd,
                        "batch": batch,
                        "k": k,
                        "rows": rows,
                        "width": width,
                        "fan_out": fan_out,
                        "f_max": None,
                        "backup": backup_for(batch),
                        "snapshots": snapshots,
                        "output_len": 256,
                        "seed": 71291 + rep,
                        "prompts": prof_prompts,
                        "warmup": splits["warmup"],
                    }
                    res = sweep_session.run(stem, job)
                    draft = res["draft_overlap_median_ms"]
                    verifier = res["target_verify_median_ms"]
                    est = {
                        "draft_ms": draft,
                        "verifier_ms": verifier,
                        "ratio": draft / verifier,
                        "throughput": res["throughput"],
                        "cache_hit_rate": res["cache_hit_rate"],
                    }
                    write_json(prof_file, est)
                estimates.append(est)
            rep_med = sorted(estimates, key=lambda r: r["ratio"])[len(estimates) // 2]
            out = {**rep_med, "measurements": estimates}
            records[(k, rows)] = out
            print(
                f"[profile-{dyn_mode}{'-noflash' if not flash_ssd else ''}] B={batch} K={k} rows={rows} ratio={out['ratio']:.4f} "
                f"(draft={out['draft_ms']:.3f}ms, ver={out['verifier_ms']:.3f}ms) n={reps}",
                flush=True,
            )
            return out

        def fits(k, rows):
            rec = records.get((k, rows))
            if rec is None:
                rec = measure(k, rows, reps=1)
                if abs(rec["ratio"] - 1.0) <= 0.02:
                    rec = measure(k, rows, reps=2)
            return rec["ratio"] < 1.0

        def target_met(k, rows):
            rec = records[(k, rows)]
            return len(rec["measurements"]) >= 2 and 0.99 < rec["ratio"] < 1.0

        try:
            for k in lookaheads:
                minimum = k + 1
                fit, fail = boundary(
                    lambda r: fits(k, r),
                    minimum,
                    None,
                    initials_by_batch[batch][k],
                    lambda r: target_met(k, r),
                )
                for r in (fit, fail):
                    if r is not None and len(records[(k, r)]["measurements"]) < 2:
                        measure(k, r, reps=2)
                batch_summary[str(k)] = {
                    "fits": fit,
                    "fails": fail,
                    "fit_record": records[(k, fit)] if fit is not None else None,
                    "fail_record": records[(k, fail)] if fail is not None else None,
                }
                if fit is None:
                    print(f"[profile-{dyn_mode}] B={batch} K={k} has no fitting budget; stopping K sweep.", flush=True)
                    break
        finally:
            sweep_session.close()
        full_summary[str(batch)] = batch_summary

    suffix = f"{dyn_mode}{'-noflash' if not flash_ssd else ''}"
    if tuple(lookaheads) == (1,):
        suffix += "-k1"
    write_json(output_dir / f"profile-summary-{suffix}.json", full_summary)
    return full_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("profile-b1", "profile-sweep", "pilot", "heldout", "all"), default="all")
    parser.add_argument("--profile-mode", choices=("batch_global", "intra_seq"), default="batch_global")
    parser.add_argument("--profile-batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--profile-lookaheads", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    parser.add_argument("--profile-no-flash", action="store_true")
    parser.add_argument("--primary-reps", type=int, default=3)
    parser.add_argument("--secondary-reps", type=int, default=1)
    parser.add_argument("--include-secondary", action="store_true")
    parser.add_argument("--continue-after-gate-failure", action="store_true",
                        help="Record failed greedy gates and continue collecting exploratory blocks")
    parser.add_argument("--skip-greedy-gates", action="store_true",
                        help="Skip untimed greedy tie-check replays and collect arm results only")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    splits = prompt_splits(Path(os.environ["SSD_DATASET_DIR"]), pilot=False)
    snapshots, token_hashes = pinned_snapshots(splits)

    manifest_path = output / "manifest.json"
    if not manifest_path.exists():
        write_json(manifest_path, {
            "snapshots": snapshots,
            "prompt_token_hashes": token_hashes,
            "primary_cells": PRIMARY_CELLS,
            "secondary_cells": SECONDARY_CELLS,
            "all_arms": ALL_ARMS,
        })

    if args.phase == "profile-b1":
        summary = profile_b1_batch_global(output, splits, snapshots, args.timeout)
        print("B=1 profile summary:", json.dumps(summary, indent=2), flush=True)
        return
    if args.phase == "profile-sweep":
        summary = profile_flash_sweep(
            output, splits, snapshots, args.timeout,
            dyn_mode=args.profile_mode, batches=args.profile_batches,
            lookaheads=args.profile_lookaheads, flash_ssd=not args.profile_no_flash,
        )
        print(f"Profile sweep ({args.profile_mode}) summary:", json.dumps(summary, indent=2), flush=True)
        return

    winners_path = output / "pilot-winners.json"
    if args.phase in ("pilot", "all"):
        pilot_dir = output / "pilot"
        pilot_dir.mkdir(exist_ok=True)
        pilot_blocks = []
        for cell in PRIMARY_CELLS:
            tag = f"pilot-b{cell['batch']}-k{cell['k']}"
            pilot_blocks.append(
                run_paired_block(
                    pilot_dir, tag, cell, splits["profiling"], splits["warmup"],
                    ALL_ARMS, snapshots, output_len=128, rep=0, timeout=args.timeout,
                )
            )
        winners = select_pilot_winners(pilot_blocks)
        write_json(winners_path, winners)
        print("Pilot winners:", json.dumps(winners, indent=2), flush=True)

    if args.phase in ("heldout", "all"):
        winners = json.loads(winners_path.read_text())
        heldout_arms = ALL_ARMS
        heldout_dir = output / "heldout"
        heldout_dir.mkdir(exist_ok=True)
        eval_prompts = splits["evaluation"]  # 512 prompts (128 per dataset, interleaved)
        blocks = [eval_prompts[i * 128 : (i + 1) * 128] for i in range(4)]

        cells_and_reps = [(c, args.primary_reps) for c in PRIMARY_CELLS]
        if args.include_secondary:
            cells_and_reps.extend((c, args.secondary_reps) for c in SECONDARY_CELLS)

        for cell, reps in cells_and_reps:
            block_specs = []
            for b_idx, block_prompts in enumerate(blocks):
                for rep in range(reps):
                    tag = f"b{cell['batch']}-k{cell['k']}-blk{b_idx + 1}-r{rep + 1}"
                    block_specs.append((tag, block_prompts, rep))
            run_cell_reused(
                heldout_dir, cell, block_specs, splits["warmup"], heldout_arms,
                snapshots, output_len=256, timeout=args.timeout,
                continue_after_gate_failure=args.continue_after_gate_failure,
                skip_gates=args.skip_greedy_gates,
            )


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "--cell-worker":
        cell_worker(Path(sys.argv[2]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "--sweep-worker":
        sweep_worker(Path(sys.argv[2]))
    else:
        main()
