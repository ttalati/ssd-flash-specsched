"""Run the paired SpecSched++ versus Theorem 12 experiment."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

from theorem12_policy import fan_out, fit
from theorem12_greedy import attach_trace, first_divergences, verified_tie

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("humaneval", "alpaca", "gsm8k", "ultrafeedback")
TARGET_TP = 4
WORLD_SIZE = TARGET_TP + 1
BATCHES = (1, 2, 4, 8, 16)
BUDGETS = ((2, 3), (4, 3), (4, 4), (6, 3), (6, 4))
WIDTHS = (2, 3, 4, 6, 8)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def prompt_splits(dataset_root, pilot):
    # The processed HumanEval test set has 164 rows, which limits split sizes.
    ranges = {"evaluation": (0, 128), "profiling": (128, 144),
              "calibration": (144, 160), "warmup": (160, 164)}
    if pilot:
        ranges = {"evaluation": (132, 136), "profiling": (128, 132),
                  "calibration": (144, 148), "warmup": (160, 164)}
    texts = {}
    for dataset in DATASETS:
        path = dataset_root / dataset / f"{dataset}_data_10000.jsonl"
        with path.open() as source:
            texts[dataset] = [json.loads(line)["text"] for _, line in zip(range(164), source)]
        if len(texts[dataset]) != 164:
            raise ValueError(f"Expected at least 164 rows in {path}")

    splits = {}
    seen = {}
    for split, (start, stop) in ranges.items():
        prompts = []
        for index in range(start, stop):
            for dataset in DATASETS:
                prompt = texts[dataset][index]
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"Empty or invalid prompt at {dataset}:{index}")
                key = prompt.strip()
                if key in seen and seen[key] != split:
                    raise ValueError(f"Prompt at {dataset}:{index} overlaps {seen[key]} and {split}")
                seen[key] = split
                prompts.append(prompt)
        splits[split] = prompts
    return splits


def calibration_observations(metrics, width, k):
    rows = metrics["cache_transitions"]
    return {
        "width": width,
        "primary_accepted": sum(accepted for _, hit, accepted in rows if hit),
        "primary_trials": sum(min(accepted + 1, k) for _, hit, accepted in rows if hit),
        "next_hits": sum(hit for previous, hit, _ in rows if previous),
        "next_lookups": sum(bool(previous) for previous, _, _ in rows),
    }


def worker(job_path, result_path):
    sys.path.insert(0, str(ROOT))
    import torch
    from ssd import LLM, SamplingParams

    job = json.loads(job_path.read_text())
    model_path, draft_path = job["snapshots"]
    batch, k, width = job["batch"], job["k"], job["width"]
    output_len = job["output_len"]
    rankcdf = job.get("rankcdf")
    torch.manual_seed(job["seed"])
    require_five_gpus(torch)

    llm = LLM(model_path, draft=draft_path, num_gpus=WORLD_SIZE, speculate=True,
              draft_async=True, speculate_k=k, async_fan_out=width,
              fan_out_list=job["fan_out"], jit_speculate=job["backup"] == "jit",
              max_num_seqs=batch, max_model_len=8192, f_max=job.get("f_max"),
              flash_ssd=rankcdf is not None,
              dynamic_mode="intra_seq" if rankcdf is not None or job["arm"] == "specsched" else "none")
    try:
        if llm.num_tp_gpus != TARGET_TP or llm.model_runner.draft_rank != TARGET_TP:
            raise RuntimeError("Expected verifier ranks 0–3 and draft rank 4")
        if llm.config.MQ_LEN != sum(job["fan_out"]) or llm.config.flash_ssd != (rankcdf is not None):
            raise RuntimeError("Engine row budget or attention path differs from the manifest")
        tokenizer = llm.tokenizer
        warmup = tokenizer(job["warmup"], add_special_tokens=False)["input_ids"]
        prompts = tokenizer(job["prompts"], add_special_tokens=False)["input_ids"]
        if any(not ids or len(ids) + output_len > llm.config.max_model_len for ids in warmup + prompts):
            raise ValueError("A prompt is empty after tokenization or exceeds the model context limit")
        if set(map(tuple, warmup)).intersection(map(tuple, prompts)):
            raise ValueError("Warmup and measured prompts overlap after tokenization")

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
        timings = [start.elapsed_time(end) for size, start, end in metrics["target_verify_cuda_events"]
                   if size == batch]
        if not timings or any(not math.isfinite(ms) or ms <= 0 for ms in timings):
            raise RuntimeError("Missing or invalid full-batch verifier timing")
        result = {
            "job": {key: value for key, value in job.items() if key not in ("prompts", "warmup")},
            "snapshots": [str(Path(path).resolve()) for path in (model_path, draft_path)],
            "tokenizer": type(tokenizer).__name__,
            "prompt_token_hash": fingerprint(prompts), "output_token_hash": fingerprint(tokens),
            "throughput": len(tokens) * output_len / elapsed, "wall_seconds": elapsed,
            "tokens": len(tokens) * output_len, "branch_rows": llm.config.MQ_LEN,
            "cache_hit_rate": len(hits) / rounds,
            "accepted_draft_tokens_per_request_round": sum(n - 1 for n in hits + misses) / rounds,
            "target_verify_host_ms": 1000 * statistics.mean(metrics["target_verify_times"]),
            "target_verify_median_ms": statistics.median(timings),
            "target_full_batch_rounds": len(timings),
            "target_decode_host_ms": 1000 * statistics.mean(metrics["decode_steps"]),
            "decode_tokens_per_second": metrics["decode_total_tokens"] / metrics["decode_total_time"],
            "verified_request_rounds": rounds,
            "generated_tokens_per_batch_round": len(tokens) * output_len / len(metrics["decode_steps"]),
            "target_wait_for_draft_host_ms": 1000 * statistics.mean(metrics["spec_recv_wait_times"]),
            "response_bytes": sum(metrics.get("spec_response_bytes", ())),
            "response_count": len(metrics.get("spec_response_bytes", ())),
            "target_rank0_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        }
        if job["phase"] == "calibration":
            result["calibration"] = calibration_observations(metrics, width, k)
        if rankcdf is not None:
            eligible = [hit for previous, hit, _ in metrics["cache_transitions"] if previous is not None]
            result.update(cache_hits=sum(eligible), eligible_request_rounds=len(eligible),
                          cache_hit_rate=sum(eligible) / len(eligible),
                          prompt_tokens=sum(map(len, prompts)))
        if job["phase"] == "evaluation":
            result["output_tokens"] = tokens
        if job.get("hit_value_probe") is not None:
            result["hit_value_rounds"] = {
                "prefixes": metrics["hit_value_prefixes"],
                "outcomes": metrics["hit_value_outcomes"],
                "decode_steps": metrics["decode_steps"],
                "receive_wait": metrics["spec_recv_wait_times"],
                "target_verify": metrics["target_verify_times"],
            }
        if trace is not None:
            result["greedy_trace"] = trace
    finally:
        try:
            if os.environ.get("SSD_ARCHITECTURE_TIMELINE") == "1":
                torch.cuda.synchronize(0)
                torch.cuda.profiler.stop()
        finally:
            llm.exit(hard=False)
    write_json(result_path, result)


def draft_timings(log_path):
    log = log_path.read_text(errors="replace")
    match = re.search(r"Draft sections avg ms \(n=\d+\): (.+)", log)
    measured = re.search(r"Measured branch rows/request=(\d+) rounds=(\d+) draft_peak_allocated_bytes=(\d+)", log)
    overlap = re.search(r"Full-batch draft overlap median_ms=([\d.]+) rounds=(\d+)", log)
    if match is None or measured is None or overlap is None:
        raise RuntimeError(f"Missing draft measurements in {log_path}")
    sections = {name: {"host_ms": float(host), "cuda_ms": float(gpu)}
                for name, host, gpu in re.findall(r"(\w+) cpu=([\d.]+) gpu=([\d.]+)", match[1])}
    rows, rounds, peak = map(int, measured.groups())
    return {"draft_sections": sections, "draft_branch_rows": rows, "draft_rounds": rounds,
            "draft_peak_allocated_bytes": peak, "draft_overlap_median_ms": float(overlap[1]),
            "draft_full_batch_rounds": int(overlap[2])}


def execute(stem, job, timeout):
    job_path = Path(f"{stem}.job.json")
    result_path = Path(f"{stem}.result.json")
    log_path = Path(f"{stem}.log")
    write_json(job_path, job)
    env = os.environ.copy()
    env["SSD_RECORD_CACHE_TRANSITIONS"] = "1" if job["phase"] == "calibration" or "rankcdf" in job else "0"
    env["SSD_ALLOC_PRIOR"] = "rawc"
    env["SSD_DRAFT_RUN_SEED"] = str(job["seed"])
    env["SSD_BENCH_WARMUP_REQUESTS"] = str(len(job["warmup"]) * math.ceil(job["batch"] / len(job["warmup"])))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        env["SSD_MASTER_PORT"] = str(sock.getsockname()[1])
    env["SSD_SHM_NAME"] = f"ssd_{os.getpid()}_{env['SSD_MASTER_PORT']}"
    for key in ("SSD_PROFILE", "SSD_PROFILE_DRAFT", "SSD_PROFILE_TARGET", "SSD_KPROF",
                "SSD_LOG_RANKCDF", "SSD_RANKCDF_LOG_WIDTH", "SSD_RANKCDF_CALIBRATION",
                "SSD_CDF_TABLE", "SSD_CDF_BLEND"):
        env.pop(key, None)
    env.pop("SSD_GREEDY_TOKEN_ONLY", None)
    env.pop("SSD_ALLOC_DEPTH_BOOST", None)
    env.pop("SSD_ALLOC_HIT_WEIGHTS", None)
    env.pop("SSD_ARCHITECTURE_TRACE", None)
    env.pop("SSD_CANDIDATE_SCORING", None)
    if scoring := job.get("candidate_scoring"):
        env["SSD_CANDIDATE_SCORING"] = scoring
    if "glue_reuse" in job:
        env["SSD_D2"] = "1" if job["glue_reuse"] else "0"
    if trace_path := job.get("architecture_trace"):
        env["SSD_ARCHITECTURE_TRACE"] = trace_path
    for key in ("SSD_HIT_VALUE_DEPTH", "SSD_HIT_VALUE_START", "SSD_HIT_VALUE_FORCE"):
        env.pop(key, None)
    if (probe := job.get("hit_value_probe")) is not None:
        env["SSD_HIT_VALUE_DEPTH"] = str(probe["depth"])
        env["SSD_HIT_VALUE_START"] = str(probe["start"])
        env["SSD_HIT_VALUE_FORCE"] = str(int(probe["force"]))
    if job.get("token_only"):
        env["SSD_GREEDY_TOKEN_ONLY"] = "1"
    if weight := job.get("depth_boost"):
        env["SSD_ALLOC_DEPTH_BOOST"] = str(weight)
    if weights := job.get("hit_weights"):
        env["SSD_ALLOC_HIT_WEIGHTS"] = json.dumps(weights)
    if rankcdf := job.get("rankcdf"):
        if "counts" in rankcdf:
            env["SSD_LOG_RANKCDF"] = rankcdf["counts"]
            env["SSD_RANKCDF_LOG_WIDTH"] = str(rankcdf["log_width"])
            if rankcdf.get("calibration"):
                env["SSD_RANKCDF_CALIBRATION"] = "1"
        if "table" in rankcdf:
            env["SSD_CDF_TABLE"] = rankcdf["table"]
            env["SSD_CDF_BLEND"] = str(rankcdf["weight"])
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-O", str(Path(__file__).resolve()), "--worker", str(job_path), str(result_path)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
    if code != 0 or not result_path.exists():
        if "rankcdf" in job:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        raise RuntimeError(f"Benchmark failed ({code}); see {log_path}")
    result = json.loads(result_path.read_text())
    if scoring := job.get("candidate_scoring"):
        line = re.search(r"Candidate scoring=(\S+) cached_rounds=(\d+)", log_path.read_text(errors="replace"))
        if line is None or line[1] != scoring:
            raise RuntimeError(f"Could not verify candidate scoring mode in {log_path}")
        result["cached_scoring_rounds"] = int(line[2])
        write_json(result_path, result)
    if "rankcdf" in job:
        log = log_path.read_text(errors="replace")
        expected = f"MQ_LEN={sum(job['fan_out'])}, f_max={job['f_max']}"
        if expected not in log:
            raise RuntimeError(f"Could not verify rank-CDF budget and candidate width in {log_path}")
        weights = re.findall(r"\[SpecSched\+\+\] rank-CDF blend=(\S+)", log)
        if weights != ([str(job["rankcdf"]["weight"])] if "table" in job["rankcdf"] else []):
            raise RuntimeError(f"Unexpected effective rank-CDF blend in {log_path}")
    result.update(draft_timings(log_path))
    if result["draft_branch_rows"] != result["branch_rows"] or result["draft_rounds"] == 0:
        raise RuntimeError(f"Draft row budget was not verified in {log_path}")
    if (result["draft_full_batch_rounds"] != result["target_full_batch_rounds"]
            or not math.isfinite(result["draft_overlap_median_ms"])
            or result["draft_overlap_median_ms"] <= 0):
        raise RuntimeError(f"Full-batch draft and verifier timing does not reconcile in {log_path}")
    return result


def run_block(directory, phase, batch, repetition, configurations, splits, timeout, snapshots, pilot, f_max=None):
    name = f"{phase}-b{batch}-r{repetition}"
    block = directory / (name + ".json")
    if block.exists():
        return json.loads(block.read_text())
    order = list(configurations)
    if phase == "evaluation":
        if (batch + repetition) % 2:
            order.reverse()
    else:
        random.Random(f"{name}-20261125").shuffle(order)
    results, jobs = [], []
    attempt = 1
    while (directory / f"{name}-attempt{attempt}").exists():
        attempt += 1
    attempt_dir = directory / f"{name}-attempt{attempt}"
    attempt_dir.mkdir()
    for arm, k, width, rows in order:
        job = {"phase": phase, "arm": arm, "batch": batch, "temperature": 0.0,
               "repetition": repetition, "k": k, "width": width, "fan_out": rows, "f_max": f_max,
               "backup": backup_for(batch), "snapshots": snapshots,
               "output_len": 64 if pilot else 256, "seed": 71291 + repetition,
               "prompts": splits[phase], "warmup": splits["warmup"]}
        print(f"{name} {arm} K={k} MQ={sum(rows)}", flush=True)
        jobs.append(job)
        results.append(execute(attempt_dir / f"{arm}-k{k}-f{width}", job, timeout))
    for key in ("prompt_token_hash", "tokenizer", "torch_version", "cuda_version"):
        if len({row[key] for row in results}) != 1:
            raise RuntimeError(f"{key} differs across arms in {attempt_dir}")
    if phase == "evaluation":
        gate = check_greedy_pair(results, jobs, attempt_dir, timeout)
        for row in results:
            row.pop("output_tokens")
            row["greedy_gate"] = gate
    write_json(block, results)
    return results


def check_greedy_pair(results, jobs, directory, timeout):
    if results[0]["output_token_hash"] == results[1]["output_token_hash"]:
        return {"status": "exact", "divergences": 0}
    witnesses = first_divergences(*(row["output_tokens"] for row in results))
    print(f"{directory.name}: replaying both arms to check {len(witnesses)} greedy divergences", flush=True)
    replays = []
    for measured, job in zip(results, jobs):
        replay = execute(directory / f"{job['arm']}-greedy-replay", {**job, "witnesses": witnesses}, timeout)
        if any(replay[key] != measured[key] for key in ("output_token_hash", "prompt_token_hash")):
            raise RuntimeError(f"Greedy output was not reproduced by {job['arm']} in {directory}")
        replays.append(replay)

    evidence = {}
    for index, witness in witnesses.items():
        left, right = (row["greedy_trace"].get(index) for row in replays)
        passed = left is not None and right is not None and verified_tie(witness, left, right)
        evidence[index] = {**witness, jobs[0]["arm"]: left, jobs[1]["arm"]: right, "verified_tie": passed}
    write_json(directory / "greedy-adjudication.json", evidence)
    failures = sum(not row["verified_tie"] for row in evidence.values())
    if failures:
        raise RuntimeError(f"D10 did not explain {failures} greedy divergences in {directory}")
    return {"status": "verified_ties", "divergences": len(witnesses)}


def backup_for(batch):
    return "jit" if batch == 1 else "fast"


def select_budget(runs):
    candidates = []
    for run in runs:
        job = run["job"]
        draft_ms = run["draft_overlap_median_ms"]
        verify_ms = run["target_verify_median_ms"]
        if any(not math.isfinite(ms) or ms <= 0 for ms in (draft_ms, verify_ms)):
            raise ValueError("Budget selection needs positive, finite draft and verifier timings")
        candidates.append({"k": job["k"], "width": job["width"], "branch_rows": run["branch_rows"],
                           "draft_overlap_median_ms": draft_ms, "target_verify_median_ms": verify_ms,
                           "ratio": draft_ms / verify_ms})
    selected = max((row for row in candidates if row["ratio"] < 1),
                   key=lambda row: (row["ratio"], -row["branch_rows"], -row["k"]), default=None)
    return {"candidates": candidates, "selected": selected}


def paired_stats(dynamic, baseline):
    if not dynamic or len(dynamic) != len(baseline):
        raise ValueError("Paired statistics require equal nonempty samples")
    delta = [a - b for a, b in zip(dynamic, baseline)]
    relative = [100 * (a / b - 1) for a, b in zip(dynamic, baseline)]
    result = {"specsched_mean": statistics.mean(dynamic), "baseline_mean": statistics.mean(baseline),
              "delta": delta, "relative_percent": relative}
    for name, values in (("delta", delta), ("relative_percent", relative)):
        result[f"{name}_mean"] = statistics.mean(values)
        if len(values) > 1:
            rng = random.Random(1212)
            means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(10000))
            result[f"{name}_sd"] = statistics.stdev(values)
            result[f"{name}_ci95"] = [means[250], means[9749]]
    return result


def summarize(runs, selected):
    repetitions = {}
    for run in runs:
        job = run["job"]
        repetitions.setdefault(job["repetition"], {})[job["arm"]] = run
    if not repetitions or any(pair.keys() != {"specsched", "theorem12"} for pair in repetitions.values()):
        raise ValueError("Expected two arms for every evaluation repetition")
    pairs = [repetitions[rep] for rep in sorted(repetitions)]
    fields = ("throughput", "wall_seconds", "cache_hit_rate", "accepted_draft_tokens_per_request_round",
              "draft_overlap_median_ms", "target_verify_median_ms", "target_wait_for_draft_host_ms",
              "draft_sections", "greedy_gate")
    return {
        "selected": selected,
        "paired_throughput": paired_stats([pair["specsched"]["throughput"] for pair in pairs],
                                          [pair["theorem12"]["throughput"] for pair in pairs]),
        "repetitions": [{arm: {key: row[key] for key in fields} for arm, row in pair.items()} for pair in pairs],
    }


def require_five_gpus(torch):
    if torch.cuda.device_count() != WORLD_SIZE:
        raise RuntimeError("Expose exactly five CUDA GPUs: four verifier ranks followed by one draft rank")


def pinned_snapshots(splits):
    sys.path.insert(0, str(ROOT))
    from bench_helpers import get_model_paths
    from transformers import AutoConfig, AutoTokenizer

    _, target, draft = get_model_paths(SimpleNamespace(llama=False, size="32", draft="0.6", eagle=False))
    snapshots = [str(Path(path).resolve()) for path in (target, draft)]
    for path in map(Path, snapshots):
        index = path / "model.safetensors.index.json"
        shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
        missing = sorted(shard for shard in shards if not (path / shard).is_file())
        if missing:
            raise FileNotFoundError(f"Incomplete checkpoint at {path}: missing {', '.join(missing)}")
    target_config, draft_config = (AutoConfig.from_pretrained(path) for path in snapshots)
    if any(count % TARGET_TP for count in (target_config.num_attention_heads, target_config.num_key_value_heads)):
        raise ValueError(f"Target query and KV heads must divide evenly across {TARGET_TP} verifier ranks")
    tokenizer, draft_tokenizer = (AutoTokenizer.from_pretrained(path, use_fast=True) for path in snapshots)
    if target_config.vocab_size != draft_config.vocab_size or tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("The verifier and drafter checkpoints must use the same vocabulary and token IDs")
    fingerprints = {}
    seen = {}
    for phase, texts in splits.items():
        prompts = tokenizer(texts, add_special_tokens=False)["input_ids"]
        for ids in prompts:
            if not ids:
                raise ValueError(f"Empty tokenized prompt in {phase}")
            key = tuple(ids)
            if key in seen and seen[key] != phase:
                raise ValueError(f"Tokenized prompt overlaps {seen[key]} and {phase}")
            seen[key] = phase
        fingerprints[phase] = fingerprint(prompts)
    return snapshots, fingerprints


def experiment(args):
    batches = (1, 16) if args.pilot else BATCHES
    repetitions = 1 if args.pilot else 5
    budgets = tuple((k, width) for k, width in BUDGETS if args.f_max is None or width <= args.f_max)
    widths = tuple(width for width in WIDTHS if args.f_max is None or width <= args.f_max)
    if not budgets or len(widths) < 2:
        raise ValueError("The supplied cap leaves no profiling grid or fewer than two calibration widths")
    plan = {"pilot": args.pilot, "target": "Qwen/Qwen3-32B", "draft": "Qwen/Qwen3-0.6B",
            "target_ranks": list(range(TARGET_TP)), "draft_rank": TARGET_TP,
            "batches": list(batches), "backup": {str(batch): backup_for(batch) for batch in batches},
            "temperature": 0.0, "flash_ssd": False, "profiling_grid": budgets, "f_max": args.f_max,
            "calibration_widths": widths, "evaluation_repetitions": repetitions, "greedy_gate": "D10"}
    if args.plan:
        print(json.dumps(plan, indent=2))
        return

    import torch

    require_five_gpus(torch)
    splits = prompt_splits(Path(os.environ["SSD_DATASET_DIR"]), args.pilot)
    snapshots, prompt_token_hashes = pinned_snapshots(splits)
    args.output.mkdir(parents=True, exist_ok=True)
    source_files = sorted((ROOT / "ssd").rglob("*.py")) + [
        Path(__file__).resolve(), ROOT / "bench/theorem12_policy.py", ROOT / "bench/bench_helpers.py",
        ROOT / "bench/theorem12_greedy.py",
    ]
    devices = [torch.cuda.get_device_properties(rank) for rank in range(WORLD_SIZE)]
    placement = [{"rank": rank, "role": "verifier" if rank < TARGET_TP else "drafter",
                  "uuid": str(device.uuid), "name": device.name, "memory_bytes": device.total_memory}
                 for rank, device in enumerate(devices)]
    run_metadata = {**plan, "prompt_token_hashes": prompt_token_hashes, "snapshots": snapshots,
                    "placement": placement,
                    "prompt_hashes": {name: fingerprint(prompts) for name, prompts in splits.items()},
                    "source_hashes": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in source_files},
                    "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    "gpus": subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version",
                                                      "--format=csv,noheader"], text=True).splitlines(),
                    "environment": {key: os.environ[key] for key in (
                        "SSD_HF_CACHE", "SSD_DATASET_DIR", "SSD_CUDA_ARCH", "TORCH_CUDA_ARCH_LIST",
                        "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
                        "NCCL_NET_PLUGIN", "NCCL_IB_DISABLE", "NCCL_NET",
                    ) if key in os.environ}}
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != json.loads(json.dumps(run_metadata)):
        raise RuntimeError("Existing run manifest differs; use its original configuration or a fresh output directory")
    write_json(manifest_path, run_metadata)

    def run(phase, batch, rep, configs):
        results = run_block(args.output, phase, batch, rep, configs, splits, args.timeout,
                            snapshots, args.pilot, args.f_max)
        if any(row["prompt_token_hash"] != prompt_token_hashes[phase] for row in results):
            raise RuntimeError(f"Prompt tokens in {phase} differ from the frozen manifest")
        return results

    parameters = {}
    for batch in (1, 2):
        backup = backup_for(batch)
        probes = [("constant", 4, width, [width] * 5) for width in widths]
        observations = [row["calibration"] for row in run("calibration", batch, 0, probes)]
        parameters[backup] = fit(observations, 4)
        write_json(args.output / f"calibration-{backup}.json",
                   {"parameters": parameters[backup], "probes": observations})

    selections = {}
    for batch in batches:
        design = [("specsched", k, width, [width] * (k + 1)) for k, width in budgets]
        selection = select_budget(run("profiling", batch, 0, design))
        selected = selection["selected"]
        if selected is not None:
            fit_for_backup = parameters[backup_for(batch)]
            selected["theorem12_fan_out"] = fan_out(selected["k"], selected["branch_rows"], args.f_max,
                                                   fit_for_backup["acceptance"], fit_for_backup["exponent"])
        selection["status"] = "selected" if selected is not None else "unresolved"
        selections[batch] = selection
    write_json(args.output / "selections.json", selections)

    summaries = {}
    for batch, selection in selections.items():
        selected = selection["selected"]
        if selected is None:
            print(f"B={batch}: no profiled budget kept draft overlap strictly below verifier time", flush=True)
            summaries[batch] = {"status": "unresolved"}
            continue
        k, width = selected["k"], selected["width"]
        configurations = [("specsched", k, width, [width] * (k + 1)),
                          ("theorem12", k, width, selected["theorem12_fan_out"])]
        evaluation = [row for rep in range(repetitions) for row in run("evaluation", batch, rep, configurations)]
        summaries[batch] = {"status": "measured", **summarize(evaluation, selected)}
        write_json(args.output / f"summary-b{batch}.json", summaries[batch])
    write_json(args.output / "summary.json", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Use short, non-confirmatory prompts at B=1 and B=16")
    parser.add_argument("--plan", action="store_true", help="Print the run matrix without importing CUDA libraries")
    parser.add_argument("--f-max", type=int, help="Optional branch cap per request and outcome")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=int, default=7200, help="Seconds allowed per subprocess")
    parser.add_argument("--worker", nargs=2, type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.f_max is not None and args.f_max < 1:
        parser.error("--f-max must be positive")
    if args.worker:
        worker(*args.worker)
    else:
        if args.output is None:
            args.output = ROOT / "bench/results" / ("theorem12-pilot" if args.pilot else "theorem12")
        experiment(args)


if __name__ == "__main__":
    main()
