"""Run the comparison specified in EXPERIMENT_COMPARISON_AGAINST_BASELINES.md."""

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
import time
from time import perf_counter

from run_theorem12 import (
    ROOT, TARGET_TP, WORLD_SIZE, backup_for, fingerprint, pinned_snapshots,
    prompt_splits, require_five_gpus, write_json,
)
from theorem12_policy import fan_out, fit

BATCHES = (1, 2, 4, 8, 16)
# Uniform and geometric budgets are set to the same maximum fitting budgets
# as no-Flash SpecSched, based on the user's latest budget sweep. K is the
# largest lookahead that fits for all four arms at each batch size.
STATIC_CELL = {1: (4, 6), 2: (3, 16), 4: (3, 12), 8: (3, 8), 16: (2, 15)}
ARM_CELLS = {
    "specsched_no_flash": {1: (4, 6), 2: (3, 16), 4: (3, 12), 8: (3, 8), 16: (2, 15)},
    "specsched_flash": {1: (4, 72), 2: (3, 118), 4: (3, 64), 8: (3, 32), 16: (2, 20)},
    "global_auction_flash": {1: (4, 60), 2: (3, 120), 4: (3, 60), 8: (3, 32), 16: (2, 21)},
}
CAL_WIDTHS = (2, 3, 4, 6, 8)
HELDOUT_PROMPTS_PER_DATASET = 32
HELDOUT_PROMPT_COUNT = 4 * HELDOUT_PROMPTS_PER_DATASET
OUTPUT_TOKENS_PER_PROMPT = 256
EVALUATION_REPETITIONS = 1
ARMS = (
    ("uniform", False, "none"),
    ("geometric", False, "none"),
    ("specsched_no_flash", False, "intra_seq"),
    ("specsched_flash", True, "intra_seq"),
    ("global_auction_flash", True, "batch_global"),
)
ACCEPTANCE_STUDY_ARMS = (
    ("uniform", False, "none"),
    ("specsched_flash", True, "intra_seq"),
    ("global_auction_flash", True, "batch_global"),
)
# Use every K that fits all three arms at B=1. At larger batches use the
# largest K shared by the no-Flash uniform control, Flash SpecSched, and
# Flash global auction. MQ values are maximum fitting rows/request by arm.
ACCEPTANCE_STUDY_CELLS = {
    1: {
        1: {"uniform": 640, "specsched_flash": 864, "global_auction_flash": 864},
        2: {"uniform": 256, "specsched_flash": 400, "global_auction_flash": 384},
        3: {"uniform": 32, "specsched_flash": 240, "global_auction_flash": 197},
        4: {"uniform": 6, "specsched_flash": 72, "global_auction_flash": 60},
    },
    2: {3: {"uniform": 16, "specsched_flash": 118, "global_auction_flash": 120}},
    4: {3: {"uniform": 12, "specsched_flash": 64, "global_auction_flash": 60}},
    8: {3: {"uniform": 8, "specsched_flash": 32, "global_auction_flash": 32}},
    16: {2: {"uniform": 15, "specsched_flash": 20, "global_auction_flash": 21}},
}


def grouped(items, size):
    if len(items) % size:
        raise ValueError(f"{len(items)} prompts do not divide into groups of {size}")
    return [items[i:i + size] for i in range(0, len(items), size)]


def policy_weights(k, acceptance):
    return [(1 - acceptance) * acceptance**j for j in range(k)] + [acceptance**k]


def clear_prefix_cache(llm):
    """Drop cross-job prefix reuse while retaining the persistent model worker."""
    for manager in (llm.scheduler.block_manager, llm.scheduler.draft_block_manager):
        if manager.used_block_ids:
            raise RuntimeError("Cannot clear prefix cache while sequences still own blocks")
        manager.hash_to_block_id.clear()


def worker(manifest_path):
    sys.path.insert(0, str(ROOT))
    import torch
    from ssd import LLM, SamplingParams

    spec = json.loads(Path(manifest_path).read_text())
    model_path, draft_path = spec["snapshots"]
    batch = spec["batch"]
    is_flash = spec["flash_ssd"]
    warmup_text = spec["warmup"]
    require_five_gpus(torch)
    first = spec["jobs"][0]
    initial_k = first["k"]
    initial_dyn = first["dynamic_mode"]
    llm = LLM(
        model_path, draft=draft_path, num_gpus=WORLD_SIZE, speculate=True,
        draft_async=True, speculate_k=initial_k,
        async_fan_out=max(first["fan_out"]), fan_out_list=first["fan_out"],
        jit_speculate=backup_for(batch) == "jit", max_num_seqs=batch,
        max_model_len=8192, f_max=None, flash_ssd=is_flash,
        dynamic_mode=initial_dyn,
    )
    try:
        if llm.num_tp_gpus != TARGET_TP or llm.model_runner.draft_rank != TARGET_TP:
            raise RuntimeError("Expected verifier ranks 0-3 and draft rank 4")
        tokenizer = llm.tokenizer
        warmup_ids = tokenizer(warmup_text, add_special_tokens=False)["input_ids"]
        warmup_params = SamplingParams(temperature=0.0, ignore_eos=True, max_new_tokens=16)
        warmup_requests = len(warmup_ids) * math.ceil(batch / len(warmup_ids))

        for job in spec["jobs"]:
            job_k = job["k"]
            if (job_k != llm.config.speculate_k or job["dynamic_mode"] != llm.config.dynamic_mode
                    or job["fan_out"] != llm.config.fan_out_list):
                llm.reconfigure(
                    speculate_k=job_k, async_fan_out=max(job["fan_out"]),
                    fan_out_list=job["fan_out"], f_max=None,
                    dynamic_mode=job["dynamic_mode"],
                    jit_speculate=backup_for(batch) == "jit",
                    warmup_requests=warmup_requests, seed=job["seed"],
                )
            clear_prefix_cache(llm)
            prompts = job["prompts"]
            batches = grouped(prompts, batch)
            warmup_repeats = math.ceil(batch / len(warmup_ids))
            llm.generate(warmup_ids * warmup_repeats, warmup_params, use_tqdm=False)
            llm.collect_draft_metrics(warmup_requests=warmup_requests, seed=job["seed"])
            clear_prefix_cache(llm)
            params = SamplingParams(temperature=0.0, ignore_eos=True, max_new_tokens=job["output_len"])
            all_outputs, all_hits, all_misses, all_events, all_transitions = [], [], [], [], []
            accepted_by_step = []
            cache_hit_fractions = []
            verify_host, decode_steps, wait_draft = [], [], []
            decode_total_tokens = 0
            decode_total_time = 0.0
            prefill_total_tokens = 0
            prefill_total_time = 0.0
            torch.manual_seed(job["seed"])
            torch.cuda.reset_peak_memory_stats(0)
            started = perf_counter()
            for prompt_group in batches:
                input_ids = tokenizer(prompt_group, add_special_tokens=False)["input_ids"]
                if any(not row or len(row) + job["output_len"] > llm.config.max_model_len for row in input_ids):
                    raise ValueError("Empty prompt or prompt exceeds the model context limit")
                outputs, metrics = llm.generate(input_ids, params, use_tqdm=False)
                all_outputs.extend(output["token_ids"] for output in outputs)
                all_hits.extend(metrics["accepted_suffix_lens_on_hit"])
                all_misses.extend(metrics["accepted_suffix_lens_on_miss"])
                cache_hit_fractions.extend(metrics["cache_hits"])
                all_transitions.extend(metrics.get("cache_transitions", []))
                accepted_by_step.extend(metrics.get("accepted_draft_tokens_by_step", []))
                all_events.extend((size, start, end) for size, start, end in metrics["target_verify_cuda_events"])
                verify_host.extend(metrics["target_verify_times"])
                decode_steps.extend(metrics["decode_steps"])
                wait_draft.extend(metrics["spec_recv_wait_times"])
                decode_total_tokens += int(metrics.get("decode_total_tokens", 0))
                decode_total_time += float(metrics.get("decode_total_time", 0.0))
                prefill_total_tokens += int(metrics.get("prefill_total_tokens", 0))
                prefill_total_time += float(metrics.get("prefill_total_time", 0.0))
            torch.cuda.synchronize(0)
            elapsed = perf_counter() - started
            draft_metrics = llm.collect_draft_metrics(warmup_requests=warmup_requests, seed=job["seed"])
            rounds = len(all_hits) + len(all_misses)
            timings = [start.elapsed_time(end) for size, start, end in all_events if size == batch]
            if len(all_outputs) != len(prompts) or any(len(x) != job["output_len"] for x in all_outputs):
                raise RuntimeError("Incomplete generated output")
            if not rounds:
                raise RuntimeError("No eligible request lookups were recorded")
            draft_rounds = draft_metrics["draft_full_batch_rounds"]
            timing_counts_match = len(timings) == draft_rounds
            result = {
                "job": {key: value for key, value in job.items() if key != "prompts"},
                "prompt_token_hash": fingerprint(tokenizer(prompts, add_special_tokens=False)["input_ids"]),
                "output_token_hash": fingerprint(all_outputs),
                "throughput": decode_total_tokens / decode_total_time if decode_total_time > 0 else 0.0,
                "decode_throughput": decode_total_tokens / decode_total_time if decode_total_time > 0 else 0.0,
                "decode_tokens": decode_total_tokens,
                "decode_seconds": decode_total_time,
                "prefill_tokens": prefill_total_tokens,
                "prefill_seconds": prefill_total_time,
                "e2e_throughput": len(prompts) * job["output_len"] / elapsed,
                "wall_seconds": elapsed, "tokens": len(prompts) * job["output_len"],
                "cache_hits": len(all_hits), "eligible_request_lookups": rounds,
                "cache_hit_rate": len(all_hits) / rounds,
                "accepted_draft_step_counts": [
                    sum(row[step] for row in accepted_by_step)
                    for step in range(job_k)
                ],
                "accepted_draft_step_trials": [
                    sum(all(row[:step]) for row in accepted_by_step)
                    for step in range(job_k)
                ],
                "average_accepted_draft_tokens_per_verifier_round": (
                    sum(map(sum, accepted_by_step)) / len(accepted_by_step)
                    if accepted_by_step else None
                ),
                "accepted_draft_step_mean_per_round": [
                    (sum(row[step] for row in accepted_by_step) / len(accepted_by_step)
                     if accepted_by_step else None)
                    for step in range(job_k)
                ],
                "accepted_draft_step_conditional_rate": [
                    (sum(row[step] for row in accepted_by_step) /
                     max(1, sum(all(row[:step]) for row in accepted_by_step)))
                    for step in range(job_k)
                ],
                "accepted_draft_verifier_request_rounds": len(accepted_by_step),
                "cache_batch_rounds": len(cache_hit_fractions),
                "cache_stall_rounds": sum(hit_fraction < 1.0 for hit_fraction in cache_hit_fractions),
                "cache_stall_rate": (sum(hit_fraction < 1.0 for hit_fraction in cache_hit_fractions)
                                     / len(cache_hit_fractions) if cache_hit_fractions else None),
                "target_verify_median_ms": statistics.median(timings) if timings else None,
                "target_verify_host_ms": 1000 * statistics.mean(verify_host) if verify_host else None,
                "target_decode_host_ms": 1000 * statistics.mean(decode_steps) if decode_steps else None,
                "target_wait_for_draft_host_ms": 1000 * statistics.mean(wait_draft) if wait_draft else None,
                "target_full_batch_rounds": len(timings),
                "draft_full_batch_rounds": draft_rounds,
                "full_batch_timing_counts_match": timing_counts_match,
                "branch_rows": llm.config.MQ_LEN,
                "output_tokens": all_outputs,
                "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                "snapshots": [str(Path(p).resolve()) for p in (model_path, draft_path)],
                "branch_accounting": draft_metrics,
            }
            if job["phase"] == "calibration":
                transitions = all_transitions
                result["calibration"] = {
                    "width": max(job["fan_out"]),
                    "primary_accepted": sum(a for _, hit, a in transitions if hit),
                    "primary_trials": sum(min(a + 1, job_k) for _, hit, a in transitions if hit),
                    "next_hits": sum(hit for previous, hit, _ in transitions if previous),
                    "next_lookups": sum(bool(previous) for previous, _, _ in transitions),
                }
            write_json(Path(job["result_path"]), result)
    finally:
        llm.exit(hard=False)


def launch(output, batch, is_flash, jobs, snapshots, warmup, timeout):
    path = output / f"worker-b{batch}-flash{int(is_flash)}.manifest.json"
    write_json(path, {"batch": batch, "k": jobs[0]["k"], "flash_ssd": is_flash,
                      "snapshots": snapshots, "warmup": warmup, "jobs": jobs})
    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
    env["SSD_RECORD_CACHE_TRANSITIONS"] = "1"
    env["SSD_RECORD_BRANCH_VECTORS"] = "1"
    env["SSD_ALLOC_PRIOR"] = "rawc"
    env["SSD_BENCH_WARMUP_REQUESTS"] = str(len(warmup) * math.ceil(batch / len(warmup)))
    for key in ("SSD_PROFILE", "SSD_PROFILE_DRAFT", "SSD_BG_OBJ", "SSD_BG_BETA", "SSD_BG_ALPHA"):
        env.pop(key, None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        env["SSD_MASTER_PORT"] = str(sock.getsockname()[1])
    env["SSD_SHM_NAME"] = f"ssd_cmp_{os.getpid()}_{env['SSD_MASTER_PORT']}"
    log_path = output / f"worker-b{batch}-flash{int(is_flash)}-{int(time.time())}.log"
    with log_path.open("w") as log:
        process = subprocess.Popen([sys.executable, "-O", str(Path(__file__).resolve()), "--worker", str(path)],
                                   cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            import signal
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise
    if code:
        raise RuntimeError(f"Comparison worker exited {code}; see {log_path}")


def run_acceptance_study(output, selected_arms, splits, snapshots, timeout):
    """Run each B/K cell with one persistent worker per B/path."""
    for batch, k_cells in ACCEPTANCE_STUDY_CELLS.items():
        prompts = splits["evaluation"]
        for k, budgets in k_cells.items():
            jobs_by_flash = {False: [], True: []}
            vectors = {}
            for arm, _, _ in selected_arms:
                budget = budgets[arm]
                vector = [budget // (k + 1) + int(i < budget % (k + 1))
                          for i in range(k + 1)]
                if sum(vector) != budget or min(vector) < 1:
                    raise RuntimeError(f"Invalid fan-out vector for B={batch}, K={k}, arm={arm}")
                vectors[arm] = vector
            write_json(output / f"fanout-b{batch}-k{k}.json", {
                "batch": batch, "K": k, "settings": budgets, "vectors": vectors,
                "budget_source": "budget_test.md, maximum fitting budget per arm",
            })
            order = list(selected_arms)
            random.Random(f"{batch}-{k}-evaluation-0").shuffle(order)
            for arm, flash, dynamic_mode in order:
                target = output / f"evaluation-b{batch}-k{k}-r0-{arm}.json"
                if target.exists():
                    continue
                jobs_by_flash[flash].append({
                    "phase": "evaluation", "arm": arm, "batch": batch, "k": k,
                    "fan_out": vectors[arm], "dynamic_mode": dynamic_mode,
                    "seed": 71291, "output_len": OUTPUT_TOKENS_PER_PROMPT,
                    "prompts": prompts, "result_path": str(target),
                })
            for is_flash, jobs in jobs_by_flash.items():
                if jobs:
                    launch(output, batch, is_flash, jobs, snapshots, splits["warmup"], timeout)

        for k in k_cells:
            results = [json.loads((output / f"evaluation-b{batch}-k{k}-r0-{arm}.json").read_text())
                       for arm, _, _ in selected_arms]
            baseline = next(row for row in results if row["job"]["arm"] == "uniform")
            if any(row["prompt_token_hash"] != baseline["prompt_token_hash"] for row in results):
                raise RuntimeError(f"Prompt token hash mismatch at B={batch}, K={k}")
            correctness = {}
            for row in results:
                arm = row["job"]["arm"]
                if arm == "uniform":
                    continue
                expected = baseline["output_tokens"]
                actual = row["output_tokens"]
                correctness[arm] = {
                    "matches_uniform_exactly": expected == actual,
                    "mismatched_output_tokens": sum(
                        x != y for xrow, yrow in zip(expected, actual) for x, y in zip(xrow, yrow)),
                    "mismatched_prompts": sum(x != y for x, y in zip(expected, actual)),
                }
            write_json(output / f"correctness-b{batch}-k{k}.json", {
                "method": "exact comparison of timed held-out output tokens",
                "does_not_use_replay": True,
                "uniform_output_token_hash": baseline["output_token_hash"],
                "arms": correctness,
                "all_exact": all(item["matches_uniform_exactly"] for item in correctness.values()),
            })

    expected = [output / f"evaluation-b{batch}-k{k}-r0-{arm}.json"
                for batch, cells in ACCEPTANCE_STUDY_CELLS.items()
                for k in cells for arm, _, _ in selected_arms]
    missing = [path.name for path in expected if not path.exists()]
    if missing:
        raise RuntimeError(f"Acceptance study incomplete; missing {len(missing)} results: {missing[:5]}")
    for script in ("summarize_acceptance_study.py", "create_acceptance_allocation_notebook.py"):
        subprocess.run([sys.executable, str(ROOT / "bench" / script), "--results-dir", str(output)],
                       cwd=ROOT, check=True)


def experiment(args):
    output = args.output.resolve()
    selected_arms = (list(ACCEPTANCE_STUDY_ARMS) if args.acceptance_study else
                     [entry for entry in ARMS if args.only_arm is None or entry[0] == args.only_arm])
    if args.only_arm and len(selected_arms) != 1:
        raise ValueError(f"Unknown arm: {args.only_arm}")
    if args.baseline_dir is not None and args.only_arm is None:
        raise ValueError("--baseline-dir is only used with --only-arm")
    if args.acceptance_study and (args.only_arm or args.baseline_dir):
        raise ValueError("--acceptance-study selects its three arms and does not use --only-arm/--baseline-dir")
    if args.only_arm and "uniform" not in [arm for arm, _, _ in selected_arms] and not args.baseline_dir:
        raise ValueError("--only-arm requires --baseline-dir for exact comparison to uniform")
    output.mkdir(parents=True, exist_ok=True)
    if args.plan:
        print(json.dumps({"acceptance_study_cells": ACCEPTANCE_STUDY_CELLS if args.acceptance_study else None,
                          "static_control_cells": {str(b): {"K": STATIC_CELL[b][0], "MQ": STATIC_CELL[b][1]} for b in BATCHES},
                          "scheduler_cells": {arm: {str(b): {"K": cells[b][0], "MQ": cells[b][1]}
                                                     for b in BATCHES}
                                              for arm, cells in ARM_CELLS.items()},
                          "arms": [name for name, _, _ in selected_arms],
                          "evaluation_repetitions": EVALUATION_REPETITIONS,
                          "heldout_prompts": HELDOUT_PROMPT_COUNT,
                          "output_tokens_per_prompt": OUTPUT_TOKENS_PER_PROMPT,
                          "calibration_widths": CAL_WIDTHS}, indent=2))
        return

    import torch
    require_five_gpus(torch)
    splits = prompt_splits(Path(os.environ["SSD_DATASET_DIR"]), False)
    # The standard split interleaves datasets by row. Its first 128 prompts
    # select rows 0–31 from each of the four datasets.
    splits["evaluation"] = splits["evaluation"][:HELDOUT_PROMPT_COUNT]
    if len(splits["evaluation"]) != HELDOUT_PROMPT_COUNT:
        raise RuntimeError("Held-out comparison must contain exactly 128 prompts")
    snapshots, token_hashes = pinned_snapshots(splits)

    manifest_path = output / "manifest.json"
    manifest = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "snapshots": snapshots, "prompt_hashes": token_hashes,
                "static_control_cells": {str(b): {"K": STATIC_CELL[b][0], "MQ": STATIC_CELL[b][1]} for b in BATCHES},
                "scheduler_cells": {arm: {str(b): {"K": cells[b][0], "MQ": cells[b][1]}
                                           for b in BATCHES}
                                    for arm, cells in ARM_CELLS.items()},
                "arms": [name for name, _, _ in selected_arms], "calibration_widths": list(CAL_WIDTHS),
                "evaluation_repetitions": EVALUATION_REPETITIONS,
                "heldout_prompts": HELDOUT_PROMPT_COUNT,
                "output_tokens_per_prompt": OUTPUT_TOKENS_PER_PROMPT,
                "acceptance_study": bool(args.acceptance_study),
                "acceptance_study_cells": (ACCEPTANCE_STUDY_CELLS if args.acceptance_study else None),
                "metric_definition": (
                    "Accepted draft prefix length excludes the final target recovery token. At each 1-based "
                    "drafter step, report accepted tokens per verifier request-round and conditional acceptance "
                    "among rounds that reached that position."
                ) if args.acceptance_study else None,
                "batch_group_hashes": {str(b): fingerprint(grouped(splits["evaluation"], b)) for b in BATCHES},
                "environment": {key: os.environ[key] for key in (
                    "SSD_HF_CACHE", "SSD_DATASET_DIR", "SSD_CUDA_ARCH", "TORCH_CUDA_ARCH_LIST",
                    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "NCCL_NET_PLUGIN", "NCCL_IB_DISABLE", "NCCL_NET",
                    "SSD_P2P_AR", "SSD_FAST_GEMV", "FLASHINFER_WORKSPACE_BASE", "CUDA_HOME",
                ) if key in os.environ}}
    source_paths = [Path(__file__).resolve(), ROOT / "bench/run_theorem12.py",
                    ROOT / "bench/theorem12_policy.py", ROOT / "bench/theorem12_greedy.py",
                    ROOT / "ssd/engine/draft_runner.py", ROOT / "ssd/engine/verifier.py",
                    ROOT / "ssd/engine/llm_engine.py", ROOT / "EXPERIMENT_COMPARISON_AGAINST_BASELINES.md"]
    manifest["source_hashes"] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_paths
    }
    manifest["gpu_inventory"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).splitlines()
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        old_outputs = list(output.rglob("calibration-*.json")) + list(output.rglob("gate-b*.json")) \
            + list(output.rglob("evaluation-b*.json"))
        if old_outputs:
            raise RuntimeError("Existing comparison manifest does not match current configuration")
    write_json(manifest_path, manifest)

    if args.acceptance_study:
        run_acceptance_study(output, selected_arms, splits, snapshots, args.timeout)
        return

    # Calibrate only when this invocation includes the geometric arm.
    parameters = {}
    for batch in ((1, 2) if any(arm == "geometric" for arm, _, _ in selected_arms) else ()):
        calibration = []
        k = 4
        jobs = []
        for width in CAL_WIDTHS:
            result_path = output / f"calibration-{backup_for(batch)}-f{width}.json"
            job = {"phase": "calibration", "arm": "calibration", "batch": batch, "k": k,
                   "fan_out": [width] * (k + 1), "dynamic_mode": "none", "seed": 71291,
                   "output_len": 64, "prompts": splits["calibration"], "result_path": str(result_path)}
            if not result_path.exists():
                jobs.append(job)
        if jobs:
            launch(output, batch, False, jobs, snapshots, splits["warmup"], args.timeout)
        for width in CAL_WIDTHS:
            calibration.append(json.loads((output / f"calibration-{backup_for(batch)}-f{width}.json").read_text())["calibration"])
        parameters[backup_for(batch)] = fit(calibration, k)
    write_json(output / "calibration-fit.json", parameters)

    for batch in BATCHES:
        params = parameters.get(backup_for(batch), {})
        settings = {arm: ARM_CELLS[arm][batch] for arm, _, _ in selected_arms if arm in ARM_CELLS}
        if any(arm == "uniform" for arm, _, _ in selected_arms):
            settings["uniform"] = STATIC_CELL[batch]
        if any(arm == "geometric" for arm, _, _ in selected_arms):
            settings["geometric"] = STATIC_CELL[batch]
        vectors = {}
        for arm, (arm_k, budget) in settings.items():
            if arm == "geometric":
                vector = fan_out(arm_k, budget, None, params["acceptance"], params["exponent"])
            else:
                vector = [budget // (arm_k + 1) + int(i < budget % (arm_k + 1))
                          for i in range(arm_k + 1)]
            if sum(vector) != budget or min(vector) < 1:
                raise RuntimeError(f"Invalid fan-out vector for B={batch}, arm={arm}: {vector}")
            vectors[arm] = vector
        write_json(output / f"fanout-b{batch}.json", {"settings": settings, "vectors": vectors,
                                                          "fit": params})
        phase, prompts, rep = "evaluation", splits["evaluation"], 0
        order = list(selected_arms)
        random.Random(f"{batch}-{phase}-{rep}").shuffle(order)
        for is_flash in (False, True):
            jobs = []
            for arm, flash, dyn in order:
                if flash != is_flash:
                    continue
                target = output / f"{phase}-b{batch}-r{rep}-{arm}.json"
                if target.exists():
                    continue
                arm_k, _ = settings[arm]
                jobs.append({"phase": phase, "arm": arm, "batch": batch, "k": arm_k,
                             "fan_out": vectors[arm], "dynamic_mode": dyn,
                             "seed": 71291 + rep, "output_len": OUTPUT_TOKENS_PER_PROMPT,
                             "prompts": prompts, "result_path": str(target)})
            if jobs:
                launch(output, batch, is_flash, jobs, snapshots, splits["warmup"], args.timeout)

        # Compare all timed outputs directly; no separate gate workers or replays.
        results = [json.loads((output / f"evaluation-b{batch}-r{rep}-{arm}.json").read_text())
                   for arm, _, _ in selected_arms]
        if any(arm == "uniform" for arm, _, _ in selected_arms):
            baseline = next(row for row in results if row["job"]["arm"] == "uniform")
        else:
            baseline_path = args.baseline_dir.resolve() / f"evaluation-b{batch}-r{rep}-uniform.json"
            baseline = json.loads(baseline_path.read_text())
        if any(row["prompt_token_hash"] != baseline["prompt_token_hash"] for row in results):
            raise RuntimeError(f"Prompt token hash differs from the uniform baseline at B={batch}")
        correctness = {}
        for row in results:
            arm = row["job"]["arm"]
            if arm == "uniform":
                continue
            same = baseline["output_tokens"] == row["output_tokens"]
            mismatch_count = sum(
                expected != actual
                for expected_prompt, actual_prompt in zip(
                    baseline["output_tokens"], row["output_tokens"]
                )
                for expected, actual in zip(expected_prompt, actual_prompt)
            )
            correctness[arm] = {
                "matches_uniform_exactly": same,
                "mismatched_output_tokens": mismatch_count,
                "mismatched_prompts": sum(
                    expected != actual
                    for expected, actual in zip(
                        baseline["output_tokens"], row["output_tokens"]
                    )
                ),
            }
        write_json(output / f"correctness-b{batch}.json", {
            "method": "exact comparison of timed held-out output tokens",
            "does_not_use_replay": True,
            "uniform_output_token_hash": baseline["output_token_hash"],
            "arms": correctness,
            "all_exact": all(result["matches_uniform_exactly"] for result in correctness.values()),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "bench/results/comparison_against_baselines")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--acceptance-study", action="store_true",
                        help="Run the 128-prompt, three-arm per-step acceptance matrix")
    parser.add_argument("--only-arm", choices=[name for name, _, _ in ARMS])
    parser.add_argument("--baseline-dir", type=Path,
                        help="Directory with matching uniform timed outputs for --only-arm")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        experiment(args)


if __name__ == "__main__":
    main()
