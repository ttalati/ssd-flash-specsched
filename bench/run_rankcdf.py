"""Start the rank-CDF fit and pilot on the optimized budget-sweep runtime."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from profile_draft_budget import balanced_counts
from run_theorem12 import (BATCHES, ROOT, backup_for, check_greedy_pair, execute,
                           fingerprint, pinned_snapshots, prompt_splits, write_json)


def load_budgets(directories):
    manifests = []
    budgets = {}
    for directory in directories:
        manifest = json.loads((directory / "manifest.json").read_text())
        results = json.loads((directory / "summary.json").read_text())
        if set(results) != set(map(str, manifest["batches"])):
            raise ValueError(f"Incomplete sweep summary in {directory}")
        for batch, result in results.items():
            if int(batch) in budgets or set(result["boundaries"]) != set(map(str, manifest["lookaheads"])):
                raise ValueError(f"Unexpected sweep results for batch {batch} in {directory}")
            budgets[int(batch)] = {int(k): info["fits"] for k, info in result["boundaries"].items()}
        manifests.append(manifest)
    if set(budgets) != set(BATCHES):
        raise ValueError("Expected optimized sweep budgets for all five batch sizes")
    for key in ("commit", "sources", "snapshot_paths", "cap", "gpus"):
        if any(item[key] != manifests[0][key] for item in manifests[1:]):
            raise ValueError(f"Sweep manifests disagree on {key}")
    if manifests[0]["cap"] is not None:
        raise ValueError("Expected the uncapped optimized sweep")
    return budgets, manifests[0]


def evaluation_cells(budgets):
    cells = []
    for batch, depths in sorted(budgets.items()):
        for k in (2, 4, 6):
            if depths[k] is not None:
                cells.append({"batch": batch, "k": k, "rows": depths[k]})
        fitting = [k for k in (2, 4, 6) if depths[k] is not None]
        if len(fitting) > 1:
            common_rows = min(depths[k] for k in fitting)
            for k in fitting:
                if common_rows >= k + 1 and common_rows != depths[k]:
                    cells.append({"batch": batch, "k": k, "rows": common_rows})
    return cells


def job_for(batch, k, rows, phase, arm, options, splits, snapshots, seed):
    return {"batch": batch, "k": k, "width": max(balanced_counts(k, rows, None)),
            "fan_out": balanced_counts(k, rows, None), "f_max": rows, "phase": phase,
            "arm": arm, "rankcdf": options, "snapshots": snapshots, "seed": seed,
            "output_len": 256, "backup": backup_for(batch), "warmup": splits["warmup"],
            "prompts": splits["fit" if phase == "rankcdf-fit" else "evaluation"]}


def pilot(output, splits, snapshots, table, reps, timeout, cell):
    arms = (("production", {}), ("loaded-zero", {**table, "weight": 0.0}),
            ("blend-half", {**table, "weight": 0.5}))
    pairs = []
    for rep in range(reps):
        directory = output / f"pilot-{rep + 1:02}"
        directory.mkdir()
        jobs = [job_for(**cell, phase="evaluation", arm=name, options=options,
                        splits=splits, snapshots=snapshots, seed=rep)
                for name, options in arms]
        order = ((0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1), (1, 0, 2))[rep % 6]
        results = {}
        for index in order:
            job = jobs[index]
            print(f"Pilot {rep + 1}: {job['arm']}", flush=True)
            results[index] = execute(directory / job["arm"], job, timeout)
        contrasts = {}
        for base, alt in ((0, 1), (0, 2), (1, 2)):
            baseline, candidate = results[base], results[alt]
            if baseline["prompt_token_hash"] != candidate["prompt_token_hash"]:
                raise RuntimeError("Pilot used different prompt tokens across arms")
            key = f"{arms[alt][0]}-vs-{arms[base][0]}"
            gate_dir = directory / key
            gate_dir.mkdir()
            contrasts[key] = {
                "throughput_ratio": candidate["throughput"] / baseline["throughput"],
                "throughput_delta": candidate["throughput"] - baseline["throughput"],
                "hit_rate_delta_pp": 100 * (candidate["cache_hit_rate"] - baseline["cache_hit_rate"]),
                "correctness": check_greedy_pair([baseline, candidate], [jobs[base], jobs[alt]], gate_dir, timeout),
            }
        write_json(directory / "contrasts.json", contrasts)
        pairs.append(contrasts)
    write_json(output / "pilot-summary.json", {key: {
        metric: statistics.mean(pair[key][metric] for pair in pairs)
        for metric in ("throughput_ratio", "throughput_delta", "hit_rate_delta_pp")
    } for key in pairs[0]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    budgets, sweep = load_budgets(args.sweep)
    pilot_rows = budgets[2][3]
    if pilot_rows is None:
        raise ValueError("No profiled fit for batch size 2, lookahead 3")
    cell = {"batch": 2, "k": 3, "rows": pilot_rows}
    cells = [cell]
    width = pilot_rows
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_splits = prompt_splits(Path(os.environ["SSD_DATASET_DIR"]), pilot=False)
    prompts = source_splits["evaluation"]
    splits = {"fit": prompts[:128], "evaluation": prompts[128:], "warmup": source_splits["warmup"]}
    snapshots, token_hashes = pinned_snapshots(splits)
    if snapshots != sweep["snapshot_paths"]:
        raise ValueError("Model snapshots differ from the optimized sweep")
    recorded_sources = ("bench/run_rankcdf.py", "bench/run_theorem12.py", "scripts/fit_rankcdf.py",
                        "ssd/engine/draft_runner.py", "ssd/engine/spec_sched.py")
    write_json(output / "manifest.json", {
        "sweeps": [str(path.resolve()) for path in args.sweep], "runtime_base": sweep["commit"],
        "rankcdf_source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                  for name in recorded_sources},
        "snapshots": snapshots, "gpu_ids": sweep["gpus"], "selected_budgets": budgets,
        "evaluation_cells": cells, "pilot_rows": pilot_rows, "pilot_cell": cell, "logging_width": width,
        "prompt_token_hashes": token_hashes, "raw_prompt_hashes": {
            name: fingerprint(texts) for name, texts in splits.items()},
    })
    counts_path, table_path = output / "counts.pt", output / "table.pt"
    print(f"Starting 128-prompt rank-CDF fit run with {pilot_rows} rows and logging width {width}", flush=True)
    job = job_for(**cell, phase="rankcdf-fit", arm="fit",
                  options={"counts": str(counts_path), "log_width": width},
                  splits=splits, snapshots=snapshots, seed=0)
    execute(output / "fit", job, args.timeout)

    import torch

    counts = torch.load(counts_path, map_location="cpu", weights_only=True)
    if not counts["final"] or not 0 < counts["valid_outcomes"] == counts["counts"].sum().item():
        raise RuntimeError("The final rank-CDF dump is missing or does not reconcile")
    if counts["f_max"] != width or counts["counts"].shape[1] != width + 1:
        raise RuntimeError("Rank-CDF counts do not cover the configured logging width")
    with (output / "fit-table.log").open("w") as log:
        subprocess.run([sys.executable, str(ROOT / "scripts/fit_rankcdf.py"), str(counts_path), str(table_path)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    table = {"table": str(table_path), "sha256": hashlib.sha256(table_path.read_bytes()).hexdigest()}
    write_json(output / "table.json", {**table, "valid_outcomes": counts["valid_outcomes"],
                                      "feedback_calls": counts["feedback_calls"]})
    pilot(output, splits, snapshots, table, args.reps, args.timeout, cell)


if __name__ == "__main__":
    main()
