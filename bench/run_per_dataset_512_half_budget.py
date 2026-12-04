#!/usr/bin/env python3
"""Run 512-prompt (128 per dataset), 256-output-token decode-only benchmark
at half the Flash-SSD budget from run_per_dataset_512.py.

At B=4, K=5 (MQ=6), half budget (3) cannot support uniform fan-out >= 1 (3 < 6),
so K is decreased to 4 (original fitting budget MQ=24, half budget MQ=12) and
both MQ=12 and MQ=24 are run at K=4.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

from run_per_dataset_512 import (
    ARMS,
    BASE,
    DATASETS,
    OUTPUT_LEN,
    PROMPTS_PER_DATASET,
    ROOT,
    SEED,
    TARGET_SNAPSHOT,
    even_fanout,
    launch,
    load_dataset_prompts,
    print_table,
    write_json,
)

# (batch, flash_ssd, K, MQ)
CELLS = [
    (1, True, 4, 36),   # half of (1, 4, 72)
    (2, True, 4, 20),   # half of (2, 4, 40)
    (4, True, 4, 12),   # K decreased 5->4; half of (4, 4, 24)
    (4, True, 4, 24),   # original budget at K=4
    (8, True, 4, 7),    # half of (8, 4, 15)
    (16, True, 2, 10),  # half of (16, 2, 20)
]


def summarize(out_dir: Path) -> dict:
    rows = []
    for batch, is_flash, k, mq in CELLS:
        cell_dir = out_dir / f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
        for ds in DATASETS:
            base_p = cell_dir / f"{ds}-uniform_flash.json"
            base = json.loads(base_p.read_text()) if base_p.exists() else None
            arms_data = {}
            for arm, _ in ARMS:
                p = cell_dir / f"{ds}-{arm}.json"
                if not p.exists():
                    continue
                res = json.loads(p.read_text())
                mism = (sum(a != b for x, y in zip(base["output_tokens"], res["output_tokens"])
                            for a, b in zip(x, y))
                        if base is not None else None)
                arms_data[arm] = {
                    "decode_throughput_tps": res["decode_throughput"],
                    "decode_vs_uniform": (res["decode_throughput"] / base["decode_throughput"]
                                          if base is not None else None),
                    "decode_tokens": res["decode_tokens"],
                    "decode_seconds": res["decode_seconds"],
                    "e2e_throughput_tps": res["e2e_throughput"],
                    "cache_hit_rate": res["cache_hit_rate"],
                    "cache_stall_rate": res.get("cache_stall_rate"),
                    "avg_accepted_draft_tokens": res.get("average_accepted_draft_tokens_per_verifier_round"),
                    "target_verify_median_ms": res["target_verify_median_ms"],
                    "draft_round_overlap_median_ms": res["branch_accounting"].get("draft_overlap_median_ms"),
                    "output_mismatched_tokens_vs_uniform": mism,
                }
            if arms_data:
                rows.append({
                    "batch": batch, "K": k, "MQ": mq, "dataset": ds, "arms": arms_data,
                })
    summary = {"cells": rows}
    write_json(out_dir / "summary.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path,
                    default=ROOT / "bench/results/per_dataset_512_half_budget-20261204")
    ap.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4"))
    ap.add_argument("--timeout", type=int, default=14400)
    args = ap.parse_args()
    out_dir = args.output.resolve()

    base_manifest = json.loads((BASE / "manifest.json").read_text())
    os.environ.update(base_manifest["environment"])
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    if len(args.gpus.split(",")) != 5:
        raise RuntimeError("Need exactly five GPUs (4 verifier + 1 draft)")
    snapshots = [TARGET_SNAPSHOT, base_manifest["snapshots"][1]]
    for s in snapshots:
        if not (Path(s) / "config.json").is_file():
            raise FileNotFoundError(s)
    original_worker = json.loads((BASE / "worker-b1-flash0.manifest.json").read_text())
    warmup = original_worker["warmup"]
    ds_prompts = load_dataset_prompts(Path(os.environ["SSD_DATASET_DIR"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "run-manifest.json", {
        "objective": "512-prompt per-dataset half-budget decode-only Flash-SSD comparison",
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "cells": [dict(batch=b, flash_ssd=f, K=k, MQ=m) for b, f, k, m in CELLS],
        "datasets": list(DATASETS),
        "prompts_per_dataset": PROMPTS_PER_DATASET,
        "total_prompts": PROMPTS_PER_DATASET * len(DATASETS),
        "output_len": OUTPUT_LEN,
        "arms": [a for a, _ in ARMS],
        "snapshots": snapshots,
        "gpus": args.gpus,
    })

    for batch, is_flash, k, mq in CELLS:
        fan = even_fanout(mq, k + 1)
        cell_dir = out_dir / f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        for arm, dyn in ARMS:
            for ds in DATASETS:
                target = cell_dir / f"{ds}-{arm}.json"
                if target.exists():
                    continue
                jobs.append({
                    "phase": "evaluation", "arm": arm, "dataset": ds,
                    "batch": batch, "k": k, "fan_out": fan, "dynamic_mode": dyn,
                    "seed": SEED, "output_len": OUTPUT_LEN,
                    "prompts": ds_prompts[ds], "result_path": str(target),
                })
        if jobs:
            tag = f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
            launch(cell_dir, tag, batch, is_flash, jobs, snapshots, warmup, args.timeout)
        summary = summarize(out_dir)
        print_table(summary)


if __name__ == "__main__":
    main()
