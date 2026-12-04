#!/usr/bin/env python3
"""Measure uniform_flash vs specsched_flash hit-rate & throughput scaling
at 0.5x and 2.0x of the optimal (mean) budget across B in {1, 2, 4, 8, 16},
evaluated independently per dataset (32 prompts per dataset, 256 output tokens).
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from run_per_dataset_512 import (
    ARMS,
    BASE,
    DATASETS,
    OUTPUT_LEN,
    ROOT,
    SEED,
    TARGET_SNAPSHOT,
    even_fanout,
    launch,
    load_dataset_prompts,
    write_json,
)
from run_recalc_budgets_128 import _extract_arm

# (batch, flash_ssd, K, MQ, scale_label)
CELLS_TO_RUN = [
    (1, True, 4, 23, "0.5x"),
    (1, True, 4, 90, "2.0x"),
    (2, True, 4, 14, "0.5x"),
    (2, True, 4, 56, "2.0x"),
    (4, True, 4, 10, "0.5x"),
    (4, True, 4, 38, "2.0x"),
    (8, True, 4, 7, "0.5x"),
    (8, True, 4, 26, "2.0x"),
    (16, True, 2, 16, "0.5x"),
    (16, True, 2, 62, "2.0x"),
]

OPTIMAL_CELLS = [
    (1, True, 4, 45, "1.0x"),
    (2, True, 4, 28, "1.0x"),
    (4, True, 4, 19, "1.0x"),
    (8, True, 4, 13, "1.0x"),
    (16, True, 2, 31, "1.0x"),
]

ALL_CELLS = sorted(CELLS_TO_RUN + OPTIMAL_CELLS, key=lambda c: (c[0], c[3]))


def summarize(out_dir: Path, opt_dir: Path) -> dict:
    rows = []
    agg = defaultdict(
        lambda: defaultdict(lambda: {"tok": 0, "sec": 0.0, "tps_list": [], "hit_list": [], "acc_list": []})
    )
    for batch, is_flash, k, mq, scale in ALL_CELLS:
        src_root = opt_dir if scale == "1.0x" else out_dir
        cell_dir = src_root / f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
        for ds in DATASETS:
            base_p = cell_dir / f"{ds}-uniform_flash.json"
            base = json.loads(base_p.read_text()) if base_p.exists() else None
            arms_data = {}
            for arm, _ in ARMS:
                p = cell_dir / f"{ds}-{arm}.json"
                if not p.exists():
                    continue
                res = json.loads(p.read_text())
                entry = _extract_arm(res, base if arm != "uniform_flash" else None)
                arms_data[arm] = entry
                bkt = agg[(batch, k, mq, scale)][arm]
                if entry["decode_tokens"] and entry["decode_seconds"]:
                    bkt["tok"] += entry["decode_tokens"]
                    bkt["sec"] += entry["decode_seconds"]
                if entry["decode_throughput_tps"] is not None:
                    bkt["tps_list"].append(entry["decode_throughput_tps"])
                if entry["cache_hit_rate"] is not None:
                    bkt["hit_list"].append(entry["cache_hit_rate"])
                if entry["avg_accepted_draft_tokens"] is not None:
                    bkt["acc_list"].append(entry["avg_accepted_draft_tokens"])
            if arms_data:
                rows.append({"batch": batch, "K": k, "MQ": mq, "scale": scale, "dataset": ds, "arms": arms_data})

    averages = []
    for (batch, k, mq, scale), arms_dict in agg.items():
        avg_arms = {}
        for arm, v in arms_dict.items():
            n = max(1, len(v["tps_list"]))
            avg_arms[arm] = {
                "pooled_decode_throughput_tps": v["tok"] / v["sec"] if v["sec"] > 0 else 0.0,
                "mean_dataset_decode_throughput_tps": sum(v["tps_list"]) / n,
                "mean_cache_hit_rate": sum(v["hit_list"]) / n,
                "mean_accepted_draft_tokens": (sum(v["acc_list"]) / len(v["acc_list"])) if v["acc_list"] else None,
                "datasets_completed": len(v["tps_list"]),
            }
        averages.append({"batch": batch, "K": k, "MQ": mq, "scale": scale, "arms": avg_arms})

    summary = {"cells": rows, "averages": averages}
    write_json(out_dir / "summary.json", summary)
    return summary


def print_table(summary: dict) -> None:
    if summary.get("averages"):
        print("--- 4-DATASET SCALING SUMMARY ---", flush=True)
        for avg in summary["averages"]:
            for arm, _ in ARMS:
                a = avg["arms"].get(arm)
                if not a:
                    continue
                print(
                    f"B={avg['batch']:2d} K={avg['K']} MQ={avg['MQ']:2d} ({avg['scale']:<4}) "
                    f"{arm:<16} hit={a['mean_cache_hit_rate']*100:5.2f}% "
                    f"pooled={a['pooled_decode_throughput_tps']:7.2f} "
                    f"mean_ds={a['mean_dataset_decode_throughput_tps']:7.2f}",
                    flush=True,
                )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "bench/results/budget_scaling_05x_2x_128-20261204",
    )
    ap.add_argument(
        "--optimal-dir",
        type=Path,
        default=ROOT / "bench/results/recalc_mean_per_dataset_128-20261204",
    )
    ap.add_argument("--gpus", default="0,1,2,3,4")
    ap.add_argument("--prompts-per-dataset", type=int, default=32)
    ap.add_argument("--timeout", type=int, default=14400)
    args = ap.parse_args()

    out_dir = args.output.resolve()
    opt_dir = args.optimal_dir.resolve()
    base_manifest = json.loads((BASE / "manifest.json").read_text())
    os.environ.update(base_manifest["environment"])
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    snapshots = [TARGET_SNAPSHOT, base_manifest["snapshots"][1]]
    warmup = json.loads((BASE / "worker-b1-flash0.manifest.json").read_text())["warmup"]
    all_ds = load_dataset_prompts(Path(os.environ["SSD_DATASET_DIR"]))
    ds_prompts = {ds: rows[:args.prompts_per_dataset] for ds, rows in all_ds.items()}
    out_dir.mkdir(parents=True, exist_ok=True)

    for batch, is_flash, k, mq, scale in CELLS_TO_RUN:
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
                    "phase": "evaluation",
                    "arm": arm,
                    "dataset": ds,
                    "batch": batch,
                    "k": k,
                    "fan_out": fan,
                    "dynamic_mode": dyn,
                    "seed": SEED,
                    "output_len": OUTPUT_LEN,
                    "prompts": ds_prompts[ds],
                    "result_path": str(target),
                })
        if jobs:
            tag = f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
            launch(cell_dir, tag, batch, is_flash, jobs, snapshots, warmup, args.timeout)
        summary = summarize(out_dir, opt_dir)
        print_table(summary)


if __name__ == "__main__":
    main()
