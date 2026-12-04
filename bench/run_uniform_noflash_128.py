#!/usr/bin/env python3
"""Evaluate baseline uniform SSD (no Flash-SSD) at newly swept budgets
across 4 datasets independently (32 prompts per dataset, 256 output tokens).
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from run_per_dataset_512 import (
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

# (batch, flash_ssd, K, MQ) from profile-summary-uniform-noflash.json
CELLS_MAX_FIT = [
    (1, False, 3, 32),
    (2, False, 3, 16),
    (4, False, 3, 9),
    (8, False, 3, 8),
    (16, False, 2, 14),
]
CELLS_FANOUT1 = [
    (1, False, 3, 4),
    (2, False, 3, 4),
    (4, False, 3, 4),
    (8, False, 3, 4),
    (16, False, 3, 4),
]
ARM_NAME = "uniform_noflash"


def _extract_arm(res: dict) -> dict:
    return {
        "decode_throughput_tps": res["decode_throughput"],
        "decode_tokens": res["decode_tokens"],
        "decode_seconds": res["decode_seconds"],
        "e2e_throughput_tps": res["e2e_throughput"],
        "cache_hit_rate": res["cache_hit_rate"],
        "cache_stall_rate": res.get("cache_stall_rate"),
        "avg_accepted_draft_tokens": res.get("average_accepted_draft_tokens_per_verifier_round"),
        "target_verify_median_ms": res.get("target_verify_median_ms"),
        "draft_round_overlap_median_ms": res.get("branch_accounting", {}).get("draft_overlap_median_ms"),
    }


def summarize(out_dir: Path, cells: list) -> tuple[list[dict], list[dict]]:
    rows = []
    agg = defaultdict(lambda: {"tok": 0, "sec": 0.0, "tps_list": [], "hit_list": [], "acc_list": []})
    for batch, is_flash, k, mq in cells:
        cell_dir = out_dir / f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
        for ds in DATASETS:
            p = cell_dir / f"{ds}-{ARM_NAME}.json"
            if not p.exists():
                continue
            res = json.loads(p.read_text())
            entry = _extract_arm(res)
            rows.append({"batch": batch, "K": k, "MQ": mq, "dataset": ds, "arm": ARM_NAME, **entry})
            bucket = agg[(batch, k, mq)]
            if entry["decode_tokens"] and entry["decode_seconds"]:
                bucket["tok"] += entry["decode_tokens"]
                bucket["sec"] += entry["decode_seconds"]
            if entry["decode_throughput_tps"] is not None:
                bucket["tps_list"].append(entry["decode_throughput_tps"])
            if entry["cache_hit_rate"] is not None:
                bucket["hit_list"].append(entry["cache_hit_rate"])
            if entry["avg_accepted_draft_tokens"] is not None:
                bucket["acc_list"].append(entry["avg_accepted_draft_tokens"])

    averages = []
    for (batch, k, mq), v in agg.items():
        n = max(1, len(v["tps_list"]))
        averages.append({
            "batch": batch,
            "K": k,
            "MQ": mq,
            "arm": ARM_NAME,
            "pooled_decode_throughput_tps": (v["tok"] / v["sec"]) if v["sec"] > 0 else 0.0,
            "mean_dataset_decode_throughput_tps": sum(v["tps_list"]) / n,
            "mean_cache_hit_rate": sum(v["hit_list"]) / n,
            "mean_accepted_draft_tokens": (sum(v["acc_list"]) / len(v["acc_list"])) if v["acc_list"] else None,
            "datasets_completed": len(v["tps_list"]),
        })

    write_json(out_dir / "summary.json", {"cells": rows, "averages": averages})
    return rows, averages


def print_table(rows: list[dict], averages: list[dict]) -> None:
    print("  B  K  MQ dataset       dec_tok/s    hit  stall   acc    ver  draft", flush=True)
    for r in rows:
        hit = f"{r['cache_hit_rate']*100:5.2f}%" if r["cache_hit_rate"] is not None else "   n/a"
        st = f"{r['cache_stall_rate']*100:5.2f}%" if r["cache_stall_rate"] is not None else "   n/a"
        acc = f"{r['avg_accepted_draft_tokens']:5.3f}" if r["avg_accepted_draft_tokens"] is not None else "  n/a"
        ver = f"{r['target_verify_median_ms']:6.2f}" if r["target_verify_median_ms"] is not None else "   n/a"
        dr = f"{r['draft_round_overlap_median_ms']:6.2f}" if r["draft_round_overlap_median_ms"] is not None else "   n/a"
        print(
            f"{r['batch']:3d}{r['K']:3d}{r['MQ']:4d} {r['dataset']:<13} "
            f"{r['decode_throughput_tps']:9.2f} {hit} {st} {acc} {ver} {dr}",
            flush=True,
        )
    if averages:
        print("--- 4-DATASET AVERAGES ---", flush=True)
        for avg in averages:
            print(
                f"B={avg['batch']:2d} K={avg['K']} MQ={avg['MQ']:2d} {ARM_NAME:<16} "
                f"pooled={avg['pooled_decode_throughput_tps']:7.2f} "
                f"mean_ds={avg['mean_dataset_decode_throughput_tps']:7.2f} "
                f"hit={avg['mean_cache_hit_rate']*100:5.2f}%",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--fanout1", action="store_true", help="Run K=3, MQ=4 (fanout=1) across all batch sizes.")
    parser.add_argument("--prompts-per-dataset", type=int, default=32)
    parser.add_argument("--gpus", default="0,1,2,3,4")
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()

    cells = CELLS_FANOUT1 if args.fanout1 else CELLS_MAX_FIT
    if args.out is None:
        args.out = ROOT / (
            "bench/results/uniform_noflash_fanout1_128-20261204"
            if args.fanout1 else "bench/results/uniform_noflash_128-20261204"
        )

    manifest = json.loads((BASE / "manifest.json").read_text())
    os.environ.update(manifest["environment"])
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    snapshots = [TARGET_SNAPSHOT, manifest["snapshots"][1]]
    warmup = json.loads((BASE / "worker-b1-flash0.manifest.json").read_text())["warmup"]
    ds_prompts = load_dataset_prompts(Path(os.environ["SSD_DATASET_DIR"]))
    args.out.mkdir(parents=True, exist_ok=True)

    for batch, is_flash, k, mq in cells:
        cell_dir = args.out / f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        fan_out = even_fanout(mq, k + 1)
        jobs = []
        for ds in DATASETS:
            res_p = cell_dir / f"{ds}-{ARM_NAME}.json"
            if res_p.exists():
                continue
            prompts = ds_prompts[ds][:args.prompts_per_dataset]
            jobs.append({
                "phase": "evaluation",
                "arm": ARM_NAME,
                "batch": batch,
                "k": k,
                "fan_out": fan_out,
                "dynamic_mode": "none",
                "seed": SEED,
                "output_len": OUTPUT_LEN,
                "prompts": prompts,
                "result_path": str(res_p),
            })
        if jobs:
            tag = f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
            launch(cell_dir, tag, batch, is_flash, jobs, snapshots, warmup, args.timeout)
        rows, averages = summarize(args.out, cells)
        print_table(rows, averages)


if __name__ == "__main__":
    main()
