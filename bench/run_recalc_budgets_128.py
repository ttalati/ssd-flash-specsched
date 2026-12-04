#!/usr/bin/env python3
"""Compare uniform_flash vs specsched_flash at the recalculated conservative
(worst-case humaneval 99%) and 4-dataset-mean (99%) budgets across B in {1,2,4,8,16}.

Supports both per-dataset (32 prompts per dataset measured independently, then
pooled/averaged) and interleaved 128-prompt evaluation.
"""

import argparse
import json
import os
import subprocess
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

# (batch, flash_ssd, K, MQ, budget_kind)
CELLS = [
    (1, True, 4, 39, "conservative"),
    (1, True, 4, 45, "mean"),
    (2, True, 4, 24, "conservative"),
    (2, True, 4, 28, "mean"),
    (4, True, 4, 16, "conservative"),
    (4, True, 4, 19, "mean"),
    (8, True, 4, 10, "conservative"),
    (8, True, 4, 13, "mean"),
    (16, True, 2, 30, "conservative"),
    (16, True, 2, 31, "mean"),
]


def _extract_arm(res: dict, base: dict | None) -> dict:
    mism = (sum(a != b for x, y in zip(base["output_tokens"], res["output_tokens"])
                for a, b in zip(x, y))
            if base is not None else None)
    return {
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
        "target_wait_for_draft_host_ms": res["target_wait_for_draft_host_ms"],
        "output_mismatched_tokens_vs_uniform": mism,
    }


def summarize(out_dir: Path, active_cells: list, per_dataset: bool) -> dict:
    rows = []
    agg = defaultdict(lambda: defaultdict(lambda: {"tok": 0, "sec": 0.0, "tps_list": [], "hit_list": [], "acc_list": []}))
    for batch, is_flash, k, mq, kind in active_cells:
        cell_dir = out_dir / f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
        if per_dataset:
            for ds in DATASETS:
                base_p = cell_dir / f"{ds}-uniform_flash.json"
                base = json.loads(base_p.read_text()) if base_p.exists() else None
                arms_data = {}
                for arm, _ in ARMS:
                    p = cell_dir / f"{ds}-{arm}.json"
                    if not p.exists():
                        continue
                    res = json.loads(p.read_text())
                    entry = _extract_arm(res, base)
                    arms_data[arm] = entry
                    a = agg[(batch, k, mq, kind)][arm]
                    a["tok"] += entry["decode_tokens"]
                    a["sec"] += entry["decode_seconds"]
                    a["tps_list"].append(entry["decode_throughput_tps"])
                    a["hit_list"].append(entry["cache_hit_rate"])
                    if entry["avg_accepted_draft_tokens"] is not None:
                        a["acc_list"].append(entry["avg_accepted_draft_tokens"])
                if arms_data:
                    rows.append({
                        "batch": batch, "K": k, "MQ": mq, "budget_kind": kind,
                        "dataset": ds, "arms": arms_data,
                    })
        else:
            base_p = cell_dir / "uniform_flash.json"
            base = json.loads(base_p.read_text()) if base_p.exists() else None
            arms_data = {}
            for arm, _ in ARMS:
                p = cell_dir / f"{arm}.json"
                if not p.exists():
                    continue
                res = json.loads(p.read_text())
                arms_data[arm] = _extract_arm(res, base)
            if arms_data:
                rows.append({
                    "batch": batch, "K": k, "MQ": mq, "budget_kind": kind, "arms": arms_data,
                })

    averages = []
    if per_dataset:
        for (batch, k, mq, kind), arms_dict in agg.items():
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
            averages.append({
                "batch": batch, "K": k, "MQ": mq, "budget_kind": kind, "arms": avg_arms,
            })

    summary = {"per_dataset": per_dataset, "cells": rows, "averages": averages}
    write_json(out_dir / "summary.json", summary)
    return summary


def print_table(summary: dict):
    per_ds = summary.get("per_dataset", False)
    if per_ds:
        hdr = (f"{'B':>3} {'K':>2} {'MQ':>3} {'dataset':<13} {'arm':<15} {'dec_tok/s':>9} "
               f"{'rel':>6} {'hit':>6} {'stall':>6} {'acc':>5} {'ver':>6} {'draft':>6} {'mism':>5}")
        print(hdr, flush=True)
        for c in summary["cells"]:
            for arm, a in c["arms"].items():
                rel = f"{a['decode_vs_uniform']:>6.3f}" if a["decode_vs_uniform"] is not None else "   n/a"
                stall = f"{a['cache_stall_rate']*100:>5.2f}%" if a["cache_stall_rate"] is not None else "   n/a"
                mism = a["output_mismatched_tokens_vs_uniform"]
                print(f"{c['batch']:>3} {c['K']:>2} {c['MQ']:>3} {c['dataset']:<13} {arm:<15} "
                      f"{a['decode_throughput_tps']:>9.2f} {rel} "
                      f"{a['cache_hit_rate']*100:>5.2f}% {stall} "
                      f"{(a['avg_accepted_draft_tokens'] or 0):>5.3f} "
                      f"{(a['target_verify_median_ms'] or 0):>6.2f} "
                      f"{(a['draft_round_overlap_median_ms'] or 0):>6.2f} "
                      f"{mism if mism is not None else '-':>5}", flush=True)
        if summary["averages"]:
            print("--- 4-DATASET AVERAGES ---", flush=True)
            for av in summary["averages"]:
                for arm, a in av["arms"].items():
                    print(f"B={av['batch']:>2} K={av['K']} MQ={av['MQ']:>2} {arm:<15} "
                          f"pooled={a['pooled_decode_throughput_tps']:>7.2f} "
                          f"mean_ds={a['mean_dataset_decode_throughput_tps']:>7.2f} "
                          f"hit={a['mean_cache_hit_rate']*100:>5.2f}%", flush=True)
    else:
        hdr = (f"{'B':>3} {'K':>2} {'MQ':>3} {'kind':<12} {'arm':<15} {'dec_tok/s':>9} "
               f"{'rel':>6} {'e2e':>7} {'hit':>6} {'stall':>6} {'acc':>5} {'ver':>6} {'draft':>6} {'mism':>5}")
        print(hdr, flush=True)
        for c in summary["cells"]:
            for arm, a in c["arms"].items():
                rel = f"{a['decode_vs_uniform']:>6.3f}" if a["decode_vs_uniform"] is not None else "   n/a"
                stall = f"{a['cache_stall_rate']*100:>5.2f}%" if a["cache_stall_rate"] is not None else "   n/a"
                mism = a["output_mismatched_tokens_vs_uniform"]
                print(f"{c['batch']:>3} {c['K']:>2} {c['MQ']:>3} {c['budget_kind']:<12} {arm:<15} "
                      f"{a['decode_throughput_tps']:>9.2f} {rel} {a['e2e_throughput_tps']:>7.2f} "
                      f"{a['cache_hit_rate']*100:>5.2f}% {stall} "
                      f"{(a['avg_accepted_draft_tokens'] or 0):>5.3f} "
                      f"{(a['target_verify_median_ms'] or 0):>6.2f} "
                      f"{(a['draft_round_overlap_median_ms'] or 0):>6.2f} "
                      f"{mism if mism is not None else '-':>5}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path,
                    default=ROOT / "bench/results/recalc_mean_per_dataset_128-20261204")
    ap.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4"))
    ap.add_argument("--prompts-per-dataset", type=int, default=32)
    ap.add_argument("--kind", choices=("mean", "conservative", "all"), default="mean")
    ap.add_argument("--interleaved", action="store_true",
                    help="Run interleaved batches instead of per-dataset independent batches.")
    ap.add_argument("--timeout", type=int, default=14400)
    args = ap.parse_args()
    out_dir = args.output.resolve()
    per_dataset = not args.interleaved

    active_cells = [c for c in CELLS if args.kind == "all" or c[4] == args.kind]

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

    if per_dataset:
        all_ds = load_dataset_prompts(Path(os.environ["SSD_DATASET_DIR"]))
        ds_prompts = {ds: rows[:args.prompts_per_dataset] for ds, rows in all_ds.items()}
        total_prompts = args.prompts_per_dataset * len(DATASETS)
    else:
        prompts = original_worker["jobs"][0]["prompts"][:args.prompts_per_dataset * len(DATASETS)]
        total_prompts = len(prompts)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "run-manifest.json", {
        "objective": "128-prompt recalculated budget comparison",
        "per_dataset": per_dataset,
        "prompts_per_dataset": args.prompts_per_dataset,
        "total_prompts": total_prompts,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "cells": [dict(batch=b, flash_ssd=f, K=k, MQ=m, kind=kind) for b, f, k, m, kind in active_cells],
        "output_len": OUTPUT_LEN,
        "arms": [a for a, _ in ARMS],
        "snapshots": snapshots,
        "gpus": args.gpus,
    })

    for batch, is_flash, k, mq, _kind in active_cells:
        fan = even_fanout(mq, k + 1)
        cell_dir = out_dir / f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        if per_dataset:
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
        else:
            for arm, dyn in ARMS:
                target = cell_dir / f"{arm}.json"
                if target.exists():
                    continue
                jobs.append({
                    "phase": "evaluation", "arm": arm,
                    "batch": batch, "k": k, "fan_out": fan, "dynamic_mode": dyn,
                    "seed": SEED, "output_len": OUTPUT_LEN,
                    "prompts": prompts, "result_path": str(target),
                })
        if jobs:
            tag = f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
            launch(cell_dir, tag, batch, is_flash, jobs, snapshots, warmup, args.timeout)
        summary = summarize(out_dir, active_cells, per_dataset)
        print_table(summary)


if __name__ == "__main__":
    main()
