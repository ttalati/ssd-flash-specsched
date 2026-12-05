#!/usr/bin/env python3
"""Evaluate B=1 across all fitting K values (K=1..X) for uniform_noflash,
uniform_flash, and specsched_flash at their swept optimal budgets, tracking
per-dataset throughput, hit rate, stall rate, mean acceptance length, and
depth-by-depth branch allocation distribution (SSD_RECORD_BRANCH_VECTORS=1).
"""

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from run_per_dataset_512 import (
    BASE,
    DATASETS,
    OUTPUT_LEN,
    ROOT,
    SEED,
    TARGET_SNAPSHOT,
    WORKER_SCRIPT,
    even_fanout,
    load_dataset_prompts,
    write_json,
)
from run_recalc_budgets_128 import _extract_arm

# (arm_name, flash_ssd, dynamic_mode, K, MQ)
CELLS = [
    # uniform_noflash (max K = 3)
    ("uniform_noflash", False, "none", 1, 560),
    ("uniform_noflash", False, "none", 2, 256),
    ("uniform_noflash", False, "none", 3, 32),
    # uniform_flash (max K = 4)
    ("uniform_flash", True, "none", 1, 810),
    ("uniform_flash", True, "none", 2, 384),
    ("uniform_flash", True, "none", 3, 180),
    ("uniform_flash", True, "none", 4, 70),
    # specsched_flash (max K = 4)
    ("specsched_flash", True, "intra_seq", 1, 810),
    ("specsched_flash", True, "intra_seq", 2, 350),
    ("specsched_flash", True, "intra_seq", 3, 180),
    ("specsched_flash", True, "intra_seq", 4, 45),
]


def launch_with_branch_vectors(out_dir: Path, tag: str, batch: int, is_flash: bool,
                               jobs: list, snapshots: list, warmup: list, timeout: int) -> None:
    path = out_dir / f"worker-{tag}.manifest.json"
    write_json(path, {
        "batch": batch, "k": jobs[0]["k"], "flash_ssd": is_flash,
        "snapshots": snapshots, "warmup": warmup, "jobs": jobs,
    })
    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(ROOT)
    env["SSD_RECORD_CACHE_TRANSITIONS"] = "1"
    env["SSD_RECORD_BRANCH_VECTORS"] = "1"
    env["SSD_ALLOC_PRIOR"] = "rawc"
    env["SSD_BENCH_WARMUP_REQUESTS"] = str(len(warmup) * math.ceil(batch / len(warmup)))
    for key in ("SSD_PROFILE", "SSD_PROFILE_DRAFT", "SSD_BG_OBJ", "SSD_BG_BETA",
                "SSD_BG_ALPHA", "SSD_KPROF", "SSD_ALLOC_FORCE_UNIFORM"):
        env.pop(key, None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        env["SSD_MASTER_PORT"] = str(sock.getsockname()[1])
    env["SSD_SHM_NAME"] = f"ssd_b1k_{os.getpid()}_{env['SSD_MASTER_PORT']}"
    log_path = out_dir / f"worker-{tag}-{int(time.time())}.log"
    print(f"[{time.strftime('%H:%M:%S')}] launching {tag} ({len(jobs)} jobs) -> {log_path.name}", flush=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-O", str(WORKER_SCRIPT), "--worker", str(path)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        code = process.wait(timeout=timeout)
    if code:
        raise RuntimeError(f"worker {tag} exited {code}; see {log_path}")


def _extract_branch_dist(res: dict) -> dict:
    bad = res.get("branch_accounting", {}).get("branch_allocation_distribution", {})
    req_rounds = bad.get("request_rounds", 0)
    totals = bad.get("per_outcome_branch_totals", [])
    mean_by_depth = [t / req_rounds for t in totals] if (req_rounds and totals) else []
    profiles = bad.get("allocation_profile_counts", {})
    top_profiles = sorted(profiles.items(), key=lambda kv: -kv[1])[:5] if isinstance(profiles, dict) else []
    return {
        "request_rounds": req_rounds,
        "per_outcome_branch_totals": totals,
        "mean_branches_by_depth": mean_by_depth,
        "top_allocation_profiles": top_profiles,
    }


def summarize(out_dir: Path) -> dict:
    rows = []
    agg = defaultdict(lambda: {
        "tok": 0, "sec": 0.0, "tps_list": [], "hit_list": [], "stall_list": [],
        "acc_list": [], "req_rounds": 0, "depth_totals": None,
    })
    for arm_name, is_flash, _dyn, k, mq in CELLS:
        cell_dir = out_dir / f"{arm_name}-k{k}-mq{mq}"
        for ds in DATASETS:
            p = cell_dir / f"{ds}.json"
            if not p.exists():
                continue
            res = json.loads(p.read_text())
            entry = _extract_arm(res, None)
            bdist = _extract_branch_dist(res)
            rows.append({
                "arm": arm_name, "flash_ssd": is_flash, "K": k, "MQ": mq,
                "dataset": ds, **entry, "branch_distribution": bdist,
            })
            bkt = agg[(arm_name, is_flash, k, mq)]
            bkt["tok"] += entry["decode_tokens"]
            bkt["sec"] += entry["decode_seconds"]
            bkt["tps_list"].append(entry["decode_throughput_tps"])
            bkt["hit_list"].append(entry["cache_hit_rate"])
            if entry["cache_stall_rate"] is not None:
                bkt["stall_list"].append(entry["cache_stall_rate"])
            if entry["avg_accepted_draft_tokens"] is not None:
                bkt["acc_list"].append(entry["avg_accepted_draft_tokens"])
            if bdist["request_rounds"] and bdist["per_outcome_branch_totals"]:
                bkt["req_rounds"] += bdist["request_rounds"]
                if bkt["depth_totals"] is None:
                    bkt["depth_totals"] = list(bdist["per_outcome_branch_totals"])
                else:
                    bkt["depth_totals"] = [a + b for a, b in zip(bkt["depth_totals"], bdist["per_outcome_branch_totals"])]

    averages = []
    for (arm_name, is_flash, k, mq), v in agg.items():
        n = max(1, len(v["tps_list"]))
        mean_by_depth = (
            [t / v["req_rounds"] for t in v["depth_totals"]]
            if (v["req_rounds"] and v["depth_totals"]) else []
        )
        averages.append({
            "arm": arm_name,
            "flash_ssd": is_flash,
            "K": k,
            "MQ": mq,
            "pooled_decode_throughput_tps": v["tok"] / v["sec"] if v["sec"] > 0 else 0.0,
            "mean_dataset_decode_throughput_tps": sum(v["tps_list"]) / n,
            "mean_cache_hit_rate": sum(v["hit_list"]) / n,
            "mean_cache_stall_rate": (sum(v["stall_list"]) / len(v["stall_list"])) if v["stall_list"] else None,
            "mean_accepted_draft_tokens": (sum(v["acc_list"]) / len(v["acc_list"])) if v["acc_list"] else None,
            "mean_branches_by_depth": mean_by_depth,
            "datasets_completed": len(v["tps_list"]),
        })

    summary = {"cells": rows, "averages": averages}
    write_json(out_dir / "summary.json", summary)
    return summary


def print_table(summary: dict) -> None:
    print("--- B=1 K=1..4 SUMMARY ---", flush=True)
    for a in summary["averages"]:
        dist_s = "[" + ", ".join(f"{x:.2f}" for x in a["mean_branches_by_depth"]) + "]"
        print(
            f"{a['arm']:<16} K={a['K']} MQ={a['MQ']:3d} | "
            f"pooled={a['pooled_decode_throughput_tps']:6.2f} "
            f"hit={a['mean_cache_hit_rate']*100:5.2f}% "
            f"stall={a['mean_cache_stall_rate']*100:5.2f}% "
            f"acc={a['mean_accepted_draft_tokens']:.3f} "
            f"branches={dist_s}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=ROOT / "bench/results/b1_all_k_eval_128-20261205")
    ap.add_argument("--gpus", default="0,1,2,3,4")
    ap.add_argument("--prompts-per-dataset", type=int, default=32)
    ap.add_argument("--timeout", type=int, default=14400)
    args = ap.parse_args()

    out_dir = args.output.resolve()
    base_manifest = json.loads((BASE / "manifest.json").read_text())
    os.environ.update(base_manifest["environment"])
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    snapshots = [TARGET_SNAPSHOT, base_manifest["snapshots"][1]]
    warmup = json.loads((BASE / "worker-b1-flash0.manifest.json").read_text())["warmup"]
    all_ds = load_dataset_prompts(Path(os.environ["SSD_DATASET_DIR"]))
    ds_prompts = {ds: rows[:args.prompts_per_dataset] for ds, rows in all_ds.items()}
    out_dir.mkdir(parents=True, exist_ok=True)

    for arm_name, is_flash, dyn, k, mq in CELLS:
        fan = even_fanout(mq, k + 1)
        cell_dir = out_dir / f"{arm_name}-k{k}-mq{mq}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        for ds in DATASETS:
            target = cell_dir / f"{ds}.json"
            if target.exists():
                continue
            jobs.append({
                "phase": "evaluation",
                "arm": arm_name,
                "dataset": ds,
                "batch": 1,
                "k": k,
                "fan_out": fan,
                "dynamic_mode": dyn,
                "seed": SEED,
                "output_len": OUTPUT_LEN,
                "prompts": ds_prompts[ds],
                "result_path": str(target),
            })
        if jobs:
            tag = f"{arm_name}-k{k}-mq{mq}"
            launch_with_branch_vectors(cell_dir, tag, 1, is_flash, jobs, snapshots, warmup, args.timeout)
        summary = summarize(out_dir)
        print_table(summary)


if __name__ == "__main__":
    main()
