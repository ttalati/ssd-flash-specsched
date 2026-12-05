#!/usr/bin/env python3
"""Verify whether the linear-regression-estimated uniform_flash budgets
(MQ = 70, 44, 27, 18, 34) fit under the verifier (4-dataset mean draft/verify < 1.0)
using the exact same -O per-dataset harness as recalc_mean_per_dataset_128.
If any estimated budget exceeds 1.0, binary-search down from mq_est toward mq_spec
to find the largest fitting MQ.
"""

import argparse
import json
import os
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
from run_recalc_budgets_128 import _extract_arm

# (batch, K, mq_spec_known_fit, mq_est)
CELLS = [
    (1, 4, 45, 70),
    (2, 4, 28, 44),
    (4, 4, 19, 27),
    (8, 4, 13, 18),
    (16, 2, 31, 34),
]
ARM_NAME = "uniform_flash"


def eval_mq(out_dir: Path, batch: int, k: int, mq: int, ds_prompts: dict,
            snapshots: list, warmup: list, timeout: int) -> dict:
    cell_dir = out_dir / f"b{batch}-flash1-k{k}-mq{mq}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    fan = even_fanout(mq, k + 1)
    jobs = []
    for ds in DATASETS:
        target = cell_dir / f"{ds}-{ARM_NAME}.json"
        if target.exists():
            continue
        jobs.append({
            "phase": "evaluation",
            "arm": ARM_NAME,
            "dataset": ds,
            "batch": batch,
            "k": k,
            "fan_out": fan,
            "dynamic_mode": "none",
            "seed": SEED,
            "output_len": OUTPUT_LEN,
            "prompts": ds_prompts[ds],
            "result_path": str(target),
        })
    if jobs:
        launch(cell_dir, f"b{batch}-flash1-k{k}-mq{mq}", batch, True, jobs, snapshots, warmup, timeout)

    per_ds = {}
    tok, sec = 0, 0.0
    tps_list, hit_list, ver_list, draft_list = [], [], [], []
    for ds in DATASETS:
        res = json.loads((cell_dir / f"{ds}-{ARM_NAME}.json").read_text())
        entry = _extract_arm(res, None)
        per_ds[ds] = entry
        tok += entry["decode_tokens"]
        sec += entry["decode_seconds"]
        tps_list.append(entry["decode_throughput_tps"])
        hit_list.append(entry["cache_hit_rate"])
        ver_list.append(entry["target_verify_median_ms"])
        draft_list.append(entry["draft_round_overlap_median_ms"])

    mean_ver = sum(ver_list) / len(ver_list)
    mean_draft = sum(draft_list) / len(draft_list)
    ratio = mean_draft / mean_ver
    summary = {
        "batch": batch,
        "K": k,
        "MQ": mq,
        "fits": ratio < 1.0,
        "mean_draft_ms": mean_draft,
        "mean_verify_ms": mean_ver,
        "ratio": ratio,
        "pooled_decode_throughput_tps": tok / sec,
        "mean_dataset_decode_throughput_tps": sum(tps_list) / len(tps_list),
        "mean_cache_hit_rate": sum(hit_list) / len(hit_list),
        "per_dataset": per_ds,
    }
    print(
        f"[uniform_flash] B={batch:2d} K={k} MQ={mq:2d} | draft={mean_draft:6.3f}ms "
        f"ver={mean_ver:6.3f}ms ratio={ratio:.4f} fits={ratio < 1.0} | "
        f"pooled={summary['pooled_decode_throughput_tps']:7.2f} hit={summary['mean_cache_hit_rate']*100:5.2f}%",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "bench/results/uniform_flash_est_128-20261204",
    )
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

    probes = []
    accepted = []
    for batch, k, mq_lo, mq_est in CELLS:
        est_res = eval_mq(out_dir, batch, k, mq_est, ds_prompts, snapshots, warmup, args.timeout)
        probes.append(est_res)
        if est_res["fits"]:
            accepted.append(est_res)
        else:
            lo, hi = mq_lo, mq_est
            best = None
            while hi - lo > 1:
                mid = (lo + hi) // 2
                res = eval_mq(out_dir, batch, k, mid, ds_prompts, snapshots, warmup, args.timeout)
                probes.append(res)
                if res["fits"]:
                    lo = mid
                    best = res
                else:
                    hi = mid
            if best is None:
                best = eval_mq(out_dir, batch, k, lo, ds_prompts, snapshots, warmup, args.timeout)
                probes.append(best)
            accepted.append(best)
        write_json(out_dir / "summary.json", {"accepted": accepted, "probes": probes})

    print("=== FINAL ACCEPTED UNIFORM_FLASH BUDGETS ===", flush=True)
    for a in accepted:
        print(
            f"B={a['batch']:2d} K={a['K']} MQ={a['MQ']:2d} | ratio={a['ratio']:.4f} "
            f"(draft={a['mean_draft_ms']:.3f}ms, ver={a['mean_verify_ms']:.3f}ms) | "
            f"pooled={a['pooled_decode_throughput_tps']:.2f} hit={a['mean_cache_hit_rate']*100:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
