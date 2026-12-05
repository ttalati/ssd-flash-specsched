#!/usr/bin/env python3
"""Sweep B=1 maximum fitting draft budgets (MQ) across K in {1, 2, 3, 4, 5}
for uniform_noflash, uniform_flash, and specsched_flash.
"""

import argparse
import json
import os
from pathlib import Path
import sys

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

os.environ.setdefault("SSD_DATASET_DIR", "/tmp/specsched-datasets/processed_datasets")
os.environ.setdefault("SSD_HF_CACHE", "/tmp/specsched-hf/hub")
os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", "/tmp/b1-all-k-flashinfer")
os.environ.setdefault("NCCL_NET_PLUGIN", "none")
os.environ.setdefault("NCCL_IB_DISABLE", "1")
os.environ.setdefault("NCCL_NET", "Socket")
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")
os.environ.setdefault("SSD_CUDA_ARCH", "8.0")
Path(os.environ["FLASHINFER_WORKSPACE_BASE"]).mkdir(parents=True, exist_ok=True)

from run_batch_global_fairness import SweepSession, balanced_counts, boundary
from run_theorem12 import backup_for, prompt_splits, write_json

TARGET_SNAPSHOT = (
    "/dev/shm/specsched-hf/hub/models--Qwen--Qwen3-32B/snapshots/"
    "9216db5781bf21249d130ec9da846c4624c16137"
)
DRAFT_SNAPSHOT = (
    "/tmp/specsched-hf/hub/models--Qwen--Qwen3-0.6B/snapshots/"
    "c1899de289a04d12100db370d81485cdf75e47ca"
)

# (arm_name, flash_ssd, dyn_mode, ks_to_sweep, initial_mq_by_k)
ARM_CONFIGS = [
    ("uniform_noflash", False, "none", [1, 2, 3, 4], {1: 640, 2: 256, 3: 32, 4: 5}),
    ("uniform_flash", True, "none", [1, 2, 3, 4, 5], {1: 864, 2: 400, 3: 240, 4: 70, 5: 6}),
    ("specsched_flash", True, "intra_seq", [1, 2, 3, 4, 5], {1: 864, 2: 400, 3: 240, 4: 45, 5: 6}),
]


def run_sweep(output_dir: Path, arms_filter: list[str] | None, timeout: int) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = prompt_splits(Path(os.environ["SSD_DATASET_DIR"]), pilot=False)
    snapshots = [TARGET_SNAPSHOT, DRAFT_SNAPSHOT]
    prof_prompts = splits["profiling"][:24]

    summary_path = output_dir / "profile-summary-b1-all-k.json"
    full_summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    for arm_name, flash_ssd, dyn_mode, ks, initials in ARM_CONFIGS:
        if arms_filter and arm_name not in arms_filter:
            continue
        prof_dir = output_dir / f"profile-{arm_name}"
        prof_dir.mkdir(parents=True, exist_ok=True)
        records = {}
        arm_summary = full_summary.get(arm_name, {})
        sweep_session = SweepSession(prof_dir / "sweep.log", timeout)

        def measure(k: int, rows: int, reps: int = 1) -> dict:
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
                        "arm": "uniform" if dyn_mode == "none" else "specsched",
                        "arm_group": arm_name,
                        "arm_env": {},
                        "dynamic_mode": dyn_mode,
                        "flash_ssd": flash_ssd,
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
                f"[{arm_name}] B=1 K={k} rows={rows} ratio={out['ratio']:.4f} "
                f"(draft={out['draft_ms']:.3f}ms, ver={out['verifier_ms']:.3f}ms) n={reps}",
                flush=True,
            )
            return out

        def fits(k: int, rows: int) -> bool:
            rec = records.get((k, rows))
            if rec is None:
                rec = measure(k, rows, reps=1)
                if 0.95 <= rec["ratio"] <= 1.02:
                    rec = measure(k, rows, reps=2)
            return rec["ratio"] < 1.0

        def target_met(k: int, rows: int) -> bool:
            rec = records[(k, rows)]
            return len(rec["measurements"]) >= 2 and 0.95 < rec["ratio"] < 1.0

        try:
            for k in ks:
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
                arm_summary[str(k)] = {
                    "fits": fit,
                    "fails": fail,
                    "fit_record": records[(k, fit)] if fit is not None else None,
                    "fail_record": records[(k, fail)] if fail is not None else None,
                }
                full_summary[arm_name] = arm_summary
                write_json(summary_path, full_summary)
                if fit is None:
                    print(f"[{arm_name}] B=1 K={k} has no fitting budget; stopping K sweep.", flush=True)
                    break
        finally:
            sweep_session.close()

    return full_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("bench/results/b1_all_k_sweep-20261205"),
    )
    parser.add_argument("--arms", nargs="+", default=None)
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()
    summary = run_sweep(args.output.resolve(), args.arms, args.timeout)
    print("B=1 all-K sweep summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
