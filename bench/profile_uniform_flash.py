#!/usr/bin/env python3
"""Sweep maximum fitting draft budgets (MQ) for uniform_flash (flash_ssd=True,
dynamic_mode='none') at K=4 for B in {1,2,4,8} and K=2 for B=16, starting
binary search from the optimal specsched_flash (mean) budgets and accepting
any fitting budget with 0.95 < draft_ms / verifier_ms < 1.0.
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
os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", "/tmp/uniform-flash-sweep-flashinfer")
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

# (batch, K, initial_MQ = optimal specsched_flash mean budget)
CELLS_BY_BATCH = {
    1: (4, 45),
    2: (4, 28),
    4: (4, 19),
    8: (4, 13),
    16: (2, 31),
}


def run_sweep(output_dir: Path, batches: list[int], timeout: int) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = prompt_splits(Path(os.environ["SSD_DATASET_DIR"]), pilot=False)
    snapshots = [TARGET_SNAPSHOT, DRAFT_SNAPSHOT]
    prof_prompts = splits["profiling"][:24]

    full_summary = {}
    for batch in batches:
        k, initial_mq = CELLS_BY_BATCH[batch]
        prof_dir = output_dir / f"profile-uniform-flash-b{batch}"
        prof_dir.mkdir(parents=True, exist_ok=True)
        records = {}
        sweep_session = SweepSession(prof_dir / "sweep.log", timeout)

        def measure(rows: int, reps: int = 1) -> dict:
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
                        "arm": "uniform",
                        "arm_group": "uniform",
                        "arm_env": {},
                        "dynamic_mode": "none",
                        "flash_ssd": True,
                        "batch": batch,
                        "k": k,
                        "rows": rows,
                        "width": width,
                        "fan_out": fan_out,
                        "f_max": None,
                        "backup": backup_for(batch),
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
                f"[profile-uniform-flash] B={batch} K={k} rows={rows} ratio={out['ratio']:.4f} "
                f"(draft={out['draft_ms']:.3f}ms, ver={out['verifier_ms']:.3f}ms) n={reps}",
                flush=True,
            )
            return out

        def fits(rows: int) -> bool:
            rec = records.get((k, rows))
            if rec is None:
                rec = measure(rows, reps=1)
                if 0.95 <= rec["ratio"] <= 1.02:
                    rec = measure(rows, reps=2)
            return rec["ratio"] < 1.0

        def target_met(rows: int) -> bool:
            rec = records[(k, rows)]
            return len(rec["measurements"]) >= 2 and 0.95 < rec["ratio"] < 1.0

        try:
            minimum = k + 1
            fit, fail = boundary(
                lambda r: fits(r),
                minimum,
                None,
                initial_mq,
                lambda r: target_met(r),
            )
            for r in (fit, fail):
                if r is not None and len(records[(k, r)]["measurements"]) < 2:
                    measure(r, reps=2)
            full_summary[str(batch)] = {
                "K": k,
                "initial_MQ": initial_mq,
                "fits": fit,
                "fails": fail,
                "fit_record": records[(k, fit)] if fit is not None else None,
                "fail_record": records[(k, fail)] if fail is not None else None,
            }
            print(
                f"[profile-uniform-flash] B={batch} K={k} finished: "
                f"MQ={fit} (fail={fail}), ratio={records[(k, fit)]['ratio']:.4f}"
                if fit is not None else
                f"[profile-uniform-flash] B={batch} K={k} finished: no fit (fail={fail})",
                flush=True,
            )
        finally:
            sweep_session.close()
        write_json(output_dir / "profile-summary-uniform-flash.json", full_summary)

    return full_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("bench/results/uniform_flash_budget_sweep-20261204"),
    )
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()
    summary = run_sweep(args.output.resolve(), args.batches, args.timeout)
    print("Uniform Flash budget sweep summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
