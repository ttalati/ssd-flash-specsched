#!/usr/bin/env python3
"""Wait for four idle GPUs, then run the Qwen3-32B SGLang/vLLM matrix."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
DEFAULT_OUT = BENCH_DIR / "results" / "tp4-engine-matrix-qwen32b-512x256-20261202"
MODEL_PATH = "/dev/shm/ssd-engine-models/Qwen3-32B"
MODEL_CACHE = "/dev/shm/ssd-engine-models"


def gpu_snapshot():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in result.stdout.splitlines():
        index, memory, utilization = (int(part.strip()) for part in line.split(","))
        rows.append({"index": index, "memory_mib": memory, "utilization_pct": utilization})
    return rows


def available_gpus(min_free_mib):
    return [g["index"] for g in gpu_snapshot() if g["memory_mib"] <= min_free_mib]


def write_status(path, state, **details):
    payload = {"updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "state": state, **details}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--min-free-gpus", type=int, default=4)
    parser.add_argument("--max-used-mib", type=int, default=2048)
    parser.add_argument("--gpus", default=None, help="Explicit four GPU indices; otherwise select first four idle GPUs")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    status_path = out_dir / "monitor-status.json"
    if not (Path(MODEL_PATH) / "config.json").is_file():
        write_status(status_path, "waiting_for_model", model_path=MODEL_PATH)
        raise SystemExit(f"Qwen3-32B is not ready at {MODEL_PATH}")

    if args.gpus:
        selected = [int(x) for x in args.gpus.split(",")]
        if len(selected) != 4:
            raise SystemExit("--gpus must contain exactly four indices")
    else:
        selected = None

    while True:
        snapshot = gpu_snapshot()
        idle = [g["index"] for g in snapshot if g["memory_mib"] <= args.max_used_mib]
        if selected is not None:
            ready = all(index in idle for index in selected)
        else:
            ready = len(idle) >= args.min_free_gpus
            if ready:
                selected = idle[:4]
        write_status(
            status_path,
            "waiting_for_gpus" if not ready else "starting",
            gpu_snapshot=snapshot,
            idle_gpus=idle,
            selected_gpus=selected,
            required_free_gpus=args.min_free_gpus,
            out_dir=str(out_dir),
        )
        if ready:
            break
        print(f"Waiting for {args.min_free_gpus} GPUs with <= {args.max_used_mib} MiB used; idle={idle}", flush=True)
        time.sleep(args.poll_seconds)

    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, selected)),
            "BENCH_QWEN_32B": MODEL_PATH,
            "SSD_HF_CACHE": MODEL_CACHE,
            "SSD_DATASET_DIR": "/tmp/specsched-datasets/processed_datasets",
            "HF_HUB_OFFLINE": "1",
        }
    )
    command = [
        "/tmp/specsched-env/bin/python",
        str(BENCH_DIR / "run_tp4_comparison.py"),
        "--model", "qwen",
        "--batches", "1", "2", "4", "8", "16",
        "--reps", "1",
        "--numseqs", "128",  # --all loads 128 from each of four datasets = 512 total
        "--output_len", "256",
        "--k", "5",
        "--max_model_len", "4096",
        "--gpus", ",".join(map(str, selected)),
        "--arms", "sglang:ar", "sglang:sd", "vllm:ar", "vllm:sd",
        "--out_dir", str(out_dir),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "matrix-run.log"
    print(f"Starting matrix on GPUs {selected}; log: {log_path}", flush=True)
    with log_path.open("a") as log:
        proc = subprocess.Popen(command, cwd=BENCH_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
        write_status(status_path, "running", pid=proc.pid, selected_gpus=selected, command=command, log_path=str(log_path))
        rc = proc.wait()
    write_status(status_path, "complete" if rc == 0 else "failed", exit_code=rc, selected_gpus=selected, log_path=str(log_path))
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
