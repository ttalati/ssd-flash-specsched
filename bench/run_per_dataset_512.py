#!/usr/bin/env python3
"""Run 512-prompt (128 per dataset), 256-output-token decode-only benchmark
for the largest K with a fitting SpecSched (intra_seq + Flash-SSD) budget at
each batch size B in {1, 2, 4, 8, 16}, comparing uniform_flash vs specsched_flash
split by (batch, K, dataset).
"""

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bench/results/comparison_against_baselines-full-20261201"
TARGET_SNAPSHOT = ("/dev/shm/specsched-hf/hub/models--Qwen--Qwen3-32B/snapshots/"
                   "9216db5781bf21249d130ec9da846c4624c16137")
WORKER_SCRIPT = ROOT / "bench/run_comparison_baselines.py"

DATASETS = ("humaneval", "alpaca", "gsm8k", "ultrafeedback")

# Largest K where intra_seq (Flash-SSD) has a fitting budget in budget_test.md
CELLS = [
    (1, True, 4, 72),
    (2, True, 4, 40),
    (4, True, 5, 6),
    (8, True, 4, 15),
    (16, True, 2, 20),
]
ARMS = (
    ("uniform_flash", "none"),
    ("specsched_flash", "intra_seq"),
)
SEED = 71291
OUTPUT_LEN = 256
PROMPTS_PER_DATASET = 128


def even_fanout(rows, outcomes):
    q, r = divmod(rows, outcomes)
    return [q + (i < r) for i in range(outcomes)]


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def load_dataset_prompts(dataset_root: Path) -> dict[str, list[str]]:
    out = {}
    for ds in DATASETS:
        p = dataset_root / ds / f"{ds}_data_10000.jsonl"
        with p.open() as f:
            rows = [json.loads(line)["text"] for _, line in zip(range(PROMPTS_PER_DATASET), f)]
        if len(rows) != PROMPTS_PER_DATASET:
            raise RuntimeError(f"Expected {PROMPTS_PER_DATASET} rows in {p}, got {len(rows)}")
        out[ds] = rows
    return out


def launch(out_dir, tag, batch, is_flash, jobs, snapshots, warmup, timeout):
    path = out_dir / f"worker-{tag}.manifest.json"
    write_json(path, {"batch": batch, "k": jobs[0]["k"], "flash_ssd": is_flash,
                      "snapshots": snapshots, "warmup": warmup, "jobs": jobs})
    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(ROOT)
    env["SSD_RECORD_CACHE_TRANSITIONS"] = "1"
    env["SSD_ALLOC_PRIOR"] = "rawc"
    env["SSD_BENCH_WARMUP_REQUESTS"] = str(len(warmup) * math.ceil(batch / len(warmup)))
    for key in ("SSD_PROFILE", "SSD_PROFILE_DRAFT", "SSD_BG_OBJ", "SSD_BG_BETA",
                "SSD_BG_ALPHA", "SSD_RECORD_BRANCH_VECTORS", "SSD_KPROF",
                "SSD_ALLOC_FORCE_UNIFORM"):
        env.pop(key, None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        env["SSD_MASTER_PORT"] = str(sock.getsockname()[1])
    env["SSD_SHM_NAME"] = f"ssd_ds512_{os.getpid()}_{env['SSD_MASTER_PORT']}"
    log_path = out_dir / f"worker-{tag}-{int(time.time())}.log"
    print(f"[{time.strftime('%H:%M:%S')}] launching {tag} ({len(jobs)} jobs) -> {log_path.name}",
          flush=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-O", str(WORKER_SCRIPT), "--worker", str(path)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            import signal
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise
    if code:
        raise RuntimeError(f"worker {tag} exited {code}; see {log_path}")


def summarize(out_dir):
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
                    "batch": batch, "K": k, "MQ": mq, "dataset": ds, "arms": arms_data
                })
    summary = {"cells": rows}
    write_json(out_dir / "summary.json", summary)
    return summary


def print_table(summary):
    hdr = (f"{'B':>3} {'K':>2} {'MQ':>3} {'dataset':<13} {'arm':<16} {'dec_tok/s':>9} "
           f"{'rel':>6} {'hit':>6} {'stall':>6} {'acc':>5} {'mism':>5}")
    print(hdr, flush=True)
    for c in summary["cells"]:
        for arm, a in c["arms"].items():
            rel = f"{a['decode_vs_uniform']:>6.3f}" if a["decode_vs_uniform"] is not None else "   n/a"
            stall = f"{a['cache_stall_rate']*100:>5.2f}%" if a["cache_stall_rate"] is not None else "   n/a"
            print(f"{c['batch']:>3} {c['K']:>2} {c['MQ']:>3} {c['dataset']:<13} {arm:<16} "
                  f"{a['decode_throughput_tps']:>9.2f} {rel} "
                  f"{a['cache_hit_rate']*100:>5.2f}% {stall} "
                  f"{(a['avg_accepted_draft_tokens'] or 0):>5.3f} "
                  f"{a['output_mismatched_tokens_vs_uniform'] if a['output_mismatched_tokens_vs_uniform'] is not None else '-':>5}",
                  flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path,
                    default=ROOT / "bench/results/per_dataset_512_decode-20261204")
    ap.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4"))
    ap.add_argument("--batches", default="1,2,4,8,16",
                    help="Comma-separated batch sizes to run.")
    ap.add_argument("--timeout", type=int, default=14400)
    args = ap.parse_args()
    out_dir = args.output.resolve()
    wanted_batches = {int(x) for x in args.batches.split(",") if x.strip()}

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
        "objective": "512-prompt per-dataset decode-only throughput at largest fitting K (Flash-SSD)",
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
        if batch not in wanted_batches:
            continue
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
            tag = f"b{batch}-flash{int(is_flash)}-k{k}"
            launch(cell_dir, tag, batch, is_flash, jobs, snapshots, warmup, args.timeout)
        summary = summarize(out_dir)
        print_table(summary)


if __name__ == "__main__":
    main()
