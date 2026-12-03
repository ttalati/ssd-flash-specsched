#!/usr/bin/env python3
"""Run 128-prompt, 256-output-token decode-only comparison for B in {1, 2, 4}
on uniform vs specsched (intra_seq) using SpecSched's measured optimal budgets.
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
MAIN_REPO = Path("/home/team11/ssd-flash-specsched")
BASE = MAIN_REPO / "bench/results/comparison_against_baselines-full-20261201"
TARGET_SNAPSHOT = ("/dev/shm/specsched-hf/hub/models--Qwen--Qwen3-32B/snapshots/"
                   "9216db5781bf21249d130ec9da846c4624c16137")
WORKER_SCRIPT = ROOT / "bench/run_comparison_baselines.py"

# Measured optimal Flash-SSD budgets for SpecSched (intra_seq) from budget_test.md / fanout-b*.json
CELLS = [
    (1, True, 4, 72),
    (2, True, 3, 118),
    (4, True, 3, 64),
    (8, True, 3, 32),
    (16, True, 2, 20),
]
ARMS = (
    ("uniform", "none"),
    ("specsched", "intra_seq"),
)
SEED = 71291
OUTPUT_LEN = 256


def even_fanout(rows, outcomes):
    q, r = divmod(rows, outcomes)
    return [q + (i < r) for i in range(outcomes)]


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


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
    env["SSD_SHM_NAME"] = f"ssd_dec_{os.getpid()}_{env['SSD_MASTER_PORT']}"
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
    cells = []
    for batch, is_flash, k, mq in CELLS:
        cell_dir = out_dir / f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
        results = {}
        for arm, _ in ARMS:
            p = cell_dir / f"{arm}.json"
            if p.exists():
                results[arm] = json.loads(p.read_text())
        if "uniform" not in results:
            continue
        base = results["uniform"]
        row = {"batch": batch, "flash_ssd": is_flash, "K": k, "MQ": mq, "arms": {}}
        for arm, res in results.items():
            mism = sum(a != b for x, y in zip(base["output_tokens"], res["output_tokens"])
                       for a, b in zip(x, y))
            row["arms"][arm] = {
                "decode_throughput_tps": res["decode_throughput"],
                "decode_vs_uniform": res["decode_throughput"] / base["decode_throughput"],
                "decode_tokens": res["decode_tokens"],
                "decode_seconds": res["decode_seconds"],
                "prefill_seconds": res["prefill_seconds"],
                "e2e_throughput_tps": res["e2e_throughput"],
                "cache_hit_rate": res["cache_hit_rate"],
                "cache_stall_rate": res.get("cache_stall_rate"),
                "avg_accepted_draft_tokens": res.get("average_accepted_draft_tokens_per_verifier_round"),
                "target_verify_median_ms": res["target_verify_median_ms"],
                "draft_round_overlap_median_ms": res["branch_accounting"].get("draft_overlap_median_ms"),
                "target_wait_for_draft_host_ms": res["target_wait_for_draft_host_ms"],
                "output_mismatched_tokens_vs_uniform": mism,
            }
        cells.append(row)
    summary = {"cells": cells}
    write_json(out_dir / "summary.json", summary)
    return summary


def print_table(summary):
    hdr = (f"{'B':>3} {'K':>2} {'MQ':>3} {'arm':<12} {'dec_tok/s':>9} {'rel':>6} "
           f"{'e2e_tok/s':>9} {'hit':>6} {'acc':>5} {'verify':>7} {'draft':>7} {'mism':>5}")
    print(hdr, flush=True)
    for c in summary["cells"]:
        for arm, a in c["arms"].items():
            print(f"{c['batch']:>3} {c['K']:>2} {c['MQ']:>3} {arm:<12} "
                  f"{a['decode_throughput_tps']:>9.2f} {a['decode_vs_uniform']:>6.3f} "
                  f"{a['e2e_throughput_tps']:>9.2f} {a['cache_hit_rate']*100:>5.2f}% "
                  f"{(a['avg_accepted_draft_tokens'] or 0):>5.3f} "
                  f"{(a['target_verify_median_ms'] or 0):>7.2f} "
                  f"{(a['draft_round_overlap_median_ms'] or 0):>7.2f} "
                  f"{a['output_mismatched_tokens_vs_uniform']:>5}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path,
                    default=ROOT / "bench/results/decode_only_b124-20261203")
    ap.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4"))
    ap.add_argument("--wait-gpus", action="store_true",
                    help="Wait until 5 GPUs are idle (<500 MiB, <=5%% util) and use them.")
    ap.add_argument("--prompts", type=int, default=128)
    ap.add_argument("--timeout", type=int, default=7200)
    args = ap.parse_args()
    out_dir = args.output.resolve()

    if args.wait_gpus:
        while True:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader"],
                text=True,
            )
            free = []
            for line in out.splitlines():
                idx, util_s, mem_s = [p.strip() for p in line.split(",")]
                if int(util_s.split()[0]) <= 5 and int(mem_s.split()[0]) <= 500:
                    free.append(idx)
            if len(free) >= 5:
                args.gpus = ",".join(free[:5])
                print(f"[{time.strftime('%H:%M:%S')}] acquired 5 free GPUs: {args.gpus}", flush=True)
                break
            time.sleep(5)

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
    prompts = original_worker["jobs"][0]["prompts"][:args.prompts]
    warmup = original_worker["warmup"]

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "run-manifest.json", {
        "objective": "Decode-only throughput comparison: uniform vs specsched (intra_seq) for B=1,2,4",
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
        "cells": [dict(batch=b, flash_ssd=f, K=k, MQ=m) for b, f, k, m in CELLS],
        "arms": [a for a, _ in ARMS], "prompts": len(prompts), "output_len": OUTPUT_LEN,
        "snapshots": snapshots, "gpus": args.gpus,
    })

    for batch, is_flash, k, mq in CELLS:
        fan = even_fanout(mq, k + 1)
        cell_dir = out_dir / f"b{batch}-flash{int(is_flash)}-k{k}-mq{mq}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        for arm, dyn in ARMS:
            target = cell_dir / f"{arm}.json"
            if target.exists():
                continue
            jobs.append({"phase": "evaluation", "arm": arm, "batch": batch, "k": k,
                         "fan_out": fan, "dynamic_mode": dyn, "seed": SEED,
                         "output_len": OUTPUT_LEN, "prompts": prompts,
                         "result_path": str(target)})
        if jobs:
            tag = f"b{batch}-flash{int(is_flash)}-k{k}"
            launch(cell_dir, tag, batch, is_flash, jobs, snapshots, warmup, args.timeout)
        summary = summarize(out_dir)
        print_table(summary)


if __name__ == "__main__":
    main()
