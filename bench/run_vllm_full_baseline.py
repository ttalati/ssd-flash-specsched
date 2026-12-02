"""Full-instrument vLLM baseline chain for the 14B comparison.

Runs vLLM on the SAME instrument as the reportable grid (tab:grid):
--all --numseqs 128 -> 512 prompts (128 per dataset x 4), 256 greedy
tokens each, ignore_eos, batches of 8, TP=2. Arms: autoregressive, then
draft-model speculative decoding swept over num_speculative_tokens.

The server runs in a dedicated vLLM venv (SERVER_PY); the client is
vllm_eval_client.py (pure HTTP) and runs in any env with the repo deps
(CLIENT_PY). Fail-fast: the chain stops on the first failed arm.

Usage on the box (GPUs per GPU_CLAIMS.md):
    SSD_HF_CACHE=/home/team/hf/hub \
    SSD_DATASET_DIR=/home/team/hf/processed_datasets \
    CUDA_VISIBLE_DEVICES=0,1 \
    SERVER_PY=/tmp/vllm32-env/bin/python \
    CLIENT_PY=/tmp/specsched-env/bin/python \
    python3 bench/run_vllm_full_baseline.py
"""
import os
import sys
import json
import time
import signal
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(__file__))
from bench_paths import HF_CACHE_DIR, MODELS, resolve_snapshot


def wait_for_server(port, proc, timeout=1200, interval=5):
    import requests
    url = f"http://localhost:{port}/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return True
        except requests.exceptions.RequestException:
            pass
        time.sleep(interval)
    return False


def kill_server(proc):
    if proc.poll() is None:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait()


def run_arm(name, spec_config, args, target, out_path):
    server_py = os.environ.get("SERVER_PY", sys.executable)
    client_py = os.environ.get("CLIENT_PY", sys.executable)
    bench_dir = os.path.dirname(os.path.abspath(__file__))

    cmd = [
        server_py, "-m", "vllm.entrypoints.openai.api_server",
        "--model", target,
        "--tensor-parallel-size", str(args.tp),
        "--gpu-memory-utilization", str(args.mem_frac),
        "--max-num-seqs", str(args.b),
        "--max-model-len", str(args.max_model_len),
        "--port", str(args.port),
    ]
    if spec_config is not None:
        cmd += ["--speculative-config", json.dumps(spec_config)]

    env = dict(os.environ)
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

    log_path = out_path.replace(".json", ".server.log")
    print(f"=== ARM {name}: launching server (log {log_path})", flush=True)
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, preexec_fn=os.setsid, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_for_server(args.port, proc):
            print(f"ARM {name}: server failed to start; see {log_path}")
            return None
        print(f"ARM {name}: server ready, running client", flush=True)
        eval_cmd = [
            client_py, os.path.join(bench_dir, "vllm_eval_client.py"),
            "--qwen", "--size", "14", "--draft", "0.6",
            "--all", "--numseqs", str(args.numseqs),
            "--output_len", str(args.output_len),
            "--temp", str(args.temp),
            "--b", str(args.b),
            "--port", str(args.port),
            "--results_json", out_path,
        ]
        subprocess.run(eval_cmd, check=True, cwd=bench_dir)
    finally:
        kill_server(proc)
        print(f"ARM {name}: server stopped", flush=True)

    with open(out_path) as f:
        res = json.load(f)
    res["arm"] = name
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--b", type=int, default=8)
    parser.add_argument("--numseqs", type=int, default=128,
                        help="per dataset; --all makes it x4 prompts total")
    parser.add_argument("--output_len", type=int, default=256)
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--mem_frac", type=float, default=0.90)
    parser.add_argument("--port", type=int, default=40021)
    parser.add_argument("--nst", type=str, default="2,3,4,5,6")
    parser.add_argument("--skip_ar", action="store_true")
    parser.add_argument("--outdir", type=str, default="results/vllm_full")
    args = parser.parse_args()

    target = resolve_snapshot(os.path.join(HF_CACHE_DIR, "models--Qwen--Qwen3-14B"))
    draft = resolve_snapshot(MODELS["qwen_0.6b"])
    print(f"Target: {target}\nDraft:  {draft}")

    args.outdir = os.path.abspath(args.outdir)
    os.makedirs(args.outdir, exist_ok=True)
    summary = []

    arms = []
    if not args.skip_ar:
        arms.append(("ar", None))
    for nst in [int(x) for x in args.nst.split(",") if x.strip()]:
        arms.append((f"sd_nst{nst}", {
            "model": draft,
            "num_speculative_tokens": nst,
            "method": "draft_model",
        }))

    for name, spec in arms:
        out_path = os.path.join(args.outdir, f"{name}.json")
        res = run_arm(name, spec, args, target, out_path)
        if res is None:
            print(f"CHAIN STOPPED: arm {name} failed. Diagnose before rerun.")
            sys.exit(1)
        tps = res["decode_only_throughput_tps"]
        summary.append((name, tps))
        print(f"ARM {name}: decode-only {tps:.1f} tok/s", flush=True)

    print("\n=== CHAIN SUMMARY (decode-only tok/s) ===")
    for name, tps in summary:
        print(f"{name:12s} {tps:8.1f}")
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump([{"arm": n, "decode_only_tps": t} for n, t in summary], f, indent=2)


if __name__ == "__main__":
    main()
