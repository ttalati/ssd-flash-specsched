"""Orchestrate TP=4 comparison of ssd, SGLang, and vLLM (AR and sync-SD).

Runs on 4 GPUs (e.g. CUDA_VISIBLE_DEVICES=4,5,6,7) using the three isolated
virtual environments (/tmp/specsched-env, /tmp/sglang-env, /tmp/vllm-env).
Never kills unrelated user processes.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time


BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)

PYTHON_ENVS = {
    "ssd": "/tmp/specsched-env/bin/python",
    "sglang": "/tmp/sglang-env/bin/python",
    "vllm": "/tmp/vllm-env/bin/python",
}

ARMS = [
    ("ssd", "ar"),
    ("ssd", "sd"),
    ("sglang", "ar"),
    ("sglang", "sd"),
    ("vllm", "ar"),
    ("vllm", "sd"),
]


def build_env(gpus: str) -> dict:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": gpus,
            "SSD_CUDA_ARCH": "8.0",
            "SSD_HF_CACHE": os.environ.get("SSD_HF_CACHE", "/tmp/specsched-hf/hub"),
            "SSD_DATASET_DIR": os.environ.get(
                "SSD_DATASET_DIR", "/tmp/specsched-datasets/processed_datasets"
            ),
            "FLASHINFER_WORKSPACE_BASE": "/tmp/specsched-compile",
            "XDG_CACHE_HOME": "/tmp/specsched-compile",
            "TRITON_CACHE_DIR": "/tmp/specsched-compile/triton",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/specsched-compile/inductor",
            "CUDA_HOME": "/usr/local/cuda",
            "HF_HUB_OFFLINE": "1",
            "PYTHONFAULTHANDLER": "1",
            "NCCL_NET_PLUGIN": "none",
            "NCCL_IB_DISABLE": "1",
            "NCCL_NET": "Socket",
        }
    )
    return env


def write_summary_checkpoint(path: str, results: list[dict]) -> None:
    """Publish completed cells atomically so partial runs remain inspectable."""
    directory = os.path.dirname(path)
    fd, tmp_path = tempfile.mkstemp(prefix=".summary-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(results, f, indent=2)
            f.write("\n")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def run_one(
    engine: str,
    mode: str,
    model_flag: str,
    batch_size: int,
    numseqs: int,
    output_len: int,
    k: int,
    max_model_len: int,
    gpus: str,
    out_dir: str,
    tag: str,
) -> dict:
    py = PYTHON_ENVS[engine]
    json_path = os.path.join(out_dir, f"{tag}.json")
    log_path = os.path.join(out_dir, f"{tag}.log")

    if engine == "ssd":
        cmd = [
            py,
            "-O",
            os.path.join(BENCH_DIR, "bench.py"),
            f"--{model_flag}",
            "--size",
            "32" if model_flag == "qwen" else "70",
            "--gpus",
            "4",
            "--b",
            str(batch_size),
            "--numseqs",
            str(numseqs),
            "--output_len",
            str(output_len),
            "--max_model_len",
            str(max_model_len),
            "--temp",
            "0.0",
            "--all",
            "--results_json",
            json_path,
        ]
        if mode == "sd":
            cmd += [
                "--spec",
                "--k",
                str(k),
                "--draft",
                "0.6" if model_flag == "qwen" else "1",
            ]
        cmd += ["--roundtrip_prompts"]
    elif engine == "sglang":
        cmd = [
            py,
            os.path.join(BENCH_DIR, "run_sglang_bench.py"),
            f"--{model_flag}",
            "--mode",
            mode,
            "--tp",
            "4",
            "--b",
            str(batch_size),
            "--max_model_len",
            str(max_model_len),
            "--num_steps",
            str(k - 1),
            "--num_draft_tokens",
            str(k),
            "--numseqs",
            str(numseqs),
            "--output_len",
            str(output_len),
            "--temp",
            "0.0",
            "--port",
            "40015",
            "--results_json",
            json_path,
        ]
    elif engine == "vllm":
        cmd = [
            py,
            os.path.join(BENCH_DIR, "run_vllm_bench.py"),
            f"--{model_flag}",
            "--mode",
            mode,
            "--tp",
            "4",
            "--b",
            str(batch_size),
            "--max_model_len",
            str(max_model_len),
            "--num_draft_tokens",
            str(k),
            "--numseqs",
            str(numseqs),
            "--output_len",
            str(output_len),
            "--temp",
            "0.0",
            "--port",
            "40025",
            "--results_json",
            json_path,
        ]
    else:
        raise ValueError(f"Unknown engine: {engine}")

    env = build_env(gpus)
    env["PATH"] = os.path.dirname(py) + ":" + env.get("PATH", "")
    if engine == "ssd":
        env["PYTHONPATH"] = REPO_ROOT + (
            ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )

    print(f"\n>>> [{tag}] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    with open(log_path, "w") as logf:
        proc = subprocess.run(
            cmd,
            cwd=BENCH_DIR,
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
            text=True,
        )
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"[{tag}] failed with exit code {proc.returncode}. See {log_path}"
        )

    with open(json_path) as f:
        res = json.load(f)
    res["tag"] = tag
    res["wall_s"] = wall
    print(
        f"<<< [{tag}] decode_only={res['decode_only_throughput_tps']:.2f} tok/s "
        f"(tokens={res['total_decode_tokens']}, decode_time={res['total_decode_time_s']:.2f}s)",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["qwen", "llama"], default="qwen")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--numseqs", type=int, default=128)
    parser.add_argument("--output_len", type=int, default=512)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--gpus", type=str, default="4,5,6,7")
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join(BENCH_DIR, "results", "tp4-engine-comparison"),
    )
    parser.add_argument(
        "--arms",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset like ssd:ar sglang:sd",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    arms = (
        [tuple(a.split(":")) for a in args.arms]
        if args.arms
        else ARMS
    )

    all_results = []
    summary_path = os.path.join(args.out_dir, f"summary_{args.model}.json")
    for b in args.batches:
        for rep in range(1, args.reps + 1):
            order = arms if rep % 2 == 1 else list(reversed(arms))
            for engine, mode in order:
                tag = f"{args.model}_b{b}_{engine}_{mode}_rep{rep}"
                json_path = os.path.join(args.out_dir, f"{tag}.json")
                if os.path.exists(json_path):
                    print(f"Skipping existing {tag}", flush=True)
                    with open(json_path) as f:
                        all_results.append(json.load(f))
                    write_summary_checkpoint(summary_path, all_results)
                    continue
                res = run_one(
                    engine=engine,
                    mode=mode,
                    model_flag=args.model,
                    batch_size=b,
                    numseqs=args.numseqs,
                    output_len=args.output_len,
                    k=args.k,
                    max_model_len=args.max_model_len,
                    gpus=args.gpus,
                    out_dir=args.out_dir,
                    tag=tag,
                )
                all_results.append(res)
                write_summary_checkpoint(summary_path, all_results)

    print("\n=== SUMMARY ===")
    for b in args.batches:
        for engine, mode in arms:
            vals = [
                r["decode_only_throughput_tps"]
                for r in all_results
                if r.get("batch_size") == b
                and r.get("engine") == engine
                and (
                    (engine == "ssd" and r.get("mode") == ("sync-sd" if mode == "sd" else "ar"))
                    or (engine != "ssd" and f"_{engine}_{mode}_" in r.get("tag", ""))
                )
            ]
            if vals:
                mean_v = statistics.mean(vals)
                med_v = statistics.median(vals)
                print(
                    f"B={b} {engine:6s} {mode:2s}: median={med_v:7.2f} mean={mean_v:7.2f} "
                    f"min={min(vals):7.2f} max={max(vals):7.2f} tok/s (n={len(vals)})"
                )


if __name__ == "__main__":
    main()
