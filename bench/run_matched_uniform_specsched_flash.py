"""Matched Flash-SSD uniform vs intra-sequence SpecSched matrix.

Qwen3-32B TP=4 + Qwen3-0.6B draft, 128 held-out prompts, 256 outputs.
Each pair uses the same per-request row budget: the measured SpecSched-optimal
budget from the comparison plan. Flash-SSD is enabled for both arms.
"""
import json
import os
from pathlib import Path
import random
import sys

from run_comparison_baselines import launch
from run_theorem12 import backup_for, prompt_splits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench/results/matched_uniform_specsched_flash_specsched_budget_128_20261202"
DATA = Path("/tmp/specsched-datasets/processed_datasets")
SNAPSHOTS = [
    "/dev/shm/specsched-hf/hub/models--Qwen--Qwen3-32B/snapshots/9216db5781bf21249d130ec9da846c4624c16137",
    "/tmp/specsched-hf/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca",
]
CELLS = {
    1: {1: 864, 2: 400, 3: 240, 4: 72},
    2: {3: 118}, 4: {3: 64}, 8: {3: 32}, 16: {2: 20},
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.update({
        "SSD_DATASET_DIR": str(DATA),
        "SSD_HF_CACHE": "/tmp/specsched-hf/hub",
        "FLASHINFER_WORKSPACE_BASE": "/tmp/matched-uniform-specsched-flashinfer",
        "NCCL_NET_PLUGIN": "none", "NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket",
        "CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "8.0",
        "SSD_CUDA_ARCH": "8.0",
    })
    Path(os.environ["FLASHINFER_WORKSPACE_BASE"]).mkdir(parents=True, exist_ok=True)
    if any(not Path(p).is_dir() for p in SNAPSHOTS):
        raise FileNotFoundError(SNAPSHOTS)
    splits = prompt_splits(DATA, False)
    prompts, warmup = splits["evaluation"][:128], splits["warmup"]
    if len(prompts) != 128:
        raise RuntimeError(f"Expected 128 prompts, got {len(prompts)}")
    manifest = {
        "objective": "matched uniform fan-out vs SpecSched with Flash-SSD",
        "model": "Qwen3-32B TP=4", "draft": "Qwen3-0.6B TP=1",
        "snapshots": SNAPSHOTS, "flash_ssd": True, "prompts": len(prompts),
        "output_tokens_per_prompt": 256, "budget_policy": "maximum measured fitting Flash-SSD SpecSched rows, matched across arms",
        "cells": {str(b): {str(k): rows for k, rows in ks.items()} for b, ks in CELLS.items()},
        "prompt_hash_source": "run_theorem12.prompt_splits evaluation[:128]",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    for batch, k_cells in CELLS.items():
        for k, budget in k_cells.items():
            vector = [budget // (k + 1) + int(i < budget % (k + 1)) for i in range(k + 1)]
            if sum(vector) != budget or min(vector) < 1:
                raise RuntimeError(f"Invalid B={batch} K={k} fan-out {vector}")
            jobs = []
            for arm, mode in (("uniform_flash", "none"), ("specsched_flash", "intra_seq")):
                result_path = OUT / f"evaluation-b{batch}-k{k}-r0-{arm}.json"
                if result_path.exists():
                    continue
                jobs.append({"phase": "evaluation", "arm": arm, "batch": batch, "k": k,
                             "fan_out": vector, "dynamic_mode": mode, "seed": 71291,
                             "output_len": 256, "prompts": prompts,
                             "result_path": str(result_path)})
            random.Random(f"{batch}-{k}-uniform-specsched").shuffle(jobs)
            if jobs:
                launch(OUT, batch, True, jobs, SNAPSHOTS, warmup, 7200)

    summary = {}
    for batch, k_cells in CELLS.items():
        for k, budget in k_cells.items():
            cell = {"batch": batch, "k": k, "budget_rows": budget, "arms": {}}
            for arm in ("uniform_flash", "specsched_flash"):
                result = json.loads((OUT / f"evaluation-b{batch}-k{k}-r0-{arm}.json").read_text())
                cell["arms"][arm] = {name: result.get(name) for name in (
                    "throughput", "cache_hit_rate", "average_accepted_draft_tokens_per_verifier_round",
                    "cache_stall_rate", "cache_hits", "eligible_request_lookups",
                    "cache_stall_rounds", "cache_batch_rounds", "prompt_token_hash", "output_token_hash")}
                cell["arms"][arm]["fan_out"] = result["job"]["fan_out"]
                cell["arms"][arm]["dynamic_mode"] = result["job"]["dynamic_mode"]
                cell["arms"][arm]["branch_rows"] = result["branch_rows"]
            if cell["arms"]["uniform_flash"]["prompt_token_hash"] != cell["arms"]["specsched_flash"]["prompt_token_hash"]:
                raise RuntimeError(f"Prompt mismatch at B={batch}, K={k}")
            summary[f"b{batch}_k{k}"] = cell
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
