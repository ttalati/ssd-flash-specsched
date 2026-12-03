"""Rerun notebook geometric cells and refresh B=1/K=4 uniform data."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from huggingface_hub import snapshot_download
from run_comparison_baselines import launch
from run_theorem12 import ROOT, backup_for, fingerprint, prompt_splits
from theorem12_policy import fan_out, fit


RESULTS = ROOT / "bench/results/global_fairness_acceptance_128_20261202"
CALIBRATION_DIR = ROOT / "bench/results/comparison_against_baselines-final6"
GEOMETRIC_CELLS = ((2, 3), (4, 3), (8, 3), (16, 2))
UNIFORM_RERUN = (1, 4)
WIDTHS = (2, 3, 4, 6, 8)


def load_fit(batch):
    source = backup_for(batch)
    observations = [
        json.loads((CALIBRATION_DIR / f"calibration-{source}-f{width}.json").read_text())["calibration"]
        for width in WIDTHS
    ]
    return fit(observations, k=4), observations


def compare_outputs(result, baseline):
    expected, actual = baseline["output_tokens"], result["output_tokens"]
    return {
        "matches_exactly": expected == actual,
        "mismatched_prompts": sum(a != b for a, b in zip(expected, actual)),
        "mismatched_output_tokens": sum(
            x != y for a, b in zip(expected, actual) for x, y in zip(a, b)
        ),
    }


def main():
    study = json.loads((RESULTS / "manifest.json").read_text())
    study_env = study["environment"]
    for key in ("SSD_DATASET_DIR", "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "TORCH_CUDA_ARCH_LIST",
                "SSD_CUDA_ARCH", "NCCL_NET_PLUGIN", "NCCL_IB_DISABLE", "NCCL_NET"):
        if key in study_env:
            os.environ[key] = str(study_env[key])
    hf_cache = Path("/dev/shm/specsched-hf/hub")
    hf_cache.mkdir(parents=True, exist_ok=True)
    target_snapshot = snapshot_download(
        repo_id="Qwen/Qwen3-32B",
        revision="9216db5781bf21249d130ec9da846c4624c16137",
        cache_dir=str(hf_cache),
    )
    draft_snapshot = Path(
        "/tmp/specsched-hf/hub/models--Qwen--Qwen3-0.6B/snapshots/"
        "c1899de289a04d12100db370d81485cdf75e47ca"
    )
    if not draft_snapshot.is_dir():
        raise FileNotFoundError(f"Draft snapshot is missing: {draft_snapshot}")
    snapshots = [target_snapshot, str(draft_snapshot)]
    os.environ["SSD_HF_CACHE"] = str(hf_cache)
    compile_cache = Path("/tmp/specsched-compile")
    compile_cache.mkdir(parents=True, exist_ok=True)
    os.environ["FLASHINFER_WORKSPACE_BASE"] = str(compile_cache)

    calibration_manifest = json.loads((CALIBRATION_DIR / "manifest.json").read_text())
    if calibration_manifest["prompt_hashes"]["calibration"] != study["prompt_hashes"]["calibration"]:
        raise RuntimeError("Geometric fit uses different calibration prompts")
    if [Path(p).name for p in calibration_manifest["snapshots"]] != [Path(p).name for p in study["snapshots"]]:
        raise RuntimeError("Calibration and acceptance study use different model snapshots")

    prompts = prompt_splits(Path(os.environ["SSD_DATASET_DIR"]), False)["evaluation"][:study["heldout_prompts"]]
    if len(prompts) != study["heldout_prompts"]:
        raise RuntimeError("Acceptance prompt count does not match the study manifest")

    jobs = []
    geometry_specs = []
    for batch, k in GEOMETRIC_CELLS:
        fit_params, calibration = load_fit(batch)
        settings = json.loads((RESULTS / f"fanout-b{batch}-k{k}.json").read_text())["settings"]
        budget = settings["uniform"]
        vector = fan_out(k, budget, None, fit_params["acceptance"], fit_params["exponent"])
        geometry_specs.append({
            "batch": batch, "k": k, "budget_rows": budget, "fan_out": vector,
            "fit": fit_params, "calibration_inputs": calibration,
        })
        jobs.append({
            "phase": "evaluation", "arm": "geometric", "batch": batch, "k": k,
            "fan_out": vector, "dynamic_mode": "none", "seed": 71291,
            "output_len": study["output_tokens_per_prompt"], "prompts": prompts,
            "result_path": str(RESULTS / f"evaluation-b{batch}-k{k}-r0-geometric.json"),
        })

    # Preserve the original logged metrics and hash for comparison with this rerun.
    uniform_path = RESULTS / "evaluation-b1-k4-r0-uniform.json"
    previous_uniform = json.loads(uniform_path.read_text())
    uniform_metadata = {
        "batch": 1, "k": 4, "arm": "uniform", "budget_rows": 6,
        "previous_output_token_hash": previous_uniform["output_token_hash"],
        "previous_throughput": previous_uniform["throughput"],
        "previous_cache_hit_rate": previous_uniform["cache_hit_rate"],
    }
    uniform_budget = json.loads((RESULTS / "fanout-b1-k4.json").read_text())["settings"]["uniform"]
    uniform_vector = [uniform_budget // 5 + int(i < uniform_budget % 5) for i in range(5)]
    jobs.append({
        "phase": "evaluation", "arm": "uniform", "batch": 1, "k": 4,
        "fan_out": uniform_vector, "dynamic_mode": "none", "seed": 71291,
        "output_len": study["output_tokens_per_prompt"], "prompts": prompts,
        "result_path": str(uniform_path),
    })

    warmups = {
        batch: json.loads((RESULTS / f"worker-b{batch}-flash0.manifest.json").read_text())["warmup"]
        for batch in (1, 2, 4, 8, 16)
    }
    worker_manifests = {
        batch: RESULTS / f"worker-b{batch}-flash0.manifest.json"
        for batch in (1, 2, 4, 8, 16)
    }
    original_worker_bytes = {path: path.read_bytes() for path in worker_manifests.values()}
    try:
        # A new process per cell avoids cross-K or cross-batch CUDA graph reconfiguration.
        for job in jobs:
            launch(RESULTS, job["batch"], False, [job], snapshots,
                   warmups[job["batch"]], 7200)
    finally:
        # launch() uses these tracked files as temporary worker manifests.
        for path, contents in original_worker_bytes.items():
            path.write_bytes(contents)

    uniform_result = json.loads(uniform_path.read_text())
    uniform_metadata.update({
        "new_output_token_hash": uniform_result["output_token_hash"],
        "new_throughput": uniform_result["throughput"],
        "new_cache_hit_rate": uniform_result["cache_hit_rate"],
        "same_output_as_previous": uniform_result["output_token_hash"] == uniform_metadata["previous_output_token_hash"],
        "fan_out": uniform_result["job"]["fan_out"],
    })
    uniform_metadata["comparison_to_previous_uniform"] = compare_outputs(uniform_result, previous_uniform)

    geometry_results = []
    for spec in geometry_specs:
        batch, k = spec["batch"], spec["k"]
        result_path = RESULTS / f"evaluation-b{batch}-k{k}-r0-geometric.json"
        result = json.loads(result_path.read_text())
        baseline = json.loads((RESULTS / f"evaluation-b{batch}-k{k}-r0-uniform.json").read_text())
        if result["prompt_token_hash"] != baseline["prompt_token_hash"]:
            raise RuntimeError(f"Prompt token hash mismatch at B={batch}, K={k}")
        result["correctness_vs_uniform"] = compare_outputs(result, baseline)
        result_path.write_text(json.dumps(result, indent=2) + "\n")
        geometry_results.append({
            **spec, "throughput": result["throughput"], "cache_hit_rate": result["cache_hit_rate"],
            "cache_stall_rate": result["cache_stall_rate"],
            "output_token_hash": result["output_token_hash"],
            "correctness_vs_uniform": result["correctness_vs_uniform"],
            "result_file": result_path.name,
        })

    geometric_b1_k4 = json.loads((RESULTS / "evaluation-b1-k4-r0-geometric.json").read_text())
    uniform_metadata["comparison_to_geometric"] = compare_outputs(uniform_result, geometric_b1_k4)
    geometric_b1_k4["correctness_vs_uniform_rerun"] = uniform_metadata["comparison_to_geometric"]
    (RESULTS / "evaluation-b1-k4-r0-geometric.json").write_text(
        json.dumps(geometric_b1_k4, indent=2) + "\n"
    )
    rerun_meta = {
        "uniform_b1_k4": uniform_metadata,
        "geometric_cells": geometry_results,
        "calibration_source": str(CALIBRATION_DIR),
        "snapshots": snapshots,
        "prompt_hash": study["prompt_hashes"]["evaluation"],
        "prompts": study["heldout_prompts"],
        "output_tokens_per_prompt": study["output_tokens_per_prompt"],
        "method": "One fresh worker per B/K cell; batch cell budget matches that cell's uniform fan-out budget.",
    }
    (RESULTS / "geometric-notebook-cell-reruns.json").write_text(json.dumps(rerun_meta, indent=2) + "\n")
    correctness_path = RESULTS / "correctness-b1-k4.json"
    correctness = json.loads(correctness_path.read_text())
    correctness["uniform_rerun"] = {
        "output_token_hash": uniform_result["output_token_hash"],
        "matches_geometric_exactly": uniform_metadata["comparison_to_geometric"]["matches_exactly"],
        "mismatches_vs_previous_uniform": uniform_metadata["comparison_to_previous_uniform"],
        "previous_uniform_output_token_hash": uniform_metadata["previous_output_token_hash"],
        "previous_uniform_matches_rerun": uniform_metadata["same_output_as_previous"],
        "comparison_scope": "Separate repetition; does not replace the original same-run comparisons in arms.",
    }
    correctness_path.write_text(json.dumps(correctness, indent=2) + "\n")

    manifest = json.loads((RESULTS / "manifest.json").read_text())
    manifest.setdefault("supplemental_arms", {})["geometric_notebook_cells"] = {
        "status": "measured_outputs_saved",
        "cells": [f"B{cell['batch']}-K{cell['k']}" for cell in geometry_results],
        "metadata": "geometric-notebook-cell-reruns.json",
    }
    manifest["supplemental_arms"]["uniform_b1_k4_rerun"] = {
        "status": "measured_outputs_saved",
        "same_output_as_previous": uniform_metadata["same_output_as_previous"],
        "metadata": "geometric-notebook-cell-reruns.json",
    }
    (RESULTS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    for script in ("summarize_acceptance_study.py", "create_acceptance_allocation_notebook.py"):
        subprocess.run([sys.executable, str(ROOT / "bench" / script), "--results-dir", str(RESULTS)],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
