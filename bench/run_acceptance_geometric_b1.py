"""Add the paper's geometric fan-out arm to the B=1 acceptance study."""

import json
import os
from pathlib import Path
import subprocess
import sys

from huggingface_hub import snapshot_download
from run_comparison_baselines import launch
from run_theorem12 import ROOT, backup_for, prompt_splits
from theorem12_policy import fan_out, fit


RESULTS = ROOT / "bench/results/global_fairness_acceptance_128_20261202"
CALIBRATION_DIR = ROOT / "bench/results/comparison_against_baselines-final6"
K_VALUES = (1, 2, 3, 4)


def main():
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    env = manifest["environment"]
    for key in ("SSD_HF_CACHE", "SSD_DATASET_DIR", "CUDA_VISIBLE_DEVICES", "CUDA_HOME",
                "TORCH_CUDA_ARCH_LIST", "SSD_CUDA_ARCH", "NCCL_NET_PLUGIN", "NCCL_IB_DISABLE",
                "NCCL_NET", "FLASHINFER_WORKSPACE_BASE"):
        if key in env:
            os.environ[key] = str(env[key])
    # The original cache path is gone. Restore the exact manifest revision in
    # this process's /dev/shm so its worker subprocess can use the same mount.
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
    # The acceptance-study cache was created by a different UID and is
    # read-only for the current worker. Reuse our team's existing kernel cache.
    writable_cache = Path("/tmp/specsched-compile")
    writable_cache.mkdir(parents=True, exist_ok=True)
    os.environ["FLASHINFER_WORKSPACE_BASE"] = str(writable_cache)

    calibration_manifest = json.loads((CALIBRATION_DIR / "manifest.json").read_text())
    if calibration_manifest["prompt_hashes"]["calibration"] != manifest["prompt_hashes"]["calibration"]:
        raise RuntimeError("Geometric fit calibration prompts differ from the acceptance study")
    if [Path(p).name for p in calibration_manifest["snapshots"]] != [
            Path(p).name for p in manifest["snapshots"]]:
        raise RuntimeError("Geometric calibration model snapshots differ from the acceptance study")

    calibration = []
    for width in (2, 3, 4, 6, 8):
        result = json.loads((CALIBRATION_DIR / f"calibration-{backup_for(1)}-f{width}.json").read_text())
        calibration.append(result["calibration"])
    fitted = fit(calibration, k=4)

    warmup_manifest = json.loads((RESULTS / "worker-b1-flash0.manifest.json").read_text())
    dataset_root = Path(os.environ["SSD_DATASET_DIR"])
    prompts = prompt_splits(dataset_root, False)["evaluation"][:128]
    if len(prompts) != 128:
        raise RuntimeError("Expected the acceptance study's 128 held-out prompts")

    pending_jobs = []
    vectors = {}
    for k in K_VALUES:
        uniform_budget = json.loads((RESULTS / f"fanout-b1-k{k}.json").read_text())["settings"]["uniform"]
        vector = fan_out(k, uniform_budget, None, fitted["acceptance"], fitted["exponent"])
        vectors[str(k)] = {"budget_rows": uniform_budget, "fan_out": vector}
        result_path = RESULTS / f"evaluation-b1-k{k}-r0-geometric.json"
        if not result_path.exists():
            pending_jobs.append({
                "phase": "evaluation", "arm": "geometric", "batch": 1, "k": k,
                "fan_out": vector, "dynamic_mode": "none", "seed": 71291,
                "output_len": manifest["output_tokens_per_prompt"], "prompts": prompts,
                "result_path": str(result_path),
            })

    supplement = {
        "arm": "geometric", "batch": 1, "K": list(K_VALUES),
        "prompt_hash": manifest["prompt_hashes"]["evaluation"],
        "prompts": manifest["heldout_prompts"],
        "output_tokens_per_prompt": manifest["output_tokens_per_prompt"],
        "budget_source": "uniform fan-out budget from the corresponding acceptance-study B=1/K cell",
        "fan_out_vectors": vectors,
        "calibration_source": str(CALIBRATION_DIR),
        "runtime_snapshots": snapshots,
        "calibration_prompt_hash": calibration_manifest["prompt_hashes"]["calibration"],
        "calibration_inputs": calibration,
        "fit": fitted,
        "allocation_method": "SSD Theorem 12 bounded integer fan-out; separate all-accepted outcome weight",
    }
    (RESULTS / "geometric-b1-supplement.json").write_text(json.dumps(supplement, indent=2) + "\n")
    # Reconfiguration between lookaheads can leave a stale CUDA graph. Use a
    # fresh worker for each K; keep each measured output's setup outside its
    # timed generation interval, as in the original study.
    for job in pending_jobs:
        launch(RESULTS, 1, False, [job], snapshots, warmup_manifest["warmup"], 7200)

    for k in K_VALUES:
        baseline = json.loads((RESULTS / f"evaluation-b1-k{k}-r0-uniform.json").read_text())
        result = json.loads((RESULTS / f"evaluation-b1-k{k}-r0-geometric.json").read_text())
        if result["prompt_token_hash"] != baseline["prompt_token_hash"]:
            raise RuntimeError(f"Geometric prompt mismatch at K={k}")
        result["correctness_vs_uniform"] = {
            "matches_exactly": result["output_tokens"] == baseline["output_tokens"],
            "mismatched_prompts": sum(a != b for a, b in zip(result["output_tokens"], baseline["output_tokens"])),
            "mismatched_output_tokens": sum(x != y for a, b in zip(result["output_tokens"], baseline["output_tokens"])
                                             for x, y in zip(a, b)),
        }
        (RESULTS / f"evaluation-b1-k{k}-r0-geometric.json").write_text(json.dumps(result, indent=2) + "\n")

    manifest.setdefault("supplemental_arms", {})["geometric_b1"] = {
        "status": "measured_outputs_saved",
        "correctness": "mismatches_vs_uniform_pending_adjudication",
        "supplement": "geometric-b1-supplement.json",
        "results": [f"evaluation-b1-k{k}-r0-geometric.json" for k in K_VALUES],
    }
    (RESULTS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for script in ("summarize_acceptance_study.py", "create_acceptance_allocation_notebook.py"):
        subprocess.run([sys.executable, str(ROOT / "bench" / script),
                        "--results-dir", str(RESULTS)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
