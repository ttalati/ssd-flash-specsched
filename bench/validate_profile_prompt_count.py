"""Validate a smaller profiling split against B=1 references and continue the sweep."""

import argparse
import json
import math
import os
from pathlib import Path
import statistics

from profile_draft_budget import LOOKAHEADS, REPETITIONS, TARGET_RATIO, profile_batch
from run_theorem12 import (
    BATCHES, DATASETS, ROOT, fingerprint, pinned_snapshots, prompt_splits, require_five_gpus, write_json,
)

REFERENCE_DEPTHS = (1, 2, 4)
FULL_PROMPTS_PER_DATASET = 16


def reduced_split(splits, prompts_per_dataset, batch):
    prompts = splits["profiling"][:len(DATASETS) * prompts_per_dataset]
    return {"profiling": prompts * math.ceil(batch / len(prompts)), "warmup": splits["warmup"]}


def boundary_evidence(root, k, boundary):
    evidence = dict(boundary)
    for key in ("fits", "fails"):
        rows = boundary[key]
        if rows is None:
            continue
        raw = [json.loads((root / f"b1/k{k}-rows{rows}-r{repeat}.profile.json").read_text())
               for repeat in range(REPETITIONS)]
        ratio = statistics.median(row["ratio"] for row in raw)
        if (ratio < 1) != (key == "fits"):
            raise RuntimeError(f"Recorded B=1, K={k} endpoint contradicts its repeated measurements")
        evidence[f"{key}_ratio"] = ratio
    met_target = TARGET_RATIO < evidence.get("fits_ratio", 0) < 1
    if boundary["target_met"] != met_target:
        raise RuntimeError(f"Recorded B=1, K={k} stopping rule contradicts its measurements")
    return evidence


def record_references(previous, output, full, snapshots, hashes, manifest, timeout):
    references = {}
    for k in (2, 3, 4):
        path = previous / f"b1/k{k}-boundary.json"
        references[k] = boundary_evidence(previous, k, json.loads(path.read_text()))
    k1_root = output / "reference-k1"
    k1_root.mkdir(exist_ok=True)
    result = profile_batch(k1_root, 1, full, snapshots, hashes["profiling"], timeout,
                           manifest["cap"], manifest["max_rows"], lookaheads=(1,))
    references[1] = boundary_evidence(k1_root, 1, result["boundaries"][1])
    write_json(output / "references.json", references)
    return references


def validate_counts(output, full, references, snapshots, manifest, timeout):
    checkpoints = {}
    chosen = FULL_PROMPTS_PER_DATASET
    for count in (2, 1):
        samples = reduced_split(full, count, 1)
        actual_snapshots, hashes = pinned_snapshots(samples)
        if actual_snapshots != snapshots:
            raise RuntimeError("Model snapshots changed during prompt validation")
        trial_root = output / f"validation-{count}-per-dataset"
        trial_root.mkdir(exist_ok=True)
        policy = {"prompts_per_dataset": count, "prompt_token_sha256": hashes["profiling"],
                  "raw_prompt_sha256": fingerprint(samples["profiling"])}
        policy_path = trial_root / "prompts.json"
        if policy_path.exists() and json.loads(policy_path.read_text()) != policy:
            raise RuntimeError(f"Different profiling prompts already exist in {trial_root}")
        write_json(policy_path, policy)
        result = profile_batch(trial_root, 1, samples, snapshots, hashes["profiling"], timeout,
                               manifest["cap"], manifest["max_rows"], lookaheads=REFERENCE_DEPTHS)
        checks = {}
        for k in REFERENCE_DEPTHS:
            base = references[k]
            small = boundary_evidence(trial_root, k, result["boundaries"][k])
            checks[k] = {"reference": base, "reduced": small,
                         "same_rows": base["fits"] is not None and small["fits"] == base["fits"]}
        match = all(cell["same_rows"] for cell in checks.values())
        checkpoints[count] = {"matches": match, "lookaheads": checks}
        if match:
            chosen = count
        write_json(output / "prompt-count-validation.json",
                   {"complete": not match or count == 1,
                    "selected_per_dataset": chosen, "validation": checkpoints})
        print(f"{count} prompts per dataset: all row counts match={match}; "
              f"selected prompts per dataset={chosen}", flush=True)
        if not match:
            break
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "bench/results/theorem12-profiling-short-split")
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()

    import torch

    require_five_gpus(torch)
    previous = args.reference.resolve()
    manifest = json.loads((previous / "manifest.json").read_text())
    full_inputs = prompt_splits(Path(os.environ["SSD_DATASET_DIR"]), pilot=False)
    full = reduced_split(full_inputs, FULL_PROMPTS_PER_DATASET, 1)
    snapshots, hashes = pinned_snapshots(full)
    devices = [str(torch.cuda.get_device_properties(i).uuid) for i in range(5)]
    if (manifest["snapshot_paths"] != snapshots or manifest["token_hashes"] != hashes
            or manifest["gpus"] != devices or manifest["early_stop_ratio"] != TARGET_RATIO
            or manifest["confirmation_repetitions"] != REPETITIONS or manifest["output_tokens_per_prompt"] != 256):
        raise RuntimeError("The reference workload, model snapshots, devices, or timing rule differ")
    if any(os.environ.get(key) != value for key, value in manifest["runtime"].items()):
        raise RuntimeError("The runtime environment differs from the reference")
    for name, old_hash in manifest["sources"].items():
        if name != "bench/profile_draft_budget.py" and fingerprint((ROOT / name).read_text()) != old_hash:
            raise RuntimeError(f"The benchmark worker changed since the reference: {name}")

    args.output.mkdir(parents=True, exist_ok=True)
    run_manifest = {"reference_directory": str(previous), "reference_manifest_sha256": fingerprint(manifest),
                    "reference_lookaheads": list(REFERENCE_DEPTHS), "gpu_uuids": devices,
                    "sources": {str(path.relative_to(ROOT)): fingerprint(path.read_text()) for path in
                                (Path(__file__).resolve(), ROOT / "bench/profile_draft_budget.py")}}
    path = args.output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != run_manifest:
        raise RuntimeError("Existing continuation has a different reference or profiling implementation")
    write_json(path, run_manifest)
    references = record_references(previous, args.output, full, snapshots, hashes, manifest, args.timeout)
    selected = validate_counts(args.output, full, references, snapshots, manifest, args.timeout)

    subsequent = args.output / "continued-sweep"
    subsequent.mkdir(exist_ok=True)
    policy = {}
    for batch in BATCHES:
        samples = reduced_split(full, selected, batch)
        _, token_hashes = pinned_snapshots(samples)
        lookaheads = tuple(k for k in LOOKAHEADS if batch != 1 or k not in (2, 3, 4))
        policy[batch] = {"unique_prompts": selected * len(DATASETS), "requests": len(samples["profiling"]),
                         "lookaheads": lookaheads, "prompt_token_sha256": token_hashes["profiling"]}
    write_json(subsequent / "prompt-policy.json", policy)

    summary = {}
    for batch in BATCHES:
        setup = policy[batch]
        samples = reduced_split(full, selected, batch)
        result = profile_batch(subsequent, batch, samples, snapshots, setup["prompt_token_sha256"],
                               args.timeout, manifest["cap"], manifest["max_rows"], lookaheads=setup["lookaheads"])
        boundaries = result["boundaries"]
        if batch == 1:
            boundaries.update({k: {**references[k], "prompts_per_dataset": FULL_PROMPTS_PER_DATASET}
                               for k in (2, 3, 4)})
        summary[batch] = {"boundaries": boundaries, "continuation_prompt_policy": setup}
    write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
