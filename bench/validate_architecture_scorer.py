"""Replay reference and fused allocation on captured draft logits."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssd.engine.spec_sched import SpecSchedAllocator


def compare(capture, budget, device):
    rows = torch.load(capture, map_location="cpu", weights_only=True)
    record = {"captured_rounds": 0, "request_rounds": 0, "different_counts": 0,
              "different_selected_sets": 0, "max_stop_probability_difference": 0.0,
              "max_hit_gain_difference": 0.0, "out_of_tolerance_gains": 0,
              "out_of_tolerance_stops": 0}
    for row in rows:
        if "logits" not in row:
            continue
        logits = row["logits"].to(device)
        tokens = row["tokens"].to(device)
        batch, outcomes, _ = logits.shape
        seq_ids = torch.arange(batch, device=device)
        width = row["gains"].shape[-1]
        outputs = []
        for mode in ("reference", "fused"):
            os.environ["SSD_CANDIDATE_SCORING"] = mode
            allocator = SpecSchedAllocator(batch, outcomes - 1, budget, device, f_max=width)
            gains, candidates, confidence = allocator.candidate_gains(logits, tokens)
            stops = allocator.stopping_distribution(allocator.calibrated_alpha(confidence, seq_ids))
            counts, _, selected = allocator.allocate(logits, tokens, None, seq_ids)
            if not torch.equal(candidates, selected) or not (counts.sum(-1) == budget).all():
                raise RuntimeError("Candidate or exact row accounting failed")
            if (candidates[:, :-1] == tokens[:, 1:, None]).any():
                raise RuntimeError("Masked proposed token appeared in the fork candidates")
            outputs.append((gains, stops, counts, candidates))
        ref, fused = outputs
        record["out_of_tolerance_gains"] += int((~torch.isclose(fused[0], ref[0], rtol=3e-5, atol=5e-6)).sum())
        record["out_of_tolerance_stops"] += int((~torch.isclose(fused[1], ref[1], rtol=3e-5, atol=5e-6)).sum())
        record["captured_rounds"] += 1
        record["request_rounds"] += batch
        record["different_counts"] += int((ref[2] != fused[2]).any(dim=-1).sum())
        record["max_hit_gain_difference"] = max(record["max_hit_gain_difference"], float((fused[0] - ref[0]).abs().max()))
        record["max_stop_probability_difference"] = max(
            record["max_stop_probability_difference"], float((fused[1] - ref[1]).abs().max()))
        for index in range(batch):
            left = [set(ref[3][index, k, :int(ref[2][index, k])].tolist()) for k in range(outcomes)]
            right = [set(fused[3][index, k, :int(fused[2][index, k])].tolist()) for k in range(outcomes)]
            record["different_selected_sets"] += left != right
    if not record["captured_rounds"]:
        raise ValueError(f"No logits were captured in {capture}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_directory", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.environ["SSD_ALLOC_PRIOR"] = "rawc"
    manifest = json.loads((args.trace_directory / "manifest.json").read_text())
    report = {}
    for batch, k, rows in manifest["cells"]:
        cell = f"b{batch:02}-k{k}-rows{rows}"
        report[cell] = compare(args.trace_directory / f"{cell}.pt", rows, torch.device(args.device))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
