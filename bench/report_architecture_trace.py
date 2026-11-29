"""Score depth weights against matched, realized verifier outcomes."""
import argparse
import json
from pathlib import Path

import torch


def summarize(rounds, weight):
    by_depth = {}
    moved = 0
    changed = 0
    observed = 0
    for row in rounds:
        baseline = row["counts"]
        batch, outcomes, width = row["gains"].shape
        budget = int(baseline[0].sum())
        multiplier = 1 + weight * torch.arange(outcomes) / (outcomes - 1)
        scores = row["gains"] * (row["stop_probs"] * multiplier).unsqueeze(-1)
        positions = scores.reshape(batch, -1).topk(budget, dim=-1).indices // width
        new_counts = torch.zeros_like(baseline).scatter_add_(1, positions, torch.ones_like(positions))
        for i, feedback in enumerate(row["verified"]):
            if feedback is None:
                continue
            observed += 1
            change = int((baseline[i] - new_counts[i]).abs().sum()) // 2
            moved += change
            changed += bool(change)
            stop, recovery = feedback
            ids = row["candidate_ids"][i, stop]
            old_hit = bool((ids[:baseline[i, stop]] == recovery).any())
            new_hit = bool((ids[:new_counts[i, stop]] == recovery).any())
            stratum = by_depth.setdefault(stop, {"observed": 0, "added_hits": 0, "lost_hits": 0,
                                                "baseline_hits": 0, "weighted_hits": 0})
            stratum["observed"] += 1
            stratum["added_hits"] += new_hit and not old_hit
            stratum["lost_hits"] += old_hit and not new_hit
            stratum["baseline_hits"] += old_hit
            stratum["weighted_hits"] += new_hit
    if not observed:
        raise ValueError("No verifier outcomes were joined to a recorded allocation")
    return {"matched_request_rounds": observed, "changed_allocations": changed,
            "moved_rows": moved, "by_depth": by_depth}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--export-logits", type=Path)
    args = parser.parse_args()
    if args.export_logits:
        args.export_logits.mkdir(parents=True, exist_ok=True)
    report = {}
    for path in args.traces:
        rounds = torch.load(path, map_location="cpu", weights_only=True)
        report[path.stem] = {weight: summarize(rounds, weight) for weight in (0, 0.25, 0.5, 1)}
        if args.export_logits:
            # Each captured round retains its original batch shape.
            for index, row in enumerate(rounds):
                if "logits" in row:
                    torch.save(row["logits"], args.export_logits / f"{path.stem}-r{index:02}.pt")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
