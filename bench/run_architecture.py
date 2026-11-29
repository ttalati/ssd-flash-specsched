"""Run matched greedy SpecSched architecture experiment blocks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from run_rankcdf import job_for
from run_theorem12 import ROOT, execute, pinned_snapshots, prompt_splits, write_json
from theorem12_greedy import first_divergences, verified_tie


CELLS = ((1, 4, 6), (2, 3, 16), (4, 3, 12), (8, 3, 8), (16, 3, 4))
LOWER_PRESSURE = ((1, 3, 6), (2, 3, 8), (4, 3, 6), (8, 3, 4), (16, 2, 3))
ARMS = {
    "production": {},
    "token-only": {"token_only": True},
    "depth-025": {"depth_boost": 0.25},
    "depth-050": {"depth_boost": 0.50},
    "depth-100": {"depth_boost": 1.00},
    "fused": {"candidate_scoring": "fused"},
    "compact": {"candidate_scoring": "compact"},
    "measured-value": {},
}



def check_greedy_block(results, jobs, block, timeout=1800):
    """Verify candidate outputs using one production replay per prompt block."""
    production = results["production"]
    witnesses_by_arm = {}
    baseline_witnesses = {}
    gates = {}
    for name, candidate in results.items():
        if name == "production":
            continue
        for key in ("prompt_token_hash", "tokens", "branch_rows"):
            if candidate[key] != production[key]:
                raise RuntimeError(f"{block.name}: {key} changed in {name}")
        if candidate["output_token_hash"] == production["output_token_hash"]:
            gates[name] = {"status": "exact", "divergences": 0}
            continue
        witnesses = {
            f"{name}:{index}": {**witness, "prompt_index": int(index)}
            for index, witness in first_divergences(production["output_tokens"], candidate["output_tokens"]).items()
        }
        witnesses_by_arm[name] = witnesses
        baseline_witnesses.update(witnesses)

    if not baseline_witnesses:
        return gates
    baseline = execute(block / "production-greedy-replay",
                       {**jobs["production"], "witnesses": baseline_witnesses}, timeout)
    baseline_stable = all(baseline[key] == production[key] for key in ("output_token_hash", "prompt_token_hash"))
    for name, witnesses in witnesses_by_arm.items():
        gate_dir = block / f"{name}-gate"
        gate_dir.mkdir()
        if not baseline_stable:
            gates[name] = {"status": "nonreproducible", "replay": "production", "divergences": len(witnesses)}
            continue
        replay = execute(gate_dir / f"{name}-greedy-replay", {**jobs[name], "witnesses": witnesses}, timeout)
        if any(replay[key] != results[name][key] for key in ("output_token_hash", "prompt_token_hash")):
            gates[name] = {"status": "nonreproducible", "replay": name, "divergences": len(witnesses)}
            continue
        evidence = {}
        for key, witness in witnesses.items():
            left, right = baseline["greedy_trace"].get(key), replay["greedy_trace"].get(key)
            passed = left is not None and right is not None and verified_tie(witness, left, right)
            evidence[key] = {**witness, "production": left, name: right, "verified_tie": passed}
        write_json(gate_dir / "greedy-adjudication.json", evidence)
        failures = sum(not row["verified_tie"] for row in evidence.values())
        gates[name] = {"status": "failed_ties" if failures else "verified_ties",
                       "divergences": len(witnesses), "unexplained": failures}
    return gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[cell[0] for cell in CELLS])
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS)[1:], default=["token-only", "depth-025", "depth-050", "depth-100"])
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--prompts", type=int, default=16)
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument("--lower-pressure", action="store_true")
    parser.add_argument("--value-weights", type=Path,
                        help="Frozen per-cell weights from the measured cache-hit probes")
    parser.add_argument("--glue-reuse", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--split", choices=("profiling", "evaluation"), default="profiling")
    parser.add_argument("--interaction-with", choices=("depth-025", "depth-050", "depth-100", "measured-value"))
    parser.add_argument("--interaction-system", choices=("token-only", "fused", "compact"),
                        default="token-only")
    parser.add_argument("--minimum-gain-pct", type=float,
                        help="Prespecified practical throughput threshold for held-out analysis")
    parser.add_argument("--primary-batch", type=int, choices=[cell[0] for cell in CELLS])
    parser.add_argument("--baseline-only", action="store_true",
                        help="Run production without comparison arms for timeline profiling")
    parser.add_argument("--trace-only", action="store_true",
                        help="Capture diagnostic inputs and feedback without reporting throughput")
    parser.add_argument("--audit-token-only", action="store_true",
                        help="Capture proposal and allocation traces for production and token-only")
    parser.add_argument("--reuse-production-traces", type=Path,
                        help="Reuse matched production captures and only rerun token-only")
    args = parser.parse_args()
    cell_table = LOWER_PRESSURE if args.lower_pressure else CELLS
    cells = [cell for cell in cell_table if cell[0] in args.batches]
    if args.baseline_only:
        args.arms = []
    if len(cells) != len(set(args.batches)) or min(args.reps, args.prompts, args.output_len) < 1:
        parser.error("Choose supported batch sizes and positive repetition, prompt, and output counts")
    if args.split == "evaluation" and (
        args.reps < 2 or args.primary_batch not in args.batches
        or args.minimum_gain_pct is None or not 0 < args.minimum_gain_pct < float("inf")
        or args.baseline_only or args.trace_only or args.audit_token_only
    ):
        parser.error("Held-out timing requires repeated blocks, a primary cell, and a finite positive threshold")
    source = prompt_splits(Path(os.environ["SSD_DATASET_DIR"]), pilot=False)
    selected = source[args.split][:args.reps * args.prompts]
    if len(selected) != args.reps * args.prompts or args.prompts < max(args.batches):
        parser.error("Use disjoint prompt blocks with at least one full batch each")
    snapshots, hashes = pinned_snapshots({"warmup": source["warmup"], args.split: selected})
    arms = {"production": {}, **{name: ARMS[name] for name in args.arms}}
    if args.reuse_production_traces:
        if not args.audit_token_only:
            parser.error("Reusing production traces requires --audit-token-only")
        prior = json.loads((args.reuse_production_traces / "manifest.json").read_text())
        if (prior["snapshots"] != snapshots or prior["prompt_hashes"] != hashes
            or prior["prompts_per_rep"] != args.prompts or prior["output_len"] != args.output_len
            or prior["cells"] != [list(cell) for cell in cells]):
            parser.error("The production source used a different workload or runtime shape")
    value_weights = {}
    if "measured-value" in arms:
        if args.value_weights is None:
            parser.error("Measured-value scoring requires frozen weights")
        document = json.loads(args.value_weights.read_text())
        value_weights = {
            f"b{batch:02}-k{k}-rows{rows}": document.get("weights", {}).get(f"b{batch:02}-k{k}-rows{rows}")
            for batch, k, rows in cells
        }
        for batch, k, rows in cells:
            weights = value_weights[f"b{batch:02}-k{k}-rows{rows}"]
            if not isinstance(weights, list) or len(weights) != k + 1 or any(
                not isinstance(weight, (int, float)) or not 0 < weight < float("inf") for weight in weights
            ):
                parser.error(f"Invalid or missing measured weights for B={batch}, K={k}, rows={rows}")
    if args.interaction_with is not None:
        if args.interaction_system not in arms or args.interaction_with not in arms:
            parser.error("Interaction requires both single-change arms")
        arms["combined"] = {**arms[args.interaction_system], **arms[args.interaction_with]}
    args.output.mkdir(parents=True, exist_ok=False)
    sources = [*sorted((ROOT / "ssd").rglob("*.py")),
               ROOT / "bench/run_theorem12.py", ROOT / "bench/run_rankcdf.py", Path(__file__).resolve()]
    write_json(args.output / "manifest.json", {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sources},
        "cells": cells, "arms": arms, "split": args.split,
        "lower_pressure": args.lower_pressure, "primary_batch": args.primary_batch,
        "glue_reuse": args.glue_reuse, "hit_value_weights": value_weights,
        "minimum_gain_pct": args.minimum_gain_pct, "interaction_with": args.interaction_with,
        "interaction_system": args.interaction_system if args.interaction_with else None,
        "snapshots": snapshots, "prompt_hashes": hashes, "reps": args.reps,
        "reused_production": str(args.reuse_production_traces) if args.reuse_production_traces else None,
        "prompts_per_rep": args.prompts, "output_len": args.output_len,
        "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })
    if args.trace_only or args.audit_token_only:
        if args.reps != 1:
            parser.error("Trace mode takes one pass per cell")
        for batch, k, rows in cells:
            splits = {"warmup": source["warmup"],
                      "evaluation": selected[:args.prompts]}
            trace_arms = ("production",)
            if args.audit_token_only:
                trace_arms = ("token-only",) if args.reuse_production_traces else ("production", "token-only")
            for arm in trace_arms:
                label = f"b{batch:02}-k{k}-rows{rows}"
                stem = (args.output / (f"{label}-{arm}" if args.audit_token_only else label)).resolve()
                job = job_for(batch, k, rows, "architecture-trace", arm, {}, splits, snapshots, 0)
                job.update(output_len=args.output_len, architecture_trace=f"{stem}.pt", **ARMS[arm])
                print(f"{stem.name}: capturing allocator inputs and verifier feedback", flush=True)
                execute(stem, job, timeout=1800)
        return
    contrasts = []
    for batch, k, rows in cells:
        for rep in range(args.reps):
            first = rep * args.prompts
            splits = {"warmup": source["warmup"],
                      "evaluation": selected[first:first + args.prompts]}
            names = list(arms)
            order = names if rep % 2 == 0 else list(reversed(names))
            jobs = {}
            results = {}
            block = args.output / f"b{batch:02}-k{k}-rows{rows}-r{rep + 1:02}"
            block.mkdir()
            for name in order:
                print(f"{block.name}: {name}", flush=True)
                jobs[name] = job_for(batch, k, rows, "evaluation", name, {}, splits, snapshots, rep)
                jobs[name].update(output_len=args.output_len, **arms[name])
                if name == "measured-value" or (name == "combined" and args.interaction_with == "measured-value"):
                    jobs[name]["hit_weights"] = value_weights[f"b{batch:02}-k{k}-rows{rows}"]
                if args.glue_reuse != "auto":
                    jobs[name]["glue_reuse"] = args.glue_reuse == "on"
                results[name] = execute(block / name, jobs[name], timeout=1800)
            baseline = results["production"]
            gates = check_greedy_block(results, jobs, block)
            for name in names[1:]:
                candidate = results[name]
                contrast = {
                    "block": block.name, "arm": name, "greedy_gate": gates[name],
                    "throughput_change_pct": 100 * (candidate["throughput"] / baseline["throughput"] - 1),
                    "hit_change_pp": 100 * (candidate["cache_hit_rate"] - baseline["cache_hit_rate"]),
                    "target_wait_change_ms": candidate["target_wait_for_draft_host_ms"] - baseline["target_wait_for_draft_host_ms"],
                    "bytes_per_response": {
                        side: result["response_bytes"] / result["response_count"]
                        for side, result in (("baseline", baseline), ("candidate", candidate))
                    },
                }
                contrasts.append(contrast)
                write_json(args.output / "contrasts.json", contrasts)


if __name__ == "__main__":
    main()
