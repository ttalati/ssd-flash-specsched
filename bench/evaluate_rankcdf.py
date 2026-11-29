"""Resume the rank-CDF experiment after fitting and the three-arm pilot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
from subprocess import TimeoutExpired
import time

from run_rankcdf import job_for
from run_theorem12 import ROOT, execute, pinned_snapshots, prompt_splits, write_json
from theorem12_greedy import first_divergences, verified_tie


WEIGHTS = (0.25, 0.5, 0.75, 1.0)


def read(path):
    return json.loads(path.read_text())


def retry_worker(operation, *args):
    try:
        return operation(*args)
    except (RuntimeError, TimeoutExpired) as error:
        if isinstance(error, RuntimeError) and not str(error).startswith("Benchmark failed ("):
            raise
        print(f"Retrying complete attempt after {error}", flush=True)
        time.sleep(15)
        return operation(*args)


def check_block(attempt, jobs, results, comparisons, timeout):
    gates, paired, targets = {}, {}, {}
    for base, alt in comparisons:
        baseline, candidate = results[base], results[alt]
        for field in ("prompt_token_hash", "tokens", "branch_rows"):
            if baseline[field] != candidate[field]:
                raise RuntimeError(f"{field} mismatch in {attempt}")
        name = f"{jobs[alt]['arm']}-vs-{jobs[base]['arm']}"
        if baseline["output_token_hash"] == candidate["output_token_hash"]:
            gates[name] = {"status": "exact", "divergences": 0}
            continue
        witnesses = first_divergences(baseline["output_tokens"], candidate["output_tokens"])
        if not witnesses:
            raise RuntimeError(f"Output hash differs without a token difference in {attempt}")
        paired[name] = (base, alt, witnesses)
        for index in (base, alt):
            targets.setdefault(index, {}).update({
                f"{name}:{prompt}": {**witness, "prompt_index": int(prompt)}
                for prompt, witness in witnesses.items()
            })

    traces = {}
    for index, witnesses in targets.items():
        job = jobs[index]
        name = job["arm"]
        print(f"{attempt.name}: replaying {name} for {len(witnesses)} greedy witnesses", flush=True)
        replay = execute(attempt / f"{name}-greedy-replay", {**job, "witnesses": witnesses}, timeout)
        if any(replay[key] != results[index][key] for key in ("output_token_hash", "prompt_token_hash")):
            raise RuntimeError(f"Greedy output was not reproduced by {name} in {attempt}")
        traces[index] = replay["greedy_trace"]

    failures = []
    for name, (base, alt, witnesses) in paired.items():
        evidence = {}
        for prompt, witness in witnesses.items():
            key = f"{name}:{prompt}"
            left, right = traces[base].get(key), traces[alt].get(key)
            passed = left is not None and right is not None and verified_tie(witness, left, right)
            evidence[prompt] = {**witness, jobs[base]["arm"]: left, jobs[alt]["arm"]: right,
                                "verified_tie": passed}
        gate_dir = attempt / name
        gate_dir.mkdir()
        write_json(gate_dir / "greedy-adjudication.json", evidence)
        if any(not row["verified_tie"] for row in evidence.values()):
            failures.append(name)
        gates[name] = {"status": "failed_ties" if name in failures else "verified_ties",
                       "divergences": len(witnesses),
                       "failed_witnesses": sum(not row["verified_tie"] for row in evidence.values())}
    return gates


def run_block(directory, jobs, order, comparisons, timeout):
    directory.mkdir(exist_ok=True, parents=True)
    complete = directory / "complete.json"
    if complete.exists():
        return read(complete)

    number = len(list(directory.glob("attempt-*"))) + 1
    attempt = directory / f"attempt-{number:03}"
    attempt.mkdir()
    write_json(attempt / "order.json", [jobs[index]["arm"] for index in order])
    results = {}
    for index in order:
        job = jobs[index]
        print(f"{directory.relative_to(directory.parents[1])} attempt {number}: {job['arm']}", flush=True)
        results[index] = execute(attempt / job["arm"], job, timeout)
    gates = check_block(attempt, jobs, results, comparisons, timeout)
    rows = {jobs[index]["arm"]: {key: value for key, value in row.items() if key != "output_tokens"}
            for index, row in results.items()}
    block = {"runs": rows, "order": [jobs[index]["arm"] for index in order], "gates": gates,
             "correctness_failures": [name for name, gate in gates.items()
                                       if gate["status"] == "failed_ties"],
             "attempt": attempt.name}
    write_json(complete, block)
    return block


def calibrate(directory, job, cdf, timeout, zero_control=None):
    import torch

    directory.mkdir(exist_ok=True, parents=True)
    report = directory / "calibration.json"
    if report.exists():
        return read(report)
    attempt = directory / f"attempt-{len(list(directory.glob('attempt-*'))) + 1:03}"
    attempt.mkdir()
    counts_path = attempt / "counts.pt"
    job["rankcdf"] = {"counts": str(counts_path), "log_width": job["f_max"], "calibration": True}
    if zero_control is not None:
        job["rankcdf"].update(zero_control, weight=0.0)
    print(f"Calibrate {directory.name}", flush=True)
    execute(attempt / "diagnostic", job, timeout)
    blob = torch.load(counts_path, map_location="cpu", weights_only=True)
    counts = blob["stratum_counts"]
    if not blob["final"] or not 0 < blob["valid_outcomes"] == counts.sum().item():
        raise RuntimeError(f"Incomplete calibration outcomes in {attempt}")
    if not torch.equal(counts.reshape(8, 2, -1).sum(dim=1), blob["counts"]):
        raise RuntimeError(f"Calibration strata do not reconcile in {attempt}")

    strata = []
    for index, ranks in enumerate(counts):
        total = int(ranks.sum().item())
        record = {"entropy_bin": index // 2, "all_accepted": bool(index % 2), "n": total}
        if total:
            observed = ranks[:-1].cumsum(dim=0) / total
            live = blob["live_cdf_sum"][index] / total
            table = cdf[index // 2, :len(observed)]
            estimates = {str(weight): (1 - weight) * live + weight * table
                         for weight in (0.0, *WEIGHTS)}
            record.update(observed=observed.tolist(), missed=int(ranks[-1].item()),
                          estimates={key: value.tolist() for key, value in estimates.items()},
                          mean_absolute_error={key: (value - observed).abs().mean().item()
                                               for key, value in estimates.items()})
        strata.append(record)
    result = {"n": blob["valid_outcomes"], "entropy_edges": blob["edges"].tolist(),
              "strata": strata, "attempt": attempt.name}
    if zero_control is not None:
        if blob["zero_checked_rows"] < result["n"] or blob["zero_mismatched_rows"] != 0:
            raise RuntimeError(f"Weight-zero candidate gains differ from production in {attempt}")
        result["zero_control"] = {"checked_rows": blob["zero_checked_rows"],
                                  "mismatched_rows": blob["zero_mismatched_rows"]}
    write_json(report, result)
    return result


def cell_name(cell):
    return f"b{cell['batch']:02}-k{cell['k']}-rows{cell['rows']}"


def finish_pilot(root, cell, splits, snapshots, table, reps, timeout):
    arms = (("production", {}), ("loaded-zero", {**table, "weight": 0.0}),
            ("blend-half", {**table, "weight": 0.5}))
    orders = ((0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1), (1, 0, 2))
    pairs = []
    for rep in range(reps):
        directory = root / f"pilot-{rep + 1:02}"
        path = directory / "contrasts.json"
        if path.exists():
            pairs.append(read(path))
            continue
        jobs = [job_for(**cell, phase="evaluation", arm=arm, options=options,
                        splits=splits, snapshots=snapshots, seed=rep) for arm, options in arms]
        comparisons = ((0, 1), (0, 2), (1, 2))
        block = retry_worker(run_block, directory, jobs, orders[rep % len(orders)], comparisons, timeout)
        contrasts = {}
        for base, alt in comparisons:
            base_name, alt_name = arms[base][0], arms[alt][0]
            baseline, candidate = block["runs"][base_name], block["runs"][alt_name]
            name = f"{alt_name}-vs-{base_name}"
            contrasts[name] = {
                "throughput_ratio": candidate["throughput"] / baseline["throughput"],
                "throughput_delta": candidate["throughput"] - baseline["throughput"],
                "hit_rate_delta_pp": 100 * (candidate["cache_hit_rate"] - baseline["cache_hit_rate"]),
                "correctness": block["gates"][name],
            }
        write_json(path, contrasts)
        pairs.append(contrasts)
    write_json(root / "pilot-summary.json", {key: {
        metric: statistics.mean(pair[key][metric] for pair in pairs)
        for metric in ("throughput_ratio", "throughput_delta", "hit_rate_delta_pp")
    } for key in pairs[0]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()
    if args.reps < 5:
        parser.error("at least five paired repetitions are required")
    root = args.output.resolve()
    manifest = read(root / "manifest.json")
    table = read(root / "table.json")
    if hashlib.sha256(Path(table["table"]).read_bytes()).hexdigest() != table["sha256"]:
        raise RuntimeError("The fitted table checksum has changed")

    prompts = prompt_splits(Path(os.environ["SSD_DATASET_DIR"]), pilot=False)
    splits = {"fit": prompts["evaluation"][:128], "evaluation": prompts["evaluation"][128:],
              "warmup": prompts["warmup"]}
    snapshots, hashes = pinned_snapshots(splits)
    if snapshots != manifest["snapshots"] or hashes != manifest["prompt_token_hashes"]:
        raise RuntimeError("Grid evaluation models or prompts differ from the fit and pilot")
    import torch

    cdf_blob = torch.load(table["table"], map_location="cpu", weights_only=True)
    cdf = cdf_blob["table"]
    increments = torch.diff(cdf, dim=-1, prepend=torch.zeros_like(cdf[..., :1]))
    cdf = torch.cummin(increments.clamp(min=0), dim=-1).values.cumsum(dim=-1)
    cells = manifest["evaluation_cells"]
    pilot_cell = manifest["pilot_cell"]
    finish_pilot(root, pilot_cell, splits, snapshots, table, args.reps, args.timeout)
    calibration = {}
    for cell in cells:
        name = cell_name(cell)
        job = job_for(**cell, phase="rankcdf-diagnostic", arm="diagnostic", options={},
                      splits=splits, snapshots=snapshots, seed=0)
        zero_control = table if cell == pilot_cell else None
        calibration[name] = retry_worker(calibrate, root / "calibration" / name, job, cdf,
                                         args.timeout, zero_control)

    sources = ("bench/evaluate_rankcdf.py", "bench/run_theorem12.py",
               "bench/theorem12_greedy.py", "ssd/engine/spec_sched.py")
    write_json(root / "grid-manifest.json", {
        "cells": cells, "weights": list(WEIGHTS), "repetitions": args.reps, "table": table,
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in sources},
    })
    arms = [("production", {})] + [
        (f"blend-{weight:.2f}", {**table, "weight": weight}) for weight in WEIGHTS]
    blocks = {cell_name(cell): [] for cell in cells}
    for rep in range(args.reps):
        for cell in cells:
            name = cell_name(cell)
            jobs = [job_for(**cell, phase="evaluation", arm=arm, options=options, splits=splits,
                            snapshots=snapshots, seed=rep) for arm, options in arms]
            order = [(offset + rep) % len(arms) for offset in (0, 1, 4, 2, 3)]
            block = retry_worker(run_block, root / "grid" / name / f"rep-{rep + 1:02}", jobs, order,
                                 [(0, index) for index in range(1, len(arms))], args.timeout)
            blocks[name].append(block)
    write_json(root / "grid-summary.json", {"blocks": blocks, "calibration": calibration})
    print(f"Completed all rank-CDF grid arms in {root}", flush=True)


if __name__ == "__main__":
    main()
