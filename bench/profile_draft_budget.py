"""Find fitting integer draft budgets near the verifier's timing limit."""

import argparse
import json
import os
from pathlib import Path
from shutil import copy2
import statistics
import subprocess

from run_theorem12 import (
    BATCHES, DATASETS, ROOT, backup_for, execute, fingerprint, pinned_snapshots,
    prompt_splits, require_five_gpus, write_json,
)

LOOKAHEADS = (2, 3, 4, 5, 6)
REPETITIONS = 3
TARGET_RATIO = 0.99


def balanced_counts(k, budget, cap):
    base, extra = divmod(budget, k + 1)
    if base < 1 or (cap is not None and budget > cap * (k + 1)):
        raise ValueError(f"Invalid budget {budget} at K={k}")
    return [base + 1] * extra + [base] * (k + 1 - extra)


def boundary(probe, minimum, maximum, initial, target_met=lambda _: False):
    """Search until the fit target is met or adjacent endpoints are found."""
    lo = minimum - 1
    if maximum is None:
        hi = initial
        while probe(hi):
            if target_met(hi):
                return hi, None
            lo, hi = hi, 2 * hi
        initial = (lo + hi) // 2
    else:
        hi = maximum + 1
    candidate = initial
    while hi - lo > 1:
        if probe(candidate):
            if target_met(candidate):
                return candidate, None
            lo = candidate
        else:
            hi = candidate
        candidate = (lo + hi) // 2
    return lo if lo >= minimum else None, hi if maximum is None or hi <= maximum else None


def profile_batch(directory, batch, splits, snapshots, prompt_hash, timeout, cap, max_rows,
                  lookaheads=LOOKAHEADS):
    records = {}
    batch_dir = directory / f"b{batch}"
    batch_dir.mkdir(exist_ok=True)

    def timings(k, rows, repetitions=1):
        estimates = []
        counts = balanced_counts(k, rows, cap)
        for rep in range(repetitions):
            stem = batch_dir / f"k{k}-rows{rows}-r{rep}"
            complete = stem.with_suffix(".profile.json")
            if complete.exists():
                estimate = json.loads(complete.read_text())
            else:
                job = {"phase": "profiling", "arm": "specsched", "batch": batch,
                       "temperature": 0.0, "repetition": rep, "k": k, "width": max(counts),
                       "fan_out": counts, "f_max": cap, "backup": backup_for(batch), "snapshots": snapshots,
                       "output_len": 256, "seed": 71291 + rep,
                       "prompts": splits["profiling"], "warmup": splits["warmup"]}
                result = execute(stem, job, timeout)
                if result["prompt_token_hash"] != prompt_hash or result["branch_rows"] != rows:
                    raise RuntimeError(f"Profiling workload or exact row budget differs for {stem}")
                draft, verifier = (result["draft_overlap_median_ms"], result["target_verify_median_ms"])
                estimate = {"draft_ms": draft, "verifier_ms": verifier, "ratio": draft / verifier}
                write_json(complete, estimate)
            estimates.append(estimate)
        representative = sorted(estimates, key=lambda row: row["ratio"])[len(estimates) // 2]
        result = {**representative, "measurements": estimates}
        records[k, rows] = result
        print(f"B={batch} K={k} MQ={rows} ratio={result['ratio']:.4f} n={repetitions}", flush=True)
        return result

    def fits(k, rows):
        existing = records.get((k, rows))
        if existing is None:
            existing = timings(k, rows)
            if abs(existing["ratio"] - 1) <= 0.02:
                existing = timings(k, rows, REPETITIONS)
        return existing["ratio"] < 1

    def target_met(k, rows):
        timing = records[k, rows]
        return len(timing["measurements"]) == REPETITIONS and TARGET_RATIO < timing["ratio"] < 1

    brackets = {}
    for k in lookaheads:
        minimum = k + 1
        limits = [value for value in (None if cap is None else cap * minimum, max_rows) if value is not None]
        maximum = min(limits) if limits else None
        initial = {1: 128, 2: 25}.get(k, 3 * minimum) if batch == 1 else (4 if k == 2 else 3) * minimum
        if maximum is not None:
            initial = min(initial, maximum)
        # Resume at a confirmed target when a preceding sweep already measured it.
        for saved in sorted(batch_dir.glob(f"k{k}-rows*-r{REPETITIONS - 1}.profile.json")):
            rows = int(saved.name.split("-")[1].removeprefix("rows"))
            timings(k, rows, REPETITIONS)
        saved_target = max((rows for (depth, rows) in records if depth == k and target_met(k, rows)), default=None)
        while True:
            if saved_target is not None:
                fit, fail = saved_target, None
                break
            initial = max((rows for (depth, rows), evidence in records.items()
                           if depth == k and evidence["ratio"] < 1), default=initial)
            fit, fail = boundary(lambda rows: fits(k, rows), minimum, maximum, initial,
                                 lambda rows: target_met(k, rows))
            for rows in (fit, fail):
                if rows is not None and len(records[k, rows]["measurements"]) < REPETITIONS:
                    timings(k, rows, REPETITIONS)
            if fit is not None and target_met(k, fit):
                break
            higher_fit = any(rows > (fit or 0) and evidence["ratio"] < 1
                             for (depth, rows), evidence in records.items() if depth == k)
            if not higher_fit and (fit is None or fits(k, fit)) and (fail is None or not fits(k, fail)):
                break
        met = fit is not None and target_met(k, fit)
        brackets[k] = {"fits": fit, "fails": fail, "target_met": met}
        write_json(batch_dir / f"k{k}-boundary.json", brackets[k])
        print(f"B={batch} K={k} finished: fitting rows={fit}, next failing rows={fail}, target met={met}", flush=True)
    eligible = [(k, v["fits"]) for k, v in brackets.items() if v["fits"] is not None]
    winner = max(eligible, key=lambda pair: (pair[1], -pair[0]), default=None)
    result = {
        "boundaries": brackets,
        "selected": None if winner is None else {"k": winner[0], "rows": winner[1]},
        "measurements": {f"k{k}-rows{rows}": data for (k, rows), data in sorted(records.items())},
    }
    write_json(directory / f"b{batch}.json", result)
    return result


def reuse_completed_probes(previous, output, manifest):
    """Reuse complete, comparable probes when expanding the lookahead grid."""
    old = json.loads((previous / "manifest.json").read_text())

    def comparable(value):
        # Documentation-only commits can change HEAD without changing a probe.
        common = {key: item for key, item in value.items()
                  if key not in ("commit", "lookaheads", "sources", "early_stop_ratio")}
        common["sources"] = {key: item for key, item in value["sources"].items()
                             if key != "bench/profile_draft_budget.py"}
        common.setdefault("prompts_per_dataset", 16)
        common.setdefault("batch_prompt_policy", {
            str(batch): {"requests": 16 * len(DATASETS), "sha256": value["token_hashes"]["profiling"]}
            for batch in value["batches"]})
        return common

    if comparable(old) != comparable(manifest) or not set(old["lookaheads"]) <= set(manifest["lookaheads"]):
        raise ValueError("Previous probes used a different workload, runtime, or benchmark implementation")
    for profile in sorted(previous.glob("b*/k*-rows*-r*.profile.json")):
        stem = profile.with_name(profile.name.removesuffix(".profile.json"))
        target = output / stem.relative_to(previous)
        if target.with_suffix(".profile.json").exists():
            continue
        target.parent.mkdir(exist_ok=True)
        # The profile marker is written after the required worker checks. Copy
        # it last so an interrupted import cannot look like a successful probe.
        for suffix in (".job.json", ".result.json", ".log", ".profile.json"):
            copy2(stem.with_suffix(suffix), target.with_suffix(suffix))
    write_json(output / "imported-probes.json", {"directory": str(previous), "commit": old["commit"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f-max", "--cap", dest="cap", type=int, help="Optional branch cap per outcome")
    parser.add_argument("--max-rows", type=int, help="Optional upper limit on the total rows searched per request")
    parser.add_argument("--prompts-per-dataset", type=int, choices=range(1, 17), default=6,
                        metavar="N", help="Number of prompts per dataset from the profiling split (default: 6)")
    parser.add_argument("--batches", type=int, nargs="+", choices=BATCHES, default=BATCHES,
                        help="Batch sizes to profile")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reuse-from", type=Path, help="Import compatible completed probes from an earlier sweep")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-case timeout in seconds")
    args = parser.parse_args()
    if args.cap is not None and args.cap < 1:
        parser.error("--f-max must be positive")
    if args.max_rows is not None and args.max_rows < max(LOOKAHEADS) + 1:
        parser.error(f"--max-rows must be at least {max(LOOKAHEADS) + 1}")
    if args.output is None:
        suffix = "uncapped" if args.cap is None else f"cap{args.cap}"
        args.output = ROOT / (f"bench/results/theorem12-budget-refinement-k2-6-{suffix}-target99"
                              f"-p{args.prompts_per_dataset * len(DATASETS)}")

    import torch

    require_five_gpus(torch)
    inputs = prompt_splits(Path(os.environ["SSD_DATASET_DIR"]), pilot=False)
    prompts = inputs["profiling"][:len(DATASETS) * args.prompts_per_dataset]
    splits = {"profiling": prompts, "warmup": inputs["warmup"]}
    snapshots, hashes = pinned_snapshots(splits)
    batches = tuple(dict.fromkeys(args.batches))
    batch_splits, batch_tokens = {}, {}
    for batch in batches:
        copies = (batch + len(prompts) - 1) // len(prompts)
        batch_splits[batch] = {**splits, "profiling": prompts * copies}
        batch_tokens[batch] = (hashes["profiling"] if copies == 1 else
                               pinned_snapshots(batch_splits[batch])[1]["profiling"])
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"batches": list(batches), "lookaheads": list(LOOKAHEADS), "cap": args.cap, "max_rows": args.max_rows,
                "backup": {str(b): backup_for(b) for b in batches},
                "prompts_per_dataset": args.prompts_per_dataset,
                "batch_prompt_policy": {str(b): {"requests": len(batch_splits[b]["profiling"]),
                                                 "sha256": batch_tokens[b]} for b in batches},
                "full_batch_ratio_cutoff": 1, "confirmation_repetitions": REPETITIONS,
                "early_stop_ratio": TARGET_RATIO,
                "output_tokens_per_prompt": 256, "snapshot_paths": snapshots, "token_hashes": hashes,
                "raw_prompt_hashes": {key: fingerprint(splits[key]) for key in hashes},
                "gpus": [str(torch.cuda.get_device_properties(i).uuid) for i in range(5)],
                "runtime": {key: os.environ.get(key) for key in
                            ("SSD_CUDA_ARCH", "NCCL_NET_PLUGIN", "NCCL_IB_DISABLE", "NCCL_NET")},
                "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "sources": {str(path.relative_to(ROOT)): fingerprint(path.read_text()) for path in
                            [Path(__file__).resolve(), ROOT / "bench/run_theorem12.py",
                             *sorted((ROOT / "ssd").rglob("*.py"))]}}
    path = args.output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError("Existing profiling manifest differs from current source or environment")
    write_json(path, manifest)
    if args.reuse_from is not None:
        reuse_completed_probes(args.reuse_from.resolve(), args.output.resolve(), manifest)
    results = {}
    for b in batches:
        completed = args.output / f"b{b}.json"
        results[b] = json.loads(completed.read_text()) if completed.exists() else profile_batch(
            args.output, b, batch_splits[b], snapshots, batch_tokens[b], args.timeout, args.cap, args.max_rows)
    write_json(args.output / "summary.json", results)


if __name__ == "__main__":
    main()
