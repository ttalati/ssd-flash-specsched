"""Validate completed rank-CDF artifacts and write the results report."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import random
from statistics import mean, median

from evaluate_rankcdf import WEIGHTS, cell_name, read


METRICS = ("throughput_pct", "throughput_delta", "hit_rate_delta_pp")
CORRECTNESS = {"exact", "verified_ties", "failed_ties"}


def interval(values):
    rng = random.Random(20261127)
    samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(10000))
    return samples[249], samples[9749]


def deltas(baseline, candidate):
    return {
        "throughput_pct": 100 * (candidate["throughput"] / baseline["throughput"] - 1),
        "throughput_delta": candidate["throughput"] - baseline["throughput"],
        "hit_rate_delta_pp": 100 * (candidate["cache_hit_rate"] - baseline["cache_hit_rate"]),
    }


def show(values):
    lo, hi = interval(values)
    return f"{mean(values):+.2f} [{lo:+.2f}, {hi:+.2f}]"


def format_row(label, rows, paired, gates):
    rates = [row["throughput"] for row in rows]
    rate = mean(row["cache_hit_rate"] for row in rows) * 100
    effects = [show([pair[key] for pair in paired]) for key in METRICS] if paired else ["—"] * 3
    speedup = f"{1 + mean(pair['throughput_pct'] for pair in paired) / 100:.4f}×" if paired else "—"
    passes = sum(gate["status"] in {"exact", "verified_ties"} for gate in gates)
    correctness = f"{passes}/{len(gates)}" if gates else "—"
    return (f"| {label} | {len(rows)} | {mean(rates):.2f} | {median(rates):.2f} | "
            f"{rate:.2f}% | {speedup} | " + " | ".join(effects) + f" | {correctness} |")


def check_run(row, cell, manifest, arm, table):
    job = row["job"]
    if (job["batch"], job["k"], row["branch_rows"], job["f_max"]) != (
            cell["batch"], cell["k"], cell["rows"], cell["rows"]):
        raise ValueError("Recorded run has the wrong configuration")
    if row["prompt_token_hash"] != manifest["prompt_token_hashes"]["evaluation"] or row["tokens"] != 384 * 256:
        raise ValueError("Recorded run has the wrong measured workload")
    options = job["rankcdf"]
    if arm == "production":
        if options:
            raise ValueError("Production run used table options")
    else:
        weight = {"loaded-zero": 0.0, "blend-half": 0.5}.get(arm)
        if weight is None:
            weight = float(arm.removeprefix("blend-"))
        if (options["sha256"], options["weight"]) != (table["sha256"], weight):
            raise ValueError(f"{arm} used the wrong table or blend weight")
    if not 0 <= row["cache_hits"] <= row["eligible_request_rounds"] or row["eligible_request_rounds"] <= 0:
        raise ValueError("Recorded run has invalid cache-hit accounting")
    if (not math.isclose(row["cache_hit_rate"], row["cache_hits"] / row["eligible_request_rounds"])
            or not math.isclose(row["throughput"], row["tokens"] / row["wall_seconds"])):
        raise ValueError("Recorded run rates do not reconcile")


def repetition_rows(name, blocks, arms):
    lines = []
    for number, block in enumerate(blocks, 1):
        for arm in arms:
            row = block["runs"][arm]
            lines.append(f"| {name} | {number} | {arm} | {row['throughput']:.2f} | "
                         f"{row['cache_hits']:,}/{row['eligible_request_rounds']:,} | "
                         f"{100 * row['cache_hit_rate']:.2f}% | {row['output_token_hash'][:12]} |")
    return lines


def candidate_width(blocks, arm="production"):
    fan_out = blocks[0]["runs"][arm]["job"]["fan_out"]
    return max(fan_out)


def pilot_blocks(root, repetitions, cell, manifest, table):
    arms = ("production", "loaded-zero", "blend-half")
    blocks = []
    for rep in range(1, repetitions + 1):
        directory = root / f"pilot-{rep:02}"
        contrasts = read(directory / "contrasts.json")
        if (directory / "complete.json").exists():
            block = read(directory / "complete.json")
        else:
            block = {"runs": {arm: read(directory / f"{arm}.result.json") for arm in arms}}
        block["gates"] = {name: value["correctness"] for name, value in contrasts.items()}
        for arm in arms:
            check_run(block["runs"][arm], cell, manifest, arm, table)
        blocks.append(block)
    return blocks, arms


def unused_attempts(root):
    paths = []
    for completed in (
        *root.glob("grid/*/rep-*/complete.json"),
        *root.glob("calibration/*/calibration.json"),
        *root.glob("pilot-*/complete.json"),
    ):
        accepted = read(completed)["attempt"]
        paths.extend(str(path.relative_to(root)) for path in sorted(completed.parent.glob("attempt-*"))
                     if path.name != accepted)
        if completed.parent.name.startswith("pilot-") and any(completed.parent.glob("*.job.json")):
            paths.append(str(completed.parent.relative_to(root)) + " (original direct attempt)")
    return paths


def plot_results(output, figures, panels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures.mkdir(parents=True, exist_ok=True)
    links = []
    for metric, label, stem, scale in (
        ("throughput", "End-to-end tokens/s", "rankcdf-throughput", 1),
        ("cache_hit_rate", "Cache-hit rate (%)", "rankcdf-hit-rate", 100),
    ):
        figure, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
        for axis, (name, blocks, points) in zip(axes.flat, panels):
            averages = {arm: scale * mean(block["runs"][arm][metric] for block in blocks)
                        for arm in ("production", *(arm for _, arm in points))}
            axis.axhline(averages["production"], color="#526481", linestyle="--", label="Production")
            axis.plot([weight for weight, _ in points], [averages[arm] for _, arm in points],
                      marker="o", color="#006f5c", label="Table loaded")
            axis.set(title=name, xlim=(-0.05, 1.05), xlabel="Table weight", ylabel=label,
                     xticks=(0, .25, .5, .75, 1))
            axis.grid(axis="y", alpha=.22)
        for axis in list(axes.flat)[len(panels):]:
            axis.set_visible(False)
        axes.flat[0].legend(loc="best", fontsize="small")
        path = figures / f"{stem}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        links.extend((f"![{label}]({os.path.relpath(path, output.parent)})", ""))
    return links


def write_report(root, output, figures=None):
    manifest = read(root / "manifest.json")
    sweep = read(root / "grid-manifest.json")
    summary = read(root / "grid-summary.json")
    fit = read(root / "table.json")
    if hashlib.sha256(Path(fit["table"]).read_bytes()).hexdigest() != fit["sha256"]:
        raise ValueError("Frozen table checksum does not match")
    reps = sweep["repetitions"]
    cells = manifest["evaluation_cells"]
    pilot_cell = manifest["pilot_cell"]
    names = {cell_name(cell) for cell in cells}
    if (reps < 5 or cells != sweep["cells"] or set(summary["blocks"]) != names
            or set(summary["calibration"]) != names | {cell_name(pilot_cell)}
            or tuple(sweep["weights"]) != WEIGHTS or sweep["table"] != fit):
        raise ValueError("The completed summary does not cover the planned experiment")
    zero_check = summary["calibration"][cell_name(pilot_cell)]["zero_control"]
    if zero_check["checked_rows"] <= 0 or zero_check["mismatched_rows"] != 0:
        raise ValueError("The loaded-zero branch-equivalence diagnostic did not pass")
    grid_arms = ["production", *(f"blend-{weight:.2f}" for weight in WEIGHTS)]
    pilots, pilot_arms = pilot_blocks(root, reps, pilot_cell, manifest, fit)
    pilot_width = candidate_width(pilots)
    panels = [(f"Pilot, B={pilot_cell['batch']} K={pilot_cell['k']}, "
               f"{pilot_cell['rows']} rows, width {pilot_width}",
               pilots, [(0.0, "loaded-zero"), (0.5, "blend-half")])]
    header = ("| Arm | Runs | Mean tok/s | Median tok/s | Mean hit | Speedup | "
              "Δ throughput % [95% CI] | Δ tok/s [95% CI] | Δ hit pp [95% CI] | Correctness passes / reps |")
    separator = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [
        "# Rank-CDF blend sweep results", "", "## Setup", "",
        "Performance deltas are diagnostic where the greedy correctness gate failed; only arms "
        "whose gate passes should be treated as correctness-preserving results.", "",
        f"Optimized runtime base `{manifest['runtime_base']}`. Qwen3-32B TP4 and Qwen3-0.6B "
        "ran on GPUs 3–7 with Flash-SSD, intra-sequence allocation, the raw-confidence prior, "
        "and greedy decoding. Each timed run generated 256 tokens for each of 384 held-out prompts. "
        "Batch size 1 used JIT backup. Larger batches used fast backup.", "",
        f"The frozen table used {fit['valid_outcomes']:,} valid outcomes from 128 separate prompts. "
        f"The B={pilot_cell['batch']}, K={pilot_cell['k']} fit and pilot used {pilot_cell['rows']} branch rows per request. "
        f"The logging width was {manifest['logging_width']}. Table SHA-256 `{fit['sha256']}`.", "",
        "The intervals resample paired run repetitions 10,000 times independently within each "
        "contrast. They describe timing repeatability on this workload and are exploratory across "
        "the multiple cells and weights. Cache hits count eligible request-rounds after the first cache opportunity.", "",
        "## Pilot", "",
        f"The loaded-zero diagnostic matched live allocation gains exactly on "
        f"{zero_check['checked_rows']:,} draft request-rounds. Candidate ordering and stopping "
        "probabilities use the same inputs in both paths.", "", header, separator,
    ]
    repetitions = repetition_rows("pilot", pilots, pilot_arms)
    rows = [block["runs"]["production"] for block in pilots]
    lines.append(format_row("Production", rows, [], []))
    for base, alt in (("production", "loaded-zero"), ("production", "blend-half"),
                      ("loaded-zero", "blend-half")):
        gate_key = f"{alt}-vs-{base}"
        gates = [block["gates"][gate_key] for block in pilots]
        if any(gate["status"] not in CORRECTNESS for gate in gates):
            raise ValueError(f"Unresolved greedy correctness for {gate_key}")
        values = [deltas(block["runs"][base], block["runs"][alt]) for block in pilots]
        lines.append(format_row(f"{alt} vs {base}", [block["runs"][alt] for block in pilots], values, gates))

    lines.extend(("", "## Budgeted evaluation", ""))
    comparisons = []
    best_by_cell = []
    for cell in cells:
        name = cell_name(cell)
        blocks = summary["blocks"][name]
        cell_comparisons = []
        if len(blocks) != reps:
            raise ValueError(f"Wrong number of paired repetitions for {name}")
        width = candidate_width(blocks)
        lines.extend((f"### B={cell['batch']}, K={cell['k']}, {cell['rows']} branch rows, "
                      f"candidate width {width}",
                      "", header, separator))
        panels.append((f"B={cell['batch']} K={cell['k']}, {cell['rows']} rows, width {width}", blocks,
                       list(zip(WEIGHTS, grid_arms[1:]))))
        for arm in grid_arms:
            paired, gates = [], []
            rows = [block["runs"][arm] for block in blocks]
            for rep, (block, row) in enumerate(zip(blocks, rows), 1):
                if set(block["runs"]) != set(grid_arms) or block != read(
                        root / "grid" / name / f"rep-{rep:02}" / "complete.json"):
                    raise ValueError(f"Incomplete or inconsistent paired block for {name}")
                check_run(row, cell, manifest, arm, fit)
                if arm != "production":
                    gate = block["gates"][f"{arm}-vs-production"]
                    if gate["status"] not in CORRECTNESS:
                        raise ValueError(f"Unresolved greedy correctness for {name} {arm}")
                    gates.append(gate)
                    paired.append(deltas(block["runs"]["production"], row))
            lines.append(format_row(arm, rows, paired, gates))
            if paired:
                throughput = [pair["throughput_pct"] for pair in paired]
                cell_comparisons.append((name, arm, mean(throughput), interval(throughput),
                                         mean(pair["hit_rate_delta_pp"] for pair in paired)))
        lines.append("")
        comparisons.extend(cell_comparisons)
        best_by_cell.append(max(cell_comparisons, key=lambda row: row[2]))
        repetitions.extend(repetition_rows(name, blocks, grid_arms))
    best = max(comparisons, key=lambda row: row[2])
    worst = min(comparisons, key=lambda row: row[2])
    supported = sum(row[3][0] > 0 for row in comparisons)
    failed_gates = [(name, rep, arm, gate) for name, blocks in summary["blocks"].items()
                    for rep, block in enumerate(blocks, 1) for arm, gate in block["gates"].items()
                    if gate["status"] == "failed_ties"]
    lines.extend(("## Correctness gate failures", "",
                  f"{len(failed_gates)} blend/repetition comparisons failed greedy tie adjudication. "
                  "They remain in the performance tables for diagnosis and do not support a "
                  "correctness-preserving speedup claim.", ""))
    if failed_gates:
        lines.extend(("| Cell | Repetition | Comparison | Failed witnesses |", "| --- | ---: | --- | ---: |"))
        lines.extend(f"| {name} | {rep} | {arm} | {gate.get('failed_witnesses', 'unknown')} |"
                     for name, rep, arm, gate in failed_gates)
        lines.append("")
    lines.extend(("## Observed throughput and coverage", "",
                  f"The largest mean throughput change was {best[2]:+.2f}% ({best[0]}, {best[1]}, "
                  f"{best[4]:+.2f} percentage points of cache hits). The smallest was {worst[2]:+.2f}% "
                  f"({worst[0]}, {worst[1]}). {supported} of {len(comparisons)} exploratory throughput "
                  "intervals lay entirely above zero.", "",
                  "The table gives the fastest observed table weight in each cell and its "
                  "change relative to production.", "",
                  "| Cell | Table arm | Δ throughput % [95% CI] | Δ hit pp |",
                  "| --- | --- | ---: | ---: |"))
    for name, arm, change, (low, high), hit in best_by_cell:
        lines.append(f"| {name} | {arm} | {change:+.2f} [{low:+.2f}, {high:+.2f}] | {hit:+.2f} |")
    lines.append("")
    if figures is not None:
        lines.extend(plot_results(output, figures, panels))
    lines.extend(("## Held-out calibration", "",
                  "Errors are mean absolute differences in percentage points, averaged over every "
                  "rank cutoff within each stratum. Earlier stops and all-accepted outcomes use "
                  "the same held-out verifier feedback across all weights.", "",
                  "| Cell | Entropy bin | Stop | Outcomes | Rank misses | Live | 0.25 | 0.50 | 0.75 | 1.00 |",
                  "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"))
    for name, result in summary["calibration"].items():
        if (result != read(root / "calibration" / name / "calibration.json")
                or len(result["strata"]) != 16 or result["n"] != sum(row["n"] for row in result["strata"])):
            raise ValueError(f"Invalid held-out strata for {name}")
        for row in result["strata"]:
            errors = row.get("mean_absolute_error")
            values = ([f"{100 * errors[str(weight)]:.2f}" for weight in (0.0, *WEIGHTS)]
                      if errors else ["—"] * 5)
            stop = "All accepted" if row["all_accepted"] else "Earlier"
            lines.append(f"| {name} | {row['entropy_bin']} | {stop} | {row['n']:,} | "
                         f"{row.get('missed', '—')} | " + " | ".join(values) + " |")
    lines.extend(("", "<details>", "<summary>All timed repetitions</summary>", "",
                  "| Cell | Rep | Arm | tok/s | Hits / eligible | Hit rate | Output hash prefix |",
                  "| --- | ---: | --- | ---: | ---: | ---: | --- |", *repetitions, "",
                  "</details>", "", "## Run completion", "",
                  f"All {len(repetitions)} timed runs completed and their required correctness "
                  "checks passed. The held-out calibration completed.", ""))
    discarded = unused_attempts(root)
    if discarded:
        lines.extend(("The archive retains these earlier attempts. The results exclude them.", "",
                      *(f"- `{path}`" for path in discarded), ""))
    else:
        lines.extend(("Each timed block and calibration has one recorded attempt.", ""))
    lines.extend(("## Artifacts", "",
                  f"The run directory is `{root.name}`. It contains the table and raw counts, "
                  "the source and workload manifests, full per-cutoff calibration, raw logs, "
                  "and any correctness replays or failed attempts.", ""))
    output.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--figures", type=Path)
    args = parser.parse_args()
    write_report(args.run, args.report, args.figures)
