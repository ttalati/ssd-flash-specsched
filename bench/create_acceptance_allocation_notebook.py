"""Create a notebook with allocation charts for every measured B/K cell."""

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "bench/results/global_fairness_acceptance_128_20261202"
ARM_ORDER = ("uniform", "geometric", "specsched_flash", "global_auction_flash")
CELLS = ((1, 1), (1, 2), (1, 3), (1, 4), (2, 3), (4, 3), (8, 3), (16, 2))
ARM_COLORS = {"uniform": "#4C78A8", "geometric": "#B279A2",
              "specsched_flash": "#F58518", "global_auction_flash": "#54A24B"}


def md(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source, svg):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [{"data": {"image/svg+xml": svg.splitlines(True),
                                   "text/plain": ["<SVG branch allocation charts>"]},
                         "metadata": {}, "output_type": "display_data"}],
            "source": source.splitlines(True)}


def summarize_result(result):
    allocation = result["branch_accounting"]["branch_allocation_distribution"]
    vectors_by_round = allocation["allocation_vectors_by_outcome_per_round"]
    vector_counts = Counter()
    request_total_profiles = Counter()
    step_totals = []
    for round_vectors in vectors_by_round:
        request_total_profiles[",".join(map(str, sorted(map(sum, round_vectors), reverse=True)))] += 1
        for vector in round_vectors:
            vector_counts[",".join(map(str, vector))] += 1
            if len(step_totals) < len(vector):
                step_totals.extend([0] * (len(vector) - len(step_totals)))
            for step, value in enumerate(vector):
                step_totals[step] += value
    total_branches = sum(step_totals)
    step_pcts = [100.0 * value / total_branches if total_branches else 0.0 for value in step_totals]
    return vector_counts, request_total_profiles, step_pcts


def chart_svg(batch, k, arms, vectors_by_arm, request_totals_by_arm, step_pcts):
    width, left, right = 1120, 260, 72
    row_height, top_profile_count = 23, 20
    vector_pooled = Counter()
    totals_pooled = Counter()
    for counts in vectors_by_arm.values():
        vector_pooled.update(counts)
    for counts in request_totals_by_arm.values():
        totals_pooled.update(counts)
    vector_labels = [label for label, _ in vector_pooled.most_common(top_profile_count)]
    vector_remainder = set(vector_pooled) - set(vector_labels)
    if vector_remainder:
        vector_labels.append("Other vectors")
        vectors_by_arm = {
            arm: Counter({label: counts.get(label, 0) for label in vector_labels[:-1]})
            | Counter({"Other vectors": sum(count for label, count in counts.items() if label in vector_remainder)})
            for arm, counts in vectors_by_arm.items()
        }
    total_labels = [label for label, _ in totals_pooled.most_common(top_profile_count)]
    total_remainder = set(totals_pooled) - set(total_labels)
    if total_remainder:
        total_labels.append("Other profiles")
        request_totals_by_arm = {
            arm: Counter({label: counts.get(label, 0) for label in total_labels[:-1]})
            | Counter({"Other profiles": sum(count for label, count in counts.items() if label in total_remainder)})
            for arm, counts in request_totals_by_arm.items()
        }
    vector_top, totals_top = 400, 400 + 72 + row_height * len(vector_labels)
    height = totals_top + 72 + row_height * len(total_labels)
    step_count = max(map(len, step_pcts.values()))
    step_max = max((value for values in step_pcts.values() for value in values), default=1) or 1
    plot_top, plot_height = 82, 245
    plot_width = width - left - right
    group_width = plot_width / step_count
    bar_width = min(42, group_width * .72 / len(arms))
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<style>text{font-family:Arial,sans-serif;fill:#222}.small{font-size:12px}.label{font-size:12px}.title{font-size:18px;font-weight:bold}</style>',
           f'<text x="{left}" y="28" class="title">Batch {batch}, K={k}: branch allocation by drafter depth</text>',
           f'<text x="{left}" y="52" class="small">Upper: percentage of branch rows allocated at each k (within each approach)</text>']
    for step in range(step_count):
        center = left + (step + .5) * group_width
        svg.append(f'<text x="{center:.2f}" y="{plot_top+plot_height+20}" text-anchor="middle" class="label">k={step}</text>')
        for arm_i, arm in enumerate(arms):
            value = step_pcts[arm][step] if step < len(step_pcts[arm]) else 0
            height_px = value / step_max * plot_height
            x = center + (arm_i - (len(arms)-1)/2) * bar_width - bar_width/2
            y = plot_top + plot_height - height_px
            svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width-2:.2f}" height="{height_px:.2f}" fill="{ARM_COLORS[arm]}"/>')
            svg.append(f'<text x="{x+bar_width/2:.2f}" y="{y-3:.2f}" text-anchor="middle" class="small">{value:.1f}%</text>')

    bar_height = max(2, (row_height - 2) // len(arms))
    def histogram(title, subtitle, labels, counts_by_arm, y_top):
        svg.extend((f'<text x="{left}" y="{y_top-35}" class="title">{escape(title)}</text>',
                    f'<text x="{left}" y="{y_top-15}" class="small">{escape(subtitle)}</text>'))
        max_count = max((count for counts in counts_by_arm.values() for count in counts.values()), default=1)
        scale = (width - left - right) / max_count
        for index, label in enumerate(labels):
            y = y_top + index * row_height
            svg.append(f'<text x="{left-10}" y="{y+12}" text-anchor="end" class="label">{escape(label)}</text>')
            for arm_i, arm in enumerate(arms):
                count = counts_by_arm[arm].get(label, 0)
                bar_y, bar_px = y + arm_i * bar_height, count * scale
                svg.append(f'<rect x="{left}" y="{bar_y}" width="{bar_px:.2f}" height="{bar_height-1}" fill="{ARM_COLORS[arm]}"/>')
                if count:
                    svg.append(f'<text x="{left+bar_px+4:.2f}" y="{bar_y+bar_height-2}" class="small">{count}</text>')
    histogram("Observed per-request branch vectors by k", "Top 20 vectors; each vector lists rows allocated at k=0..K", vector_labels, vectors_by_arm, vector_top)
    histogram("Total branch rows across requests", "Top 20 sorted per-round profiles; each tuple lists branches per active request", total_labels, request_totals_by_arm, totals_top)
    for arm_i, arm in enumerate(arms):
        lx = left + arm_i * 190
        svg.extend((f'<rect x="{lx}" y="{height-17}" width="12" height="12" fill="{ARM_COLORS[arm]}"/>',
                    f'<text x="{lx+18}" y="{height-6}" class="small">{escape(arm)}</text>'))
    svg.append("</svg>")
    return "\n".join(svg)


parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
RESULTS = parser.parse_args().results_dir.resolve()

cells = [md(
    "# Observed branch allocation profiles\n\n"
    "Each B/K cell has one executable chart cell. The upper chart shows the percentage of branch rows allocated at each "
    "drafter depth k (within each approach); the middle chart shows the observed per-request allocation vectors across k; the lower "
    "chart shows total branch rows distributed across requests in each round. The profile charts show the top "
    "20 pooled values plus Other for readability. "
    "Exact per-round, per-request, per-depth vectors and all profile counts remain in the result JSON files. "
    "At B=1/K=4, uniform and geometric both use [2,1,1,1,1], so matching allocation profiles are expected. "
    "See results.md for output-token comparisons and the separately rerun uniform result.\n"
)]

for batch, k in CELLS:
    vectors_by_arm, request_totals_by_arm, step_pcts = {}, {}, {}
    arms = [arm for arm in ARM_ORDER
            if (RESULTS / f"evaluation-b{batch}-k{k}-r0-{arm}.json").exists()]
    if not arms:
        raise FileNotFoundError(f"No results found for B={batch}, K={k}")
    for arm in arms:
        result = json.loads((RESULTS / f"evaluation-b{batch}-k{k}-r0-{arm}.json").read_text())
        vectors_by_arm[arm], request_totals_by_arm[arm], step_pcts[arm] = summarize_result(result)
    svg = chart_svg(batch, k, arms, vectors_by_arm, request_totals_by_arm, step_pcts)
    source = f'''import json
from pathlib import Path
from collections import Counter
from IPython.display import SVG, display

root = Path("bench/results/global_fairness_acceptance_128_20261202")
if not root.exists():
    root = Path(".")
batch, k = {batch}, {k}
arms = {arms!r}
vectors_by_arm, request_totals_by_arm, step_pcts = {{}}, {{}}, {{}}
for arm in arms:
    result = json.loads((root / f"evaluation-b{{batch}}-k{{k}}-r0-{{arm}}.json").read_text())
    vectors_by_round = result["branch_accounting"]["branch_allocation_distribution"]["allocation_vectors_by_outcome_per_round"]
    vector_counts, total_profiles, step_totals = Counter(), Counter(), []
    for round_vectors in vectors_by_round:
        total_profiles[",".join(map(str, sorted(map(sum, round_vectors), reverse=True)))] += 1
        for vector in round_vectors:
            vector_counts[",".join(map(str, vector))] += 1
            while len(step_totals) < len(vector):
                step_totals.append(0)
            for index, value in enumerate(vector):
                step_totals[index] += value
    total_branches = sum(step_totals)
    vectors_by_arm[arm] = vector_counts
    request_totals_by_arm[arm] = total_profiles
    step_pcts[arm] = [100.0 * value / total_branches if total_branches else 0.0 for value in step_totals]
display(SVG({svg!r}))
'''
    arms_label = ", ".join(arms)
    cell_note = ""
    if batch == 1 and k == 4 and "uniform" in arms and "geometric" in arms:
        cell_note = "\nUniform and geometric both use fan-out `[2,1,1,1,1]` here, so identical branch allocation profiles are expected."
    cells.extend((md(f"## Batch size {batch}, K={k} — {arms_label}{cell_note}\n"), {
        "cell_type": "code", "execution_count": None,
        "metadata": {}, "outputs": [{
            "data": {"image/svg+xml": svg.splitlines(True), "text/plain": ["<SVG branch allocation charts>"]},
            "metadata": {}, "output_type": "display_data",
        }], "source": source.splitlines(True),
    }))

notebook = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3"}},
    "nbformat": 4, "nbformat_minor": 5,
}
RESULTS.mkdir(parents=True, exist_ok=True)
target = RESULTS / "branch_allocation_profiles.ipynb"
target.write_text(json.dumps(notebook, indent=1) + "\n")
print(target)
