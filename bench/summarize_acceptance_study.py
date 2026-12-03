"""Write throughput, cache, correctness, and per-step acceptance tables."""

import argparse
import json
from pathlib import Path


ARM_ORDER = ("uniform", "geometric", "specsched_flash", "global_auction_flash")
CELLS = ((1, 1), (1, 2), (1, 3), (1, 4), (2, 3), (4, 3), (8, 3), (16, 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        "# 128-prompt global fairness and fan-out acceptance study",
        "",
        "Each cell uses 128 held-out prompts and 256 output tokens per prompt. "
        "Hit rate is cached proposal lookups divided by eligible lookups. "
        "Accepted draft tokens exclude the target recovery token.",
        "",
        "| Batch | K | Arm | Fan-out vector | Throughput (tok/s) | Cache hit rate | Batch stall rate | Mean accepted draft tokens / verifier round | Per-step accepted fraction (1-based) |",
        "| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for batch, k in CELLS:
        arms = [arm for arm in ARM_ORDER
                if (args.results_dir / f"evaluation-b{batch}-k{k}-r0-{arm}.json").exists()]
        for arm in arms:
            path = args.results_dir / f"evaluation-b{batch}-k{k}-r0-{arm}.json"
            result = json.loads(path.read_text())
            vector = ",".join(map(str, result["job"]["fan_out"]))
            step_means = result["accepted_draft_step_mean_per_round"]
            steps = ", ".join(f"{index + 1}: {value:.3f}" for index, value in enumerate(step_means))
            rows.append(
                f"| {batch} | {k} | {arm} | {vector} | {result['throughput']:.2f} | "
                f"{result['cache_hit_rate']:.4f} | {result['cache_stall_rate']:.4f} | "
                f"{result['average_accepted_draft_tokens_per_verifier_round']:.3f} | {steps} |"
            )
    rows.extend(("", "## Conditional acceptance by draft position", "",
                 "The rate at position j is conditional on the verifier having accepted every prior draft token; "
                 "the trials column counts rounds that reached that position.", "",
                 "| Batch | K | Arm | Position | Accepted / reached | Conditional rate |", "| ---: | ---: | --- | ---: | ---: | ---: |"))
    for batch, k in CELLS:
        arms = [arm for arm in ARM_ORDER
                if (args.results_dir / f"evaluation-b{batch}-k{k}-r0-{arm}.json").exists()]
        for arm in arms:
            result = json.loads((args.results_dir / f"evaluation-b{batch}-k{k}-r0-{arm}.json").read_text())
            for index, (count, trials, rate) in enumerate(zip(
                    result["accepted_draft_step_counts"], result["accepted_draft_step_trials"],
                    result["accepted_draft_step_conditional_rate"])):
                rows.append(f"| {batch} | {k} | {arm} | {index + 1} | {count} / {trials} | {rate:.4f} |")
    rows.extend(("", "## Exact output comparison", "",
                 "Timed outputs are compared token-for-token against uniform fanout within each B/K cell.", "",
                 "| Batch | K | SpecSched exact | SpecSched mismatches (prompts / tokens) | Auction exact | Auction mismatches (prompts / tokens) |",
                 "| ---: | ---: | :---: | ---: | ---: | :---: |"))
    for batch, k in CELLS:
        result = json.loads((args.results_dir / f"correctness-b{batch}-k{k}.json").read_text())
        sched = result["arms"]["specsched_flash"]
        auction = result["arms"]["global_auction_flash"]
        rows.append(
            f"| {batch} | {k} | {'yes' if sched['matches_uniform_exactly'] else 'no'} | "
            f"{sched['mismatched_prompts']} prompts / {sched['mismatched_output_tokens']} tokens | "
            f"{'yes' if auction['matches_uniform_exactly'] else 'no'} | "
            f"{auction['mismatched_prompts']} prompts / {auction['mismatched_output_tokens']} tokens |"
        )
    geometric_rows = []
    for batch, k in CELLS:
        path = args.results_dir / f"evaluation-b{batch}-k{k}-r0-geometric.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        exact = result.get("correctness_vs_uniform_rerun") or result.get("correctness_vs_uniform")
        if exact:
            geometric_rows.append(
                f"| {batch} | {k} | {'yes' if exact['matches_exactly'] else 'no'} | "
                f"{exact['mismatched_prompts']} | {exact['mismatched_output_tokens']} |"
            )
    if geometric_rows:
        rows.extend(("", "## Geometric output comparison", "",
                     "Geometric timed outputs are compared token-for-token with uniform in the same B/K cell. "
                     "For B=1/K=4, the comparison uses the separately rerun uniform output; other rows use "
                     "their original uniform cell.", "",
                     "| Batch | K | Exact match | Mismatched prompts | Mismatched output tokens |",
                     "| ---: | ---: | :---: | ---: | ---: |", *geometric_rows))
    rerun_path = args.results_dir / "geometric-notebook-cell-reruns.json"
    if rerun_path.exists():
        rerun = json.loads(rerun_path.read_text())["uniform_b1_k4"]
        previous = rerun["comparison_to_previous_uniform"]
        geometric = rerun["comparison_to_geometric"]
        rows.extend(("", "## B=1/K=4 uniform rerun", "",
                     f"Uniform and geometric both use fan-out `{rerun['fan_out']}` in this cell, so matching "
                     "allocation profiles are expected. The uniform rerun measured "
                     f"{rerun['new_throughput']:.2f} output tokens/s with cache hit rate "
                     f"{rerun['new_cache_hit_rate']:.4f}. Its output is "
                     f"{'identical to' if geometric['matches_exactly'] else 'different from'} the existing "
                     f"geometric result ({geometric['mismatched_prompts']} mismatched prompts, "
                     f"{geometric['mismatched_output_tokens']} mismatched tokens). Compared with the prior "
                     f"uniform result, it differs on {previous['mismatched_prompts']} prompts and "
                     f"{previous['mismatched_output_tokens']} output tokens. This is recorded as a separate "
                     "repetition and does not replace the original same-run correctness comparison."))
    rows.extend(("", "## Branch allocation charts", "",
                 "The companion notebook has one executable bar-chart cell per B/K cell. Its panels show mean "
                 "branches assigned at each drafter depth k, the most common per-request allocation vectors "
                 "across k, and total branches allocated across active requests per round. The profile panels "
                 "show the top 20 pooled values plus Other; exact per-round vectors remain in the JSON results."))
    target = args.results_dir / "results.md"
    target.write_text("\n".join(rows) + "\n")
    print(target)


if __name__ == "__main__":
    main()
