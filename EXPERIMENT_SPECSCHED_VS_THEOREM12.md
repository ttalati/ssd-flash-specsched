# Experiment: SpecSched++ vs. Theorem 12 fan-out

## Question

At the same total number of cached draft branches, does SpecSched++'s online,
per-request placement improve cache-hit probability and end-to-end throughput
over the static geometric fan-out derived by Theorem 12? Separate the effect of
the allocation rule from kernel speed, total speculation budget, and benchmark
noise.

The comparison is between two ways to place a fixed budget:

- **Theorem 12:** a static geometric fan-out by depth, derived from the
  theorem's acceptance-rate/power-law model and fixed before evaluation.
- **SpecSched++ (`intra_seq`):** each round, rank branch slots using estimated
  stopping-position probabilities and candidate probabilities, then place the
  same per-request budget on the highest-value slots.

This tests the allocation policy. It does not test whether SpecSched chooses a
better total budget, since total budget is held fixed within each comparison.

## Primary configuration

Use the repository's full-stack, well-characterized setup:

| Control | Fixed setting |
|---|---|
| Target and draft | Qwen3-14B target, TP=2; Qwen3-0.6B draft |
| Hardware | Same 4×A100-SXM4-40GB machine and GPU placement for every arm |
| Engine | Same async SSD engine, same code revision, same CUDA/runtime stack |
| Batch size | B=8 |
| Workload | Existing 131k-token instrument: 512 prompts across HumanEval, Alpaca, C4, UltraFeedback; 256 generated tokens per prompt |
| Sampling | Run T=0 and T=0.7 as separate strata; same sampling settings within each pair |
| Backup | `fast` for both arms (the appropriate throughput comparison at B≥2) |
| Draft attention | Flash-SSD enabled in both arms; same Stage-1 dispatch and kernel settings |
| Other policy knobs | Same confidence prior (`rawc` for SpecSched), same max fan-out, bypass/fallback settings, and all other flags |

Record the exact model revisions, tokenizer, commit SHA, GPU mapping, command
line, and environment variables with every run. If the full 131k instrument is
too expensive for an initial pilot, use a smaller fixed prompt subset only to
debug the harness; do not mix pilot results into the confirmatory result.

## Budget and baseline construction

Use at least three budgets to test whether the result depends on the operating
point. The existing matrix identifies `K=4, F=3` as a strong throughput
operating point and includes `K=4, F=4` and `K=6, F=3` as useful adjacent
budgets. For each budget:

1. Define the per-request budget as the exact number of branch rows in the
   static tree: `(K+1) × F` for constant fan-out, or `sum(f_k)` for a
   depth-varying list. State explicitly whether the implementation counts
   shared/root rows; use the same convention for both arms.
2. Give SpecSched exactly that many allocated rows per request per round.
   Keep the same depth `K` and the same per-position cap `f_max`. Do not let
   `batch_global` move rows between requests in the primary experiment; that
   would add a second policy difference. Evaluate it separately if desired.
3. Derive the Theorem 12 geometric fan-out from the theorem's stated model and
   its acceptance-rate/power-law parameters. Fix the derivation procedure and
   parameter source before looking at evaluation results. Do not select the
   best geometric list from test-set throughput or hit rate.
4. If parameters must be estimated from data, use a disjoint calibration split
   (or a separate pilot workload). Report the estimator, fit procedure, and
   resulting integer fan-out list. Freeze that list for all evaluation prompts
   and batches. A historical constant-F control should be included as a
   reference, not substituted for Theorem 12.
5. Check the integer schedule sums to the same branch budget as SpecSched. If
   rounding makes an exact match impossible, adjust the final depth using a
   predeclared deterministic rule and report the resulting list.

The repo has previously documented candidate geometric lists such as
`[6,4,2,2,1]` for a K=4-budget comparison and `[8,5,3,2,1,1,1]` for K=6.
Treat these as historical configurations, not automatically as the canonical
Theorem 12 baseline: the original paper does not prescribe released-code
fan-out lists. Verify the theorem's parameterization and derive the primary
list using the frozen procedure above. If reproducing the historical result,
label it explicitly as such.

## Arms

For each `(temperature, budget)` cell, compare:

1. **Static Theorem 12 geometric** — `--flh <f1> <f2> ...`, allocator off.
2. **Dynamic SpecSched++** — `--dynamic-mode intra_seq`, geometric list off,
   with equal per-request total branch count.
3. **Static constant fan-out reference** — allocator off; same total budget.
4. **No-Flash-SSD control (optional factorial)** — repeat arms 1–3 with
   Flash-SSD disabled. This determines whether any policy difference depends
   on the new kernels. Keep these runs separate from the primary full-stack
   claim.

Do not compare SpecSched on Flash-SSD against a geometric baseline on the
vanilla mask path: that would confound allocation with attention-kernel speed.

## Procedure and repeatability

- Run at least 5 measured repetitions per cell after identical warmup. Use
  paired prompt order and alternate/randomize arm order within each repetition
  to reduce thermal, clock, and shared-machine drift.
- Keep prompt set, prompt order, output length, EOS handling, and seed policy
  identical within a pair. For T=0.7, use matched per-request random seeds
  where supported; if asynchronous scheduling prevents exact RNG alignment,
  state that limitation and rely on repeated paired runs.
- Do not change GPU clocks, process placement, cache state, or concurrent
  workloads between the paired arms. Fail and rerun a pair if either arm has
  an OOM, scheduler anomaly, incomplete prompt count, or non-finite metrics.
- Verify greedy output equivalence for the lossless paths using the existing
  byte-identity gate. For T>0, verify that both arms use the same exact
  speculative-sampling acceptance/residual path; compare distributional
  correctness using the project's existing audit/gates rather than requiring
  identical sampled text.
- Store raw logs and per-run metadata, not only aggregated means.

## Measurements

Report metrics separately; a higher hit rate alone is not proof of higher
serving throughput.

- End-to-end throughput (tokens/s) and wall-clock time.
- Cache-hit rate and accepted tokens per verification round.
- Draft-round GPU time, target verification GPU time, and end-to-end step time.
- Actual branch rows allocated per request/round and any padding or unused
  capacity.
- Allocator CPU/GPU time and synchronization overhead for SpecSched.
- Peak GPU memory and failed/incomplete runs.

For each paired cell, report mean, standard deviation, and a 95% confidence
interval for the paired difference and relative throughput change. Use a
paired bootstrap over prompts or paired run-level differences, and specify
which one is used. Show the individual repetitions or a distribution plot;
do not report only the best run.

## Analysis and interpretation

- **Primary outcome:** paired end-to-end tokens/s difference between
  SpecSched++ and Theorem 12 at each matched budget and temperature.
- **Mechanism outcomes:** hit rate and accepted tokens/round explain whether a
  policy changes useful coverage; draft and allocator timings explain the
  cost of obtaining it.
- Plot throughput versus exact branch budget, with separate curves for
  SpecSched, Theorem 12, and constant fan-out. Include hit rate as a second
  panel or encode it distinctly.
- Do not pool budgets and claim the allocator wins because it chose a better
  budget. First compare policies at each matched budget; then, separately,
  compare the best fixed budget for each policy as an operating-point result.
- Interpret a hit-rate gain without a throughput gain as a coverage benefit
  that did not pay for itself in this system. This is especially relevant
  because SpecSched's current objective maximizes hit probability, not
  expected accepted tokens or throughput.
- Limit conclusions to the evaluated model pair, hardware, batch sizes,
  temperatures, and workload. Add another target/draft scale or batch size
  before making a generality claim.

## Reproduction commands (starting point)

From `bench/`, adapt these to the frozen geometric list and budget under test:

```bash
# SpecSched++ (example: K=4, F=3 budget; full stack)
python -O bench.py --qwen --size 14 --gpus 3 --spec --async \
  --k 4 --f 3 --backup fast --flash-ssd --dynamic-mode intra_seq \
  --b 8 --numseqs 128 --output_len 256 --all

# Theorem 12 static geometric baseline (replace list with the prederived list)
python -O bench.py --qwen --size 14 --gpus 3 --spec --async \
  --k 4 --backup fast --flash-ssd --flh 6 4 2 2 1 \
  --b 8 --numseqs 128 --output_len 256 --all
```

Add the repository's temperature option for the T=0.7 stratum, and record its
exact spelling/value in the run manifest. Confirm the actual branch-row count
from runtime logs before accepting a run into the matched-budget analysis.

## Existing evidence to reconcile

The repository already reports a 12-cell budget matrix and a geometric-static
baseline sweep in `bench/RESULTS_QUICK.md`. Before presenting this as a new
experiment, reconcile those results against this protocol: in particular,
confirm identical branch-row accounting, frozen Theorem 12 parameter fitting,
the same evaluation instrument, repeated-run uncertainty, and kernel parity.
If those records do not contain the necessary details, rerun the missing cells
and describe earlier numbers as exploratory measurements.
