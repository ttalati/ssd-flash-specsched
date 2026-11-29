# Rank-CDF blend sweep for SpecSched++

## Research question

Does blending the live draft candidate probabilities with an offline,
entropy-conditioned rank-CDF table improve SpecSched++ throughput or cache
hit rate? How sensitive is the result to the blend weight, batch size, and
lookahead K?

This is a staged experiment using valid budgets from the optimized draft-budget
sweep. The original B=2, K=3 experiment is complete. Expand the evaluation to
the largest lookahead K with a passing budget for each remaining batch size,
keeping the fitted table, workload, and blend-weight sweep fixed. Retain the
completed B=2 results in the combined report without rerunning that cell.

## Hypothesis

The table may improve estimates because it is fitted from observed target-token
ranks conditioned on draft entropy. Its information may also be redundant with
the live draft distribution, or the fit from one workload may transfer poorly
to other batch sizes and K values. The experiment should distinguish these
possibilities and identify whether any gain is robust across settings.

## Fixed setup

Keep the model pair, model snapshots, tokenizer, runtime, hardware placement,
Flash-SSD path, `intra_seq` scheduler, backup mode, prompt ordering, sampling
settings, and output length fixed across paired comparisons. Record the commit
and all relevant environment variables. Set `SSD_ALLOC_PRIOR=rawc` in every
arm. Use the project's established benchmark workload and correctness
procedure, with disjoint fit and held-out evaluation prompts. Use greedy
decoding, JIT backup at batch size 1, and fast backup at larger batch sizes,
and the budget sweep's Qwen3-32B verifier and Qwen3-0.6B draft model pair.

| Control | Setting |
| --- | --- |
| Logging sequences | 128 |
| Logging output length | 256 tokens |
| Logging batch size | 2 |
| Logging lookahead | K=3 |
| Evaluation batch sizes | 1, 2, 4, 8, 16 |
| Evaluation lookahead | Largest passing K per batch size |
| Candidate blend weights | 0.25, 0.5, 0.75, 1.0 |
| Primary baseline | Production live-probability path with `SSD_CDF_TABLE` unset |
| Pilot overhead control | Same table loaded with blend weight 0.0 |

The weights apply to `(1 - weight) * live + weight * table`. At 0.0 the
allocator uses live candidate probabilities while still computing entropy and
looking up the loaded table. At 1.0 it uses table probabilities for candidate
gains. Expose and log the effective weight through the benchmark runner before
running the sweep. The current constructor default is `cdf_blend=0.5`.

### Branch-row budget and candidate width

Use the fitting row count for each batch size and K from the completed
optimized draft-budget sweep summaries (`budget-opt-b1-p64` and
`budget-opt-b2-16-p24`). The [earlier budget report](budget_test.md#selected-draft-budgets)
describes the overlap criterion. The rank-CDF run manifest records the new
values and the optimized runtime revision. Use the selected row counts as
fixed inputs to the Flash-SSD experiment and verify the realized row counts.

| Batch size | K=2 rows | K=3 rows | K=4 rows | K=5 rows | K=6 rows |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 256 | 32 | 6 | No fit | No fit |
| 2 | 128 | 16 | No fit | No fit | No fit |
| 4 | 65 | 12 | No fit | No fit | No fit |
| 8 | 43 | 8 | No fit | No fit | No fit |
| 16 | 15 | 4 | No fit | No fit | No fit |

For each selected-budget cell, hold the row budget and effective candidate
width fixed across all arms. Use the sweep's uncapped per-outcome setting,
which gives `f_max = mq_len` in `intra_seq` at these budgets. Use explicit
fan-out lists whose totals give the exact row count, and record the realized
`mq_len` and `f_max`.

For each batch size, choose the largest K with a recorded fitting budget:
B=1/K=4 (6 rows), B=2/K=3 (16 rows), B=4/K=3 (12 rows), B=8/K=3 (8 rows),
and B=16/K=3 (4 rows). B=2/K=3 is already complete. Higher K values without a
fitting budget are excluded. Here “fitting” means the optimized sweep recorded
a budget whose median draft overlap time was below verifier time; it does not
require that the sweep's separate 99% target flag was met.

Use the selected batch-size-2, K=3 budget of 16 rows for both fit and pilot.
The uncapped budget sweep measured draft and verifier times of 16.65 ms and
18.79 ms respectively at this point. The completed fit table has logging width
16 and supports the maximum candidate width in the expanded cells. Keep the
128-prompt fit separate from held-out evaluation prompts. Leave all no-fit
settings out of this experiment.

| Batch size | K | Branch-row budget | Candidate width | Status |
| ---: | ---: | ---: | ---: | --- |
| 1 | 4 | 6 | 2 | New evaluation |
| 2 | 3 | 16 | 4 | Completed; retain existing results |
| 4 | 3 | 12 | 3 | New evaluation |
| 8 | 3 | 8 | 2 | New evaluation |
| 16 | 3 | 4 | 1 | New evaluation |

## Phase 1: collect logging data and fit the table

1. Reuse the completed B=2, K=3 fit and its frozen 16-rank table. Do not refit
   or rerun the pilot for the expansion. Preserve the raw counts, entropy bin
   edges, model/runtime metadata, prompt IDs, and logs with the existing run.
2. The original fit flushed counts after final verifier feedback and reconciled
   the saved total against the number of valid outcomes processed. The current periodic dump
   runs every 500 calls and can omit the final rounds. Record total outcomes,
   per-entropy-bin counts, rank misses, and cumulative rank coverage in each
   bin. Preserve the Laplace-smoothed fitter output and record its revision.
3. Use the same frozen table and checksum for every evaluation cell so that
   comparisons isolate blend weight and do not refit per batch size or K.
4. Verify that fit logging and runtime blending use the same entropy bins,
   candidate masking, and rank ordering over their shared prefix. At
   evaluation, use the prefix of the frozen table up to the cell's fixed
   candidate width and retain the original cumulative probabilities. Verify
   table support before timing any cell.

## Held-out calibration

In separate diagnostic runs, log draft probabilities, entropy, candidate ranks,
and realized verifier stopping positions and recovery tokens on held-out
prompts. Join verifier feedback to the round that produced the candidates.
Score the live estimate and each blend on the same recorded rounds. For each
rank cutoff up to the cell's candidate width, compare predicted cumulative
coverage with the observed fraction of recovery tokens in that prefix. Include
misses in the denominator. Report sample counts and calibration error by
entropy bin and by stopping outcome (all K tokens accepted or an earlier
stop). Keep diagnostic logging out of throughput runs.

## Phase 2: evaluate the blend sweep

Retain the completed B=2, K=3 pilot and evaluation as the baseline cell. For
the four new cells, run the production baseline and each blend weight in paired
blocks. Keep the existing pilot contrasts (production, loaded-zero, and
blend-half) and correctness evidence in the combined report.

In each selected-budget and matched-budget cell, run the production baseline
and the four nonzero blend weights:

1. Run a warmup, then evaluate on the same ordered held-out prompts with the
   same seeds and output length. Pair each blend run with its production
   baseline at the same batch size, K, row budget, and candidate width.
2. Collect at least five paired repetitions per cell. Alternate run order
   within pairs to reduce order and thermal bias. Keep failed-run logs and
   rerun complete pairs rather than only the failed arm.
3. Run the project's established correctness checks and verify equal prompt
   tokens, generated token counts, and branch-row accounting. If outputs
   differ, apply the existing replay/tie analysis before treating throughput
   as comparable. Exclude diagnostic replay runs from timing results.
4. Verify that measured branch-row totals and effective candidate widths agree
   with the configured values in each arm.

Run the production baseline and all four blend weights at B=1/K=4/6 rows,
B=4/K=3/12 rows, B=8/K=3/8 rows, and B=16/K=3/4 rows for five paired
repetitions each. Reuse the already completed five B=2/K=3/16-row repetitions.
If a run fails, preserve its log and retry the complete paired block before
making a final claim about the best blend.

## Measurements and analysis

For each run, record:

- end-to-end generated tokens per second and elapsed time (primary outcome);
- cache-hit rate, hit count, and eligible request-round count, using the same
  denominator in every arm and excluding rounds without a prior draft cache;
- accepted draft tokens per request-round;
- draft service, verifier, and backup timing, plus verifier wait time if
  available;
- generated token count, prompt-token count, scheduler budget/branch rows,
  temperature, seed, and correctness status;
- table status and checksum when loaded, effective blend weight, candidate
  width, batch size, K, and run order.

For each arm at each batch size, K, and budget, report all repetitions, mean
and median throughput, and paired speedup versus production as a throughput
ratio and percent change. Include absolute tokens per second and paired
cache-hit rate changes in percentage points. Report 95% bootstrap intervals
over the run-level pairs for both outcomes. Include the two additional pilot
contrasts. Plot throughput and cache-hit rate against table weight, label the
production baseline separately, and identify the budget in each panel. Report
the best observed weights by cell if they vary materially.

## Decision rule for expanding K coverage

Expand to additional K values only if at least one nonzero table weight:

- improves the primary throughput measure over raw probabilities in repeated
  paired runs for more than one `(batch size, K)` cell;
- has a paired interval that supports a real gain in those cells, or shows a
  consistent hit-rate improvement with no meaningful throughput regression;
- passes correctness checks and does not rely on a single outlier cell.

If gains appear only at one batch size or K, first run a focused replication
of those cells and check whether the fitted entropy bins have enough data for
the relevant conditions. If no blend weight improves on raw probabilities,
record the negative result and do not expand the K sweep.

## Artifacts

Archive the logging command and log, raw count file, fitted table, table
checksum, fitter/runtime commit, evaluation manifests, held-out calibration
results, per-run logs, correctness evidence, and throughput and cache-hit
tables and plots. Record the table's B=2, K=3 fit setting and each evaluation
cell's batch size, K, branch-row budget, realized candidate width, and whether
its results were reused from the completed baseline run.
