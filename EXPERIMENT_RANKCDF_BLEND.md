# Rank-CDF blend sweep for SpecSched++

## Research question

Does blending the live draft candidate probabilities with an offline,
entropy-conditioned rank-CDF table improve SpecSched++ throughput or cache
hit rate? How sensitive is the result to the blend weight, batch size, and
lookahead K?

This is a staged experiment. First fit one table from the specified logging
workload (128 sequences, 256 output tokens, batch size 8, K=6). Then hold that
table fixed while testing blend weights at batch sizes 1, 2, 4, 8, and 16 and
K values 6, 4, and 2. Expand to other K values only if these results justify
it.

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
and all relevant environment variables. Use the project's established
benchmark workload and correctness procedure; use separate logging/fit data
and evaluation prompts where the dataset supports a split, to avoid evaluating
on the exact prompts used to fit the table.

| Control | Setting |
| --- | --- |
| Logging sequences | 128 |
| Logging output length | 256 tokens |
| Logging batch size | 8 |
| Logging lookahead | K=6 |
| Evaluation batch sizes | 1, 2, 4, 8, 16 |
| Evaluation lookahead values | K=6, 4, 2 |
| Candidate blend weights | 0.0, 0.25, 0.5, 0.75, 1.0 |
| Primary baseline | Raw live draft probabilities (blend weight 0.0) |

The blend weight is the table's weight: 0.0 means live probabilities only;
1.0 means table probabilities only. Intermediate settings use
`(1 - weight) * live + weight * table`. Confirm the runner exposes this setting;
the current allocator constructor has `cdf_blend=0.5`, but the experiment
needs a supported way to override it for each run. Do not silently edit a
source default between runs.

## Phase 1: collect logging data and fit the table

1. Run the logging configuration at batch size 8, K=6, for 128 sequences and
   256 output tokens, with rank-CDF logging enabled. Save the raw counts,
   entropy bin edges, candidate width, model/runtime metadata, prompt IDs, and
   logs as a named immutable artifact.
2. Check that the logging pass completed and produced nonzero valid outcomes.
   Record total outcomes, per-entropy-bin counts, rank misses, and the
   cumulative rank coverage for each bin. The current fitter applies Laplace
   smoothing; preserve its output and record the fitter revision.
3. Fit the table once using `scripts/fit_rankcdf.py`. Save the fitted table and
   its checksum. Use this same frozen table for every evaluation cell so that
   comparisons isolate blend weight and do not refit per batch size or K.
4. Verify that evaluation K values and candidate widths are supported by the
   saved table. If candidate width differs, use the implementation's defined
   truncation behavior and report it; do not refit selectively by evaluation
   cell.

## Phase 2: evaluate the blend sweep

For every combination of batch size (1, 2, 4, 8, 16), K (6, 4, 2), and blend
weight (0.0, 0.25, 0.5, 0.75, 1.0):

1. Run a warmup, then evaluate on the same ordered held-out prompts with the
   same seeds and output length. Pair each table-blend run with its weight-0
   raw-probability baseline at the same batch size and K.
2. Collect at least five paired repetitions per cell. Alternate run order
   within pairs to reduce order and thermal bias. Keep failed-run logs and
   rerun complete pairs rather than only the failed arm.
3. Run the project's established correctness checks and verify equal prompt
   tokens, generated token counts, and branch-row accounting. If outputs
   differ, apply the existing replay/tie analysis before treating throughput
   as comparable. Exclude diagnostic replay runs from timing results.
4. Ensure each K is compared at the same scheduler budget configuration within
   its paired runs. Record any budget or fan-out parameter that changes with
   K; do not compare different budgets as if blend weight were the only
   variable.

This is 75 settings before repetitions (5 batch sizes × 3 K values × 5 blend
weights), plus the logging run. If runtime is constrained, prioritize the
weight-0 and weight-0.5 comparison in all cells, then complete the remaining
weights before making a final claim about the best blend.

## Measurements and analysis

For each run, record:

- end-to-end generated tokens per second (primary outcome);
- cache-hit rate and hit count;
- accepted draft tokens per request-round;
- draft service, verifier, and backup timing, plus verifier wait time if
  available;
- generated token count, prompt-token count, scheduler budget/branch rows,
  temperature, seed, and correctness status;
- table checksum, blend weight, batch size, K, and run order.

For each `(batch size, K, blend weight)` cell, report all repetitions, mean
and median throughput, and paired change versus weight 0.0 in absolute tokens
per second and percent. Also report paired cache-hit changes and a 95%
bootstrap interval over run-level paired differences. Plot throughput and hit
rate against table weight, with separate panels for K and batch size. Do not
select a single global best weight from pooled results if the best setting
varies materially across cells.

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
checksum, fitter/runtime commit, evaluation manifests, per-run logs, correctness
evidence, and a results summary table/plot. The summary should clearly state
that the table was fitted at batch size 8 and K=6, then transferred unchanged
to the evaluation cells.
