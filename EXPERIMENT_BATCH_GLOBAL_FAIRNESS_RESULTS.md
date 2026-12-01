# Batch-global fairness experiment: interim results

Updated 2026-12-01 from the saved held-out run artifacts.

## Coverage so far

- **59 of 448 planned arm results** are saved, covering only `B=16, K=2,
  mq_len=21`.
- Seven block/repetition units have all eight arms; `b16-k2-blk3-r2` has
  three of eight arms. No other batch/lookahead cell has held-out results.
- This is descriptive interim data. The arm counts differ, so the means below
  are not paired estimates and should not be treated as confirmatory effects.
- Greedy correctness is not established for the full held-out data. Some early
  candidate gates failed; some later runs were marked `verified_ties`; resumed
  runs skipped further gate replays. These timings are exploratory and are
  not correctness-qualified.

## Interim means at B=16, K=2, 21 rows

Values are unweighted means across each arm's saved runs. Hit rate is pooled
cache hits divided by eligible request-rounds. Zero-allocation percentage and
profile counts are available only for runs with allocation-distribution
instrumentation. A profile is the vector of branch counts assigned across the
16 requests in one request-round.

| Arm | Runs | Throughput (tok/s) | Cache hit rate | Zero-allocation request-rounds | Mean distinct allocation profiles |
| --- | ---: | ---: | ---: | ---: | ---: |
| Floored auction | 7 | 1,178.4 | 94.30% | 0.0% (4/7 instrumented) | 961 |
| Unfloored auction | 8 | 985.2 | 66.05% | 36.4% (5/8) | 1,113 |
| Median boost, β=0.05 | 8 | 959.2 | 61.41% | 36.0% (8/8) | 1,107 |
| Median boost, β=0.10 | 7 | 1,023.5 | 72.36% | 24.6% (7/7) | 1,067 |
| Median boost, β=0.20 | 8 | 958.2 | 61.05% | 44.7% (5/8) | 1,124 |
| Ratio boost, α=0.05 | 7 | 991.3 | 66.35% | 37.1% (4/7) | 1,138 |
| Ratio boost, α=0.20 | 7 | 991.2 | 66.65% | 30.5% (7/7) | 1,093 |
| Ratio boost, α=0.50 | 7 | 990.0 | 65.73% | 31.4% (7/7) | 1,098 |

The floored auction has higher mean throughput and cache coverage in these
interim runs. Unfloored/boosted policies frequently left some requests with
zero branches; this ranged from about 25% to 45% of request-rounds in the
instrumented runs. These are not paired or correctness-qualified comparisons.

## Allocation detail

The compact machine-readable rollup contains one record per unique saved arm
run, including its batch/block/repetition, throughput and hit metrics, gate
status, instrumentation availability, zero-allocation rate, and the three most
common request-allocation vectors when available:

[`interim-rollup.json`](bench/results/batch_global_fairness/interim-rollup.json)

The original local run artifacts include full allocation-profile counts,
per-request hit rates, and output hashes under
`bench/results/batch_global_fairness/heldout/`. The raw artifact directory is
git-ignored; the compact rollup is the versioned result snapshot.
