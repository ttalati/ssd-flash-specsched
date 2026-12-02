# Comparison against baselines: results

Run completed on 2026-12-01 from runner commit `c9b55f4` on five A100s
(verifier GPUs 3–6, drafter GPU 7). It used 128 held-out prompts (32 per
dataset), 256 generated tokens per prompt, and one timed repetition for each
arm and batch size. All 20 arm runs completed. Results below are single-run
point estimates and have no run-to-run confidence intervals.

## Timed results

Throughput is generated output tokens divided by the timed decoding window.
Each run generated 32,768 output tokens. Cache hit rate is pooled over eligible
request lookups.

| Batch | Arm | `K` / `MQ` | Tokens/s | Time (s) | Cache hits / lookups | Hit rate | Exact match to uniform |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | Uniform | 4 / 6 | 118.23 | 277.2 | 6,523 / 10,560 | 61.77% | Baseline |
| 1 | Geometric | 4 / 6 | 118.16 | 277.3 | 6,523 / 10,560 | 61.77% | Yes |
| 1 | SpecSched Flash | 4 / 72 | 129.18 | 253.7 | 10,043 / 10,565 | 95.06% | Yes |
| 1 | Global auction Flash | 4 / 60 | 129.00 | 254.0 | 9,961 / 10,553 | 94.39% | Yes |
| 2 | Uniform | 3 / 16 | 194.68 | 168.3 | 10,873 / 12,930 | 84.09% | Baseline |
| 2 | Geometric | 3 / 16 | 90.95 | 360.3 | 31,184 / 32,448 | 96.10% | Yes |
| 2 | SpecSched Flash | 3 / 118 | 205.26 | 159.6 | 11,638 / 12,000 | 96.98% | Yes |
| 2 | Global auction Flash | 3 / 120 | 207.56 | 157.9 | 11,647 / 11,999 | 97.07% | Yes |
| 4 | Uniform | 3 / 12 | 344.04 | 95.2 | 10,677 / 13,141 | 81.25% | Baseline |
| 4 | Geometric | 3 / 12 | 172.29 | 190.2 | 30,589 / 32,246 | 94.86% | Yes |
| 4 | SpecSched Flash | 3 / 64 | 372.96 | 87.9 | 11,559 / 12,055 | 95.89% | Yes |
| 4 | Global auction Flash | 3 / 60 | 370.30 | 88.5 | 11,562 / 12,048 | 95.97% | Yes |
| 8 | Uniform | 3 / 8 | 316.67 | 103.5 | 11,015 / 12,600 | 87.44% | Baseline |
| 8 | Geometric | 3 / 8 | 587.63 | 55.8 | 24,845 / 32,500 | 76.44% | No: 18 prompts, 643 tokens differ |
| 8 | SpecSched Flash | 3 / 32 | 633.20 | 51.7 | 10,105 / 10,830 | 93.29% | No: 20 prompts, 701 tokens differ |
| 8 | Global auction Flash | 3 / 32 | 648.11 | 50.6 | 10,240 / 10,828 | 94.56% | No: 18 prompts, 441 tokens differ |
| 16 | Uniform | 2 / 15 | 1,014.43 | 32.3 | 10,963 / 12,455 | 88.04% | Baseline |
| 16 | Geometric | 2 / 15 | 572.95 | 57.2 | 31,445 / 32,721 | 96.08% | No: 31 prompts, 661 tokens differ |
| 16 | SpecSched Flash | 2 / 20 | 1,019.59 | 32.1 | 11,620 / 12,541 | 92.66% | No: 15 prompts, 247 tokens differ |
| 16 | Global auction Flash | 2 / 21 | 1,038.52 | 31.6 | 11,823 / 12,518 | 94.46% | No: 19 prompts, 334 tokens differ |

Exactness here is a direct token-by-token comparison of each timed output with
the uniform timed output for that batch size. No separate gate run or replay
was performed. Batches 1, 2, and 4 matched exactly. Batches 8 and 16 did not;
their mismatches remain unadjudicated.

## Fan-out vectors

Each vector lists branch rows by outcome `k = 0..K` for one request. It sums to
that arm's `MQ` budget.

| Batch | Uniform | Geometric | SpecSched Flash | Global auction Flash |
| ---: | --- | --- | --- | --- |
| 1 | `[2, 1, 1, 1, 1]` | `[2, 1, 1, 1, 1]` | `[15, 15, 14, 14, 14]` | `[12, 12, 12, 12, 12]` |
| 2 | `[4, 4, 4, 4]` | `[9, 4, 2, 1]` | `[30, 30, 29, 29]` | `[30, 30, 30, 30]` |
| 4 | `[3, 3, 3, 3]` | `[6, 3, 2, 1]` | `[16, 16, 16, 16]` | `[15, 15, 15, 15]` |
| 8 | `[2, 2, 2, 2]` | `[4, 2, 1, 1]` | `[8, 8, 8, 8]` | `[8, 8, 8, 8]` |
| 16 | `[5, 5, 5]` | `[9, 4, 2]` | `[7, 7, 6]` | `[7, 7, 7]` |

## Branch allocation across active requests

Uniform and geometric allocate a fixed `MQ` to every active request each round.
SpecSched Flash also gave each active request its full fixed `MQ`; the number of
active requests varies as requests finish. Global auction reallocates the
round's shared budget. Its profile `[a, b, …]` lists the branch rows assigned
to the active requests in that round. The raw profile counts are in each
evaluation JSON under `branch_accounting.branch_allocation_distribution`.

| Batch | SpecSched Flash observed round profiles | Global auction observed allocation profiles |
| ---: | --- | --- |
| 1 | `[72]` × 9,276 rounds | `[60]` × 9,272 rounds |
| 2 | `[118,118]` × 4,613; `[118]` × 1,292 | 118 distinct profiles; per-request rows min/median/max 4/120/236; most common `[120]` × 1,272 and `[236,4]` × 103 |
| 4 | 4 distinct profiles; most common `[64,64,64,64]` × 2,195 | 2,440 distinct profiles; per-request rows min/median/max 4/50/221; most common `[60]` × 363 and `[116,4]` × 20 |
| 8 | 8 distinct profiles; most common `[32,32,32,32,32,32,32,32]` × 1,072 | 1,470 distinct profiles; per-request rows min/median/max 4/25/197; most common `[32]` × 140 and `[60,4]` × 16 |
| 16 | 16 distinct profiles; most common `[20,20,20,20,20,20,20,20,20,20,20,20,20,20,20,20]` × 645 | 923 distinct profiles; per-request rows min/median/max 3/15/156; most common `[21]` × 39 and `[27,15]` × 6 |

## Reproducibility artifacts

The complete manifest, calibration inputs and fit, frozen fan-out vectors,
per-arm outputs, correctness summaries, and worker logs are in
[`bench/results/comparison_against_baselines-full-20261201/`](bench/results/comparison_against_baselines-full-20261201/).
The manifest records model snapshot hashes, prompt hashes, batch group hashes,
GPU inventory, environment, and source hashes. Each arm output includes
throughput inputs, cache counts, branch allocation accounting, and generated
token IDs.

This completed run did not save per-round cache-hit vectors, so its percentage
of batch rounds with at least one cache miss cannot be recovered from pooled
hit counts. The comparison runner and protocol now record this stall rate for
future runs.

The supplemental no-Flash SpecSched++ results on the same prompt groups are in
the [no-Flash results report](EXPERIMENT_COMPARISON_NO_FLASH_RESULTS.md).
