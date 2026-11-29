# Rank-CDF blend experiment results

## Scope and status

This report covers the saved, completed blocks from the expanded experiment. The plan called for five repetitions at batch sizes 1, 2, 4, 8, and 16. Batch size 2 reuses its five previously completed repetitions. At the user’s direction, the evaluator was stopped after batch size 16, repetition 4 completed; the remaining repetition 5 blocks for batch sizes 1, 4, 8, and 16 were not run. **21 of 25 planned blocks are included.**

| Batch | K | Budget rows/request | Completed reps | Production mean tok/s | Correctness by blend |
|---:|---:|---:|---:|---:|---|
| 1 | 4 | 6 | 4/5 | 109.9 | 0.25: 0/4 pass, 4 failed; 0.50: 0/4 pass, 4 failed; 0.75: 0/4 pass, 4 failed; 1.00: 0/4 pass, 4 failed |
| 2 | 3 | 16 | 5/5 | 226.4 | 0.25: 5/5 pass, 0 failed; 0.50: 5/5 pass, 0 failed; 0.75: 5/5 pass, 0 failed; 1.00: 5/5 pass, 0 failed |
| 4 | 3 | 12 | 4/5 | 382.4 | 0.25: 0/4 pass, 4 failed; 0.50: 0/4 pass, 4 failed; 0.75: 0/4 pass, 4 failed; 1.00: 0/4 pass, 4 failed |
| 8 | 3 | 8 | 4/5 | 688.8 | 0.25: 0/4 pass, 4 failed; 0.50: 0/4 pass, 4 failed; 0.75: 0/4 pass, 4 failed; 1.00: 0/4 pass, 4 failed |
| 16 | 3 | 4 | 4/5 | 1141.1 | 0.25: 0/4 pass, 4 failed; 0.50: 0/4 pass, 4 failed; 0.75: 0/4 pass, 4 failed; 1.00: 0/4 pass, 4 failed |

## Mean throughput change vs production

Each value is the arithmetic mean of the per-repetition paired throughput percentage changes. Positive values indicate higher measured throughput. Changes are diagnostic where correctness failed and should not be treated as correctness-preserving performance results.

| Batch | Reps | Blend 0.25 | Blend 0.50 | Blend 0.75 | Blend 1.00 |
|---:|---:|---:|---:|---:|---:|
| 1 | 4/5 | +0.19% | +0.00% | -0.01% | -0.00% |
| 2 | 5/5 | -0.53% | -0.42% | -0.55% | -0.74% |
| 4 | 4/5 | -0.59% | -0.72% | -0.63% | -0.51% |
| 8 | 4/5 | +0.73% | +0.77% | +0.45% | +0.55% |
| 16 | 4/5 | +0.94% | +1.25% | +0.63% | +0.38% |

## Per-repetition results

Production throughput is in tokens/s. Blend columns show paired throughput change versus production. The final column summarizes the four greedy-equivalence gates for that block.

| Batch | Rep | Production tok/s | Blend 0.25 | Blend 0.50 | Blend 0.75 | Blend 1.00 | Gate outcomes |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1 | 109.9 | -0.04% | +0.18% | +0.11% | -0.00% | failed ties, failed ties, failed ties, failed ties |
| 1 | 2 | 109.9 | -0.10% | -0.29% | +0.18% | -0.04% | failed ties, failed ties, failed ties, failed ties |
| 1 | 3 | 109.3 | +0.53% | +0.35% | +0.40% | +0.28% | failed ties, failed ties, failed ties, failed ties |
| 1 | 4 | 110.4 | +0.38% | -0.23% | -0.75% | -0.26% | failed ties, failed ties, failed ties, failed ties |
| 2 | 1 | 226.0 | -0.41% | -0.46% | -0.67% | -0.50% | exact, exact, exact, exact |
| 2 | 2 | 226.9 | -1.81% | -0.50% | -1.32% | -0.76% | exact, exact, exact, exact |
| 2 | 3 | 227.4 | -0.50% | -1.05% | -0.52% | -0.83% | exact, exact, exact, exact |
| 2 | 4 | 227.2 | -0.97% | -0.43% | -0.90% | -1.29% | exact, exact, exact, exact |
| 2 | 5 | 224.4 | +1.03% | +0.36% | +0.65% | -0.33% | exact, exact, exact, exact |
| 4 | 1 | 384.0 | -0.74% | -0.44% | -1.44% | -1.54% | failed ties, failed ties, failed ties, failed ties |
| 4 | 2 | 378.6 | +0.43% | +0.26% | +0.81% | +1.00% | failed ties, failed ties, failed ties, failed ties |
| 4 | 3 | 385.7 | -1.74% | -2.80% | -1.76% | -1.19% | failed ties, failed ties, failed ties, failed ties |
| 4 | 4 | 381.3 | -0.31% | +0.09% | -0.14% | -0.32% | failed ties, failed ties, failed ties, failed ties |
| 8 | 1 | 680.4 | +2.04% | +2.19% | +0.48% | +1.56% | failed ties, failed ties, failed ties, failed ties |
| 8 | 2 | 688.9 | +0.93% | +0.31% | +1.35% | -0.15% | failed ties, failed ties, failed ties, failed ties |
| 8 | 3 | 690.4 | -0.10% | +0.87% | +0.44% | +0.46% | failed ties, failed ties, failed ties, failed ties |
| 8 | 4 | 695.3 | +0.04% | -0.28% | -0.46% | +0.34% | failed ties, failed ties, failed ties, failed ties |
| 16 | 1 | 1156.8 | -0.30% | -0.33% | -1.33% | +0.14% | failed ties, failed ties, failed ties, failed ties |
| 16 | 2 | 1143.2 | +0.90% | +0.80% | +0.63% | -1.63% | failed ties, failed ties, failed ties, failed ties |
| 16 | 3 | 1116.5 | +2.23% | +3.48% | +2.81% | +2.12% | failed ties, failed ties, failed ties, failed ties |
| 16 | 4 | 1148.1 | +0.91% | +1.06% | +0.44% | +0.87% | failed ties, failed ties, failed ties, failed ties |

## Correctness interpretation

`exact` means the blend and production output-token hashes matched. Where outputs diverged, the evaluator replayed the first divergence witnesses and checked whether both choices were tied for the target model’s top score. `failed_ties` means at least one divergence was not explained by an exact top-score tie; it establishes a greedy-decoding mismatch, not semantic answer quality.

Across all completed blocks, every blend comparison at batch size 2 was exact (20/20). At batch sizes 1, 4, 8, and 16, every completed blend comparison was marked `failed_ties` (64/64).

## Run artifacts

Raw jobs, outputs, per-block completion markers, and witness adjudications are under the ignored local path `bench/results/rankcdf-b2-k3-rows16-20261128/`. This committed report is the portable summary; the raw result directory is not included in Git.
