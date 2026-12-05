# 128-Prompt `uniform_flash` Largest Fitting Budgets & Timing (`70, 44, 27, 17, 32`)

Completed on 2026-12-05 (`bench/run_uniform_flash_est_128.py`) on 5× NVIDIA A100-SXM4-40GB GPUs (`0–3` Qwen3-32B TP=4 verifier, `4` Qwen3-0.6B async draft).

## Motivation & Budget Estimation
Using the `0.5× / 1.0× / 2.0×` scaling data (`bench/results/budget_scaling_05x_2x_128-20261204/summary.json`), linear regression showed that `uniform_flash` has the same marginal per-branch cost as `specsched_flash` (`0.034–0.336 ms/branch`) while saving `~0.7–1.1 ms` of fixed per-round overhead. Solving `D_unif(MQ_unif) = D_spec(MQ_spec)` predicted `MQ = 70, 44, 27, 18, 34` for `B = 1, 2, 4, 8, 16`.

We verified these estimates directly in the same `-O` non-interleaved 4-dataset harness (`32` prompts each from `humaneval`, `alpaca`, `gsm8k`, `ultrafeedback`, `256` output tokens, greedy, `SSD_ALLOC_PRIOR=rawc`), binary-searching downward whenever `mean_draft_ms / mean_verify_ms >= 1.0`:

## 1. Verified Fitting Budgets & Comparison vs. `specsched_flash`

| `(B, K)` | Estimated `MQ` | Verified `uniform_flash` `MQ` | Draft / Verify median (ms) | Ratio | `uniform_flash` Pooled (`tok/s`) | `uniform_flash` Mean Hit | `specsched_flash` (`MQ`, `tok/s`, `hit`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `(1, 4)` | 70 | **70** | 18.377 / 18.504 | 0.9931 | 146.26 | 92.55% | `MQ=45`: **146.87** (`93.48%`) |
| `(2, 4)` | 44 | **44** | 18.606 / 18.933 | 0.9827 | 256.34 | 90.57% | `MQ=28`: **259.96** (`91.81%`) |
| `(4, 4)` | 27 | **27** | 19.187 / 19.532 | 0.9823 | 452.62 | 86.78% | `MQ=19`: **460.70** (`89.11%`) |
| `(8, 4)` | 18 | **17** *(18: `1.0053`)* | 20.547 / 20.646 | 0.9952 | 789.47 | 82.60% | `MQ=13`: **810.18** (`86.16%`) |
| `(16, 2)` | 34 | **32** *(33: `1.0508`, 34: `1.0621`)* | 19.841 / 21.105 | 0.9401 | 1,305.18 | 93.16% | `MQ=31`: **1,340.69** (`95.09%`) |

Even at its own larger fitting budgets (`70, 44, 27, 17, 32`), `uniform_flash` still trails `specsched_flash` (`45, 28, 19, 13, 31`) in both decode-only throughput and cache hit rate across all five batch sizes.

## 2. Per-Dataset Breakdown (Accepted `uniform_flash` Budgets)

| Batch | `K` / `MQ` | Dataset | Decode-only (`tok/s`) | Cache hit | Stall rate | Avg accepted | Verify / Draft median (ms) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 / 70 | `humaneval` | 168.95 | 94.91% | 5.09% | 2.554 | 18.51 / 18.55 |
| 1 | 4 / 70 | `alpaca` | 129.63 | 88.59% | 11.41% | 1.798 | 18.50 / 18.21 |
| 1 | 4 / 70 | `gsm8k` | 172.63 | 96.30% | 3.70% | 2.583 | 18.50 / 18.30 |
| 1 | 4 / 70 | `ultrafeedback` | 126.22 | 90.39% | 9.61% | 1.707 | 18.51 / 18.44 |
| 2 | 4 / 44 | `humaneval` | 292.20 | 93.62% | 10.16% | 2.411 | 18.94 / 18.66 |
| 2 | 4 / 44 | `alpaca` | 217.87 | 84.96% | 24.88% | 1.512 | 18.90 / 18.41 |
| 2 | 4 / 44 | `gsm8k` | 322.22 | 95.77% | 6.62% | 2.556 | 18.94 / 18.65 |
| 2 | 4 / 44 | `ultrafeedback` | 222.79 | 87.93% | 20.57% | 1.529 | 18.95 / 18.71 |
| 4 | 4 / 27 | `humaneval` | 520.06 | 90.47% | 26.22% | 2.379 | 19.55 / 19.41 |
| 4 | 4 / 27 | `alpaca` | 391.58 | 81.33% | 49.39% | 1.425 | 19.51 / 18.81 |
| 4 | 4 / 27 | `gsm8k` | 573.51 | 92.74% | 21.02% | 2.433 | 19.53 / 19.15 |
| 4 | 4 / 27 | `ultrafeedback` | 382.09 | 82.59% | 45.86% | 1.451 | 19.54 / 19.39 |
| 8 | 4 / 17 | `humaneval` | 862.95 | 85.74% | 56.87% | 2.231 | 20.72 / 20.76 |
| 8 | 4 / 17 | `alpaca` | 667.34 | 76.21% | 75.96% | 1.381 | 20.55 / 20.06 |
| 8 | 4 / 17 | `gsm8k` | 1,058.32 | 90.22% | 48.25% | 2.389 | 20.67 / 20.48 |
| 8 | 4 / 17 | `ultrafeedback` | 682.83 | 78.25% | 72.52% | 1.424 | 20.64 / 20.88 |
| 16 | 2 / 32 | `humaneval` | 1,312.71 | 95.75% | 35.42% | 1.478 | 21.28 / 20.07 |
| 16 | 2 / 32 | `alpaca` | 1,223.04 | 89.17% | 72.51% | 1.049 | 20.93 / 19.16 |
| 16 | 2 / 32 | `gsm8k` | 1,582.10 | 96.77% | 28.83% | 1.533 | 21.09 / 19.93 |
| 16 | 2 / 32 | `ultrafeedback` | 1,172.02 | 90.94% | 66.01% | 1.070 | 21.12 / 20.20 |

Raw artifacts and summary JSON: `bench/results/uniform_flash_est_128-20261204/summary.json`.

## 3. `uniform_flash` `0.5× / 1.0× / 2.0×` Budget Scaling (`bench/run_uniform_flash_scaling_128.py`)

Measured `uniform_flash` across `0.5×` (`35, 22, 14, 9, 16`) and `2.0×` (`140, 88, 54, 34, 64`) of its verified max-fit budgets (`1.0×`: `70, 44, 27, 17, 32`), `32` prompts per dataset (`128` total), `256` output tokens:

| `(B, K)` | Scale (`MQ`) | Cache hit rate | Avg accepted (`tok/round`) | Pooled decode (`tok/s`) | Mean-ds decode (`tok/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `(1, 4)` | `0.5×` (`35`) | 87.89% | 2.164 | 143.00 | 146.49 |
| `(1, 4)` | `1.0×` (`70`) | 92.55% | 2.161 | **146.26** | **149.36** |
| `(1, 4)` | `2.0×` (`140`) | 95.35% | 2.154 | 138.92 | 141.56 |
| `(2, 4)` | `0.5×` (`22`) | 85.21% | 1.908 | 247.31 | 255.07 |
| `(2, 4)` | `1.0×` (`44`) | 90.57% | 2.002 | **256.34** | **263.77** |
| `(2, 4)` | `2.0×` (`88`) | 94.07% | 2.064 | 249.15 | 255.25 |
| `(4, 4)` | `0.5×` (`14`) | 79.58% | 1.784 | 428.06 | 442.37 |
| `(4, 4)` | `1.0×` (`27`) | 86.78% | 1.922 | **452.62** | **466.81** |
| `(4, 4)` | `2.0×` (`54`) | 91.33% | 1.985 | 432.61 | 444.85 |
| `(8, 4)` | `0.5×` (`9`) | 72.98% | 1.667 | 730.64 | 757.97 |
| `(8, 4)` | `1.0×` (`17`) | 82.60% | 1.856 | **789.47** | **817.86** |
| `(8, 4)` | `2.0×` (`34`) | 88.77% | 1.964 | 723.79 | 747.64 |
| `(16, 2)` | `0.5×` (`16`) | 89.27% | 1.232 | 1,278.57 | 1,298.04 |
| `(16, 2)` | `1.0×` (`32`) | 93.16% | 1.283 | **1,305.18** | **1,322.47** |
| `(16, 2)` | `2.0×` (`64`) | 95.76% | 1.312 | 1,003.83 | 1,014.28 |

Raw artifacts and summary JSON: `bench/results/uniform_flash_scaling_05x_2x_128-20261204/summary.json`.
