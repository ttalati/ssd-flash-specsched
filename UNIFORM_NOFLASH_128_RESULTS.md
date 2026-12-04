# 128-Prompt Baseline SSD (`uniform_noflash`) Budget Sweep & Evaluation

Completed on 2026-12-04 (`bench/profile_uniform_noflash.py` and `bench/run_uniform_noflash_128.py`) on 5× NVIDIA A100-SXM4-40GB GPUs (`0–3` Qwen3-32B TP=4 verifier, `4` Qwen3-0.6B async draft).

## 1. Re-Swept Fitting Budgets (`uniform`, `flash_ssd=False`, `dynamic_mode="none"`)

Swept on 24 profiling prompts (`6` per dataset, `256` output tokens, greedy decoding), selecting the largest fitting `K` and largest fitting `MQ` (`draft_overlap_median_ms / target_verify_median_ms < 1.0`, stopping target `> 0.95`):

| Batch | Old (`2026-11-27`) | **New largest fitting (`K`, `MQ`)** | Draft / Verify median (ms) | Ratio | Next failing probe |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | `K=4, MQ=6` | **`K=3, MQ=32`** *(K=4 no fit)* | `16.748 / 18.457` | `0.9074` | `K=4, MQ=5` (`1.0048`), `K=3, MQ=33` (`1.0192`) |
| 2 | `K=3, MQ=16` | **`K=3, MQ=16`** *(K=4 no fit)* | `17.324 / 18.826` | `0.9202` | `K=4, MQ=5` (`1.1123`), `K=3, MQ=17` (`1.0292`) |
| 4 | `K=3, MQ=12` | **`K=3, MQ=9`** *(K=4 no fit)* | `19.448 / 19.507` | `0.9970` | `K=4, MQ=5` (`1.0726`), `K=3, MQ=12` (`1.0036`) |
| 8 | `K=3, MQ=8` | **`K=3, MQ=8`** *(K=4 no fit)* | `20.121 / 20.422` | `0.9852` | `K=4, MQ=5` (`1.1610`) |
| 16 | `K=2, MQ=15` | **`K=2, MQ=14`** | `20.938 / 21.331` | `0.9816` | `K=2, MQ=15` (`1.0135`) |

Raw sweep summary: `bench/results/uniform_noflash_budget_sweep-20261204/profile-summary-uniform-noflash.json`.

## 2. Non-Interleaved 4-Dataset Evaluation (`32` prompts × 4 datasets)

Evaluated independently per dataset (`humaneval`, `alpaca`, `gsm8k`, `ultrafeedback`, `32` prompts each, `256` output tokens, decode-only):

### 4-Dataset Summary & Comparison vs. `specsched_flash` (`Mean` 128p)

| Batch | Baseline SSD (`uniform_noflash`) | Pooled (`tok/s`) | Mean-of-datasets (`tok/s`) | Mean hit rate | `specsched_flash` (`Mean` 128p pooled) | `specsched_flash` vs. Baseline SSD |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `K=3, MQ=32` | **131.29** | 133.15 | 89.97% | 146.87 (`K=4, MQ=45`) | **+11.9%** |
| 2 | `K=3, MQ=16` | **226.39** | 231.36 | 85.34% | 259.96 (`K=4, MQ=28`) | **+14.8%** |
| 4 | `K=3, MQ=9` | **394.75** | 403.76 | 79.74% | 460.70 (`K=4, MQ=19`) | **+16.7%** |
| 8 | `K=3, MQ=8` | **709.42** | 733.75 | 77.05% | 810.18 (`K=4, MQ=13`) | **+14.2%** |
| 16 | `K=2, MQ=14` | **1,269.77** | 1,290.68 | 88.17% | 1,340.69 (`K=2, MQ=31`) | **+5.6%** |

### Per-Dataset Breakdown

| Batch | `K` / `MQ` | Dataset | Decode-only (`tok/s`) | Cache hit | Stall rate | Avg accepted | Verify / Draft median (ms) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 / 32 | `humaneval` | 146.96 | 93.60% | 6.40% | 2.082 | 18.48 / 16.52 |
| 1 | 3 / 32 | `alpaca` | 118.61 | 84.40% | 15.60% | 1.564 | 18.46 / 16.25 |
| 1 | 3 / 32 | `gsm8k` | 150.62 | 95.41% | 4.59% | 2.116 | 18.45 / 16.37 |
| 1 | 3 / 32 | `ultrafeedback` | 116.38 | 86.48% | 13.52% | 1.488 | 18.44 / 16.40 |
| 2 | 3 / 16 | `humaneval` | 253.12 | 89.86% | 16.78% | 1.919 | 18.87 / 16.75 |
| 2 | 3 / 16 | `alpaca` | 195.77 | 78.72% | 35.47% | 1.214 | 18.83 / 16.39 |
| 2 | 3 / 16 | `gsm8k` | 276.07 | 92.64% | 12.66% | 2.028 | 18.86 / 16.78 |
| 2 | 3 / 16 | `ultrafeedback` | 200.50 | 80.15% | 33.37% | 1.230 | 18.87 / 16.67 |
| 4 | 3 / 9 | `humaneval` | 428.49 | 84.83% | 40.60% | 1.816 | 19.50 / 18.80 |
| 4 | 3 / 9 | `alpaca` | 354.97 | 72.65% | 65.22% | 1.127 | 19.43 / 17.76 |
| 4 | 3 / 9 | `gsm8k` | 493.05 | 87.26% | 36.94% | 1.888 | 19.48 / 18.55 |
| 4 | 3 / 9 | `ultrafeedback` | 338.53 | 74.21% | 61.36% | 1.158 | 19.51 / 18.81 |
| 8 | 3 / 8 | `humaneval` | 787.15 | 82.91% | 63.60% | 1.787 | 20.42 / 19.43 |
| 8 | 3 / 8 | `alpaca` | 617.90 | 68.86% | 87.33% | 1.113 | 20.27 / 18.22 |
| 8 | 3 / 8 | `gsm8k` | 934.56 | 86.07% | 61.32% | 1.905 | 20.32 / 19.03 |
| 8 | 3 / 8 | `ultrafeedback` | 595.38 | 70.35% | 83.90% | 1.103 | 20.35 / 19.28 |
| 16 | 2 / 14 | `humaneval` | 1,283.71 | 91.82% | 56.07% | 1.425 | 21.01 / 18.74 |
| 16 | 2 / 14 | `alpaca` | 1,178.52 | 82.35% | 88.12% | 0.977 | 20.90 / 17.70 |
| 16 | 2 / 14 | `gsm8k` | 1,572.97 | 94.37% | 46.43% | 1.492 | 20.97 / 18.57 |
| 16 | 2 / 14 | `ultrafeedback` | 1,127.51 | 84.14% | 84.49% | 0.991 | 21.03 / 18.80 |

Raw artifacts and summary JSON: `bench/results/uniform_noflash_128-20261204/summary.json`.

## 3. `uniform_noflash` at Largest Fitting `K` with `fanout = 1` (`K=3, MQ=4`)

Checked `B=16, K=3, MQ=4` (`draft = 21.333 ms`, `ver = 22.010 ms`, `ratio = 0.9692`), confirming **`K=3` (`fan_out = [1, 1, 1, 1]`, `MQ=4`)** is the largest fitting `K` with `fanout = 1` across all five batch sizes (`K=4, MQ=5` failed at `B=1, 2, 4, 8` with ratios `1.0048–1.1610`).

### 4-Dataset Summary (`fanout=1` vs. Max-Fit `uniform_noflash` vs. `specsched_flash` Mean)

| Batch | `uniform_noflash` `K=3, MQ=4` (`fanout=1`) | Mean-of-datasets | Mean hit | `uniform_noflash` Max-Fit (`pooled`) | `specsched_flash` Mean (`pooled`) | `specsched_flash` vs. `fanout=1` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **119.97** | 122.30 | 62.20% | 131.29 (`K=3, MQ=32`) | 146.87 (`K=4, MQ=45`) | **+22.4%** |
| 2 | **196.07** | 201.56 | 66.04% | 226.39 (`K=3, MQ=16`) | 259.96 (`K=4, MQ=28`) | **+32.6%** |
| 4 | **354.60** | 362.96 | 66.15% | 394.75 (`K=3, MQ=9`) | 460.70 (`K=4, MQ=19`) | **+29.9%** |
| 8 | **651.71** | 676.13 | 66.32% | 709.42 (`K=3, MQ=8`) | 810.18 (`K=4, MQ=13`) | **+24.3%** |
| 16 | **1,153.10** | 1,188.08 | 66.12% | 1,269.77 (`K=2, MQ=14`) | 1,340.69 (`K=2, MQ=31`) | **+16.3%** |

### Per-Dataset Breakdown (`K=3, MQ=4, fanout=[1, 1, 1, 1]`)

| Batch | Dataset | Decode-only (`tok/s`) | Cache hit | Stall rate | Avg accepted | Verify / Draft median (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `humaneval` | 137.38 | 72.21% | 27.79% | 2.078 | 18.44 / 15.21 |
| 1 | `alpaca` | 107.22 | 51.04% | 48.96% | 1.560 | 18.43 / 15.08 |
| 1 | `gsm8k` | 140.74 | 74.85% | 25.15% | 2.114 | 18.43 / 15.12 |
| 1 | `ultrafeedback` | 103.84 | 50.68% | 49.32% | 1.490 | 18.45 / 15.12 |
| 2 | `humaneval` | 221.63 | 71.88% | 44.29% | 1.591 | 18.82 / 15.47 |
| 2 | `alpaca` | 166.41 | 57.40% | 62.59% | 0.907 | 18.79 / 15.39 |
| 2 | `gsm8k` | 246.48 | 76.28% | 39.33% | 1.682 | 18.81 / 15.43 |
| 2 | `ultrafeedback` | 171.74 | 58.62% | 61.95% | 0.912 | 18.82 / 15.54 |
| 4 | `humaneval` | 385.47 | 72.38% | 63.46% | 1.582 | 19.49 / 16.93 |
| 4 | `alpaca` | 317.63 | 57.40% | 82.43% | 0.899 | 19.44 / 16.56 |
| 4 | `gsm8k` | 444.74 | 75.28% | 62.92% | 1.649 | 19.47 / 16.68 |
| 4 | `ultrafeedback` | 304.02 | 59.52% | 81.28% | 0.928 | 19.48 / 16.85 |
| 8 | `humaneval` | 721.81 | 72.64% | 81.18% | 1.601 | 20.42 / 17.21 |
| 8 | `alpaca` | 562.35 | 57.77% | 93.77% | 0.947 | 20.27 / 16.54 |
| 8 | `gsm8k` | 873.80 | 76.95% | 79.05% | 1.714 | 20.33 / 16.78 |
| 8 | `ultrafeedback` | 546.56 | 57.92% | 91.15% | 0.921 | 20.34 / 16.94 |
| 16 | `humaneval` | 1,168.25 | 72.64% | 87.42% | 1.590 | 21.87 / 20.94 |
| 16 | `alpaca` | 1,038.03 | 57.01% | 97.31% | 0.893 | 21.48 / 19.64 |
| 16 | `gsm8k` | 1,550.70 | 76.77% | 91.40% | 1.715 | 21.81 / 20.65 |
| 16 | `ultrafeedback` | 995.32 | 58.04% | 95.11% | 0.897 | 21.75 / 20.91 |

Raw artifacts and summary JSON: `bench/results/uniform_noflash_fanout1_128-20261204/summary.json`.
