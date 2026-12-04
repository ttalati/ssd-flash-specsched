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
