# 512-Prompt Per-Dataset Decode-Only Results (Largest Fitting `K`, Flash-SSD)

Run completed on 2026-12-04 (`bench/run_per_dataset_512.py`) on 5× NVIDIA A100-SXM4-40GB GPUs (`0–3` Qwen3-32B TP=4 verifier, `4` Qwen3-0.6B async draft).

## Setup
- **Prompts:** All 512 evaluation prompts (`128` per dataset from `humaneval`, `alpaca`, `gsm8k`, and `ultrafeedback`), evaluated **separately per dataset** (`256` output tokens per prompt, greedy decoding, `ignore_eos=True`, `SSD_ALLOC_PRIOR=rawc`).
- **Metric:** Decode-only throughput (`decode_total_tokens / decode_total_time`, excluding prefill and tokenization).
- **Budgets:** Largest `K` with a fitting `SpecSched` (`intra_seq` + `Flash-SSD`) budget at each batch size from `budget_test.md`:
  - `B=1`: `K=4, MQ=72` (`[15, 15, 14, 14, 14]`, JIT backup)
  - `B=2`: `K=4, MQ=40` (`[8, 8, 8, 8, 8]`, fast backup)
  - `B=4`: `K=5, MQ=6` (`[1, 1, 1, 1, 1, 1]`, fast backup)
  - `B=8`: `K=4, MQ=15` (`[3, 3, 3, 3, 3]`, fast backup)
  - `B=16`: `K=2, MQ=20` (`[7, 7, 6]`, fast backup)
- **Arms:** `uniform_flash` (`dynamic_mode="none"`, `flash_ssd=True`) vs. `specsched_flash` (`dynamic_mode="intra_seq"`, `flash_ssd=True`) at the same `(B, K, MQ)` budget.

## Per-Dataset Results

| Batch | `K` / `MQ` | Dataset | Arm | Decode-only (tok/s) | vs Uniform | Cache hit rate | Stall rate | Mean accepted draft tok/round | Mismatches vs uniform |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 / 72 | `humaneval` | `uniform_flash` | **160.79** | 1.000× | 95.02% | 4.98% | 2.410 | 0 |
| 1 | 4 / 72 | `humaneval` | `specsched_flash` | 157.15 | 0.977× | 96.41% | 3.59% | 2.408 | 0 |
| 1 | 4 / 72 | `alpaca` | `uniform_flash` | **128.35** | 1.000× | 89.19% | 10.81% | 1.767 | 0 |
| 1 | 4 / 72 | `alpaca` | `specsched_flash` | 128.30 | 1.000× | 92.89% | 7.11% | 1.761 | 0 |
| 1 | 4 / 72 | `gsm8k` | `uniform_flash` | **171.13** | 1.000× | 96.34% | 3.66% | 2.581 | 0 |
| 1 | 4 / 72 | `gsm8k` | `specsched_flash` | 168.20 | 0.983× | 97.31% | 2.69% | 2.583 | 0 |
| 1 | 4 / 72 | `ultrafeedback` | `uniform_flash` | **126.26** | 1.000× | 90.17% | 9.83% | 1.724 | 0 |
| 1 | 4 / 72 | `ultrafeedback` | `specsched_flash` | 125.14 | 0.991× | 93.66% | 6.34% | 1.723 | 0 |
| 2 | 4 / 40 | `humaneval` | `uniform_flash` | 282.13 | 1.000× | 92.97% | 11.18% | 2.267 | 0 |
| 2 | 4 / 40 | `humaneval` | `specsched_flash` | **282.39** | 1.001× | 95.50% | 6.88% | 2.316 | 0 |
| 2 | 4 / 40 | `alpaca` | `uniform_flash` | 218.80 | 1.000× | 85.27% | 24.58% | 1.522 | 0 |
| 2 | 4 / 40 | `alpaca` | `specsched_flash` | **226.14** | 1.034× | 90.46% | 15.94% | 1.609 | 0 |
| 2 | 4 / 40 | `gsm8k` | `uniform_flash` | **311.57** | 1.000× | 95.14% | 7.71% | 2.490 | 0 |
| 2 | 4 / 40 | `gsm8k` | `specsched_flash` | 311.29 | 0.999× | 96.80% | 4.63% | 2.523 | 0 |
| 2 | 4 / 40 | `ultrafeedback` | `uniform_flash` | 215.38 | 1.000× | 86.31% | 22.80% | 1.501 | 0 |
| 2 | 4 / 40 | `ultrafeedback` | `specsched_flash` | **220.78** | 1.025× | 91.11% | 14.90% | 1.579 | 0 |
| 4 | 5 / 6 | `humaneval` | `uniform_flash` | 429.16 | 1.000× | 66.03% | 70.94% | 1.930 | 0 |
| 4 | 5 / 6 | `humaneval` | `specsched_flash` | **470.02** | **1.095×** | 80.21% | 48.39% | 2.251 | 478 |
| 4 | 5 / 6 | `alpaca` | `uniform_flash` | 315.49 | 1.000× | 54.67% | 82.64% | 1.116 | 0 |
| 4 | 5 / 6 | `alpaca` | `specsched_flash` | **355.46** | **1.127×** | 70.12% | 66.78% | 1.380 | 377 |
| 4 | 5 / 6 | `gsm8k` | `uniform_flash` | 508.13 | 1.000× | 70.26% | 67.86% | 2.226 | 0 |
| 4 | 5 / 6 | `gsm8k` | `specsched_flash` | **564.46** | **1.111×** | 83.94% | 43.56% | 2.585 | 245 |
| 4 | 5 / 6 | `ultrafeedback` | `uniform_flash` | 313.36 | 1.000× | 55.46% | 83.07% | 1.093 | 0 |
| 4 | 5 / 6 | `ultrafeedback` | `specsched_flash` | **350.69** | **1.119×** | 70.77% | 65.72% | 1.366 | 434 |
| 8 | 4 / 15 | `humaneval` | `uniform_flash` | 879.88 | 1.000× | 84.87% | 61.48% | 2.066 | 0 |
| 8 | 4 / 15 | `humaneval` | `specsched_flash` | **920.90** | **1.047×** | 90.72% | 41.62% | 2.190 | 268 |
| 8 | 4 / 15 | `alpaca` | `uniform_flash` | 654.74 | 1.000× | 73.56% | 79.70% | 1.327 | 0 |
| 8 | 4 / 15 | `alpaca` | `specsched_flash` | **694.52** | **1.061×** | 81.88% | 66.41% | 1.465 | 468 |
| 8 | 4 / 15 | `gsm8k` | `uniform_flash` | 999.61 | 1.000× | 87.90% | 53.26% | 2.293 | 0 |
| 8 | 4 / 15 | `gsm8k` | `specsched_flash` | **1,029.44** | **1.030×** | 93.12% | 32.88% | 2.414 | 215 |
| 8 | 4 / 15 | `ultrafeedback` | `uniform_flash` | 659.58 | 1.000× | 74.26% | 80.54% | 1.312 | 0 |
| 8 | 4 / 15 | `ultrafeedback` | `specsched_flash` | **703.71** | **1.067×** | 83.09% | 65.71% | 1.458 | 252 |
| 16 | 2 / 20 | `humaneval` | `uniform_flash` | 1,383.92 | 1.000× | 94.09% | 47.60% | 1.397 | 0 |
| 16 | 2 / 20 | `humaneval` | `specsched_flash` | **1,396.29** | 1.009× | 95.74% | 34.65% | 1.417 | 1,310 |
| 16 | 2 / 20 | `alpaca` | `uniform_flash` | 1,185.52 | 1.000× | 86.78% | 80.28% | 1.031 | 0 |
| 16 | 2 / 20 | `alpaca` | `specsched_flash` | **1,196.07** | 1.009× | 89.72% | 72.20% | 1.059 | 235 |
| 16 | 2 / 20 | `gsm8k` | `uniform_flash` | 1,522.05 | 1.000× | 95.59% | 39.40% | 1.480 | 0 |
| 16 | 2 / 20 | `gsm8k` | `specsched_flash` | **1,544.86** | 1.015× | 96.83% | 26.31% | 1.497 | 138 |
| 16 | 2 / 20 | `ultrafeedback` | `uniform_flash` | 1,156.42 | 1.000× | 87.17% | 77.55% | 1.028 | 0 |
| 16 | 2 / 20 | `ultrafeedback` | `specsched_flash` | **1,189.93** | 1.029× | 90.34% | 69.15% | 1.069 | 1,075 |

Raw artifacts and summary JSON: `bench/results/per_dataset_512_decode-20261204/summary.json`.
