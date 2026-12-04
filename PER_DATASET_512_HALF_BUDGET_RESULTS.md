# 512-Prompt Per-Dataset Half-Budget Decode-Only Results (Flash-SSD)

Run completed on 2026-12-04 (`bench/run_per_dataset_512_half_budget.py`) on 5× NVIDIA A100-SXM4-40GB GPUs (`0–3` Qwen3-32B TP=4 verifier, `4` Qwen3-0.6B async draft).

## Setup
- **Prompts:** All 512 evaluation prompts (`128` per dataset from `humaneval`, `alpaca`, `gsm8k`, and `ultrafeedback`), evaluated **separately per dataset** (`256` output tokens per prompt, greedy decoding, `ignore_eos=True`, `SSD_ALLOC_PRIOR=rawc`).
- **Metric:** Decode-only throughput (`decode_total_tokens / decode_total_time`, excluding prefill and tokenization).
- **Budgets (halved from [PER_DATASET_512_DECODE_RESULTS.md](PER_DATASET_512_DECODE_RESULTS.md)):**
  - `B=1`: `K=4, MQ=36` (half of `MQ=72`; `[8, 7, 7, 7, 7]`)
  - `B=2`: `K=4, MQ=20` (half of `MQ=40`; `[4, 4, 4, 4, 4]`)
  - `B=4`: At `K=5, MQ=6`, half budget (`3`) cannot fit uniform fan-out `>= 1` (`3 < 6`), so `K` was decreased to `K=4` (original fitting budget `MQ=24` from `budget_test.md`, half budget `MQ=12`). Both `(4, 4, 12)` (`[3, 3, 2, 2, 2]`) and `(4, 4, 24)` (`[5, 5, 5, 5, 4]`) were run.
  - `B=8`: `K=4, MQ=7` (half of `MQ=15`; `[2, 2, 1, 1, 1]`)
  - `B=16`: `K=2, MQ=10` (half of `MQ=20`; `[4, 3, 3]`)

## Per-Dataset Results

| Batch | `K` / `MQ` | Dataset | Arm | Decode-only (tok/s) | vs Uniform | Cache hit rate | Stall rate | Mean accepted draft tok/round | Mismatches vs uniform |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 / 36 | `humaneval` | `uniform_flash` | 159.33 | 1.000× | 91.93% | 8.07% | 2.411 | 0 |
| 1 | 4 / 36 | `humaneval` | `specsched_flash` | **161.40** | **1.013×** | 94.59% | 5.41% | 2.408 | 0 |
| 1 | 4 / 36 | `alpaca` | `uniform_flash` | 125.12 | 1.000× | 82.85% | 17.15% | 1.769 | 0 |
| 1 | 4 / 36 | `alpaca` | `specsched_flash` | **127.73** | **1.021×** | 88.38% | 11.62% | 1.765 | 0 |
| 1 | 4 / 36 | `gsm8k` | `uniform_flash` | 169.86 | 1.000× | 94.12% | 5.88% | 2.585 | 0 |
| 1 | 4 / 36 | `gsm8k` | `specsched_flash` | **170.90** | **1.006×** | 96.01% | 3.99% | 2.581 | 0 |
| 1 | 4 / 36 | `ultrafeedback` | `uniform_flash` | 123.56 | 1.000× | 84.08% | 15.92% | 1.728 | 0 |
| 1 | 4 / 36 | `ultrafeedback` | `specsched_flash` | **126.34** | **1.023×** | 89.58% | 10.42% | 1.728 | 0 |
| 2 | 4 / 20 | `humaneval` | `uniform_flash` | 274.70 | 1.000× | 88.37% | 19.03% | 2.172 | 0 |
| 2 | 4 / 20 | `humaneval` | `specsched_flash` | **283.67** | **1.033×** | 92.91% | 11.35% | 2.263 | 0 |
| 2 | 4 / 20 | `alpaca` | `uniform_flash` | 208.19 | 1.000× | 77.86% | 35.69% | 1.396 | 0 |
| 2 | 4 / 20 | `alpaca` | `specsched_flash` | **218.63** | **1.050×** | 84.92% | 24.97% | 1.518 | 0 |
| 2 | 4 / 20 | `gsm8k` | `uniform_flash` | 303.60 | 1.000× | 91.07% | 14.91% | 2.395 | 0 |
| 2 | 4 / 20 | `gsm8k` | `specsched_flash` | **309.29** | **1.019×** | 95.05% | 7.85% | 2.478 | 0 |
| 2 | 4 / 20 | `ultrafeedback` | `uniform_flash` | 205.42 | 1.000× | 78.48% | 35.16% | 1.373 | 0 |
| 2 | 4 / 20 | `ultrafeedback` | `specsched_flash` | **215.88** | **1.051×** | 85.98% | 23.38% | 1.500 | 0 |
| 4 | 4 / 12 | `humaneval` | `uniform_flash` | 480.54 | 1.000× | 83.23% | 43.79% | 2.053 | 0 |
| 4 | 4 / 12 | `humaneval` | `specsched_flash` | **502.75** | **1.046×** | 89.32% | 29.02% | 2.186 | 418 |
| 4 | 4 / 12 | `alpaca` | `uniform_flash` | 358.71 | 1.000× | 71.97% | 65.24% | 1.282 | 0 |
| 4 | 4 / 12 | `alpaca` | `specsched_flash` | **378.10** | **1.054×** | 79.69% | 51.70% | 1.403 | 566 |
| 4 | 4 / 12 | `gsm8k` | `uniform_flash` | 541.58 | 1.000× | 86.13% | 38.72% | 2.279 | 0 |
| 4 | 4 / 12 | `gsm8k` | `specsched_flash` | **567.75** | **1.048×** | 91.75% | 23.34% | 2.412 | 90 |
| 4 | 4 / 12 | `ultrafeedback` | `uniform_flash` | 356.41 | 1.000× | 72.72% | 62.90% | 1.306 | 0 |
| 4 | 4 / 12 | `ultrafeedback` | `specsched_flash` | **381.03** | **1.069×** | 80.91% | 49.41% | 1.444 | 442 |
| 4 | 4 / 24 | `humaneval` | `uniform_flash` | 507.52 | 1.000× | 89.66% | 27.94% | 2.192 | 0 |
| 4 | 4 / 24 | `humaneval` | `specsched_flash` | **520.17** | **1.025×** | 93.37% | 17.85% | 2.272 | 379 |
| 4 | 4 / 24 | `alpaca` | `uniform_flash` | 381.46 | 1.000× | 80.05% | 50.61% | 1.416 | 0 |
| 4 | 4 / 24 | `alpaca` | `specsched_flash` | **400.05** | **1.049×** | 86.40% | 36.87% | 1.520 | 459 |
| 4 | 4 / 24 | `gsm8k` | `uniform_flash` | 566.56 | 1.000× | 91.78% | 23.32% | 2.414 | 0 |
| 4 | 4 / 24 | `gsm8k` | `specsched_flash` | **581.61** | **1.027×** | 95.21% | 13.00% | 2.484 | 35 |
| 4 | 4 / 24 | `ultrafeedback` | `uniform_flash` | 383.07 | 1.000× | 81.13% | 49.12% | 1.445 | 0 |
| 4 | 4 / 24 | `ultrafeedback` | `specsched_flash` | **399.08** | **1.042×** | 87.60% | 34.19% | 1.555 | 404 |
| 8 | 4 / 7 | `humaneval` | `uniform_flash` | 809.38 | 1.000× | 74.97% | 80.44% | 1.852 | 0 |
| 8 | 4 / 7 | `humaneval` | `specsched_flash` | **877.83** | **1.085×** | 84.23% | 62.60% | 2.050 | 203 |
| 8 | 4 / 7 | `alpaca` | `uniform_flash` | 619.35 | 1.000× | 64.36% | 88.71% | 1.176 | 0 |
| 8 | 4 / 7 | `alpaca` | `specsched_flash` | **655.38** | **1.058×** | 73.69% | 79.66% | 1.327 | 406 |
| 8 | 4 / 7 | `gsm8k` | `uniform_flash` | 933.86 | 1.000× | 78.71% | 77.28% | 2.085 | 0 |
| 8 | 4 / 7 | `gsm8k` | `specsched_flash` | **993.37** | **1.064×** | 87.46% | 55.56% | 2.289 | 202 |
| 8 | 4 / 7 | `ultrafeedback` | `uniform_flash` | 613.86 | 1.000× | 64.76% | 89.22% | 1.158 | 0 |
| 8 | 4 / 7 | `ultrafeedback` | `specsched_flash` | **660.25** | **1.076×** | 73.97% | 81.85% | 1.305 | 159 |
| 16 | 2 / 10 | `humaneval` | `uniform_flash` | 1,324.44 | 1.000× | 89.67% | 69.02% | 1.342 | 0 |
| 16 | 2 / 10 | `humaneval` | `specsched_flash` | **1,361.01** | **1.028×** | 92.85% | 54.40% | 1.378 | 2,104 |
| 16 | 2 / 10 | `alpaca` | `uniform_flash` | 1,131.32 | 1.000× | 80.13% | 90.02% | 0.954 | 0 |
| 16 | 2 / 10 | `alpaca` | `specsched_flash` | **1,159.13** | **1.025×** | 84.10% | 86.38% | 1.001 | 213 |
| 16 | 2 / 10 | `gsm8k` | `uniform_flash` | 1,483.80 | 1.000× | 91.68% | 65.16% | 1.431 | 0 |
| 16 | 2 / 10 | `gsm8k` | `specsched_flash` | **1,515.32** | **1.021×** | 94.37% | 47.31% | 1.466 | 99 |
| 16 | 2 / 10 | `ultrafeedback` | `uniform_flash` | 1,115.79 | 1.000× | 79.99% | 89.22% | 0.952 | 0 |
| 16 | 2 / 10 | `ultrafeedback` | `specsched_flash` | **1,137.16** | **1.019×** | 84.49% | 84.67% | 1.000 | 1,324 |

Raw artifacts and summary JSON: `bench/results/per_dataset_512_half_budget-20261204/summary.json`.
