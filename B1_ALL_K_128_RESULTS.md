# Batch-Size-1 Sweep & Evaluation Across All Fitting `K` (`K = 1..4`)

Completed on 2026-12-05 (`bench/profile_b1_all_k.py` and `bench/run_b1_k_sweep_128.py`) on 5× NVIDIA A100-SXM4-40GB GPUs (`0–3` Qwen3-32B TP=4 verifier, `4` Qwen3-0.6B async draft).

## Setup
- **Batch size:** `B = 1`, `K ∈ {1..5}` (stopping when a `K` has no fitting budget).
- **Arms:** `uniform_noflash` (`flash_ssd=False`, `dynamic_mode="none"`), `uniform_flash` (`flash_ssd=True`, `dynamic_mode="none"`), and `specsched_flash` (`flash_ssd=True`, `dynamic_mode="intra_seq"`).
- **Evaluation:** `128` prompts evaluated independently per dataset (`32` each from `humaneval`, `alpaca`, `gsm8k`, `ultrafeedback`), `256` output tokens, greedy decoding, `SSD_ALLOC_PRIOR=rawc`, `SSD_RECORD_BRANCH_VECTORS=1` (`-O` worker).

## 1. Largest Fitting `K` & 4-Dataset Summary

- **`uniform_noflash`:** max fitting **`K = 3`** (`K=4, MQ=5` failed at `ratio = 1.0040`)
- **`uniform_flash`:** max fitting **`K = 4`** (`K=5, MQ=6` failed at `ratio = 1.0658`)
- **`specsched_flash`:** max fitting **`K = 4`** (`K=5, MQ=6` failed at `ratio = 1.0854`)

| `K` | Arm | `MQ` | Pooled Decode (`tok/s`) | Mean Hit Rate | Mean Stall Rate | Mean Acceptance Length | Mean Branches by Depth (`[k=0 .. k=K]`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `uniform_noflash` | 560 | 92.46 | 98.98% | 1.02% | 0.770 | `[280.00, 280.00]` |
| 1 | `uniform_flash` | 810 | **92.57** | 99.10% | 0.90% | 0.769 | `[405.00, 405.00]` |
| 1 | `specsched_flash` | 810 | 91.60 | **99.15%** | **0.85%** | 0.769 | `[461.32, 348.68]` |
| 2 | `uniform_noflash` | 256 | 113.93 | 97.96% | 2.04% | 1.347 | `[86.00, 85.00, 85.00]` |
| 2 | `uniform_flash` | 384 | **114.21** | 98.30% | 1.70% | 1.349 | `[128.00, 128.00, 128.00]` |
| 2 | `specsched_flash` | 350 | **114.21** | **98.56%** | **1.44%** | 1.349 | `[141.92, 116.27, 91.81]` |
| 3 | `uniform_noflash` | 32 | 131.27 | 89.97% | 10.03% | 1.813 | `[8.00, 8.00, 8.00, 8.00]` |
| 3 | `uniform_flash` | 180 | **134.91** | 96.77% | 3.23% | 1.814 | `[45.00, 45.00, 45.00, 45.00]` |
| 3 | `specsched_flash` | 180 | 134.74 | **97.54%** | **2.46%** | 1.814 | `[58.76, 48.37, 40.46, 32.42]` |
| 4 | `uniform_flash` | 70 | 145.41 | 92.55% | 7.45% | 2.161 | `[14.00, 14.00, 14.00, 14.00, 14.00]` |
| 4 | `specsched_flash` | 45 | **146.76** | **93.48%** | **6.52%** | **2.166** | `[12.79, 10.23, 8.44, 6.94, 6.60]` |

## 2. Per-Dataset `specsched_flash` Breakdown (`K = 1..4`) & Branch Allocation

| `K` / `MQ` | Dataset | Decode-only (`tok/s`) | Hit Rate | Stall Rate | Mean Acceptance Length | Mean Branches by Depth (`[k=0 .. k=K]`) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 / 810 | `humaneval` | 93.87 | 99.13% | 0.87% | 0.825 | `[474.46, 335.54]` |
| 1 / 810 | `alpaca` | 88.94 | 98.94% | 1.06% | 0.701 | `[445.69, 364.31]` |
| 1 / 810 | `gsm8k` | 95.69 | 99.28% | 0.72% | 0.845 | `[482.89, 327.11]` |
| 1 / 810 | `ultrafeedback` | 88.33 | 99.23% | 0.77% | 0.706 | `[444.84, 365.16]` |
| 2 / 350 | `humaneval` | 123.81 | 98.62% | 1.38% | 1.526 | `[143.78, 114.16, 92.05]` |
| 2 / 350 | `alpaca` | 105.06 | 97.97% | 2.03% | 1.142 | `[144.50, 109.99, 95.51]` |
| 2 / 350 | `gsm8k` | 124.54 | 98.91% | 1.09% | 1.552 | `[138.43, 125.90, 85.67]` |
| 2 / 350 | `ultrafeedback` | 106.39 | 98.73% | 1.27% | 1.176 | `[140.63, 116.34, 93.02]` |
| 3 / 180 | `humaneval` | 149.57 | 97.98% | 2.02% | 2.082 | `[59.89, 46.92, 40.32, 32.87]` |
| 3 / 180 | `alpaca` | 123.89 | 96.42% | 3.58% | 1.562 | `[60.23, 47.68, 39.79, 32.30]` |
| 3 / 180 | `gsm8k` | 151.42 | 98.33% | 1.67% | 2.124 | `[55.60, 49.63, 42.98, 31.79]` |
| 3 / 180 | `ultrafeedback` | 120.12 | 97.46% | 2.54% | 1.490 | `[58.90, 49.19, 39.26, 32.65]` |
| 4 / 45 | `humaneval` | 169.32 | 95.51% | 4.49% | 2.557 | `[12.77, 9.62, 8.39, 7.31, 6.91]` |
| 4 / 45 | `alpaca` | 130.78 | 90.12% | 9.88% | 1.807 | `[13.39, 10.32, 8.57, 6.37, 6.35]` |
| 4 / 45 | `gsm8k` | 171.99 | 96.64% | 3.36% | 2.595 | `[11.64, 10.13, 8.44, 7.78, 7.02]` |
| 4 / 45 | `ultrafeedback` | 126.77 | 91.65% | 8.35% | 1.705 | `[13.08, 10.66, 8.35, 6.59, 6.32]` |

Raw sweep summary: `bench/results/b1_all_k_sweep-20261205/profile-summary-b1-all-k.json`.  
Raw evaluation & branch distribution JSON: `bench/results/b1_all_k_eval_128-20261205/summary.json`.
