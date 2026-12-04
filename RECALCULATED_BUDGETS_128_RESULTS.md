# 128-Prompt Comparison at Recalculated Conservative & Mean Budgets (Flash-SSD)

Run completed on 2026-12-04 (`bench/run_recalc_budgets_128.py`) on 5× NVIDIA A100-SXM4-40GB GPUs (`0–3` Qwen3-32B TP=4 verifier, `4` Qwen3-0.6B async draft).

## Setup
- **Prompts:** 128 interleaved evaluation prompts (`32` per dataset from `humaneval`, `alpaca`, `gsm8k`, `ultrafeedback`), `256` output tokens per prompt, greedy decoding, `ignore_eos=True`, `SSD_ALLOC_PRIOR=rawc`.
- **Budgets:** Recalculated from the 512-prompt timing interpolation so `specsched_flash` fits cleanly inside `target_verify_median_ms` (`≤ 99%`):
  - **Conservative:** worst-case dataset (`humaneval`) `draft_round_overlap_median_ms ≤ 0.99 × verify`.
  - **Mean:** 4-dataset mean `draft_round_overlap_median_ms ≤ 0.99 × verify`.
- **Arms:** `uniform_flash` (`dynamic_mode="none"`, `flash_ssd=True`) vs. `specsched_flash` (`dynamic_mode="intra_seq"`, `flash_ssd=True`) at matched `(B, K, MQ)`.

## Results

| Batch | `K` / `MQ` | Budget kind | Arm | Decode-only (tok/s) | vs Uniform | E2E (tok/s) | Cache hit rate | Stall rate | Mean accepted draft tok/round | Verify median (ms) | Draft overlap median (ms) | Mismatches vs uniform |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 / 39 | conservative | `uniform_flash` | 143.54 | 1.000× | 134.05 | 88.18% | 11.82% | 2.110 | 18.51 | 17.00 | 0 |
| 1 | 4 / 39 | conservative | `specsched_flash` | **146.23** | **1.019×** | 136.42 | 92.43% | 7.57% | 2.110 | 18.52 | 17.85 | 0 |
| 1 | 4 / 45 | mean | `uniform_flash` | 143.85 | 1.000× | 134.28 | 89.25% | 10.75% | 2.109 | 18.52 | 17.26 | 0 |
| 1 | 4 / 45 | mean | `specsched_flash` | **146.57** | **1.019×** | 136.65 | 93.15% | 6.85% | 2.112 | 18.53 | 18.07 | 0 |
| 2 | 4 / 24 | conservative | `uniform_flash` | 231.12 | 1.000× | 217.55 | 84.88% | 23.90% | 1.836 | 18.93 | 17.33 | 0 |
| 2 | 4 / 24 | conservative | `specsched_flash` | **241.02** | **1.043×** | 226.54 | 90.13% | 15.59% | 1.933 | 18.94 | 18.14 | 0 |
| 2 | 4 / 28 | mean | `uniform_flash` | 233.39 | 1.000× | 219.64 | 86.45% | 21.49% | 1.868 | 18.96 | 17.68 | 0 |
| 2 | 4 / 28 | mean | `specsched_flash` | **241.31** | **1.034×** | 226.85 | 91.14% | 13.97% | 1.949 | 18.96 | 18.72 | 0 |
| 4 | 4 / 16 | conservative | `uniform_flash` | 403.13 | 1.000× | 381.42 | 81.28% | 45.52% | 1.777 | 19.52 | 17.83 | 0 |
| 4 | 4 / 16 | conservative | `specsched_flash` | **423.68** | **1.051×** | 400.06 | 87.35% | 33.00% | 1.883 | 19.51 | 18.76 | 1,277 |
| 4 | 4 / 19 | mean | `uniform_flash` | 409.44 | 1.000× | 387.12 | 82.79% | 42.64% | 1.805 | 19.53 | 18.43 | 0 |
| 4 | 4 / 19 | mean | `specsched_flash` | **427.08** | **1.043×** | 403.18 | 88.78% | 29.16% | 1.911 | 19.52 | 19.43 | 855 |
| 8 | 4 / 10 | conservative | `uniform_flash` | 663.30 | 1.000× | 632.87 | 73.59% | 77.90% | 1.636 | 20.60 | 19.10 | 0 |
| 8 | 4 / 10 | conservative | `specsched_flash` | **723.05** | **1.090×** | 687.63 | 82.87% | 62.86% | 1.809 | 20.60 | 20.06 | 1,085 |
| 8 | 4 / 13 | mean | `uniform_flash` | 693.37 | 1.000× | 660.08 | 78.16% | 71.07% | 1.723 | 20.64 | 19.61 | 0 |
| 8 | 4 / 13 | mean | `specsched_flash` | **733.12** | **1.057×** | 695.77 | 85.58% | 54.94% | 1.859 | 20.65 | 20.56 | 589 |
| 16 | 2 / 30 | conservative | `uniform_flash` | 1,231.53 | 1.000× | 1,177.50 | 92.74% | 56.92% | 1.253 | 20.99 | 19.76 | 0 |
| 16 | 2 / 30 | conservative | `specsched_flash` | **1,270.20** | **1.031×** | 1,212.91 | 94.75% | 44.20% | 1.279 | 20.97 | 20.74 | 286 |
| 16 | 2 / 31 | mean | `uniform_flash` | 1,224.92 | 1.000× | 1,167.77 | 92.90% | 56.27% | 1.254 | 21.04 | 19.76 | 0 |
| 16 | 2 / 31 | mean | `specsched_flash` | **1,257.75** | **1.027×** | 1,201.56 | 94.88% | 43.01% | 1.280 | 20.97 | 20.88 | 302 |

Raw artifacts and summary JSON: `bench/results/recalc_budgets_128-20261204/summary.json`.

## Non-Interleaved Per-Dataset Mean-Budget Results (`32` prompts × 4 datasets)

Run with `bench/run_recalc_budgets_128.py` (default `--per-dataset --kind mean`) evaluating each dataset independently (`humaneval`, `alpaca`, `gsm8k`, `ultrafeedback`, `32` prompts each, `256` output tokens).

### 4-Dataset Pooled & Mean-of-Datasets Averages

| Batch | `K` / `MQ` | Arm | Pooled decode-only (tok/s) | vs Uniform (pooled) | Mean-of-datasets (tok/s) | Mean cache hit | Mean accepted draft tok/round |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 / 45 | `uniform_flash` | 143.90 | 1.000× | 147.22 | 89.81% | 2.163 |
| 1 | 4 / 45 | `specsched_flash` | **146.87** | **1.021×** | **149.81** | 93.48% | 2.166 |
| 2 | 4 / 28 | `uniform_flash` | 251.88 | 1.000× | 259.47 | 87.46% | 1.947 |
| 2 | 4 / 28 | `specsched_flash` | **259.96** | **1.032×** | **266.80** | 91.81% | 2.023 |
| 4 | 4 / 19 | `uniform_flash` | 440.44 | 1.000× | 455.01 | 83.28% | 1.857 |
| 4 | 4 / 19 | `specsched_flash` | **460.70** | **1.046×** | **474.75** | 89.11% | 1.958 |
| 8 | 4 / 13 | `uniform_flash` | 769.66 | 1.000× | 797.34 | 79.22% | 1.791 |
| 8 | 4 / 13 | `specsched_flash` | **810.18** | **1.053×** | **839.10** | 86.16% | 1.919 |
| 16 | 2 / 31 | `uniform_flash` | 1,308.76 | 1.000× | 1,326.64 | 93.08% | 1.282 |
| 16 | 2 / 31 | `specsched_flash` | **1,340.69** | **1.024×** | **1,357.21** | 95.09% | 1.307 |

Raw artifacts and summary JSON: `bench/results/recalc_mean_per_dataset_128-20261204/summary.json`, and budget-tier comparison notebook: `bench/specsched_budget_tiers.ipynb`.
