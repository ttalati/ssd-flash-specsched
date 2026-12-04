# 128-Prompt Budget Scaling (`0.5× / 1.0× / 2.0×`): `uniform_flash` vs. `specsched_flash`

Completed on 2026-12-04 (`bench/run_budget_scaling_128.py`, merged with `1.0×` optimal runs from `bench/run_recalc_budgets_128.py`) on 5× NVIDIA A100-SXM4-40GB GPUs (`0–3` Qwen3-32B TP=4 verifier, `4` Qwen3-0.6B async draft).

## Setup
- **Prompts:** `128` evaluation prompts evaluated independently per dataset (`32` each from `humaneval`, `alpaca`, `gsm8k`, `ultrafeedback`), `256` output tokens, greedy decoding, `ignore_eos=True`, `SSD_ALLOC_PRIOR=rawc`.
- **Budgets:** `0.5×`, `1.0×` (4-dataset-mean optimal), and `2.0×` of `MQ` for each `(B, K)`:
  - `(1, 4)`: `23 / 45 / 90`
  - `(2, 4)`: `14 / 28 / 56`
  - `(4, 4)`: `10 / 19 / 38`
  - `(8, 4)`: `7 / 13 / 26`
  - `(16, 2)`: `16 / 31 / 62`

## 4-Dataset Summary (Mean Cache Hit Rate & Pooled Decode-Only Throughput)

| `(B, K)` | Scale (`MQ`) | `uniform_flash` Hit | `uniform_flash` Pooled (`tok/s`) | `specsched_flash` Hit | `specsched_flash` Pooled (`tok/s`) | Hit-Rate Gain (`spec - unif`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `(1, 4)` | `0.5×` (`23`) | 84.33% | 140.71 | **89.45%** | 144.16 | +5.12 pp |
| `(1, 4)` | `1.0×` (`45`) | 89.81% | 143.90 | **93.48%** | **146.87** | +3.67 pp |
| `(1, 4)` | `2.0×` (`90`) | 93.66% | 146.38 | **95.89%** | 144.11 | +2.23 pp |
| `(2, 4)` | `0.5×` (`14`) | 79.73% | 237.06 | **87.06%** | 249.73 | +7.33 pp |
| `(2, 4)` | `1.0×` (`28`) | 87.46% | 251.88 | **91.81%** | **259.96** | +4.35 pp |
| `(2, 4)` | `2.0×` (`56`) | 91.91% | 258.84 | **94.74%** | 258.45 | +2.83 pp |
| `(4, 4)` | `0.5×` (`10`) | 74.68% | 410.19 | **83.60%** | 440.95 | +8.92 pp |
| `(4, 4)` | `1.0×` (`19`) | 83.28% | 440.44 | **89.11%** | **460.70** | +5.83 pp |
| `(4, 4)` | `2.0×` (`38`) | 89.19% | 442.03 | **92.86%** | 449.72 | +3.67 pp |
| `(8, 4)` | `0.5×` (`7`) | 71.01% | 721.08 | **80.27%** | 779.14 | +9.26 pp |
| `(8, 4)` | `1.0×` (`13`) | 79.22% | 769.66 | **86.16%** | **810.18** | +6.94 pp |
| `(8, 4)` | `2.0×` (`26`) | 86.59% | 792.97 | **91.23%** | 795.60 | +4.64 pp |
| `(16, 2)` | `0.5×` (`16`) | 89.27% | 1,273.55 | **91.98%** | 1,297.73 | +2.71 pp |
| `(16, 2)` | `1.0×` (`31`) | 93.08% | 1,308.76 | **95.09%** | **1,340.69** | +2.01 pp |
| `(16, 2)` | `2.0×` (`62`) | 95.63% | 1,012.18 | **96.74%** | 998.57 | +1.11 pp |

Raw artifacts and summary JSON: `bench/results/budget_scaling_05x_2x_128-20261204/summary.json`.
