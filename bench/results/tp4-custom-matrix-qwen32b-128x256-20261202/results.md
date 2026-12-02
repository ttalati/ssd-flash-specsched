# Custom engine Qwen3-32B TP=4 matrix (128 prompts × 256 tokens)

Completed both custom-engine autoregressive (AR) and synchronous speculative decoding (SD) for every batch size B=1, 2, 4, 8, 16. Each cell used all 128 prompts (32 each from HumanEval, Alpaca, GSM8K, and UltraFeedback), 256 output tokens per prompt, greedy sampling, and one measured repetition. SD used Qwen3-0.6B with K=5.

The prompts were converted exactly as in the SGLang/vLLM client path: dataset token IDs → decoded text (skip special tokens, first 128 IDs) → re-encoded token IDs. All ten custom cells record 7,669 prompt tokens and the same token-ID SHA-256. This matches the SGLang/vLLM matrix’s recorded 7,669 prompt tokens. The original custom pilot that passed source token IDs directly is preserved separately under `bench/results/tp4-custom-matrix-qwen32b-128x256-direct-tokenids-20261202/` and is not used for the comparison below.

## Decode-only throughput

Custom output-normalized throughput uses `(32768 generated completion tokens − 128 first tokens) / custom decode time`, matching the SGLang/vLLM numerator. The custom engine’s internal `decode_total_tokens` also counts speculative verification work, so its internal metric is listed separately below.

| Batch | Custom AR | Custom SD (output-normalized) | SGLang AR | SGLang SD | vLLM AR | vLLM SD |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 62.80 | 101.87 | 60.75 | 106.23 | 59.93 | 16.85 |
| 2 | 119.83 | 188.06 | 121.27 | 178.38 | 117.09 | 30.55 |
| 4 | 222.55 | 348.07 | 237.78 | 325.96 | 232.59 | 51.30 |
| 8 | 434.38 | 669.19 | 463.52 | 593.18 | 456.83 | 95.75 |
| 16 | 830.94 | 1070.36 | 880.95 | not run | not run | not run |

Rates are tok/s. External engine matrix cells report decode-only throughput with 32,640 output decode tokens. For custom cells, the displayed output-normalized number uses the same 32,640 token numerator and the custom engine’s decode-only timer.

## Custom run details

| Batch | Mode | Internal decode tok/s | Output-normalized tok/s | Decode time (s) | End-to-end tok/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | AR | 62.80 | 62.80 | 519.73 | 62.78 |
| 1 | Sync-SD, K=5 | 102.96 | 101.87 | 320.40 | 101.04 |
| 2 | AR | 119.83 | 119.83 | 272.40 | 119.37 |
| 2 | Sync-SD, K=5 | 190.04 | 188.06 | 173.56 | 184.68 |
| 4 | AR | 222.55 | 222.55 | 146.67 | 220.36 |
| 4 | Sync-SD, K=5 | 351.58 | 348.07 | 93.77 | 336.21 |
| 8 | AR | 434.38 | 434.38 | 75.14 | 424.74 |
| 8 | Sync-SD, K=5 | 676.18 | 669.19 | 48.78 | 611.64 |
| 16 | AR | 830.94 | 830.94 | 39.28 | 794.14 |
| 16 | Sync-SD, K=5 | 1081.28 | 1070.36 | 30.49 | 885.00 |

Every cell produced 128 requests × 256 completion tokens (32,768 completion tokens total). The output-normalized decode count is 32,640. The prompt-token-ID hash in every cell is `d1d6d4706550a089a0dda9bd28a1fc7343b08b5dbe226bf6c5fab63da442c0b3`.

The custom engine warms model kernels and captures CUDA graphs during engine initialization; the SGLang/vLLM clients additionally issue one untimed full-batch request before the timed loop. All reported decode timers exclude prefill. The run used GPUs 3–6, each NVIDIA A100-SXM4-40GB. These are one-run point estimates without confidence intervals.

Raw per-cell JSON, logs, and the manifest are in this directory. The original SGLang/vLLM report is [EXPERIMENT_ENGINE_FULL_MATRIX.md](../../../EXPERIMENT_ENGINE_FULL_MATRIX.md).
