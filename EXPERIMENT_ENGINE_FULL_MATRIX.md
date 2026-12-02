# Qwen3-32B SGLang and vLLM full batch matrix

## Workload

- Target: Qwen3-32B BF16; draft: Qwen3-0.6B for speculative decoding.
- Engines and modes: SGLang autoregressive and standalone draft speculative
  decoding; vLLM autoregressive and draft-model speculative decoding.
- Batch sizes: 1, 2, 4, 8, and 16; one measured run per cell.
- Prompts: 128 total, using 32 prompts from each of HumanEval, Alpaca, GSM8K,
  and UltraFeedback, loaded in the benchmark's established `--all` order.
- Generation: greedy (`temperature=0`), EOS ignored, 256 output tokens per
  prompt. Decode-only throughput is reported separately from end-to-end
  completion throughput.
- Speculative lookahead: K=5. Tensor parallelism: TP=4 on four A100 GPUs.

This matrix has 20 cells. Every cell runs the same full 128-prompt workload;
prompts are not divided among GPUs. The monitor waits until four GPUs have at
most 2 GiB allocated, then uses the first four available devices. The run uses
the existing isolated SGLang and vLLM environments and keeps raw JSON results
and per-cell logs under `bench/results/tp4-engine-matrix-qwen32b-128x256-20261202/`.

## Results

The initial 512-prompt attempt was stopped during the first cell after 51 of
512 requests because the projected runtime across all 20 cells was several
hours. Those partial measurements are not part of this matrix. The replacement
run uses 128 prompts per cell.

The run was stopped at the requested checkpoint after SGLang batch-8 AR and
speculative results were collected. The runner had continued through all four
batch-8 arms and completed SGLang batch-16 AR before the stop took effect. It
was in SGLang batch-16 speculative decoding when stopped. Thus, 17 of the 20
matrix cells have completed results; batch-16 SGLang speculative has no result
JSON, and batch-16 vLLM AR and speculative were not started. All matrix
processes were stopped; the GPUs were idle in the immediate post-stop check.

Decode-only throughput (tok/s; 128 prompts × 256 output tokens):

| Batch | SGLang AR | SGLang speculative | vLLM AR | vLLM speculative |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 60.75 | 106.23 | 59.93 | 16.85 |
| 2 | 121.27 | 178.38 | 117.09 | 30.55 |
| 4 | 237.78 | 325.96 | 232.59 | 51.30 |
| 8 | 463.52 | 593.18 | 456.83 | 95.75 |
| 16 | 880.95 | Stopped before result | Not run | Not run |

Each completed JSON records 128 requests and 32,640 decode tokens. The raw
per-cell JSON and logs, an interim `summary_qwen.json`, and the final monitor
status are in `bench/results/tp4-engine-matrix-qwen32b-128x256-20261202/`.
The interim summary contains completed cells only and is not a complete 20-cell
matrix.

For context, the earlier TP=4 custom-engine benchmark is summarized in
`OPTIMIZATIONS_TP4_ENGINE.md`; its optimized custom-engine AR/speculative
throughputs were B1 62.71/108.50, B2 119.01/197.78, B4 221.47/347.94, B8
430.89/623.04, and B16 822.93/931.30 tok/s. That run used 32 prompts and 512
output tokens, so comparisons with this 128-prompt, 256-token matrix are
directional.
