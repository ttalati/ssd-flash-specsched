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

Pending. See the live run directory and its `monitor-status.json` while the
matrix is running; `summary_qwen.json` is written when all cells finish.
