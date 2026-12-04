# Qwen3-32B TP=4 engine comparison matrix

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

## SGLang and vLLM results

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
| 16 | 880.95 | 1,024.23 | Not run | Not run |

*(Note: `B=16` SGLang speculative was subsequently completed on 2026-12-04 using `--mem_frac 0.65` on GPUs `0–3`: `1,024.23 tok/s` decode-only, `998.70 tok/s` E2E, saved in `bench/results/tp4-sglang-sd-b16-20261204/qwen_b16_sglang_sd_rep1.json`.)*

Each completed JSON records 128 requests and 32,640 decode tokens. The raw
per-cell JSON and logs, an interim `summary_qwen.json`, and the final monitor
status are in `bench/results/tp4-engine-matrix-qwen32b-128x256-20261202/`.
The interim summary contains completed cells only and is not a complete 20-cell
matrix.

## Custom engine results

The custom engine completed all ten AR and synchronous speculative cells on
the same 128-prompt, 256-output-token workload, with K=5 for speculative
decoding. The prompts were round-tripped through text exactly as in the
SGLang/vLLM clients: decode the dataset token IDs with special tokens skipped,
truncate to 128 IDs, then re-encode. All custom cells record 7,669 prompt
tokens and the same prompt-token-ID hash. This matches the prompt token total
recorded by SGLang and vLLM.

The custom engine's internal speculative `decode_total_tokens` includes
verification work and can exceed output tokens. The custom SD column below is
therefore normalized to the same numerator used by SGLang/vLLM:
`(completion tokens - request count) / decode time`. The custom internal metric
is also preserved in the per-cell JSON and in
[`the custom result report`](bench/results/tp4-custom-matrix-qwen32b-128x256-20261202/results.md).

| Batch | Custom AR | Custom SD, output-normalized | SGLang AR | SGLang SD | vLLM AR | vLLM SD |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 62.80 | 101.87 | 60.75 | 106.23 | 59.93 | 16.85 |
| 2 | 119.83 | 188.06 | 121.27 | 178.38 | 117.09 | 30.55 |
| 4 | 222.55 | 348.07 | 237.78 | 325.96 | 232.59 | 51.30 |
| 8 | 434.38 | 669.19 | 463.52 | 593.18 | 456.83 | 95.75 |
| 16 | 830.94 | 1,070.36 | 880.95 | Not completed | Not run | Not run |

All values are decode-only tok/s. The custom matrix used GPUs 3–6 and one
repetition per cell. Its raw JSON, logs, and prompt hash manifest are in
`bench/results/tp4-custom-matrix-qwen32b-128x256-20261202/`. The earlier custom
engine run used 32 prompts and 512 output tokens; its results remain documented
in `OPTIMIZATIONS_TP4_ENGINE.md` and are not used in this aligned comparison.
