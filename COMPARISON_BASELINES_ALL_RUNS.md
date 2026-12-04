# Comparison baseline results across runs

This report gathers the three scheduler comparison runs and the separate
autoregressive/speculative engine baselines. Measurements are single-run
throughput point estimates; workloads differ across sections, so compare within
each section unless its workload details match.

## Scheduler comparison: initial 128 prompts

The initial run used 128 held-out prompts (32 from each of four datasets),
256 generated tokens per prompt, and batch sizes 1, 2, 4, 8, and 16. Its full
results, including cache counts, fan-out vectors, and correctness details, are
in [the original results report](EXPERIMENT_COMPARISON_AGAINST_BASELINES_RESULTS.md).

| Batch | Arm | K / budget rows | Throughput (tok/s) | Cache hit rate | Exact vs uniform |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | Uniform | 4 / 6 | 118.23 | 61.77% | baseline |
| 1 | Geometric | 4 / 6 | 118.16 | 61.77% | yes |
| 1 | SpecSched Flash | 4 / 72 | 129.18 | 95.06% | yes |
| 1 | Global auction Flash | 4 / 60 | 129.00 | 94.39% | yes |
| 2 | Uniform | 3 / 16 | 194.68 | 84.09% | baseline |
| 2 | Geometric | 3 / 16 | 90.95 | 96.10% | yes |
| 2 | SpecSched Flash | 3 / 118 | 205.26 | 96.98% | yes |
| 2 | Global auction Flash | 3 / 120 | 207.56 | 97.07% | yes |
| 4 | Uniform | 3 / 12 | 344.04 | 81.25% | baseline |
| 4 | Geometric | 3 / 12 | 172.29 | 94.86% | yes |
| 4 | SpecSched Flash | 3 / 64 | 372.96 | 95.89% | yes |
| 4 | Global auction Flash | 3 / 60 | 370.30 | 95.97% | yes |
| 8 | Uniform | 3 / 8 | 316.67 | 87.44% | baseline |
| 8 | Geometric | 3 / 8 | 587.63 | 76.44% | no |
| 8 | SpecSched Flash | 3 / 32 | 633.20 | 93.29% | no |
| 8 | Global auction Flash | 3 / 32 | 648.11 | 94.56% | no |
| 16 | Uniform | 2 / 15 | 1,014.43 | 88.04% | baseline |
| 16 | Geometric | 2 / 15 | 572.95 | 96.08% | no |
| 16 | SpecSched Flash | 2 / 20 | 1,019.59 | 92.66% | no |
| 16 | Global auction Flash | 2 / 21 | 1,038.52 | 94.46% | no |

The initial run's high-batch mismatches were not adjudicated. Its raw results
and original analysis are preserved under
[`bench/results/comparison_against_baselines-full-20261201/`](bench/results/comparison_against_baselines-full-20261201/).

## Scheduler comparison: remaining 384 prompts

This continuation used prompt indices 128–511, 256 output tokens per prompt,
one repetition, and the same arm budgets. The first 128 outputs were retained
from the initial run, giving a 512-prompt combined B=1 set. The B=2,4,8,16
continuation was separately run on all 384 prompts; do not treat it as a
512-prompt measurement.

### Batch size 1, 384-prompt continuation

| Arm | Throughput (tok/s) | Cache hit rate | Cache stall rate | Extension output vs uniform |
| --- | ---: | ---: | ---: | --- |
| Uniform | 105.60 | 61.27% | 38.73% | baseline |
| Geometric | 101.32 | 61.27% | 38.73% | exact |
| SpecSched, no Flash | 46.87 | 92.86% | 7.14% | exact |
| SpecSched, Flash | 126.62 | 94.80% | 5.20% | exact |
| Global auction, Flash | 126.36 | 94.19% | 5.81% | exact |

The independently repeated no-Flash run measured 116.57 tok/s, 71.91% cache
hit rate, and 28.09% batch stall rate; its output matched the original
continuation. The large spread is a warning that the 46.87 tok/s no-Flash
measurement is not representative of the repeat.

### Batch sizes 2, 4, 8, and 16, 384-prompt continuation

| Batch | Arm | K / budget rows | Throughput (tok/s) | Cache hit rate | Stall rate | Exact vs uniform |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 2 | Uniform | 3 / 16 | 191.97 | 84.38% | 25.39% | baseline |
| 2 | Geometric | 3 / 16 | 90.46 | 96.18% | 7.09% | yes |
| 2 | SpecSched Flash | 3 / 118 | 204.12 | 97.02% | 4.42% | yes |
| 2 | Global auction Flash | 3 / 120 | 203.74 | 97.13% | 4.21% | yes |
| 4 | Uniform | 3 / 12 | 332.57 | 81.04% | 47.55% | baseline |
| 4 | Geometric | 3 / 12 | 172.18 | 94.60% | 18.83% | yes |
| 4 | SpecSched Flash | 3 / 64 | 363.91 | 95.60% | 11.75% | yes |
| 4 | Global auction Flash | 3 / 60 | 366.58 | 95.91% | 10.55% | yes |
| 8 | Uniform | 3 / 8 | 316.08 | 86.59% | 66.64% | baseline |
| 8 | Geometric | 3 / 8 | 579.21 | 76.06% | 77.09% | no (1,496 tokens) |
| 8 | SpecSched Flash | 3 / 32 | 631.80 | 93.13% | 32.07% | no (1,438 tokens) |
| 8 | Global auction Flash | 3 / 32 | 643.07 | 94.16% | 26.52% | no (1,365 tokens) |
| 16 | Uniform | 2 / 15 | 1,001.96 | 87.82% | 76.01% | baseline |
| 16 | Geometric | 2 / 15 | 570.55 | 96.06% | 43.22% | no (3,089 tokens) |
| 16 | SpecSched Flash | 2 / 20 | 1,001.03 | 92.71% | 56.18% | no (2,259 tokens) |
| 16 | Global auction Flash | 2 / 21 | 1,027.39 | 94.26% | 46.51% | no (2,262 tokens) |

Full run artifacts: [`B=1 continuation`](bench/results/comparison_against_baselines-b1-remaining384-20261201/)
and [`B=2–16 continuation`](bench/results/comparison_against_baselines-b2-16-remaining384-20261202/).

## Scheduler comparison: latest 128-prompt acceptance study

This follow-up added mean accepted draft tokens per verifier round and
conditional acceptance by draft position, alongside throughput, cache hit
rate, batch stall rate, and output comparison. The tested cells are B=1,
K=1–4; B=2,4,8 with K=3; and B=16 with K=2. Output length was 256 tokens.

| Batch | K | Arm | Throughput (tok/s) | Cache hit rate | Stall rate | Mean accepted draft tokens / verifier round | Exact vs uniform |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | Uniform | 85.74 | 98.99% | 1.01% | 0.763 | baseline |
| 1 | 1 | SpecSched Flash | 82.83 | 99.12% | 0.88% | 0.763 | yes |
| 1 | 1 | Global auction Flash | 82.70 | 99.12% | 0.88% | 0.763 | yes |
| 1 | 2 | Uniform | 105.42 | 97.92% | 2.08% | 1.337 | baseline |
| 1 | 2 | SpecSched Flash | 101.72 | 98.56% | 1.44% | 1.334 | yes |
| 1 | 2 | Global auction Flash | 101.66 | 98.54% | 1.46% | 1.334 | yes |
| 1 | 3 | Uniform | 120.52 | 89.64% | 10.36% | 1.787 | baseline |
| 1 | 3 | SpecSched Flash | 118.53 | 97.86% | 2.14% | 1.788 | yes |
| 1 | 3 | Global auction Flash | 118.53 | 97.67% | 2.33% | 1.788 | yes |
| 1 | 4 | Uniform | 118.71 | 61.77% | 38.23% | 2.122 | baseline |
| 1 | 4 | SpecSched Flash | 130.21 | 95.06% | 4.94% | 2.120 | yes |
| 1 | 4 | Global auction Flash | 129.98 | 94.39% | 5.61% | 2.123 | yes |
| 2 | 3 | Uniform | 194.51 | 84.09% | 25.55% | 1.545 | baseline |
| 2 | 3 | SpecSched Flash | 207.33 | 96.98% | 4.41% | 1.743 | yes |
| 2 | 3 | Global auction Flash | 207.61 | 97.07% | 4.27% | 1.744 | yes |
| 4 | 3 | Uniform | 344.34 | 81.25% | 47.32% | 1.504 | baseline |
| 4 | 3 | SpecSched Flash | 373.38 | 95.89% | 10.83% | 1.730 | yes |
| 4 | 3 | Global auction Flash | 374.57 | 95.97% | 10.55% | 1.732 | yes |
| 8 | 3 | Uniform | 585.30 | 76.01% | 76.82% | 1.422 | baseline |
| 8 | 3 | SpecSched Flash | 640.14 | 93.29% | 30.18% | 1.692 | no (20 prompts / 778 tokens) |
| 8 | 3 | Global auction Flash | 652.76 | 94.56% | 24.91% | 1.715 | no (20 prompts / 841 tokens) |
| 16 | 2 | Uniform | 1,018.50 | 88.04% | 74.60% | 1.199 | baseline |
| 16 | 2 | SpecSched Flash | 1,021.53 | 92.66% | 57.06% | 1.249 | no (15 prompts / 247 tokens) |
| 16 | 2 | Global auction Flash | 1,042.42 | 94.46% | 46.21% | 1.267 | no (19 prompts / 334 tokens) |

The full per-position acceptance table and the exact branch-allocation data are
in [`the acceptance report`](bench/results/global_fairness_acceptance_128_20261202/results.md).
Its [Jupyter notebook](bench/results/global_fairness_acceptance_128_20261202/branch_allocation_profiles.ipynb)
contains one chart cell per batch/K cell. Each run JSON preserves generated
tokens and allocation distributions.

## Scheduler comparison: decode-only Flash-SSD (B=1–16)

This run modified `ssd/engine/step.py` (`SpecDecodeStep.decode` returning
committed completion tokens) and `bench/run_comparison_baselines.py` to measure
decode-only throughput (`decode_total_tokens / decode_total_time`, excluding
prefill and tokenization), matching the denominator used by the AR/SD engine
baselines. It ran 128 held-out prompts (32 per dataset), 256 output tokens per
prompt, greedy decoding (`SSD_ALLOC_PRIOR=rawc`), and `flash_ssd=True` for both
`Uniform` (`dynamic_mode="none"`) and `SpecSched` (`dynamic_mode="intra_seq"`)
at SpecSched's measured optimal Flash-SSD budgets (`B=1: K=4/MQ=72`,
`B=2: K=3/MQ=118`, `B=4: K=3/MQ=64`, `B=8: K=3/MQ=32`, `B=16: K=2/MQ=20`).

| Batch | `K` / `MQ` | Arm | Decode-only (tok/s) | vs Uniform | E2E (tok/s) | Cache hit rate | Stall rate | Mean accepted draft tok/round | Verify median (ms) | Draft overlap median (ms) | Exact vs uniform |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 4 / 72 | Uniform Flash | **141.56** | 1.000× | 132.29 | 92.45% | 7.55% | 2.107 | 18.55 | 18.49 | baseline |
| 1 | 4 / 72 | SpecSched Flash | 138.38 | 0.978× | 129.53 | 94.99% | 5.01% | 2.105 | 18.56 | 18.37 | yes (0 mismatches) |
| 2 | 3 / 118 | Uniform Flash | **225.39** | 1.000× | 212.70 | 95.78% | 6.58% | 1.720 | 18.78 | 18.29 | baseline |
| 2 | 3 / 118 | SpecSched Flash | 219.57 | 0.974× | 207.13 | 96.96% | 4.46% | 1.739 | 18.77 | 18.33 | yes (0 mismatches) |
| 4 | 3 / 64 | Uniform Flash | **395.81** | 1.000× | 374.88 | 94.03% | 16.54% | 1.696 | 19.42 | 18.62 | baseline |
| 4 | 3 / 64 | SpecSched Flash | 388.43 | 0.981× | 368.31 | 95.74% | 11.17% | 1.722 | 19.46 | 18.68 | yes (0 mismatches) |
| 8 | 3 / 32 | Uniform Flash | 671.31 | 1.000× | 639.47 | 90.19% | 43.39% | 1.639 | 20.35 | 18.58 | baseline |
| 8 | 3 / 32 | SpecSched Flash | **673.40** | 1.003× | 642.99 | 93.33% | 30.78% | 1.686 | 20.31 | 18.70 | no (316 tokens differ) |
| 16 | 2 / 20 | Uniform Flash | **1,058.45** | 1.000× | 1,017.19 | 90.49% | 66.92% | 1.225 | 21.05 | 17.14 | baseline |
| 16 | 2 / 20 | SpecSched Flash | 1,053.91 | 0.996× | 1,014.68 | 92.99% | 54.22% | 1.254 | 21.03 | 17.18 | no (316 tokens differ) |

Raw artifacts and summary are in `bench/results/decode_only_b124-20261203/summary.json`.

## Autoregressive and speculative engine baselines

These are standalone Qwen3-32B, TP=4 measurements with K=5. The custom engine
was subsequently run on the same 128-prompt, 256-token workload with matching
prompt construction. The earlier 32-prompt, 512-token measurement is retained
below as historical context.

### SGLang and vLLM: 128 prompts × 256 tokens

| Batch | SGLang AR | SGLang speculative | vLLM AR | vLLM speculative |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 60.75 | 106.23 | 59.93 | 16.85 |
| 2 | 121.27 | 178.38 | 117.09 | 30.55 |
| 4 | 237.78 | 325.96 | 232.59 | 51.30 |
| 8 | 463.52 | 593.18 | 456.83 | 95.75 |
| 16 | 880.95 | 1,024.23 | not run | not run |

All values are decode-only tok/s. The `B=1..8` SGLang/vLLM cells and `B=16` SGLang AR cell are from `bench/results/tp4-engine-matrix-qwen32b-128x256-20261202/`, while `B=16` SGLang speculative (`1,024.23 tok/s`, `--mem_frac 0.65`) was completed separately in `bench/results/tp4-sglang-sd-b16-20261204/qwen_b16_sglang_sd_rep1.json` (`B=16` vLLM cells were not run). See [`the full matrix report`](EXPERIMENT_ENGINE_FULL_MATRIX.md).

### Custom engine: aligned 128-prompt × 256-token run

These custom-engine cells match the SGLang/vLLM prompt token total (7,669) and
prompt-token-ID hash. Speculative decoding used Qwen3-0.6B with K=5. The custom
engine's internal speculative counter includes verification work, so the SD
throughput below uses output decode tokens divided by decode time, matching the
SGLang/vLLM numerator. End-to-end rates and internal counter rates are in
[`the detailed custom report`](bench/results/tp4-custom-matrix-qwen32b-128x256-20261202/results.md).

| Batch | Custom AR | Custom SD (output-normalized) | SGLang AR | SGLang SD | vLLM AR | vLLM SD |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 62.80 | 101.87 | 60.75 | 106.23 | 59.93 | 16.85 |
| 2 | 119.83 | 188.06 | 121.27 | 178.38 | 117.09 | 30.55 |
| 4 | 222.55 | 348.07 | 237.78 | 325.96 | 232.59 | 51.30 |
| 8 | 434.38 | 669.19 | 463.52 | 593.18 | 456.83 | 95.75 |
| 16 | 830.94 | 1,070.36 | 880.95 | not completed | not run | not run |

Rates are decode-only tok/s. All custom cells used 128 prompts × 256 output
tokens, one repetition, and K=5 for speculative decoding. See the [matrix
report](EXPERIMENT_ENGINE_FULL_MATRIX.md) and the custom run's raw per-cell
artifacts in `bench/results/tp4-custom-matrix-qwen32b-128x256-20261202/`.

### Custom engine without the BF16 GEMV extension (`SSD_FAST_GEMV=0`)

The custom engine's `SSD_FAST_GEMV` extension speeds up only paths that SSD
never runs. Its warp-level GEMV fires only for matmuls with 1 or 2 rows (AR
decode and the sync-SD draft rollout at B=1 and B=2). SSD verify has B×(K+1)
rows and the SSD draft builds multi-row trees. Its `advance_decode_state`
kernel is called only from the sync-SD draft rollout. The GEMV also changes
bf16 rounding, so it is not exact against `F.linear`. The matrix below reruns
the aligned custom AR and SD cells with the extension disabled, so these
baselines get only optimizations that SSD can also use. The command,
workload, prompts, K=5 and GPUs 3–6 are unchanged from the aligned run above.

| Batch | Custom AR | AR, no GEMV | Change | Custom SD | SD, no GEMV | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 62.80 | 56.62 | −9.8% | 101.87 | 99.96 | −1.9% |
| 2 | 119.83 | 112.41 | −6.2% | 188.06 | 181.69 | −3.4% |
| 4 | 222.55 | 222.31 | −0.1% | 348.07 | 347.17 | −0.3% |
| 8 | 434.38 | 433.49 | −0.2% | 669.19 | 668.10 | −0.2% |
| 16 | 830.94 | 831.83 | +0.1% | 1,070.36 | 1,068.00 | −0.2% |

Rates are decode-only, output-normalized tok/s, 128 prompts × 256 tokens, one
repetition. The extension never runs at B≥4, so those cells show run-to-run
variation of about ±0.3%. At B=1 and B=2, use the no-GEMV columns as the AR and
SD baselines for SSD comparisons. Raw per-cell JSON and logs are in
`bench/results/tp4-custom-matrix-qwen32b-128x256-nogemv-20261203/`.

### Custom engine: earlier optimized 32-prompt × 512-token run

| Batch | Custom AR | Custom speculative |
| ---: | ---: | ---: |
| 1 | 62.71 | 108.50 |
| 2 | 119.01 | 197.78 |
| 4 | 221.47 | 347.94 |
| 8 | 430.89 | 623.04 |
| 16 | 822.93 | 931.30 |

Values are decode-only tok/s, K=5. This is the optimized custom engine's
earlier 32-prompt/512-token benchmark; see
[`the TP=4 optimization report`](OPTIMIZATIONS_TP4_ENGINE.md).

## Caveats

- Scheduler results are single-run measurements. Initial, continuation, and
  latest studies use different prompt subsets, so differences between those
  sections can include prompt mix and run-state effects.
- Exact match is a token-ID comparison against uniform within the indicated
  run's batch/K cell. Mismatches in B=8 and B=16 remain unresolved.
- Cache hit rate is pooled over eligible proposal lookups. Stall rate counts
  decode batch rounds with at least one cache miss; it is not `1 - hit rate`
  when the cache metric counts per-lookup events.
- Engine baselines use K=5 and decode-only timing. The aligned engine matrix
  matches prompt construction and prompt-token count across engines, though
  each system has its own warmup path. The earlier scheduler tables above use
  end-to-end `wall_seconds` (including tokenization and prefill), whereas the
  decode-only Flash-SSD section uses `decode_total_tokens / decode_total_time`
  (excluding prefill) to match the engine baseline denominator.
