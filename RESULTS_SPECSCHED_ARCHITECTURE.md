# SpecSched++ architecture experiment results

The initial five-batch tuning pilot, captured-logit diagnostics, and the first
end-to-end fused-scoring and compact-cache pilot are complete. Cache-hit value
probes, timeline analysis, and held-out confirmation remain in progress.

## Setup and correctness

The experiment worktree was created from merged and pushed main revision
`7ba8015`. The target is Qwen3-32B TP=4 with a Qwen3-0.6B async draft on
a fifth A100. All online arms use Flash-SSD, greedy decoding, and the
within-request allocator. The tuning pilot used one block of 16 matched
profiling prompts per cell and 64 generated tokens per prompt. B=1 used JIT
backup and B=2, 4, 8, and 16 used fast backup. Each paired cell held lookahead
and branch rows fixed.

All 20 paired pilot comparisons passed the greedy gate. Fifteen matched
exactly and five depth comparisons passed the repository's tie adjudication.
The tuning pilot gives one observation per arm and batch size.

## Online tuning pilot

Changes are relative to production within each cell. The depth weights follow
`1 + lambda * k / K`. The hit-rate change is in percentage points.

| B | K | Rows/request | Token-only throughput | Wait, baseline → token-only (ms) | Depth 0.25 throughput / hits | Depth 0.50 throughput / hits | Depth 1.00 throughput / hits |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 6 | +0.29% | 0.210 → 0.121 | -0.82% / +0.07 pp | -0.52% / -0.58 pp | +0.02% / -0.90 pp |
| 2 | 3 | 16 | +0.40% | 0.213 → 0.121 | -0.61% / -0.27 pp | -0.10% / -0.27 pp | -0.03% / -0.02 pp |
| 4 | 3 | 12 | +0.77% | 0.203 → 0.118 | +0.25% / +0.00 pp | +0.16% / +0.27 pp | -0.01% / +0.27 pp |
| 8 | 3 | 8 | +0.28% | 0.194 → 0.120 | +0.31% / -0.03 pp | -0.68% / -0.22 pp | -1.05% / -0.92 pp |
| 16 | 3 | 4 | +1.58% | 0.215 → 0.120 | +1.59% / -0.19 pp | +0.63% / -0.25 pp | -0.24% / -0.88 pp |

Token-only returned identical generated tokens and cache hit rates in all
five cells. At B=16, the mean response payload declined from about 9.38 MB
to 329 bytes, including live-batch shrinkage. The held-out plan fixes B=16 as
primary with a 1% minimum practical throughput gain and keeps all five batch
sizes, with four independent blocks of 32 prompts and 128 tokens per prompt.
[Held-out plan](bench/results/architecture-heldout-token-plan.json)

## Fused scoring on captured logits

Component timings benchmark the first captured round at each batch size.
Branch equivalence is measured on four captured rounds per cell. Candidate
score reductions use the fused candidate ordering and normalizer, then the
same allocation rule.

| B | Reference scorer (ms) | Fused scorer (ms) | Request-rounds | Changed fan-out counts | Changed selected token sets |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.148 | 0.088 | 4 | 0 | 0 |
| 2 | 0.158 | 0.209 | 8 | 0 | 0 |
| 4 | 0.192 | 0.291 | 16 | 0 | 1 |
| 8 | 0.278 | 0.299 | 32 | 0 | 4 |
| 16 | 0.516 | 0.401 | 64 | 0 | 2 |

Across 124 captured request-rounds, all fan-out counts matched and seven
selected token sets changed. The largest stopping-probability deviation
was 2.7e-06. The largest masked gain deviation was 0.0046.
The online scorer arms will test the consequence for outputs and throughput.
[Scorer replay](bench/results/architecture-traces-01/scorer-replay.json)

## Depth weighting on matched captured states

| B | Request-rounds | 0.25 hits added / lost | 0.50 hits added / lost | 1.00 hits added / lost |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 62 | 1 / 1 | 1 / 2 | 1 / 3 |
| 2 | 124 | 0 / 1 | 0 / 1 | 1 / 1 |
| 4 | 248 | 0 / 0 | 1 / 0 | 1 / 0 |
| 8 | 381 | 2 / 1 | 3 / 3 | 3 / 6 |
| 16 | 406 | 0 / 1 | 1 / 2 | 2 / 7 |

Across all five batches, the traces contain 702 early stops and 519
all-accepted outcomes. The 25%, 50%, and 100% depth boosts added a net 1,
4, and 5 hits at all-accepted outcomes, respectively. They lost a net 2,
6, and 14 hits at early stops. The tradeoff favors a weak depth boost
over stronger weights on these traces.

Replay evaluates immediate cache coverage on the same verifier outcomes.
The matched cache-hit versus forced-miss probes estimate the downstream
effects of changed cache decisions.
[Depth replay](bench/results/architecture-traces-01/replay.json)

## GPU timeline diagnostic

The baseline profile matched draft and verifier host events for 537 of 538
requests. Draft GPU completion was resolved for 215 request rounds at live
batch sizes 1 and 2. In 206 of those rounds the preceding cache production
ended before the target sent its next request.

| Live B | Resolved GPU completions | Completed after next request | Median completion relative to request (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 103 | 1 | -2.410 |
| 2 | 112 | 8 | -5.447 |

Nsight reported incomplete CUDA activity. The first capture has host
ranges for the remaining cells and lacks draft GPU completion at B=4,
B=8, and B=16. Those cells will be profiled individually with explicit
CUDA trace flushing before drawing a stream-scheduling conclusion.
[Timeline summary](bench/results/architecture-timeline-01.summary.json)

## Raw evidence

- [Online pilot table](bench/results/architecture-pilot-progress.md)
- [First pilot run](bench/results/architecture-pilot-01/manifest.json)
- [B=2 and B=4 pilot run](bench/results/architecture-pilot-b2-b4/manifest.json)
- [Diagnostic capture manifest](bench/results/architecture-traces-01/manifest.json)

## B. Fused scoring and compact cache reuse: online pilot

The second architecture experiment compared production, fused scoring, and
compact metadata reuse on the same 16 profiling prompts per batch, generating
64 tokens per prompt. Each cell ran once. Five A100s ran the Qwen3-32B TP=4
verifier and Qwen3-0.6B draft. The primary comparison held K and branch rows
fixed. All fused and compact outputs matched production exactly; request counts
and configured branch rows also matched. Candidate response bytes were
unchanged.

| B | K | Rows/request | Fused throughput change | Compact throughput change | Fused / compact hit change | Fused / compact target-wait change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 6 | -0.10% | -0.38% | 0.00 / 0.00 pp | -0.0078 / -0.0042 ms |
| 2 | 3 | 16 | -0.51% | -0.64% | 0.00 / 0.00 pp | -0.0099 / -0.0032 ms |
| 4 | 3 | 12 | +0.11% | -0.23% | +0.27 / +0.27 pp | -0.0107 / +0.0114 ms |
| 8 | 3 | 8 | -0.90% | -0.87% | 0.00 / 0.00 pp | +0.0054 / -0.0080 ms |
| 16 | 3 | 4 | -0.46% | -0.53% | -0.25 / -0.25 pp | +0.0169 / +0.0046 ms |

These single-block pilot deltas do not show a consistent end-to-end throughput
gain for either arm. The fused arm was near neutral at B=4 and slower in the
other four cells. Compact metadata reuse was slower in all five cells. This is
screening evidence only; it does not estimate prompt-block uncertainty or
establish a held-out result. Captured-logit validation on GPU matched fan-out
counts in all five batches and greedy outputs in this online pilot, though the
offline scorer replay selected different token sets on a few near-tie cases.

The exact run artifacts, including per-arm result JSON and logs, are under
[`architecture-b-pilot-02`](bench/results/architecture-b-pilot-02).

## Reproduce the completed stages

Use the five-GPU Qwen benchmark environment and the cached checkpoints. Set
`CUDA_VISIBLE_DEVICES` to four target GPUs followed by the draft GPU. Set
`SSD_CUDA_ARCH=8.0`, `SSD_HF_CACHE`, and `SSD_DATASET_DIR`. Use fresh
output directories for each run.

```bash
python bench/run_architecture.py --output bench/results/architecture-pilot-repeat
python bench/run_architecture.py --output bench/results/architecture-traces-repeat --trace-only
python bench/report_architecture_trace.py bench/results/architecture-traces-repeat/b*-rows*.pt
python bench/validate_architecture_scorer.py bench/results/architecture-traces-repeat
```

The scorer validation can run on one GPU after trace capture. The per-cell
microbenchmarks use the first capture with a candidate count of
`rows_per_request + 1` before masking the rejected token.
