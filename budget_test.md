# SpecSched++ draft budget test

Completed. Evidence checked 2026-11-26 at 17:24 UTC. This report includes 249 completed probe runs.

## Methodology

- **Models and GPUs.** Qwen3-32B verified with tensor parallelism across four NVIDIA A100-SXM4 40 GB GPUs (physical GPUs 3–6). Qwen3-0.6B drafted asynchronously on GPU 7.
- **Decoding.** SpecSched++ `intra_seq` used its dynamic per-request allocator with the `rawc` prior and the original masked draft-attention path. Flash-SSD was disabled. This sweep timed SpecSched++ only. It used greedy decoding (temperature 0) and generated 256 tokens per prompt, ignoring EOS.
- **Backup policy.** JIT backup at batch size 1 and fast backup at batch sizes 2, 4, 8, and 16.
- **Workload.** The batch-size-1 results use 64 profiling prompts, 16 per dataset from zero-based rows 128–143. Batch sizes 2, 4, 8, and 16 use 24 profiling prompts, six per dataset from rows 128–133. Both sets interleave HumanEval, Alpaca, GSM8K, and UltraFeedback in that order. Warmup uses rows 160–163 from each dataset. The held-out evaluation split is separate.
- **Budget.** The row count is the total number of draft branch rows per request across the `K+1` verifier outcomes, excluding the shared prefix. Lookahead stays fixed during each search. The sweep uses no configured per-outcome cap and starts at or above `K+1` rows.
- **Timing and selection.** On full-batch rounds, divide median draft overlap time (response sent to next cache ready) by median verifier time. A ratio below 100% fits. An initial probe within two percentage points of 100% gets three runs. The search stops when the median of three run-level ratios is strictly between 99% and 100%. Otherwise it brackets the cutoff and confirms the adjacent fitting and failing budgets when present. A selected 99% target can have larger untested budgets.

## Per-batch and per-lookahead results

Timing cells show **rows · draft / verifier · runs**. The lower probe is the nearest tested budget below the accepted one. If the exact predecessor was measured, it appears there. The first failing probe is the lowest measured row count whose median available ratio was at least 100%. The confirmed failing endpoint is the three-run failure used to close the search when an adjacent pair or minimum-budget failure is confirmed. It can differ from the lowest failing probe when the measurements are nonmonotonic. A dash indicates no recorded value. A one-run result is provisional.

| Batch | Prompts | `K` | Accepted budget | Nearest lower probe | Lowest failing probe | Confirmed failing endpoint | Search status |
| ---: | ---: | ---: | --- | --- | --- | --- | --- |
| 1 | 64 | 1 | 819 · 97.29% · 3 | 818 · 97.57% · 1 | 820 · 100.29% · 3 | 820 · 100.29% · 3 | Adjacent boundary confirmed |
| 1 | 64 | 2 | 381 · 99.57% · 3 | 375 · 99.15% · 3 | 387 · 112.92% · 1 | — | 99% target met |
| 1 | 64 | 3 | 84 · 99.22% · 3 | 83 · 98.98% · 3 | 96 · 103.96% · 1 | — | 99% target met |
| 1 | 64 | 4 | 15 · 99.09% · 3 | — | — | — | 99% target met |
| 1 | 64 | 5 | — | — | 6 · 106.22% · 3 | 6 · 106.22% · 3 | Smallest allowed budget failed |
| 1 | 64 | 6 | — | — | 7 · 122.83% · 3 | 7 · 122.83% · 3 | Smallest allowed budget failed |
| 2 | 24 | 1 | — | — | — | — | Outside the sweep |
| 2 | 24 | 2 | 192 · 99.19% · 3 | 96 · 83.74% · 1 | — | — | 99% target met |
| 2 | 24 | 3 | 38 · 99.52% · 3 | 37 · 98.77% · 3 | 39 · 104.63% · 1 | — | 99% target met |
| 2 | 24 | 4 | 16 · 98.61% · 3 | 15 · 106.63% · 1 | 12 · 104.44% · 1 | 17 · 111.18% · 3 | Adjacent boundary confirmed |
| 2 | 24 | 5 | — | — | 6 · 117.09% · 3 | 6 · 117.09% · 3 | Smallest allowed budget failed |
| 2 | 24 | 6 | — | — | 7 · 133.93% · 3 | 7 · 133.93% · 3 | Smallest allowed budget failed |
| 4 | 24 | 1 | — | — | — | — | Outside the sweep |
| 4 | 24 | 2 | 96 · 98.00% · 3 | 48 · 81.70% · 1 | 97 · 104.44% · 3 | 97 · 104.44% · 3 | Adjacent boundary confirmed |
| 4 | 24 | 3 | 24 · 98.53% · 3 | 12 · 93.63% · 1 | 25 · 102.01% · 3 | 25 · 102.01% · 3 | Adjacent boundary confirmed |
| 4 | 24 | 4 | 6 · 99.53% · 3 | — | 9 · 115.38% · 1 | — | 99% target met |
| 4 | 24 | 5 | — | — | 6 · 116.30% · 3 | 6 · 116.30% · 3 | Smallest allowed budget failed |
| 4 | 24 | 6 | — | — | 7 · 131.73% · 3 | 7 · 131.73% · 3 | Smallest allowed budget failed |
| 8 | 24 | 1 | — | — | — | — | Outside the sweep |
| 8 | 24 | 2 | 48 · 97.49% · 3 | 24 · 82.64% · 1 | 49 · 103.52% · 3 | 49 · 103.52% · 3 | Adjacent boundary confirmed |
| 8 | 24 | 3 | 13 · 99.30% · 3 | 12 · 97.44% · 1 | 15 · 100.59% · 3 | — | 99% target met |
| 8 | 24 | 4 | — | — | 5 · 108.32% · 3 | 5 · 108.32% · 3 | Smallest allowed budget failed |
| 8 | 24 | 5 | — | — | 6 · 130.25% · 3 | 6 · 130.25% · 3 | Smallest allowed budget failed |
| 8 | 24 | 6 | — | — | 7 · 152.59% · 3 | 7 · 152.59% · 3 | Smallest allowed budget failed |
| 16 | 24 | 1 | — | — | — | — | Outside the sweep |
| 16 | 24 | 2 | 17 · 98.32% · 3 | 16 · 98.12% · 3 | 18 · 101.17% · 3 | 18 · 101.17% · 3 | Adjacent boundary confirmed |
| 16 | 24 | 3 | 5 · 96.07% · 3 | — | 6 · 102.99% · 3 | 6 · 102.99% · 3 | Adjacent boundary confirmed |
| 16 | 24 | 4 | — | — | 5 · 106.45% · 3 | 5 · 106.45% · 3 | Smallest allowed budget failed |
| 16 | 24 | 5 | — | — | 6 · 115.86% · 3 | 6 · 115.86% · 3 | Smallest allowed budget failed |
| 16 | 24 | 6 | — | — | 7 · 143.14% · 3 | 7 · 143.14% · 3 | Smallest allowed budget failed |

## Budgets whose repeats crossed 100%

Each entry shows rows, the median ratio, and repeat count. Individual runs at these budgets fall on both sides of the cutoff.

- **Batch 1, `K=2`** — 381 · 99.57% · 3
- **Batch 1, `K=3`** — 82 · 98.51% · 3 / 84 · 99.22% · 3
- **Batch 1, `K=4`** — 15 · 99.09% · 3
- **Batch 2, `K=3`** — 38 · 99.52% · 3 / 42 · 100.34% · 3
- **Batch 2, `K=4`** — 11 · 98.72% · 3
- **Batch 4, `K=2`** — 96 · 98.00% · 3
- **Batch 4, `K=3`** — 24 · 98.53% · 3
- **Batch 8, `K=3`** — 13 · 99.30% · 3
- **Batch 16, `K=2`** — 16 · 98.12% · 3
- **Batch 16, `K=3`** — 6 · 102.99% · 3

## All measured fitting probes

Each entry shows rows, the median ratio, and repeat count. The table above identifies the confirmed stopping points.

- **Batch 1, `K=1`** — 128 · 54.20% · 1 / 256 · 60.48% · 1 / 512 · 71.18% · 1 / 768 · 93.22% · 1 / 800 · 94.63% · 3 / 816 · 95.72% · 1 / 818 · 97.57% · 1 / 819 · 97.29% · 3
- **Batch 1, `K=2`** — 25 · 63.48% · 1 / 50 · 72.80% · 1 / 100 · 79.23% · 1 / 200 · 84.33% · 1 / 300 · 94.55% · 1 / 350 · 97.94% · 3 / 375 · 99.15% · 3 / 381 · 99.57% · 3
- **Batch 1, `K=3`** — 12 · 85.87% · 1 / 24 · 80.42% · 1 / 48 · 92.79% · 1 / 72 · 96.98% · 1 / 78 · 98.17% · 3 / 81 · 98.44% · 3 / 82 · 98.51% · 3 / 83 · 98.98% · 3 / 84 · 99.22% · 3
- **Batch 1, `K=4`** — 15 · 99.09% · 3
- **Batch 2, `K=2`** — 12 · 62.36% · 1 / 24 · 72.20% · 1 / 48 · 77.38% · 1 / 96 · 83.74% · 1 / 192 · 99.19% · 3
- **Batch 2, `K=3`** — 12 · 84.55% · 1 / 24 · 96.42% · 1 / 36 · 98.65% · 3 / 37 · 98.77% · 3 / 38 · 99.52% · 3
- **Batch 2, `K=4`** — 9 · 96.40% · 1 / 10 · 97.41% · 3 / 11 · 98.72% · 3 / 16 · 98.61% · 3
- **Batch 4, `K=2`** — 12 · 71.84% · 1 / 24 · 76.08% · 1 / 48 · 81.70% · 1 / 96 · 98.00% · 3
- **Batch 4, `K=3`** — 12 · 93.63% · 1 / 24 · 98.53% · 3
- **Batch 4, `K=4`** — 6 · 99.53% · 3
- **Batch 8, `K=2`** — 12 · 76.76% · 1 / 24 · 82.64% · 1 / 48 · 97.49% · 3
- **Batch 8, `K=3`** — 12 · 97.44% · 1 / 13 · 99.30% · 3
- **Batch 16, `K=2`** — 12 · 86.84% · 1 / 15 · 91.67% · 1 / 16 · 98.12% · 3 / 17 · 98.32% · 3
- **Batch 16, `K=3`** — 5 · 96.07% · 3

## Local evidence

- [Batch 1, K=1 reference](bench/results/theorem12-profiling-short-split/reference-k1/b1/)
- [Batch 1, K=2–4 probes](bench/results/theorem12-budget-refinement-k2-6-uncapped-target99/b1/)
- [Batch 1, K=5–6 probes](bench/results/theorem12-profiling-short-split/continued-sweep/b1/)
- [24-prompt sweep for batches 2–16](bench/results/theorem12-budget-refinement-k2-6-uncapped-target99-p24/)
- [Broader experiment design](EXPERIMENT_SPECSCHED_VS_THEOREM12.md#integer-budget-refinement)
