# SpecSched++ draft budget test

## Optimized Engine Re-run (`main`, commit `d48dacb`, 2026-11-27)

Re-ran `bench/profile_draft_budget.py` on GPUs `3–7` (`TP=4` target on `3–6`, async `TP=1` draft on `7`) after merging the TP=4 engine optimizations (`p2p_allreduce`, `M ∈ {1, 2}` BF16 GEMV, raw-SHM decode IPC). Results are saved in `bench/results/budget-opt-b1-p64/` (`64` profiling prompts at `B=1`) and `bench/results/budget-opt-b2-16-p24/` (`24` profiling prompts at `B ∈ {2, 4, 8, 16}`).

Because our optimizations primarily accelerated the **TP=4 target verifier** (shrinking `target_verify_ms`) while the async draft still runs on `TP=1` with Flash-SSD masked attention, the draft GPU has a smaller verification window to hide behind (`draft_ms / verifier_ms < 1.0`), so the fitting row budgets are lower than on the unoptimized engine:

| Batch size | `K=2` *(old → new)* | `K=3` *(old → new)* | `K=4` *(old → new)* | `K=5` | `K=6` |
| ---: | --- | --- | --- | ---: | ---: |
| 1 | `381` → **256** (`97.41%`, fails `257` @ `102.64%`) | `84` → **32** (`89.27%`, fails `33` @ `101.20%`) | `15` → **6** (`99.10%`, target met) | No fit (`6` @ `115.14%`) | No fit (`7` @ `130.82%`) |
| 2 | `192` → **128** (`97.55%`, fails `129` @ `102.04%`) | `38` → **16** (`88.61%`, fails `17` @ `100.35%`) | `16` → **No fit** (`5` @ `107.58%`) | No fit (`6` @ `126.00%`) | No fit (`7` @ `143.65%`) |
| 4 | `96` → **65** (`99.67%`, target met) | `24` → **12** (`97.33%`, fails `13` @ `100.34%`) | `6` → **No fit** (`5` @ `103.86%`) | No fit (`6` @ `119.05%`) | No fit (`7` @ `137.17%`) |
| 8 | `48` → **43** (`99.67%`, target met) | `13` → **8** (`97.75%`, fails `9` @ `100.07%`) | No fit (`5` @ `114.74%`) | No fit (`6` @ `134.96%`) | No fit (`7` @ `155.93%`) |
| 16 | `17` → **15** (`98.98%`, fails `16` @ `100.88%`) | `5` → **4** (`97.49%`, fails `5` @ `101.99%`) | No fit (`5` @ `109.46%`) | No fit (`6` @ `124.57%`) | No fit (`7` @ `141.34%`) |

---

## Previous Baseline Run (2026-11-26)

Completed. Evidence checked 2026-11-26 at 17:24 UTC. This report includes 249 completed probe runs.

## Methodology

- **Models and GPUs.** Qwen3-32B verified with tensor parallelism across four NVIDIA A100-SXM4 40 GB GPUs (physical GPUs 3–6). Qwen3-0.6B drafted asynchronously on GPU 7.
- **Decoding.** SpecSched++ `intra_seq` used its dynamic per-request allocator with the `rawc` prior and the original masked draft-attention path. Flash-SSD was disabled. This sweep timed SpecSched++ only. It used greedy decoding (temperature 0) and generated 256 tokens per prompt, ignoring EOS.
- **Backup policy.** JIT backup at batch size 1 and fast backup at batch sizes 2, 4, 8, and 16.
- **Workload.** The batch-size-1 results use 64 profiling prompts, 16 per dataset from zero-based rows 128–143. Batch sizes 2, 4, 8, and 16 use 24 profiling prompts, six per dataset from rows 128–133. Both sets interleave HumanEval, Alpaca, GSM8K, and UltraFeedback in that order. Warmup uses rows 160–163 from each dataset. The held-out evaluation split is separate.
- **Budget.** The row count is the total number of draft branch rows per request across the `K+1` verifier outcomes, excluding the shared prefix. Lookahead stays fixed during each search. The sweep uses no configured per-outcome cap and starts at or above `K+1` rows.
- **Timing and selection.** On full-batch rounds, divide median draft overlap time (response sent to next cache ready) by median verifier time. A ratio below 100% fits. An initial probe within two percentage points of 100% gets three runs. The search stops when the median of three run-level ratios is strictly between 99% and 100%. Otherwise it brackets the cutoff and confirms the adjacent fitting and failing budgets when present. A selected 99% target can have larger untested budgets.

## Selected draft budgets

Values are draft branch rows per request. **No fit** means the smallest tested budget exceeded verifier time. **Untested** means the combination was outside the sweep.

| Batch size | `K=1` | `K=2` | `K=3` | `K=4` | `K=5` | `K=6` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 819 | 381 | 84 | 15 | No fit | No fit |
| 2 | Untested | 192 | 38 | 16 | No fit | No fit |
| 4 | Untested | 96 | 24 | 6 | No fit | No fit |
| 8 | Untested | 48 | 13 | No fit | No fit | No fit |
| 16 | Untested | 17 | 5 | No fit | No fit | No fit |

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
