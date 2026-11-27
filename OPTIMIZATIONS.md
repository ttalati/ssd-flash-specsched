# Optimization Ledger

**Process rule (2026-11-01):** every optimization change runs
`scripts/perf_gate.sh <label>` BEFORE and AFTER landing — a fixed standardized
workload (GSM8K, 16 prompts, 192 tok, B=8, fast backup) across vanilla / flash /
flash+intra, with a greedy byte-identity losslessness check. Each run appends
(git sha, label, tok/s, draft round ms, hit rate, gate) to
`bench/perf_history.csv`, so regressions are caught at the commit that causes
them and every ledger item below gets its measured delta documented.

Every optimization in this project: where it came from, its status, the
measured impact, and the scaling axis where it matters. The paper's ablation
section is assembled from this file. Measurement context unless noted:
4×A100-SXM4-40GB, Qwen3-14B TP=2 target + Qwen3-0.6B draft, K=6, F=3
(MQ_LEN=21). "Paper/vanilla" = Saguaro as published (tanishqkumar/ssd).

Legend: origin B# = the project blueprint, D# = audit correction
(AUDIT_AND_DEVIATIONS.md), I = found during implementation.

## 2026-11-09: cross-batch finals + three engine bugs (8×A100 shared box)

| item | evidence | verdict / fix |
|---|---|---|
| **Scheduler admission thrash (upstream, initial commit)** | AR B=2 on the 131k instrument: 59.2 tok/s vs 130.5 healthy (256-prompt probe); ~13M re-prefilled tokens inferred from prefill-rate × unaccounted wall time; deep-queue (512-prompt) × low-b trigger | **Admission watermark**: keep bulk upfront admission, stop when either KV pool's free blocks < max(2·max_num_seqs, pool/16). Validated neutral on healthy cells (ours B=8 930.6 vs published 929.6; AR B=2 fixed to 131.2). First attempt (slot cap = admit only b) REJECTED: −19% on async B=8 (756.6) from per-completion prefill interruptions — greedy 939.0, watermark 930.6. SSD_GREEDY_ADMIT=1 keeps upstream behavior for A/B |
| **TP KV-pool asymmetry → IMA (upstream)** | rank-1 NCCL watchdog IMA ~40-50 seqs in (van4 B=16, ours B=4); SSD_VERIFY_DEBUG pre-replay asserts caught "block id 526 >= num_blocks 519": each TP rank probes its own free memory, scheduler hands out rank-0-sized ids; triggered on shared box by neighbor VRAM at probe time | **all_reduce(MIN) of num_kvcache_blocks over the TP group** in allocate_kv_cache. Validated: crashing cell completes 512/512, ~23k replays, zero asserts. SSD_VERIFY_DEBUG=1 keeps the pre-replay input validation for future hunts |
| **Geometric baseline calibration** | re-derived documented lists: K6-budget geo = 577-583 at B=8 (below lost originals' 737.8); K4-budget list [6,4,2,2,1] ties best constant at EVERY B (245.4/399.9/746.1/1239.5 vs 245.9/418.6/742.3/1240.7) | "best Thm-12 geometric" = max over 3 documented lists; finding: geometric SHAPING is a wash, the static baseline's strength is entirely the budget (K) choice — which is what SpecSched++ picks online. Retro-explains published 737.8 ≈ van4 742.3 |
| **Cross-batch grid completed** (see bench/RESULTS_QUICK.md ★ CROSS-BATCH GRID) | ours 282.3/535.8/1463.7 at B=2/4/16 (hit .82) | ours 2.15/2.07/1.58× AR, +14.8/+28.0/+18.0% over best static; kernels-only +33/+45/+22% over default; intra +5.1-5.2pt hit at every B with throughput delta growing with batch (−0.4%→+0.8%→+1.4%); sync-SD crosses below AR between B=4 and B=8; b* ∈ (1,2) re-confirmed post-fix (fast 282.3 vs jit 261.8 at B=2) |
| **SSD_MASTER_PORT env** | two engines on one box collided on hardcoded rendezvous port 1223 (EADDRINUSE) | port overridable; parallel bench lanes enabled |
| **Estimator ablation #26 (what should α̂(j) be?)** | 9-cell chain at flash+intra K=6 B=8 (see RESULTS_QUICK ★ ESTIMATOR ABLATION). T=0: raw-c 752.7 (.8782) > γ·c shipped 741.3 (.8561) > γ-EMA 736.2 (.8584) > table 729.5 (.8561) > flat ᾱ 728.2 (.8386). T=0.7: raw-c 607.6 (.8681) > γ-EMA 590.9 (.8453) > γ·c 586.7 (.8434) > table 583.3 (.8366) | **Shape essential, calibration harmful, offline oracle redundant.** Raw draft confidence wins at both temps; γ's calibration target (prefix-acceptance ᾱ) is biased low → under-allocates depth. Offline entropy-binned rank-CDF (39,498 outcomes, rank-1 coverage 98%→11% across entropy bins) blends to ≤ shipped: the confidence already encodes entropy online. B=16 confirmation pair: γ·c 1096.5 (.8551, reproduces grid 1099.8) vs raw-c 1119.3 (.8794) = +2.1%/+2.4pt — 4 cells, 4 wins → **SSD_ALLOC_PRIOR default FLIPPED to rawc**; grid flash+intra rows (measured under γ·c) are conservative vs shipped |
| **Draft-process atexit never fires** | ablation logging pass produced no rc_counts.pt; draft process is terminate()d by the parent, so atexit hooks are skipped silently | periodic dump every 500 log calls in spec_sched (same pattern any draft-side instrumentation must use); chain fail-fasts on missing artifact |
| **Allocation-distribution instrumentation (2026-11-25; RUN DONE 2026-11-26 on team@34.45.65.129 lane 4,5,6)** | `SSD_ALLOC_LOG=<path>` in spec_sched accumulates per round: model stopping distribution P, allocated branches per outcome position, a [K+1, f_max+1] per-position count histogram, and the verifier's realized stop positions; periodic dump every 200 calls (atexit pattern above); env-gated, sync-free device adds, zero cost when off. **Measured (headline cell K=4 F=3 B=8 flash+intra, 11,188 request-rounds, dump `bench/alloc_log_k4b8.pt`): stop distribution U-shaped and calibrated — P model .337/.143/.104/.072/.344 vs realized .351/.146/.102/.071/.330; mean branches 4.36/3.73/2.55/2.02/2.34 of 15 (pos 0 ≈29%, nothing starved); k=0 vs k=4 equal P but ~2× branches → allocation = P × g-spread (rejection residual diffuse, confident bonus concentrated), consistent with the #25 comb-tree diffuse-residual finding** | empirical confirmation of the paper's deep-vs-shallow budget claim, now fig13_alloc_distribution + "Where the budget actually goes" in §model; `scripts/alloc_log_run.sh` reruns it (~80 s), `bench/analyze_alloc.py` prints the tables and renders the figure |
| **Full-stack promotion (post-rawc intra revalidation)** | intra@K4 batch row B=1..16 (parity below B=8, +1.1/+1.5% at B=8/16, hit .883-.884 flat); T=0.7 pair 798.7/.869 vs 788.7/.809 (+1.3%); 32B pair 793.1/.861 vs 778.4/.795 (+1.9%) — see RESULTS_QUICK ★ FULL-STACK PROMOTION | **"ours" = kernels+intra @ K=4 at both scales**: 941.1 (1.91× AR) at 14B B=8, 793.1 (**2.01× AR, +47.0% vs default**) at 32B. The old −1.9% K=4 inversion was a γ-prior artifact; raw-c converted intra-at-optimal-budget from loss to win. Kernels-only row kept as the ablation rung |
| **Matched-budget matrix (12 cells, one box) + hillclimb** | van/flash/full-stack × {K4F3,K4F4,K5F3,K6F3}, B=8 T=0 (RESULTS_QUICK table); hillclimb with allocator on: F=4 −5.1% (hit .900 best-ever), K=5 −13.5% | (1) kernel gain GROWS with K (+25.4→+30.7%) — fig4 end-to-end; (2) every system peaks at K4F3 (budget optimum is model-pair property); (3) **proxy-objective finding**: intra optimizes hit probability, not E[tokens] — marginal hits sit on diffuse chains that accept less, so its edge scales with static-grid misallocation (+4.6% K6 → ~0 over-provisioned); future lever: value-weighted gains E[tokens·hit] |
| **2×2 factorial: allocator × kernels (B=8)** | vanilla+intra (no flash kernels, materialized-mask path): K=4 754.3/.8837, K=6 **594.0/.8786** vs vanilla 742.3/550.9 | intra alone beats vanilla SSD at both budgets: **+1.6% (K=4), +7.8% (K=6)** — drop-in pure-algorithm win on the authors' unmodified engine; effects independent/additive with kernels (+25% both contexts); intra's edge is larger on vanilla (slow mask-bound rounds put drafting nearer the critical path, hits worth more); hit ceiling .879–.884 invariant to path and budget |
| **32B same-model run (paper's original target)** | night32.sh: Qwen3-32B TP=4 + 0.6B draft on 5 GPUs (0,1 borrowed per GPU_CLAIMS.md), 10/10 cells clean (see RESULTS_QUICK ★ 32B SAME-MODEL GRID) | ours **1.97× AR / +44.3% vs authors' default** at B=8 (778.4 vs 394.2/539.6), **2.28× AR at B=1**; intra control CLOSED as same-K win (+4.5%/+8.2pt, 705.0→736.8); geometric ties constant again; kernel edge shrinks with target size (+7.2% B=8, nil B=1 — verify-dominated rounds hide draft-side savings via overlap), allocator edge grows (+8.2pt vs +5.1pt at 14B) |

Box hygiene notes: per-cell cleanup now kills only pids whose cmdline contains
bench.py (shared-account neighbor jobs were being killed by the old
all-pids-on-GPU loop); GPU ownership split documented in ~/GPU_CLAIMS.md on
the box (ours: 4,5,6). B=4 AR/SD/van cells ran pre-watermark but validated
healthy (per-seq rate ✓); all other new cells on the final engine.

## Implemented & measured

| # | Optimization | Origin | Measured impact | Where it scales |
|---|---|---|---|---|
| 1 | **SpecSched++ intra_seq**: per-round, per-request, per-position fan-out by exact two-level topk on concave hit curves | B1 | +5–6 pts cache-hit rate in every head-to-head (0.78→0.84 B=1; 0.80→0.85 B=8 fast); ≈+4% tokens/round under fast backup | high temperature, heterogeneous batches, costly-miss regimes (fast backup, B≥2) |
| 2 | **Per-token acceptance EMA** (numerator/denominator over accepted/attempted) replacing EMA of k/K | D1 | correctness of the prior: naive estimator converges to ~0.70 when true α=0.9 (K=6); ours to α±0.03 (unit test) | everywhere the allocator runs |
| 3 | **Mask-free 3-stage split attention** (ragged prefix + fused glue-staircase/branch-history Triton kernel + exact base-2 LSE merge) | B2 | byte-identical output to vanilla; removes mask materialization, 2D mask packing, and strided step-major KV reads from the draft critical path | batch size, lookahead K, branch budget — mask/pack/strided costs grow on all three in vanilla; flat for flash |
| 4 | **Stage-1 planned once per round** (prefix frozen during the K-step rollout) vs vanilla's per-step replan | B2 | 1 plan/round vs K plans/round; plan metadata staged on CPU | K, batch size |
| 5 | **Branch-major KV scratchpad; no paged writes for tree steps** | B2 | coalesced ≤(2K+1)-vector reads per branch vs 1-in-MQ_LEN strided gathers; tree steps no longer touch the page table | branch budget, K |
| 6 | **CUDA-graph capture of the flash path** (glue graph per bs; tree-step graph per (bs, step) with baked Triton constexpr; graph-mode Stage-1 wrapper; slot −1 padding) | I | hit-round 487→36.2 ms (tree 71→4.8 ms/step, glue 54→5.6 ms); parity with vanilla's graphed rounds at B=1 | prerequisite for every other win to be visible |
| 7 | **Dynamic-counts padding to graph batch size** (bug fix) | I | fixed a crash (IndexError→NCCL abort) whenever a sequence finished mid-batch at B>1 | correctness |

## Measured deltas of landed changes (regression audit, 2026-11-01)

No retroactive per-commit reruns needed: all features are flag-gated, so the
HEAD perf gate reproduces the ablation. Verdicts for everything landed so far:

| Landed change | Before → after (measured) | Verdict |
|---|---|---|
| Vanilla path integrity (all our infra edits with flags OFF) | 557.9 → 555.9 tok/s (B=8 fast, days apart) | **no regression** (0.4% = noise) |
| SpecSched++ intra_seq | p_hit 0.78→0.84 (B=1), 0.80→0.85 (B=8 fast); tok/s 110.7→107.2 (B=1 jit), 557.9→541.4 (B=8 fast) | **objective improved; −3% tok/s known cost**, attributed to legacy-mask-path overhead (+2.8 ms/step) — recovered by running on flash (ledger 3–6) + items 17–18 |
| D1 EMA fix | estimator converges to α (naive: 0.70 when α=0.9) | **improvement** (correctness; unit-tested) |
| Flash-SSD kernel + wiring (eager v1) | step 47→71 ms vs vanilla-eager | transitional state, superseded same-day by graphs; never benchmarked as a result |
| CUDA-graph capture of flash path | hit-round 487→36.2 ms; byte-identical output | **improvement** (13×); vs vanilla-graphed ~29–33 ms rounds: **parity-to-slightly-behind at B=1 jit, pending items 9, 15–18** — tracked, not hidden |
| Batch padding fix + batch-dim slice fix | crash → clean completion at B>1 | **improvement** (correctness) |
| Hardened wrapper + GPU pre-sweep + watchdog | wedged/zombie runs → bounded, self-cleaning | **improvement** (operational; no engine-path impact) |
| Batched spec-token extend (one `.cpu().tolist()` for the batch instead of 8 per-seq syncs) + step-section timers (send/recv-wait/extend/schedule) | long runs: flash 631.7→631.3 tok/s, extend 13.46→13.39 ms; flash+intra 614.8→614.9, extend 15.69→15.58; gate byte-identical | **NEUTRAL — kept** (strictly fewer syncs, enables the overlap fix); diagnostic value is the point: see methodology note on the extend section |
| Draft-side section timers (idle/service/build/alloc/decode/populate; CPU wall + CUDA-event GPU, summed at exit) + per-tree-step timers + SSD_KPROF one-round kernel census | localized intra's full cost: +2.27 ms/round GPU on a SATURATED draft GPU (busy ≈ step period) = −6.4% step time vs +4.4% tokens/step ⇒ the observed −1.8% | **instrumentation**; every run now self-reports its phase breakdown |
| **Sync-free intra round** (ledger 17b): uniform-budget `_level1_counts` (no `.item()`), fork helper reuses allocator's s-masked desc sort (kills full-V clone+scatter+topk AND `counts_b.max().item()`), masked `update_acceptance` (no `.any()`/bool-index sync), token confidences folded into the allocator's single full-V pass | gate: flashintra round 14.54→13.17 ms, 345.1 vs flash 343.6 tok/s (first gate win), byte-identical; long 131k: **flash+intra 672.8→697.7 tok/s, now +1.8% OVER flash** (685.4); alloc section cpu 5.08→1.92, gpu 1.46→0.63; intra GPU adder 2.27→0.23 ms/round | **WIN — the Pillar-1 payoff**: dynamic allocation now beats static fan-out end-to-end at T=0/greedy, its weakest regime |
| **Triton Stage-1 kernel** (tiny-tile paged-prefix attention replaces FlashInfer prefill in the tree step; ledger stage-1 census item) | kernel: 15.8µs vs 41.0 @ L=320 (2.6×), 34.7 vs 39.8 @ L=704, crossover vs FlashInfer at L≈1.2-1.5k (split-KV queued); gate: flash 343.6→**362.0** (+5.4%), flashintra 345.1→**362.6** (+5.1%), rounds 11.31/12.83 ms; gate byte-FAIL **adjudicated PASS-TIES** (AUDIT D10: single divergence = exact fp tie, margin 0.000000; AR control shows vanilla itself ≠ AR greedy 3/10) | **WIN**; long-run numbers + census in flight; capture-time dispatch + split-KV queued |
| **Split-KV Stage-1 v2** (2026-11-02, the queued long-context item): fixed-grid split-KV — SPLITS CTAs share the chunk loop per (request, kv-head, q-tile), each writes a normalized (O, LSE) partial, a second kernel LSE-merges; prefixes with nchunk<=DIRECT_NC(6) run the exact v1 single-pass from split 0 in-kernel (data-dependent on plen, graph-safe, no capture-time L decision) | kernel sweep (stage1_sweep.py, graph-true, MQ=21): **B=1**: v1 121us -> S8 29.4us @ L=4096; **beats fi to L~1024** (S4 14.5 vs 19.4 @ 512) where B=1 was 100% fi before; **B=8**: S2 wins L 512-2048 vs BOTH v1 and fi (70.6 vs 94.6/76.4 @ 2048), crossover vs fi moved ~1k -> ~3k; numerics <=3.9e-3 vs fi at every cell. E2e gates (byte-identical both): **B=1 K=4 136.32 -> 145.11 tok/s (+6.4%)** — dsteps 3.22/3.05 -> 3.04/2.87 ms; B=8 K=6 short-L: S2 644.9 -> 635.5 (-1.5%, the ~4us direct-path merge launch x28 layers x6 steps) | **WIN at B=1 (+6.4%, new best B=1 cell 145.1 = 2.17x AR / 1.51x SD — now beats the paper's 1.49 SSD/SD in its own regime)**; dispatch per measured map: auto = S8 at B=1, v1 at B>=2 short-L, SSD_S1_SPLITS=2 for B>=2 long-context (wins 512-2048), fi for serving tiles & >~3k. Scales with: context length (the whole point), B=1 latency serving |
| **Mode B v2 second tree (#24a)** (2026-11-02): fork-win requests address a SECOND tree decoded in the draft's idle window, rooted on the top beam path (protocol: key k=1000+m on fork wins; glue2 = graphed two-pass K-token forward over the path tokens — trunk pass A + in-window causal pass B, no paged writes, glue-buffer region 2; tree-2 rides the existing step graphs at depth K2=3 with seq_slot pointed at region 2; entries appended under (seq, 1000+m, rec') keys) | Mechanism PROVEN: **73.1% of fork-win keys hit** (125/171), T=0 gate 1/8 divergence adjudicated **PASS-TIES** (margin probe 0.000000 — D10), 27/27 unit tests. Economics FALSIFIED: fork wins are **1.6% of seq-steps** at W=2 T=0.7 (171 over ~11k; the +8-10% estimate confused batch-rounds with seq-steps), so the addressable waste is ~1.2% — and the single-stream integration costs −34% (tree-2's 23 ms GPU serializes ahead of the next round's service; scratch-row sharing with the spine forbids overlap without a second scratch region + separate tree-2 graphs + stream isolation). Also fixed in passing: a mid-loop `_all_greedy` sync (35.8→4.4 ms tree2 CPU) and step-prep offsets now honor the caller's K | **PARKED, default OFF (tree2_k=0)**: ceiling (+1%) < overlap-build cost; Mode B's real gap is the TARGET-side two-pass window cost paid EVERY round — pass fusion (#24b) is the lever. Ships as a flag for the paper's mechanism section |
| **Allocator tuning pass (#13)** (2026-11-02): measurement grid (6 cells, B=8 K=6 fast + B=1 K=4, 32k tok each) then two surgical bg trims — the sort shared with `_level1_counts` (was sort + full-width topk) and the log-curve chain fused to sub/div/log1p (provably identical allocations; 21/21 allocator tests, incl. the bypass test updated to assert the FLOOR contract it predated) | B=8 K=6 fast: flash 645.6 (hit .8030), **intra 651.9/651.2 (+1.0%, hit .8539) — default confirmed**, bg pre-trim 633.3 → **post-trim 644.0/644.9 (hit .8584, +0.45pt over intra)**; bg's gap attribution: hit-POSITIVE, loss is pure overhead (alloc cpu 3.08 vs 1.94 ms, ragged stage-1 +0.05 ms/step) against a ~5 ms draft margin. **f_max sweep: FLAT** (650.4 / 651.9 / 652.2 at f_max 6/8/10) — the allocator needs no pretuning on this axis. B=1 K=4: intra 142.4 vs plain flash 145.1 (−1.9%): plain flash stays the B=1 showcase; intra's regime is K≥6 (and T>0, from prior sweeps) | **#13 CLOSED**: intra default (+1.0% at its regime), bg = flash-parity with the best hit rate in the suite — ships opt-in (`--dynamic-mode batch_global`) as measured free-optionality vs static fan-out; remaining bg−intra gap (−1.1%) is dispatch-tax, the known fix is graphing the alloc chain (deferred, diminishing returns) |
| **D2 glue shrink (#8)** (2026-11-02): all-hit rounds reuse the winning tree row's scratch strip (strip→glue cols 0..K−1 + strip→paged slots, RoPE-identical by construction) + a new 1-token glue CUDA graph for x'_K; fork logits rows 0..K−1 replayed from the cached tree logits | correctness: **byte-identical D2-on vs D2-off in all 4 cells** (B=1/B=8 gates + 32k-token perf runs). Perf: **B=1 K=4: 135.18→136.29 tok/s (+0.8%)**, glue section (GPU events) 3.40→3.16 ms on hit rounds (n=9698); **B=8 K=6 LOSES per-section** (glue 3.76→4.05 ms, n=271; e2e 647.5→644.8, noise-level because all-hit rounds are ~20% at B=8). Why the +15–25% estimate was wrong: the glue forward is **kernel-fixed-cost-bound (~2.4–3 ms per 28-layer graph replay at bs≤8 buckets), NOT row-bound** — dropping K of K+1 rows saves ~0.24 ms, and the per-request strip gathers/scatters + [B,K+1,V] logits cat eat that at B=8. The 1-token forward is irreducible (outcome-K tree rows must attend x'_K's glue-col-K KV before step 0). | **WIN at B=1, LOSS at B=8 → shipped with win-or-dispatch gating**: `SSD_D2=auto` (default) applies D2 only on B==1 rounds (EOS-shrunk batches included), `1` forces, `0` kills. Structural finding for the paper: at tiny-draft scale the draft round is a fixed number of kernel-overhead-bound passes, so row-count optimizations are ~free in BOTH directions — the remaining B=1 headroom is fewer/fatter kernels per pass, not fewer rows. |

First `perf_gate.sh` run at HEAD seeds perf_history.csv as the baseline; every
subsequent change diffs against it per commit.

## Designed, not yet implemented (sequenced, none skipped)

| 25 | **Comb tree continuations — BUILT & CLOSED NEGATIVE 2026-11-02** (user-directed; supersedes #24's beam placement): fork children MIRROR the parent's sampled tokens (identical inputs + context ⇒ identical strips, zero copies/kernel/graph changes) until the parent's confidence first drops below fork_tau, then take the 2nd-best token; shipped as Mode B paths + a fork-depth field; the verifier resolves the fork at the first rejection position r with the SAME one-hot multi-candidate rejection. Gates: 34/34 tests, T=0 byte gate BYTE-IDENTICAL vs v1. Measured (T=0.7 K=6 B=8, 32k): comb 475.4 (hit .8084) vs Mode B v1 517.4 vs intra 532.1; comb+tree2 311.5 (tree2 serialization stacks). **Mechanism of the negative — the paper-grade finding**: mid-chain forks fire 50% MORE often (0.58-0.61/round reached vs 0.41) but win 40% LESS (17.7-18.6% vs 28-30%) and commit shorter suffixes (0.25-0.30 vs 0.40 tok/round): low draft confidence predicts a DIFFUSE target residual, not a near-miss — hedging converts best exactly where it is least needed. (Also fixed in passing: the first integration's full-vocab fp32 copy per step, −1.4 ms GPU/step.) | B3 rethought + measured death positions | **Tree family now closed with THREE controlled placements** (position-0 beams, mid-chain forks, second-tree hedging): every mechanism lossless and working, every economics negative on Qwen3-14B/0.6B — breadth dominates because the draft's top-1 is reliable when the root is right and its 2nd-best is unreliable when it isn't. Ships as flags (off) + the when-it-pays analysis | fork-win conversion × residual entropy; weaker drafts / higher-entropy targets |

| # | Optimization | Origin | Expected impact | Where it scales |
|---|---|---|---|---|
| 8 | **Almost-zero-prefill commit** — **LANDED 2026-11-02**, see the D2 glue shrink row in the measured-deltas table. The "saves 86% of glue compute" expectation was falsified: glue is kernel-fixed-cost-bound, not row-bound; measured +0.8% at B=1, loss at B=8, shipped gated to B==1 (SSD_D2=auto) | B2, corrected by audit D2 | B=1: +0.8% e2e, glue 3.40→3.16 ms; B=8: per-section loss | would scale with **draft model size** (row cost grows past the kernel floor) and **context length**; at 0.6B draft the floor dominates |
| 9 | **JIT-path graph capture** (single-token decode graph per bs) | I | miss rounds ~238→~10 ms under jit backup; makes jit-backup benchmarks fair for flash | miss rate (low acceptance, high temperature, small caches) |
| 10 | **batch_global allocation + n-gram bypass** with one-hot q-logits for losslessness | B1 + D4 | cross-request budget sharing (Level-2 log-utility is exactly optimal); bypassed stragglers stop wasting draft compute | batch size, heterogeneous prompts |
| 11 | **Tree-of-Trees Mode A** (beam inside a dominant outcome), greedy-gated | B3, gated by D3 (best-of-W path selection breaks losslessness at T>0) | raises E_hit on cache hits | high-confidence outcomes, T=0 workloads |
| 12 | **Tree-of-Trees Mode B** (true tree verification, multi-round rejection) | B3 | lossless tree gains at all temperatures | T>0 |
| 13 | **Allocator tuning pass** (f_max, EMA βs, confidence calibration, CDF table) | B1 | unknown; deferred to the end by project decision | — |
| 14 | **K / branch-budget scaling study** (flash should let K and MQ_LEN grow at near-flat cost where vanilla's mask path degrades) | B2 thesis | the headline scaling figure for the paper | K, budget |
| 22 | **DP=2 draft shard on GPU 3** (blueprint's optional topology: split B≥8 across two draft GPUs, halving draft-round time and doubling branch capacity) | B (hardware table) | feature; slots after batch_global | large B, deep K |
| 23 | **b\* shift analysis — MEASURED 2026-11-02, hypothesis FALSIFIED in direction**: jit 141.2 vs fast 139.9 at B=1 (+0.9% jit), fast +9.1% at B=2, +19.6% at B=4 (flash K=4, --all cells) ⇒ **b\* ∈ (1,2)**. Flash cut the cost of a wasted round so far that the accurate fallback stops paying beyond B=1 — the stack moves b\* toward 1 (not up), which SIMPLIFIES deployment: fast backup is near-optimal everywhere | paper Thm 17 + our measurements | paper section: locate b\* empirically + the direction result | batch scaling |
| 24 | **vLLM/SGLang same-hardware baselines** (Qwen3-14B fits one 40GB card → runs on GPU 3 in parallel with main lane; repo harnesses exist) — **PAUSED by user 2026-11-01**; staging kept for resume: `~/vllm-venv` (vllm 0.32.0 + ninja installed), runner `/tmp/vllm_baseline.py` on the box; first attempt failed only on missing ninja, now fixed | paper's comparison set | completes the claims chain | final grid |
| 19 | **Saguaro sampling × SpecSched++ interaction study**: sweep the paper's C-downweighting (`--x`) jointly with intra_seq at T>0 — does dynamic allocation reduce the needed draft-distribution distortion, and do the hit-rate gains stack? (Compatibility verified in the audit, edge case 2.) | paper's Def 14/Thm 15 + our B1 | novel interaction result for the paper | temperature, tuning phase |
| 24 | **Mode B v2 — path-hedged pre-speculation** (the missing half of tree-of-trees; USER-COMMITTED 2026-11-01, sequenced after Pillars 1-2 complete): the draft's next-round tree currently roots on the spine only, so fork wins waste the next round (the measured pipeline penalty, ~0.5 tok/step). v2 hedges across shipped paths. Two designs, prefer (b): (a) split the MQ budget across paths by estimated win probability — outcomes become (path, depth) pairs in the allocator; (b) **decode a SECOND full tree rooted on the top beam path in the draft's idle window** — at T=0/K=4 the draft idles ~25-30 ms/round vs ~13 ms busy, so a whole second tree fits WITHOUT splitting the budget (needs 2× scratchpad + populate under both roots + lookup keyed by committed root) | B3 + measured fork economics | removes the fork-win miss penalty, the term holding Mode B at parity | T>0, fork-win rate |
| 20 | **Kernel v3: load/compute reordering** (ncu-directed) | ncu counters | **NEUTRAL — falsified**: 67.3 vs 67.0µs; Triton had already hoisted the loads | recorded as negative result |
| 21 | **Kernel: num_warps=1** — one warp owns the ~13×128 tile: reductions become barrier-free intra-warp shuffles, 4× more blocks resident per SM | num_warps sweep (1/2/4/8 → 9.2/26.1/67.4/116.9µs) | **WIN: 67.4 → 9.2µs (7.3×)**, ≈ −9.7ms/draft round; end-to-end gate in flight | small-tile kernels generally; the single largest kernel win |

### Kernel hill-climb log (chronological, every hypothesis recorded)

| iteration | hypothesis | result |
|---|---|---|
| v1-fused (#15) | merge in registers, not HBM | **WIN**: flash +9.7%, flash+intra +23.3% tok/s |
| v2 per-branch grid (#16) | fewer blocks + KV reuse beats waves | **LOSS**: 98 vs 67µs (occupancy collapse; L2-resident data made reuse moot) — reverted |
| v3 load reorder (#20) | hide L2 latency w/ parallel load streams | **NEUTRAL**: compiler already did it |
| PTX audit | narrow loads suspected (12:1 pipe-busy ratio) | **ACQUITTED**: loads are 128-bit vectors, no spills |
| num_warps sweep (#21) | tile too small for 4 warps' barriers | **WIN 7.3×**: 9.2µs at 1 warp — kernel now at its roofline-predicted floor |
| num_stages sweep (GPU-3 lane) | pipelining depth matters | **NEUTRAL**: 9.22–9.24µs flat across 1/2/3 |
| allocator single-pass (#17) | two full-V fp32 passes were the intra overhead | **small WIN**: long flash+intra 611.2→614.7 tok/s; math-equivalent (10 tests); remaining ~2.2ms/round is the irreducible-ish topk+lse at V=152k — revisit only if T>0 results warrant |
| Mode A v1 (tau=0.5, convert ranks>=1) | hypothesis: dominant outcomes gain more from depth than sibling guesses | **LOSS — two causes isolated**: populate's boolean-index filter = 24.9ms CPU block/round (drained decode queue; idle 22.6→0.25ms, draft CPU became pipeline bottleneck) AND 38% slot conversion cost hit rate 0.90→0.77; 643 vs 745.6 tok/s. Fixes in v2: sentinel keys (sync-free) + ranks>=2 of counts>=3 only, tau 0.25 |
| Mode A v2 (sync-free, conservative) | same hypothesis, engineering costs removed | **LOSS at T=0 — parked as a measured negative**: 691.1 vs 745.6 (−7.3%), hit 0.87→0.85 even at ~12% conversion (102k beam rows); machinery adds ~2.5ms/round GPU (winner-lse 1.67 + step-0 topk) on a saturated draft. Reading: at T=0 with a strong draft the greedy rollout usually IS the best path — draft-side best-of-W can't pay for itself; tree value requires the VERIFIER to see all paths (Mode B, core math done & MC-verified in ssd/utils/tree_verify.py). Flag + code stay for the T>0/Mode-B follow-up |
| Mode B wiring (`tree_reject`, AUDIT D11) | lossless tree verification: verifier sees all W beam paths, one-hot multi-round rejection at the fork; payoff regime T>0 | **LANDED flag-gated, Pillar-2 path PROVEN untouched**: flags-off gate @ d9ca30a — flash 349.8 (band 339.8–365.1), flashintra 358.8 (2nd-highest ever), vanilla 388.6 (band 386–405), rounds/hits identical; byte-FAIL = the standing D10 single-tie (1/16 generations, margin-adjudicated PASS-TIES). Target window K+1→1+W·K via two-pass LSE-merged attention (graph-captured; sgl-kernel lse conventions pinned vs dense ref, err 9.5e-7); composed-scheme MC losslessness in tests/test_tree_verify.py (TV<1.5% @ T=1, exact @ T=0). Mode B benchmark numbers tracked below as they land |
| Mode B T=0 correctness (16×192 gate workload) | greedy text must match vanilla modulo D10 ties | **PASS-TIES**: 3/10 generations diverged; margin probe: two EXACT fp ties (0.000000) + one 1-ulp gap (0.125 at logit 29.4 bf16) where the HF-eager reference argmax sides with MODE B, vanilla took the runner-up. Fork machinery engages at T=0: 0.27 forks/step reached, 67.6% won, 0.56 tok/step from beam paths |
| Mode B fixup forward: eager → fixed-shape CUDA graph | the draft's eager forward costs ~46 ms of pure dispatch (the documented constant that motivated every other graph); svc_fixup measured 62 ms/call (46 eager + amortized dynamo compile) | **WIN +22%**: smoke 413.7 → 504.1 tok/s; svc_fixup 62.4 → 0.70 ms CPU (3.4 ms replayed GPU, overlapped); service 15.2 → 4.2 ms. Three bugs en route, all now invariants: (1) capture/forward paths need @torch.inference_mode (autograd chains through the two-pass torch attention into the compiled layernorm → inductor backward error); (2) pad the fixup batch to max_num_seqs so the forward has ONE shape for the process lifetime (per-shape dynamo compiles were landing mid-serving); (3) every tensor a captured graph reads must be HELD — a local cu_seqlens_q was freed after capture and its reused memory IMA'd at replay |
| Mode B remaining adders vs flash twin (16×192, K=4: 504.1 vs 621.9) | — | **open climb targets, measured**: idle +8.8 ms (target period: verify 22→27.5 — suspect the ~640-launch in-window pass-B chain, fuse via the stage23 playbook; + fork python + compact_kv calls); alloc +3.4 ms CPU (beam-block dispatches); svc_hit 1.6 + svc_send 1.0 (29 MB [B,W,K,V] logits assembly+NCCL); build +1.2 |
| jit-chain fill for fork-win rows | fork wins mint forced misses (−0.5 tok/step); the fixup already restores the true prefix, so give those rows REAL jit chains | **LOSS in all three cells — reverted**: smoke 504.1→479.0, w2 T=0.7 560.7→525.1, w3 483.9→467.0. Hit rate gained as designed (0.85→0.88) but the response-path cost (fixup replay + K jit replays inside the target's recv wait, ~25% of rounds) exceeds the recovery gain. The trunk-KV fixup stays (correctness); the fill reverts to the plain forced-miss backup. Mode B's best remains w2-no-jit |
| jit-vs-fast backup retest @ B=8, K=4 (32k) | T_p dropped 3.5× since the original call, which raises b* — maybe jit now wins at B=8 | **FAST CONFIRMED**: jit 695.8 vs fast 793.0 (−12%), hit 0.80. Even cheap drafting doesn't pay for jit's serial miss-path chain at B=8; b* ∈ (1, 8) (jit won at B=1 in the early chain: 110.7 jit vs fast-era numbers). Thm-17 datapoint for #23; n-gram (free, nonzero acceptance) is the high-B fallback to beat |
| **Mode B VERDICT (2026-11-01): PARKED AT PARITY** | — | Best Mode B = tree_w=2, no jit fill: **560.7 vs incumbent fi 562.3 at T=0.7 K=6** (−0.3%, within noise); all other cells below. Lossless (PASS-TIES + MC proofs), fork mechanism works as designed (28-72% win rates), economics quantified: fork gains ≈ pipeline penalty (forced next-round miss) + window tax. Ship state: flag-gated `tree_reject`, off by default, zero impact on other modes. Revisit after Pillars 1-2 with #24 (second-tree hedging, removes the pipeline penalty) + in-window pass fusion (removes ~4-6 ms of the window tax). Permanent side wins kept: sync-free sampler, jit decode graph (#9), D10/D11 audit machinery |
| Budget-sweep anomaly ATTRIBUTED (target timers, K4F3 vs K4F6, 32k) | why does more fan-out lose despite hit gains and "free" draft slack? | **SOLVED — stream-ordering coupling**: verify fwd 6.33 vs 6.32 ms and verify python 11.43 vs 11.45 (F untouched, as predicted) — the whole loss sits in spec_extend 1.60→4.35 ms and step 24.06→26.94: the draft's bigger tree (MQ 15→30, dsteps 3.6→4.3 GPU) queues BEFORE its next-round response on the draft stream, so draft-GPU growth converts ~1:1 into target step time even with CPU idle slack. Breadth isn't free until the draft decouples its sends from the decode (low-priority stream for tree decode = the fix candidate; the old side-stream note was this same coupling). Hit 0.89 gained +4.5% tokens/step; step +12% → net −6.6% ✓ fully accounted |
| Target "verify python 11.4 ms" — CORRECTED | the timers split the "verify-bound ~22ms" story | **misread, now resolved by subdivision**: the 11.2 ms is the 14B forward's GPU DRAIN surfacing at verify()'s first `.any().item()` sync — wall timers after an async enqueue attribute GPU time to whatever syncs first (same artifact class as the draft-side lesson; GPU-true splits need CUDA events). The target IS compute-bound: fwd-enqueue 6.3 ms CPU + ~11 ms GPU verify compute ≈ the familiar verify-bound picture. The REAL python waste found en route: the suffix loop's PER-ROW draft_tokens[b,:n].tolist() (B serial D2H syncs/step) — fused into one D2H payload: **+1.7% (883.3 → 898.7 at K4F3), v_lists now 0.12 ms**. Banked for every config |
| Dual-baseline cell completed (K=6 T=0 32k) | — | vanilla constant **550.1** ≈ vanilla geometric 553.4-553.6 (wash, confirms flash-side); fi (intra) **676.0** hit 0.85 vs flash 681.1 hit 0.80 — intra is PARITY at this T=0 cell (hit didn't convert); its measured wins remain T=0.7 (+3.1%), the B-sweep cells, and the 131k instrument (+0.7% at K=6). Allocator claim wording: "parity at T=0, wins at T>0 / heterogeneity" |
| **batch_global FINAL VERDICT (2026-11-01, data-complete)** | heterogeneous showcase (SSD_INTERLEAVE, B=16) + objective ablations, ragged-Triton (no kernel tax), DP-optimality verified | **Hit-positive, overhead-bound — parity-class.** Heterogeneous B=16: intra 947.6 (hit .8583) vs bg log+floor 926.5 (.8635) / flat 926.8 (.8657) / flat_cal 932.3 (.8632); T=0.7: intra 737.5 (.8395) vs bg 727.7 (.8477). The theory-predicted hit epsilon is REAL and grows with T (+0.5 → +0.8 pt) but never repays the ~1.5-2% fixed overhead (alloc CPU + ragged plumbing — uniform across objectives, so NOT allocation quality). Flat did NOT collapse → the unfloored-log disaster was the log objective over-feeding diffuse rows (objective pathology), not cross-row level miscalibration — a controlled three-way result for the paper. SHIP: intra default; bg flag-gated with this boundary documented; remaining lever = overhead trim in the tuning pass (#13) to reach free-optionality parity |
| batch_global earlier verdict (superseded) | cross-request knapsack (#10) | Unconstrained knapsack: **LOSS −17..−19%, hit 0.83→0.67-0.71** (over-concentration starves recovery hedges; gain model over-credits deep hedges). **Hedging floor** (every row keeps K+1 rows; knapsack moves only the surplus): hit fully restored (0.84-0.86) but tok/s still −4..−8% vs intra (622.5/894.5/693.8 vs 676.0/934.2/733.9) at EQUAL hit — the gap ≈ the forced-FlashInfer ragged Stage-1 giving up TritonS1's ~+8%, plus ~1.5 ms alloc CPU. Reading: on this workload mix the surplus finds no heterogeneity the floor doesn't already cover. Unblocks: Triton ragged tiling; a genuinely heterogeneous workload (mixed difficulty/length) for the showcase. n-gram fallback works as designed (fills live, D4-lossless) but fires rarely at T=0 with healthy hit rates. Three integration bugs found/fixed en route: mass-bypass zero-total, EOS batch-shrink pinned copy, jit-capture in the timed window |
| Night-sweep --x block (x ∈ {2,4}) | (mis)read as the paper's knob | **INVALID SWEEP — knob run backwards** (caught from the paper by the user, 2026-11-01): Saguaro's Def-14 coefficient C ∈ [0,1] DOWNWEIGHTS the top-F draft tokens so the recovery residual concentrates on the cached candidates (Thm 15: hit up as C→0, acceptance down). x>1 worsens both sides — hence the uniform −20% with flat hit rates, now fully explained and NOT an anomaly. #19 redo queued: x ∈ {0.25, 0.5, 0.75} on fi + vanilla control; expected to also raise Mode B's fork-win rate (more residual mass on the deterministic top ranks) |

### ★ FINAL standings: see "FINAL REPORTABLE GRID" in bench/RESULTS_QUICK.md
### (2026-11-02..04, 131k, dual baselines, T=0 + T=0.7 + B=1; ours 929.6 /
### 776.2 / 145.1 — 1.89× AR, +68.7% vs authors' default at T=0). The
### section below is the earlier iteration-grade snapshot, kept for history.

### End-to-end standings (131k workload, B=8, fast backup, 2026-11-02 morning)

| config | tok/s | note |
|---|---|---|
| **flash+TritonS1 @ K=4 (best-vs-best)** | **947.0** | +24.6% over vanilla@K4 (760.2), +60.9% over vanilla@K6; verify-bound (round 9.46 ms) |
| flash+intra+TritonS1 @ K=4 | 938.7 | hit 0.87; parity with flash at K=4 (intra's regime is K≥6, T>0, large B) |
| flash+intra+TritonS1 @ K=6 | 745.6 | +26.7% over vanilla@K6, hit 0.87 |
| flash+TritonS1 @ K=6 | 740.2 | |
| vanilla @ K=6 | 588.6 | the authors' released-code default (paper states K=5 for SD baseline; SSD K unstated) |

### Older standings (32k workload, pre-TritonS1, 2026-11-01)

| config | tok/s | note |
|---|---|---|
| **flash (ours, Pillar 2)** | **629.1** | **+13.1% over the paper's system** |
| flash+intra (Pillars 1+2) | 614.7 | +10.5%; hit rate 0.85 vs 0.80; intra's regimes (T>0, batch_global) untested yet |
| vanilla (paper's Saguaro) | 556.2 | the baseline being beaten |
| vanilla+intra | ~543 | intra pays mask-path costs on vanilla |

### Memory-efficiency audit of the hot paths (2026-11-01) — tuning-pass items

Already right: replay slicing is view-only (no copies); all replay inputs are
in-place writes to static buffers; graph capture pools every allocation on the
hot path (replays do zero mallocs); kernel reads are row-contiguous by design.
Found suboptimal, with estimated cost at B=8/K=6/28 layers:

| # | Item | Cost today | Fix |
|---|---|---|---|
| 15 | **Merge not fused into the kernel**: O1/LSE1 and O23/LSE23 round-trip HBM (write 4 tensors, read 4, write final; ~4 MB/layer/step fp32 ≈ 0.4–0.5 ms/round of pure traffic), plus FlashInfer's bf16 O1 is `.float()`-copied | ~0.5 ms/round | pass O1/LSE1 into the Stage 2+3 kernel and emit the merged O directly; drop the fp32 copy |
| 16 | **GQA-duplicate KV loads in the kernel**: grid is (branch, q-head), so the 2 q-heads sharing a kv-head each load the same K/V rows | 2× KV traffic (small absolute: ≤13 rows × 256 B) | grid (branch, kv-head), process the GQA group per program; also tune num_warps for the tiny block |
| 17 | **Allocator does two full-vocab fp32 passes per round**: softmax over [B,K,V] for confidences, then a `clone()`+scatter+logsumexp over [B,K+1,V] for gains — ~100 MB of fp32 temporaries and duplicated reads of nearly the same logits (eager, outside graphs) | ~1–2 ms/round | one shared pass: topk+logsumexp in bf16, fp32 only on the [B,K+1,f_max] gather; mask without clone (scatter into a reused buffer) |
| 18 | **Stage-1 plan staging reallocates CPU tensors each round** (cpu() syncs for num_tokens/dbt, boolean-index allocs) | ~1–2 ms/round | persistent pinned CPU buffers + incremental page counts, same trick as upstream's cudagraph_helpers |

### Decode kernel census (SSD_KPROF round 51, flash, B=8 — 2026-11-01)

One round = 30.8 ms self-CUDA. The decode whale (26.8 ms here) decomposes:

| group | ms/round | calls | note |
|---|---|---|---|
| GEMMs (qkv/o/mlp, ampere_bf16 tiles) | ~13.8 | 364+168+168+28×3 | tiny-M (21 rows) tiles at ~55% of weight floor; incl. lm_head 2.18 ms / 6 calls (364 µs, 61% of its 311 MB read floor) |
| **Stage-1 FlashInfer prefix attention** | **5.6** | 168 + 168 merge | **27.2 µs/call vs ~3 µs bandwidth floor — 10× off**, launch/occupancy-bound at 21 queries; biggest single target |
| elementwise soup (aten eager) | ~3.2 | 736 @ 4.3 µs | residual adds / rope applies / casts — unfused eager aten |
| rmsnorm (torch.compile triton) | 2.0 | 791 @ 2.5 µs | already compiled, fine |
| cast+cat + silu·mul glue | ~1.7 | 196×3 | per layer-pass; fusion candidates |
| _stage23_kernel (ours) | 1.3 | 168 @ 7.7 µs | already hill-climbed (ledger 21); NOT the bottleneck |
| argmax/sampling + reduces | ~1.0 | 8+7 | [B,K+1,V] argmax 66 µs ×8 |

Reading: our custom kernel is 4% of the round; the recoverable meat is
Stage-1's fixed-cost overhead, the eager elementwise soup (→ fuse, ~2 ms
back), and tiny-M GEMM efficiency (gate+up already fused; rest is tile
quantization).

**Post-Stage-1-swap census** (kprof_s1, round 51): `_stage1_prefix_kernel`
2.89 ms/round @ 17.2 µs/call replaces FlashInfer's 4.56 + 1.06 (merge) = 5.6
ms — −2.7 ms/round, merge kernel gone. New ranking: GEMMs ~13 ms (364×13.8µs
small tiles + lm_head 2.17/6 calls), elementwise soup 3.18 (736 calls, needs
op-stack attribution), stage1 2.89, compiled norms 1.97, stage23 1.28.
Next decode targets, by ROI: soup attribution → fuse; small-GEMM autotune;
stage-1 split-KV (long-L).

**Stage-1 microbench** (GPU 3, exact shapes B=8 × MQ=21, page 256, fi 0.5.2):
prefill-as-used 43.3 µs (L=320) / 44.2 µs (L=704) vs KV-read floor 12.2/18.2 µs
— FLAT in L ⇒ fixed-cost/occupancy-bound (~20 CTAs on 108 SMs), ~2.4× floor,
not 10× (census floor estimate corrected). Decode-shaped alternative (168×
qlen-1 requests): 98/203 µs — WORSE (re-reads KV per query) — falsified, closed.
Remaining Stage-1 plan: custom tiny-tile Triton paged-prefix kernel in the
stage23 style (num_warps=1, program per (req, kv-head), GQA pair per program),
est. 44 → ~20-25 µs ⇒ ~3-4 ms/round.
Draft round floor ≈ service 2 + build ~4 + gemm floor ~8 + attn ~2 ≈ 16-18 ms
vs 33.5 today, with the step target-bound at ~22 ms → est. ceiling ≈ 1.6×
current aggregate tok/s before K-scaling/Pillar 3.

## PILLAR DECLARATIONS (per the definition-of-done: proven, not assumed)

### Pillar 1 — SpecSched++ dynamic allocation: DONE (2026-11-02)

- **Bug-free**: 21/21 allocator unit tests (EMA convergence, DP-optimality of
  Level-1 and Level-2 under both objectives, ragged-map equivalence, total
  preservation under universal miss and bypass-with-floor, n-gram fill);
  byte-identical e2e gates on every landed change; the EOS-shrink crash
  family fixed and regression-covered.
- **Performant, measured (GPU-true sections, 32k-tok cells)**: intra_seq
  default: **651.5 vs flash 645.6 at B=8 K=6 fast (+1.0%) with hit
  .8539 vs .8030 (+5.1pt)** — the dynamic allocator beats static fan-out
  end-to-end in its regime with a 0.69 ms GPU / 1.94 ms CPU alloc section
  against a ~5 ms draft margin. batch_global: best hit rate in the suite
  (.8584) at flash parity (644.5), opt-in. f_max insensitive (±0.3% across
  6/8/10) — **no pretuning required**, the run-out-of-the-box contrast to
  Thm-12's (a, r)-pretuned geometric baseline.
- **Known negative, stated**: intra costs −1.9% at B=1 K=4 greedy (plain
  flash is the B=1 showcase); bg −1.1% vs intra is dispatch-tax (fix known:
  graph the alloc chain; deferred as diminishing returns).

### Pillar 2 — Flash-SSD kernel path: DONE (2026-11-02)

- **Bug-free**: flash-vs-vanilla greedy byte-identity; every 2026-11-02
  kernel change gated byte-identical (D2: 4/4 cells incl. 32k-tok runs;
  split-KV: 2/2); fp-tie divergences on kernel swaps margin-adjudicated
  (AUDIT D10 protocol); flags-off vanilla integrity 557.9 -> 555.9 (noise).
- **Roofline/optimum arguments (measured ceiling ~1400 GB/s memcpy)**:
  - stage2+3 fused kernel: 9.2 us = **50.5% of its bytes-roofline** (the
    num_warps=1 win; the exemplar measurement).
  - stage-1 split-KV v2: B=8 L=2048 S2 = 70.6 us vs 48 us KV-traffic floor
    = **68% of roofline** (bandwidth-healthy; fi is 76.4 there); B=1 L=4096
    S8 = 29.4 us vs 12 us floor = 41% — latency-bound regime, documented,
    and still 4.1x over v1.
  - glue/D2: the draft forward is kernel-fixed-cost-bound (~2.4-3 ms per
    28-layer replay) — row-count work is at its floor; remaining headroom
    is kernel-count reduction, out of scope (ledger D2 row).
- **Win-or-dispatch satisfied at every measured shape**: auto table = Triton
  S8 at B=1 (+6.4% e2e over fi), v1 at B 2-16 short-L, SSD_S1_SPLITS=2 for
  B>=2 long-context (wins L 512-2048), FlashInfer for serving tiles
  (B*MQ>600) and L>~3k; D2 auto-gated to B==1 where it wins.
- **End-to-end standings**: B=8 best-vs-best 947.0 (+24.6% over vanilla's
  best, +60.9% over the authors' code-default); **B=1 145.1 = 2.17x AR /
  1.51x SD — beats the paper's 1.49 SSD/SD in its own regime**.

### Pillar 3 — Tree-of-Trees: CLOSED (2026-11-02) as a complete negative with
### controls, plus a working lossless mechanism (the #19 C-negative pattern)

- **The machinery works and is lossless**: Mode B multi-candidate rejection
  MC-verified + greedy-exact (tests), two-pass window attention verified vs a
  dense reference, fork-win hedging (v2) converts **73.1%** of fork-win
  requests to cache hits, and every divergence in the byte gates was
  margin-adjudicated to exact fp ties (D10 protocol).
- **The economics are negative on Qwen3-14B/0.6B at every operating point**
  (32k-tok cells, B=8 K=6 fast, tree2 off unless noted):
  | config | tok/s | hit | vs intra |
  |---|---|---|---|
  | intra T=0.7 | 532.1 | .843 | — |
  | Mode B W=2 tau=0.1 | 528.9 | .825 | −0.6% |
  | Mode B W=2 tau=0.25 | 517.4 | .805 | −2.8% |
  | Mode B W=2 tau=0.5 | 519.8 | .762 | −2.3% |
  | Mode B W=3 | 484.3 | .806 | −9.0% |
  | intra T=1.0 | 516.3 | .826 | — |
  | Mode B W=2 T=1.0 | 499.8 | .776 | −3.2% |
- **Mechanism of the negative**: fork wins are only 1.6–2% of seq-steps (the
  prize), while every beam slot is a sibling-outcome guess NOT taken
  (−2 to −8 pt spine hit, monotone in beam count) — Mode B approaches intra
  from below as beams→0 and never crosses. v2's hedging recovers the
  forced-miss term (+0.8 pt hit) but not the slot opportunity cost, and its
  naive integration serializes 23 ms GPU ahead of the next service (−34%);
  proper overlap needs a second scratch region + own graphs for a ≤+1%
  ceiling — not built, by the numbers.
- **Window fusion (#24b) skipped on evidence**: Mode B's two-pass window
  costs +15 ms verify-python per step, but full step time is at PARITY with
  intra (45.6 vs 44.6 ms) — the cost is hidden by the async pipeline, so
  fusing it cannot buy back the hit-rate gap. The deficit is allocation
  economics, not kernel time.
- Paper section: tree-of-trees as a mechanism + when-it-pays analysis (needs
  fork-win rate >> beam-slot hit cost — e.g., weaker drafts or higher-entropy
  targets), with the full control grid above.

## Methodology findings worth reporting

- **Backup choice masks allocator gains**: under jit backup a miss still yields
  2.8–3.0 tokens vs ~3.7 on a hit, so hit-rate improvements move throughput
  ≤1.5%; under fast backup (paper-optimal at B≥2) a miss yields 1.0. All
  vanilla-vs-dynamic comparisons must use fast backup. (RESULTS_QUICK.md)
- **B=1 step time is weight-bound**: the draft forward's matmuls dominate at
  tiny token counts, so attention-path improvements are invisible at B=1 —
  parity there is the expected result of a correct implementation; the deltas
  live at larger B, K, and budgets.
- Cross-hardware comparisons are ratios-only: A100-40GB/14B absolute tok/s is
  not comparable to the paper's H100/32B numbers.
- **Side CUDA stream for the draft: superseded by data, kept sequenced.** The
  section timers showed the draft GPU is saturated (busy ≈ the full step
  period at B=8), so a side stream cannot create capacity — it only hides
  latency where idle gaps exist. The intra stall was removed by deleting work
  and syncs instead (sync-free allocator, 17b). A draft-side stream split
  becomes relevant again once decode shrinks (whale below) or at small B where
  the draft GPU has slack.
- **The spec-extend section is a stream-ordered wait, not host overhead**: the
  step's first D2H sync (`speculations.cpu()`) blocks until the NCCL recv of
  the draft's response materializes, so ~13–16 ms of draft latency surfaces
  there. Batching 8 per-seq `.tolist()` syncs into one moved nothing
  (631.7→631.3 tok/s) because the first sync already absorbed the whole wait.
  Corollary: intra's +2.2 ms in this section is draft-GPU allocator/tree time
  delaying the response, and the fix is overlap (draft-side stream split /
  target-side deferred sync), not fewer host calls. This is also why the
  "target wait on draft response" recv timer reads ~0.25 ms — the recv enqueues
  instantly; the wait migrates to whoever syncs first.
