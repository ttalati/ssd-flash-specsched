# Flash-SSD & SpecSched++ — paper draft skeleton (assembled 2026-11-02)

Every number below is measured on 4×A100-SXM4-40GB, Qwen3-14B TP=2 target +
Qwen3-0.6B draft, and traceable to OPTIMIZATIONS.md / bench/RESULTS_QUICK.md.
Base system: Saguaro ("Speculative Speculative Decoding", arXiv 2603.03251),
authors' released code (tanishqkumar/ssd). Dual-baseline rule: every showcase
table carries BOTH the constant-F authors'-code default AND the best Thm-12
geometric static baseline.

## 1. Headline results — THE REPORTABLE GRID (131k instrument, 512 prompts
## × 256 tok, 4 datasets interleaved; target model decision: 14B)

| B=8 | T=0 (hit) | T=0.7 (hit) |
|---|---|---|
| AR (TP=2) | 493.0 | 491.8 |
| sync-SD K=5 (paper's SD) | 457.8 | 430.5 |
| vanilla SSD, authors' default (K=6) | 550.9 (.804) | 466.6 (.791) |
| vanilla SSD, best constant static (K=4) | 742.3 (.823) | 648.4 (.811) |
| vanilla geometric (best Thm-12) | 737.8 (.817) | 643.3 (.804) |
| flash K=6 (kernels only) | 719.9 (.804) | 573.7 (.788) |
| flash+intra K=6 (allocator row) | 716.9 (.856) | 576.4 (.843) |
| **ours: flash K=4** | **929.6 (.822)** | **776.2 (.809)** |

B=1 T=0: AR 67.0, sync-SD 92.1, vanilla SSD 125.7, **ours 145.1** →
**2.17× AR, 1.58× SD — beats the paper's own 1.49× SSD/SD in its regime —
and +15.4% over vanilla SSD like-for-like** (vanilla's own ratios here,
1.88×/1.36×, sit below the paper's 32B numbers exactly as Thm 7 predicts
for a smaller target). B=8 ratios: **1.89× AR,
2.03× sync-SD, +68.7% vs authors' default, +25.2% vs best static** (T=0);
1.58× AR / +66.4% / +19.7% at T=0.7. Grid-internal findings: the Thm-12
geometric optimum loses to plain constant-F at every headline cell (Def 11
fails empirically); sync-SD sits BELOW AR at batch 8 (batched verification
kills synchronous speculation — the async story); allocator rows: +5.2pt
hit at parity in-regime.

**Row semantics — "ours" = the FULL STACK (kernels + intra, K=4),
promoted 2026-11-09.** Under the shipped raw-c prior, intra at the
optimal budget is positive at both temperatures and both model scales:
941.1 vs 930.6 at T=0 (+1.1%, hit .884 vs .822), 798.7 vs 788.7 at T=0.7
(+1.3%, .869 vs .809), 793.1 vs 778.4 at 32B (+1.9%, .861 vs .795 —
**2.01× AR, +47.0% vs the authors' default at the paper's model**);
parity within noise at B<8 (−0.9..+0.8%). The earlier −1.9% K=4
inversion that kept intra out of the headline was a γ-prior artifact.
Updated full-stack batch row (14B, this box): 144.6/284.7/531.1/941.1/
1486.2 = 2.16/2.17/2.05/1.91/1.60× AR, hit .883–.884 at every B. The
kernels-only row stays as the ablation rung. Contribution split for the
paper: kernels carry most of the throughput (+25–31% at matched budget,
growing with K); the allocator adds +4.5–7 pt hit everywhere, converts
to throughput in proportion to how misallocated the static grid is
(+4.6% at K=6, +1–2% at the optimum, parity when over-provisioned — the
proxy-objective finding, §3.2), and recovers most of a mis-chosen
budget's penalty (550.9 → 752.7 at K=6) with zero offline tuning.

- **External engines, same instrument** (128 prompts × 256 greedy, B=8):
  ours 855.9 vs **vLLM 0.32 AR 557.4 (1.54×)** vs vLLM draft-model SD 242.5
  (3.53×; vLLM's spec mode is slower than its own AR at batch 8 — reported
  as measured). Ours uses one extra GPU for the draft (stated).

- **Best-vs-best (B=8, greedy, 131k tok): 947.0 tok/s vs vanilla-SSD-at-its-
  best 760.2 (+24.6%), vs the authors' code-default config 588.6 (+60.9%).**
- **B=1 (the paper's own regime): 145.1 tok/s = 2.17× AR / 1.51× sync-SD —
  beats the paper's reported 1.49× SSD/SD** (Qwen3-32B, 5×H100) on a smaller
  target where less verify latency can hide drafting.
- Per-dataset (B=8, T=0; ours flash K=4 vs authors-default K=6): gsm +22.8%,
  humaneval +19.7%, alpaca +40.6%, ultrafeedback +45.5% — wins everywhere,
  largest where acceptance is lowest (cheap rounds matter most on misses).
- T=0.7 (fresh dual-baseline row, 2026-11-02): **ours (flash K=4) 733.2 vs
  authors'-default vanilla K=6 462.8 (+58.4%) vs best-static vanilla K=4
  619.6 (+18.3%)**, hit .811 vs .797/.813.

### 1.1 Cross-batch scaling (2026-11-09, 8×A100 box; full table in
### bench/RESULTS_QUICK.md ★ CROSS-BATCH GRID)

Every grid row now exists at B ∈ {1, 2, 4, 8, 16} (131k instrument, T=0).
Ours (full stack): 144.6 / 284.7 / 531.1 / 941.1 / 1486.2 tok/s =
2.16/2.17/2.05/1.91/1.60× AR and +15–27% over the best tuned static
baseline at every B, hit .883–.884 at every B (kernels-only rung:
145.1/282.3/535.8/930.6/1463.7, hit ~.82). Cross-box
anchors: AR B=8 487.4 vs 493.0, ours B=8 930.6 vs 929.6, vanilla B=2 182.7 vs
the night-sweep's 181.2. Three cross-batch findings: (i) the Thm-12 geometric
schedule, given its best budget (K=4 list), TIES the best constant fan-out at
every batch size — the static baseline's strength is entirely the budget
choice, i.e., exactly the quantity SpecSched++ selects online; (ii) the
allocator's +5pt hit gain holds at every B with its throughput delta growing
monotonically with batch (−0.4% → +0.8% → +1.4% at B=2→4→16, T=0); (iii)
sync-SD crosses below AR between B=4 and B=8, sharpening the async story.
b* ∈ (1, 2) re-confirmed on the fixed engine (fast 282.3 vs jit 261.8, B=2).

### 1.2 The paper's original model: Qwen3-32B (2026-11-09, TP=4 + draft on
### 5 GPUs; full table in bench/RESULTS_QUICK.md ★ 32B SAME-MODEL GRID)

Same instrument, same engine, the paper's own target model. B=8: ours
(full stack, K=4) **793.1 tok/s = 2.01× AR (394.2), +47.0% over the
authors' default (539.6)**, +9.2% over best static (726.3); kernels-only
ablation rung 778.4 (1.97×). B=1: 115.0 = **2.28× AR (50.4)** — the
regime where the paper stakes its 1.49× SSD/SD claim (B=1 measured
kernels-only; the full stack is parity at B=1 at 14B). Scale findings:
(i) the intra no-regression control closes as a WIN at matched K=6 —
flash 705.0 (hit .771) → flash+intra 736.8 (.853), +4.5%/+8.2 pt, matching
the 14B post-rawc shape (+4.6%); at K=6 the full stack recovers nearly the
entire mis-chosen-budget penalty (539.6 → 736.8). (ii) Geometric vs
constant replicates: 725.7 vs 726.3, a tie. (iii) The kernel and allocator
contributions trade places as the target grows: kernels +25%→+7.2% at B=8
and +15%→nil at B=1 (TP=4 verify dominates rounds, overlap hides
draft-side time — the overlap-economics prediction, confirmed at scale),
while the allocator's hit edge grows +5.1→+8.2 pt. (iv) Speculation is
relatively MORE valuable at 32B (best vanilla 2.28× AR at B=1 vs 1.88× at
14B): the paper's model choice flatters the baseline method; our
headroom there flows through the allocator.

## 2. System contributions (Pillar 2: Flash-SSD)

### 2.1 Mask-free 3-stage draft attention
Branch-major KV scratchpad; Stage 1 = planned-once-per-round paged-prefix
attention; Stage 2+3 = one fused Triton kernel over the glue staircase +
branch history; exact base-2 LSE merge. Byte-identical to vanilla; removes
mask materialization, 2D mask packing, per-step replans, and strided
step-major KV reads. Scaling: vanilla rounds grow 24→70 ms over K=4→10 while
flash stays flat 11–13 ms (5.4× at K=10) — the headline scaling figure.

### 2.2 Kernel engineering at the done-bar (roofline-proven)
- stage2+3 fused kernel: 9.2 µs = **50.5% of its bytes-roofline** (num_warps=1:
  one warp owns the ~13×128 tile; 7.3× over the num_warps=4 variant).
- Triton Stage-1 + split-KV v2: fixed-grid split-KV with an in-kernel DIRECT
  path (no capture-time length decision). B=1 L=4096: 121→29.4 µs (4.1×);
  beats FlashInfer to L≈1024 at B=1 and over L 512–2048 at B=8; 68% of the
  KV-traffic roofline at B=8 L=2048. E2e: **B=1 136.3→145.1 (+6.4%),
  byte-identical.**
- Win-or-dispatch policy: measured dispatch table (Triton S8 at B=1, v1 at
  B 2–16 short-L, S2 for long-context, FlashInfer for serving tiles and
  L≳3k); the system never silently runs a losing kernel shape.
- D2 "almost-zero-prefill" commit: strip-reuse replaces K of K+1 glue rows on
  all-hit rounds. Byte-identical; +0.8% at B=1, loses at B=8 → shipped gated
  to B==1. **Structural finding: the 0.6B draft forward is kernel-fixed-cost-
  bound (~2.4–3 ms per 28-layer graph replay), so row-count deltas are ~free
  in both directions; headroom is kernel-count reduction, not fewer rows.**

### 2.3 CUDA-graph discipline
Glue / per-step tree graphs per batch bucket; slot −1 padding; every tensor a
captured graph reads lives on the owner object (two IMA postmortems recorded);
jit single-token decode graph (miss rounds ~238→~10 ms under jit backup).

## 3. Algorithmic contributions (Pillar 1: SpecSched++)

### 3.1 SpecSched++ = online Theorem-12
The paper's geometric static fan-out (Thm 12/18) needs the (a, r) hit-curve
parameters pretuned per workload, and its Def-11 power-law premise fails
empirically on our traces. SpecSched++ maintains per-token acceptance EMAs
(the D1 estimator fix: numerator/denominator EMA — the naive EMA of k/K
converges to 0.70 when true α=0.9) and allocates fan-out by exact two-level
top-k on concave per-position hit curves, per round, per request, per
position — no pretuning, workload-adaptive out of the box. f_max sweep is
FLAT (650.4/651.9/652.2 at 6/8/10): no sensitive knob.

### 3.2 Measured allocator results
- intra_seq (default): +5–6 pt hit rate in every head-to-head; after the
  sync-free-round rework it beats static fan-out end-to-end: **651.5 vs
  flash 645.6 at B=8 K=6 fast (+1.0%) at hit .854 vs .803.** At K=4 greedy
  the edge inverts (−1.9% at B=1): intra's regime is K≥6 and T>0.
- batch_global (Level-2 log-utility knapsack, DP-optimality unit-proven):
  best hit rate in the suite (.8584, +0.45 pt over intra) at flash parity
  (644.5) — ships opt-in as measured free optionality. The calibration arc
  is a reportable ablation: unfloored log objective collapses diffuse rows
  (hit .83→.67); flat-sum doesn't collapse (proving the pathology is the
  log objective's relative marginals, not level miscalibration); the hedging
  floor (keep K+1 rows/request, redistribute surplus) restores it; flat /
  flat_cal / log+floor all land within 0.6%.
- **Matched-budget matrix (12 cells, one box, B=8 — fig6)**: every system
  peaks at K=4 F=3 (the budget optimum is a model-pair property); kernel
  gain grows with K (+25.4→+30.7%); the full stack owns the entire
  (hit, throughput) Pareto frontier. Hillclimb with the allocator on:
  F=4 −5.1% (hit .900, best recorded), K=5 −13.5%.
- **2×2 factorial (allocator × kernels, B=8)**: intra on the authors'
  UNMODIFIED mask path beats vanilla SSD at both budgets — 754.3 vs
  742.3 at K=4 (+1.6%), **594.0 vs 550.9 at K=6 (+7.8%)**, hit .879–.884
  — so the allocator is a drop-in, pure-algorithm win independent of our
  kernels, and the two contributions are additive (+25% kernels in both
  contexts). Intra's edge is larger on vanilla: its slow mask-bound
  rounds put drafting nearer the critical path, so hits are worth more.
- **Proxy-objective finding**: intra maximizes hit PROBABILITY, not
  expected tokens — the marginal hits it buys sit on diffuse positions
  whose chains accept fewer tokens, so its throughput edge scales with
  how misallocated the static grid is (+4.6% at K=6, +1–2% at the
  optimum, ~0 when over-provisioned, where only the proxy gap and ~1%
  alloc overhead remain). Future lever: weight candidate gains by
  E[tokens | hit] to convert the .900-hit headroom into throughput.

**Status of the n-gram bypass (honesty note).** The ᾱ<0.25 per-request
n-gram bypass (the paper suggests n-gram in one line; the trigger rule,
EMA machinery and floor contract are ours) is BUILT and lossless-verified
(one-hot q-logits, unit + integration tests; fills ran live in the
batch_global experiments) but it is flag-gated OFF and contributed to NO
reported number: on the four showcase datasets ᾱ≈0.82 never approaches
the 0.25 trigger, and the engine's own metrics line (n-gram fills,
"counted as hits") is absent from every showcase log. Present it as a
robustness mechanism for pathological text, with no measured end-to-end
claim attached.

### 3.3 Estimator ablation (#26): what should α̂(j) be?
Five priors for the per-position acceptance estimate, measured at the
allocator showcase cell (flash+intra K=6 B=8, 131k instrument; full tables
in RESULTS_QUICK ★ ESTIMATOR ABLATION). Three findings for the paper:
1. **Shape is essential.** A flat per-request ᾱ (no per-position signal)
   gives up 2–4 pt hit vs any draft-confidence-shaped prior.
2. **Level calibration is harmful.** Raw clipped draft confidence c(j)
   beats the shipped γ·c (γ = ᾱ/c̄) at BOTH temperatures: 752.7 vs 741.3
   tok/s (+2.2 pt hit) greedy, 607.6 vs 586.7 (+2.5 pt) at T=0.7.
   Explanation: ᾱ is a prefix-acceptance rate — everything after the first
   miss counts as rejected — so the calibration target is biased low and
   γ·c under-allocates depth. The uncalibrated per-token confidence is the
   less-biased estimate of per-token acceptance.
3. **An offline oracle adds nothing.** An entropy-binned rank-CDF table
   fitted on 39,498 logged outcomes shows strong structure (rank-1
   coverage falls 98%→11% across entropy bins) yet blending it into the
   prior lands at or below shipped at both temperatures: the draft's own
   confidence already carries the entropy signal, online and for free.
   This kills the "you need offline acceptance modeling" objection.
Default flipped to raw-c after a B=16 confirmation pair: γ·c 1096.5
tok/s (.8551, reproducing the grid cell) vs raw-c 1119.3 (.8794) —
four cells (B∈{8,16} × T∈{0, 0.7}), four raw-c wins. The grid's
flash+intra rows were measured under γ·c, so they understate the
shipped configuration.

## 4. Overlap economics (the draft-side budget)

B=1 draft sections show the draft is the longer leg (busy ~16 ms vs idle
~11 ms); at B=8 the system is verify-bound (draft round 9.46 ms << verify).
Stream-ordering coupling: extra draft GPU time converts ~1:1 into target step
time at B=1 because the response queues behind tree decode — measured via the
budget-sweep anomaly, and again when Mode B v2's second tree serialized ahead
of the service (−34%). Budget sweeps at the verify-bound point: (K=4, F=3) is
the measured optimum; extra budget raises hit rate but net throughput falls
(second-order target-side cost per step — open attribution note).

## 5. Theorem 17's b\* located empirically (#23)

jit (accurate fallback) wins B=1 by +0.9% (141.2 vs 139.9); fast wins from
B=2 (+9.1%) and B=4 (+19.6%) ⇒ **b\* ∈ (1, 2)** on the full stack. Direction
result: our stack moves b\* toward 1 (not up, as first hypothesized) — flash
makes a wasted round cheap enough that the accurate fallback stops paying
beyond B=1. Deployment simplifies to fast-everywhere.

## 6. Tree-of-Trees (Pillar 3): lossless mechanisms, three controlled negatives

Three branch placements built, gated lossless, and measured (T=0.7 K=6 B=8):
position-0 beams (Mode B, 517.4), mid-chain comb forks (475.4; fire 50% more
often, win 40% less — low draft confidence predicts a DIFFUSE target
residual, not a near-miss), and second-tree fork-win hedging (73% conversion,
ceiling capped by the 1.6-2% fork-win rate). All lose to breadth (intra
532.1). Unifying mechanism: the draft's top-1 continuation is reliable when
the root is right, and its 2nd-best is unreliable when it isn't — so
hedging converts best exactly where it is least needed. Details below.

Mode B ships every beam path to the verifier's multi-round one-hot rejection
(MC-verified lossless; greedy-exact; two-pass trunk+window attention with
natural-log LSE merge verified against a dense reference). v2 adds fork-win
hedging: a second tree decoded in the draft's idle window, rooted on the top
beam path, addressed by fork-win request keys (seq, 1000+m, rec') — it
converts **73.1%** of fork-win requests into cache hits.

The economics are negative on this model pair at every operating point:
Mode B ≤ intra at every beam_tau (.1/.25/.5 → 528.9/517.4/519.8 vs 532.1,
T=0.7) and at T=1.0 (499.8 vs 516.3), monotone in beam count. Mechanism:
fork wins are 1.6–2% of seq-steps, while every beam slot forgoes a sibling-
outcome guess (−2..−8 pt spine hit). Window fusion was considered and
rejected on evidence: step time is at parity with intra (45.6 vs 44.6 ms)
despite +15 ms of two-pass verify python — the cost hides in the async
pipeline; the deficit is allocation economics, not kernel time. When it
would pay: fork-win rate ≫ beam-slot hit cost (weaker drafts, higher-entropy
targets) — stated as the when-it-pays analysis.

## 7. Saguaro sampling (C / --x): negative with controls (#19)

T=0.7, K=6, B=8: plain 563.0 (hit .84) vs C ∈ {0.25, 0.5, 0.75}:
470.1/468.7/465.8 — hit rate UNMOVED (.84–.85) while the acceptance cost is
fully real (~−16%). Vanilla control reproduces the loss (486.6 → 402.7 at
C=0.5). With the earlier x>1 sweep (invalid direction), the knob is measured
unprofitable in both directions on Qwen3-14B/0.6B. (Audit note: C∈[0,1]
DOWNWEIGHTS top-F per Def 14/Thm 15 — the direction was initially misread
from the paper; both directions are now controlled.)

## 8. Methodology (reportable)

- **Byte-identity is tie-conditional (D10)**: greedy gate failures are
  adjudicated by a margin probe at the divergence token; every adjudicated
  case this project measured was an exact fp tie (margin 0.000000), and AR
  vs vanilla themselves differ 3/10 under the same gate. Round-pacing
  changes (kernel swaps, v2) flip ties without breaking losslessness.
- **Wall timers after async enqueues mislead** (twice measured): "verify
  python 11.4 ms" was GPU drain at the first sync; per-section CUDA events
  summed at exit are the standard here. GPU-true graph-replay timing for all
  kernel numbers.
- **Eager dispatch tax** on a 0.6B draft: ~46 ms/forward (~1.6 ms/layer) —
  capture-or-die; a capture inside the timed window masquerades as a
  −8..−43% regression (caught by the flags-off gate).
- Perf-gate discipline: scripts/perf_gate.sh before/after every landed
  change (byte-identity + tok/s + round ms into perf_history.csv); every
  optimization — wins, losses, neutrals — ledgered in OPTIMIZATIONS.md.
- **Two upstream engine bugs found and fixed during the cross-batch finals**
  (full postmortems in the 2026-11-09 ledger section): (1) scheduler
  admission thrash under deep queues at low batch (AR B=2: 59.2 → 131.2
  tok/s; the first fix attempt, a per-slot admission cap, was itself rejected
  by the regression gate at −19% on the async headline cell — the shipped
  watermark reproduces healthy cells to ±1%); (2) TP ranks probing free
  memory independently sized their KV pools differently on a shared box, so
  scheduler-issued block ids overran the smaller rank's pool inside the
  verify graph (IMA) — fixed by min-reducing the block count over the TP
  group, caught by env-gated pre-replay input validation (SSD_VERIFY_DEBUG).
  Both reinforce the paper's methodology claim: sanity-math on every cell +
  fail-fast chains + reproduce-before-trust catches what unit tests cannot.

## 9. Status / remaining items

- RESOLVED: final grid run on 14B (user decision 2026-11-02; the box cannot
  host the paper's 32B topology — TP=4 leaves no draft GPU, TP=3 impossible
  with 8 KV heads, TP=2 leaves ~7GB/GPU KV); vLLM external baselines done.
- Optional/parked: SGLang second external baseline (not staged); DP=2 draft
  shard (#22); window fusion (closed on step-time-parity evidence).
- Open attribution note for the paper: T>0 target-side overhead compressing
  the async edge; second-order target cost of extra draft budget.
- Next phase: manuscript assembly from this document + OPTIMIZATIONS.md +
  bench/RESULTS_QUICK.md (all claims trace to ledger rows).
