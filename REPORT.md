# Flash-SSD and the dynamic scheduler: Online Budget Allocation and Mask-Free Kernels for Asynchronous Speculative Decoding

## Abstract

Asynchronous speculative decoding (SSD) hides drafting latency by
pre-speculating all possible verification outcomes on a separate GPU, but
it leaves two quantities fixed that jointly determine its speedup: *where*
the speculation budget is spent (a constant fan-out grid, identical for
every request, position, and round) and *what a unit of budget costs* (a
materialized tree-attention mask whose cost grows with speculation depth).
We address both. **the dynamic scheduler** allocates the fan-out grid online, per
round, per request, and per position, by chaining the draft model's own
per-token confidence into a stopping distribution and solving an exact
concave top-k; it requires no offline tuning and, in a five-way ablation
of acceptance models, the *uncalibrated* confidence beats every calibrated
and offline-fitted alternative. **Flash-SSD** rewrites the draft's tree
attention as three mask-free stages whose structure lives in loop bounds
and log-sum-exp merges, holding draft rounds flat at 11–13 ms where the
baseline grows 24→70 ms with depth. On a 131k-token four-dataset
instrument, the combined system reaches 2.16–1.60× autoregressive
throughput at batch sizes 1–16 on Qwen3-14B (+15–27% over the best *tuned*
static baseline), and on the original paper's Qwen3-32B configuration it
reaches 2.01× autoregressive, +47% over the authors' shipped default,
after first reproducing the authors' own headline ratio to within one
percent. A 2×2 factorial shows the two contributions are independent and
additive, and the allocator alone is a drop-in +7.8% on the authors'
unmodified engine. We also report what failed: our own calibrated
estimator, an offline-fitted acceptance oracle, a tree-of-trees
speculation scheme, and the paper's proposed sampling modification — each
closed with controlled measurements.

## 1. Introduction

**The problem.** Speculative decoding accelerates LLM inference by letting
a small draft model propose tokens that the large target model verifies in
a single forward pass; the accept/reject rule keeps the output
distribution exactly that of the target. SSD ("speculative speculative
decoding") removes the remaining serial bottleneck: while the target
verifies round *t*, a dedicated draft GPU pre-speculates for every way
round *t* could end, caching a speculation for each (accepted-count, bonus
token) outcome. When verification lands on a covered outcome — a *cache
hit* — the next round's draft tokens are already available, and drafting
costs no wall-clock time at all. SSD fixes two things, however. First, the
pre-speculation budget, a grid of (K+1)×F branches (K = speculation depth,
F = per-position fan-out), is spent uniformly — the same allocation for
every request, position, and round, although acceptance probability varies
enormously per token. Second, the draft computes its branch-structured
attention through a materialized boolean mask whose construction and
reading cost grows with K, making depth itself expensive.

**Why it matters.** Hit rate and round time are the only two levers of
this speedup, and the two fixed choices above control exactly those
levers. The SSD paper's own theory (its Theorem 12) acknowledges that
allocation matters, but answers it only with a *static* geometric
schedule whose parameters must be pre-fit per workload and whose power-law
premise we find fails empirically.

**Why naive fixes fail.** Each obvious fix is measurably insufficient.
Tuning constants offline is workload- and model-dependent (we show the
optimal budget shifts with the model pair and that budget choice dominates
all other static decisions). The theoretically optimal static schedule, at
its best budget, only ever *ties* the best constant — shaping a static
allocation is a wash. Fitting an offline acceptance model from logged
outcomes — the "principled" approach — turns out to be redundant with a
signal the draft already computes for free. And tree attention appears to
need its mask, until one notices the mask's three regions are regular
enough to become loop bounds.

**What we do differently.** We make the allocation *online* with zero
tunable knobs, driven by a probability model whose inputs are free
by-products of the draft's forward pass; and we make budget cheap and
depth-invariant by eliminating the mask entirely, dispatching to
FlashInfer at the shapes where its tiles win so the shipped path never
loses at any shape. Everything preserves exactness: outputs are
distributionally identical to the target model at every temperature.

**Components, results, limitations.** The two components are described in
§3 and §4; §5 evaluates them separately, composed, and against four kinds
of baselines. Headlines: 2.16/2.17/2.05/1.91/1.60× autoregressive at
B=1/2/4/8/16 on Qwen3-14B; 2.01× autoregressive and +47% over the authors'
default on their own Qwen3-32B setup; the allocator alone is +7.8% on the
authors' unmodified engine. Stated limitations: one model family
(Qwen3, 0.6B draft), one GPU type (A100-40GB), kernels contribute nothing
at 32B batch-1 (verification hides the draft entirely), and the
cross-request allocator level is parity-class, not a win.

**Contributions.**
- the Dynamic Speculation Scheduler, an online fan-out allocator: a per-token acceptance model,
  a telescoped stopping distribution, and an exact two-level top-k; plus a
  five-way ablation showing raw draft confidence beats calibrated and
  offline-fitted acceptance models at both temperatures (§3).
- Flash-SSD, a three-stage mask-free draft attention with fused
  log-sum-exp merges and shape-based dispatch; draft rounds flat in K
  (§4).
- A measurement methodology and results: a 12-cell matched-budget matrix,
  a 2×2 factorial proving independence/additivity, cross-batch and
  cross-scale grids with dual static baselines, and a replication of the
  original paper's headline before beating it (§5).
- Controlled negative results: tree-of-trees speculation, the paper's
  Saguaro-C sampling knob, calibrated estimators, an offline acceptance
  oracle, and an unfloored cross-request objective (§6).

## 2. Background: the SSD system

A round proceeds as follows. The target verifies the draft's K speculated
tokens for each request in one batched forward pass. Verification is
prefix-structured: it stops at the first rejected token, having accepted
k ∈ {0..K} tokens, and emits one *bonus* token of its own. During this
verification, the draft — on its own GPU — pre-speculates for next round.
Since it cannot know (k, bonus), it covers, for each stopping position k,
the F most likely bonus tokens, and grows a K-deep speculation branch from
each: (K+1)×F branches cached under outcome keys. A covered outcome is a
hit (free drafting); a miss falls back to a *backup*: either instant
filler tokens ("fast", the authors' design) or a synchronous draft call
("jit"). The paper's Theorem 17 predicts a critical batch b\* below which
jit wins; we measured b\* ∈ (1, 2) for this model pair — jit wins at B=1
(its stall hurts only one request), fast wins from B=2 up (282.3 vs 261.8
tok/s at B=2; any member's stall delays the whole batch, and with hit rate
~0.82, some member misses in ~80% of B=8 rounds).

All numbers in this report use a fixed instrument: 512 prompts (128 each
from GSM8K, HumanEval, Alpaca, UltraFeedback — the paper's four datasets),
256 output tokens each (131,072 tokens total), greedy decoding unless a
temperature is stated, on A100-SXM4-40GB GPUs. Qwen3-14B runs TP=2 plus a
draft GPU; Qwen3-32B runs TP=4 plus a draft GPU — the paper's own
topology. Run-to-run spread on identical configurations is ~1%. Two
upstream engine defects found during this work are fixed in all reported
cells and documented in the ledger: a scheduler admission policy that
thrashes the KV pool under deep queues (autoregressive B=2 measured 59.2
tok/s before, 131.2 after a free-block watermark guard), and a
tensor-parallel KV-pool sizing race in which ranks probe free memory
independently and the scheduler can issue block ids beyond the smallest
rank's pool (fixed by an all-reduce MIN; previously an intermittent
illegal-memory-access under a shared-GPU neighbor).

## 3. the dynamic scheduler: allocating the budget by an online probability model

### 3.1 Static allocation has no headroom in shape

We first established what static allocation can and cannot do. Given its
best budget, the paper's Theorem-12 geometric schedule *ties* the best
constant fan-out at every batch size at 14B (245.4≈245.9, 399.9≈418.6,
746.1≈742.3, 1239.5≈1240.7 tok/s) and again at 32B (725.7≈726.3). The
static baseline's entire strength is its *budget* (K, F); the shape of a
static schedule contributes nothing. If allocation is to help, it must be
dynamic: per request, per position, per round.

### 3.2 The model

For each speculated token at depth j, let c(j) be the draft's own
probability of the token it chose — a free by-product of its forward pass.
The allocator estimates the acceptance probability as α̂(j) = clip(c(j)),
chains these into a proper stopping distribution
P(stop at k) = α̂(1)···α̂(k)·(1 − α̂(k+1)) (telescoping to total mass 1),
and scores each candidate branch (position k, candidate m) by
G(k, m) = P(stop at k) · g(k, m), where g is the draft's masked,
renormalized probability that the bonus token is candidate m (the
just-rejected token is excluded — if the target had wanted it, it would
have been accepted). Since g is sorted non-increasing in m, each
position's payoff curve is concave, and an exact two-level top-k over G is
provably the optimal allocation of b slots. The default level allocates
within each request ("intra"); a cross-request auction ("batch_global")
ships opt-in (§6). A per-request bypass to an n-gram predictor exists for
pathological text (trigger: acceptance EMA < 0.25) but — stated plainly —
never fires on these datasets and contributes to no reported number. The
allocator exposes no tunable parameters; its one structural constant,
f_max, measures flat (650.4/651.9/652.2 at 6/8/10).

### 3.3 Which probability model? The estimator ablation

The acceptance estimate α̂ is the heart of the model, so we ablated five
versions end-to-end (flash+intra, K=6, B=8; confirmations at B=16 and at
K=4):

| acceptance model | T=0 tok/s (hit) | T=0.7 tok/s (hit) |
|---|---|---|
| raw confidence c(j), clipped (ships) | **752.7 (.878)** | **607.6 (.868)** |
| γ·c, γ = ᾱ/c̄ (our original design) | 741.3 (.856) | 586.7 (.843) |
| γ-EMA·c (slow-EMA calibration target) | 736.2 (.858) | 590.9 (.845) |
| offline entropy-binned rank-CDF table | 729.5 (.856) | 583.3 (.837) |
| flat per-request ᾱ (no per-token shape) | 728.2 (.839) | — |

Three findings, each with its explaining model:

1. **Per-token shape is essential.** The flat model knows each request's
   true average acceptance and still gives up 2–4 hit points: knowing
   *which* positions are risky matters more than the overall rate.
2. **Level calibration is actively harmful.** The calibration target ᾱ is
   a *prefix*-acceptance rate — every token after the first miss counts as
   rejected — so it is biased low; γ drags all estimates down, the chained
   stopping distribution decays too fast, and the allocator under-invests
   in depth. The uncalibrated confidence is the less biased estimator of
   per-token acceptance. (Our own first design was the calibrated one; the
   data overruled us.)
3. **Offline modeling is redundant.** The fitted table (39,498 logged
   outcomes, binned by draft entropy) has strong structure — the target
   matches the draft's top choice 98% of the time in the lowest-entropy
   bin and 11% in the highest — yet blending it into the prior lands at or
   below the shipped model at both temperatures. The draft's confidence
   *is* an entropy-conditioned acceptance signal, recomputed for free at
   every token; an offline oracle has nothing to add.

Raw confidence confirmed at B=16 (1119.3/.879 vs 1096.5/.855 calibrated)
and shipped as the default.

### 3.4 What the allocator is worth on the unmodified engine

On the authors' engine exactly as published — materialized masks, no
kernel changes — the allocator is a drop-in, pure-algorithm win: +1.6% at
their best configuration (754.3 vs 742.3 at K=4) and **+7.8% at the
configuration they ship** (594.0 vs 550.9 at K=6), with the hit rate
raised to .879–.884. That ceiling turns out to be an invariant: the
allocator reaches .879–.884 at every batch size (1–16), every budget
tested, and both engine paths; only the *conversion* of hit rate into
throughput varies, with where the bottleneck sits (§5.4). Which raises the
question the next section answers: the conversion is capped by what a unit
of budget costs — and on the baseline engine, depth is expensive.

## 4. Flash-SSD: making budget cheap and depth-invariant

### 4.1 The limitation

Vanilla SSD evaluates branch-structured attention by building a boolean
mask with three regions — a shared-prefix block, a "staircase" for the
glue pass (each branch attends its parent chain up to its fork point), and
repeating per-step diagonals for tree decode — and the cost of building
and reading it grows with depth: draft rounds measure 24.2 / 50.5 / 69.9
ms at K = 4 / 8 / 10. Deep speculation is thus penalized by the engine
itself, independent of whether it would pay algorithmically.

### 4.2 The approach

The mask's regions are regular enough to never exist. Flash-SSD computes
the same attention in three mask-free stages: **Stage 1** attends each
request's shared prefix once per round with *one query row per request*
(not per branch), as a paged split-KV kernel whose partial results merge
by log-sum-exp — the same running-softmax algebra FlashAttention uses.
**Stages 2–3** handle the glue staircase (a loop bound: column ≤ parent's
fork position, plus the branch's own contiguous slots) and the K
tree-decode steps, each fusing its partial output into the running
(numerator, log-sum-exp) pair, so no intermediate softmax and no mask
tensor are ever materialized. Exactness is enforced by byte-level
output gates against the masked reference. At shapes where FlashInfer's
tiles are genuinely better (contexts ≳3k), a dispatcher routes to it, so
the shipped path wins or ties every shape.

### 4.3 What it is worth

Draft rounds become flat in depth: 11.2 / 12.0 / 12.9 ms at K = 4 / 8 / 10
(5.4× faster than vanilla at K=10). End-to-end at matched budget the
kernel gain *grows with depth* — +25.4%, +29.5%, +30.7% over vanilla at
K=4, 5, 6 (B=8) — exactly the round-time curve surfacing in throughput.
Hit rates are untouched at every budget (vanilla .823/.855/.812/.804 vs
flash .822/.855/.811/.804): the kernels change speed, not behavior, which
is losslessness made visible in the data.

### 4.4 Where kernels pay: overlap economics

Kernels buy draft-side time, so they pay where drafting is near the
critical path. At 14B batch 1 the draft is the long leg (busy ~16 ms vs
~11 ms idle) and kernels give +15%; at batch 8 the system is
verify-bound and the gain is +25% through cheaper rounds; at 32B,
verification (TP=4) dominates so completely that kernels give +7% at
batch 8 and *nothing* at batch 1 (115.0 vs 114.9 tok/s) — the overlap
hides them. This is the cleanest confirmation of the system's economics:
the same code, worth +15% or +0% depending only on which side of the
overlap is critical.

## 5. Evaluation of the composed system

### 5.1 The 2×2 factorial: the contributions are independent

| B=8, tok/s (hit) | vanilla engine | + Flash kernels |
|---|---|---|
| **no allocator** | K=4: 742.3 (.823) · K=6: 550.9 (.804) | 930.6 (.822) · 719.9 (.804) |
| **+ intra allocator** | 754.3 (.884) · 594.0 (.879) | **941.1 (.884)** · 752.7 (.878) |

The kernels add ~+25% in both rows; the allocator adds its hit points in
both columns. Neither contribution is an artifact of the other, and the
allocator's throughput conversion is *larger* on the slower engine
(+7.8% vs +4.6% at K=6): vanilla's mask-bound rounds keep drafting nearer
the critical path, so hits are worth more there. Our kernels partially
obsolete our allocator's time savings — both effects measured.

### 5.2 The matched-budget matrix

Across four budgets × three systems (12 cells, one box, B=8), every
system peaks at the same budget (K=4, F=3): the optimal budget is a
property of the model pair, not of the system. A hillclimb with the
allocator active confirms it is a local optimum (F=4: −5.1% despite the
best hit rate recorded, .900; K=5: −13.5%). In the (hit rate, throughput)
plane, the full stack owns the entire Pareto frontier (fig. 6).

### 5.3 Headline grids

**Qwen3-14B, across batch** (tok/s; AR = autoregressive):

| | B=1 | B=2 | B=4 | B=8 | B=16 |
|---|---|---|---|---|---|
| AR (TP=2) | 67.0 | 131.2 | 258.9 | 493.0 | 926.6 |
| sync-SD (K=5) | 92.1 | 163.7 | 278.4 | 457.8 | 724.6 |
| authors' default (K=6) | — | 182.7 | 303.5 | 550.9 | 885.8 |
| best static baseline | 125.7 | 245.9 | 418.6 | 746.1 | 1240.7 |
| **ours (full stack)** | **144.6** | **284.7** | **531.1** | **941.1** | **1486.2** |

= 2.16/2.17/2.05/1.91/1.60× AR and +15–27% over the best *tuned* static
baseline, with hit .883–.884 at every batch size. Synchronous speculative
decoding falls below plain autoregressive between B=4 and B=8 — batched
verification kills synchronous speculation, which is the asynchronous
story in one row. At T=0.7 the ordering holds (full stack 798.7 at B=8,
+23% over best static).

**Qwen3-32B — the paper's own setup** (TP=4 + draft, same datasets):
our faithful baseline first *replicates* the paper: vanilla SSD at B=1 is
2.28× AR against their published 2.29×. On top of that, the full stack at
B=8 reaches **793.1 tok/s (.861) = 2.01× AR, +47.0% over the authors'
default**, +9.2% over the best static. Per-dataset wins at 14B range from
+19.7% (HumanEval) to +45.5% (UltraFeedback) over the default — largest
where acceptance is lowest, i.e., where cheap rounds matter most.

**External engines, same instrument**: 1.54× vLLM 0.32 autoregressive and
3.53× vLLM draft-model speculative decoding (whose spec mode is slower
than its own AR at batch 8 — reported as measured; ours uses one extra
GPU for the draft, stated).

### 5.4 The proxy-objective finding

The allocator maximizes hit *probability*; the objective is tokens per
second. The matrix shows the proxy is tight exactly when budget is scarce
or misallocated and loose when abundant: at K=6 the allocator converts
its hit points into +4.6–7.8% throughput; at the optimum, +1–2%; at
over-provisioned budgets (F=4, K=5) it still buys hit rate (to .900) but
converts none of it, because its marginal hits sit on diffuse positions
whose speculation chains accept fewer tokens, and because at batch the
system is verify-bound, so the draft time a hit saves is mostly hidden.
Hit rate is the allocator's instrument, not its goal — a distinction the
future-work section acts on.

## 6. What did not work

Reported with the same rigor as the wins; all machinery below ships
flag-off, verified lossless.

1. **Our own calibrated estimator** (§3.3): worse than no calibration at
   both temperatures; the measured acceptance rate is prefix-biased.
2. **The offline acceptance oracle** (§3.3): real structure, zero
   marginal value over the online signal.
3. **Tree-of-trees** (mid-round forking / beam speculation): three
   controlled negatives (position-0 beams 517.4, mid-chain comb forks
   475.4, fork-win hedging — all below plain intra 532.1 at T=0.7; same
   ordering at T=1.0). Mechanism: when the draft's best token is wrong,
   its second-best is *diffuse*, not near-miss — forks fire 50% more
   often precisely where they win 40% less. Breadth beats depth.
4. **Saguaro-C** (the paper's proposed sampling modification, Def. 14):
   loses in both directions of its knob on this model pair, for both
   systems — closed with a vanilla control.
5. **The cross-request allocator** (batch_global): hit-positive
   (best in suite, .858) but overhead-bound — parity-class at ~1.5–2% CPU
   cost. An unfloored log-utility objective *collapses* (hit .83→.67 by
   over-feeding diffuse rows); a flat-sum objective does not, proving the
   pathology is the objective's relative marginals, not miscalibration; a
   per-request floor restores it. A three-way control worth reporting.
6. **n-gram bypass**: built, lossless, never needed on these workloads.

## 7. Discussion and related work

Speculative decoding and its exactness guarantee originate with
draft-and-verify sampling (Leviathan et al.); SSD/Saguaro (Kumar, Dao,
May) contributes the asynchronous pre-speculation architecture we build
on, including the outcome-keyed cache, backup policies, and the static
fan-out theory whose empirical content we characterize (its Theorem 12
schedule ties constants; its Theorem 17 crossover we measure at
b\* ∈ (1,2); its Theorem 7 speedup model matches our overlap economics).
FlashAttention's running-softmax recomputation and FlashInfer's paged
kernels supply the kernel vocabulary Flash-SSD applies to
branch-structured draft attention; our contribution there is the
three-stage mask-free decomposition and the win-or-dispatch discipline.
Trained-draft methods (EAGLE, Medusa) change the draft model itself and
are an explicit non-goal: everything here treats both models as given,
which is what makes the allocator a drop-in for existing deployments.

## 8. Conclusions

Both of SSD's fixed choices were worth unfixing, for different reasons
and by different amounts. Making budget cheap (kernels) is worth +25–31%
at matched budget, growing with depth, and is the larger lever at batch;
making allocation online (the probability model) is worth a +6–8 point
hit-rate ceiling that is invariant to batch, budget, and engine, converts
to +1.6–7.8% throughput in proportion to how wrong the static
configuration is, and costs one line of arithmetic per token with zero
knobs. The two compose additively to 2.16–1.60× autoregressive across
batch sizes and 2.01×/+47% at the original paper's own 32B
configuration — after reproducing that paper's headline to within 1%. The
most consequential single finding is negative: every attempt to be more
sophisticated about the acceptance model — calibration, moving averages,
offline fitting — lost to the rawest possible signal, because the
sophistication imported a biased target while the raw signal was already
entropy-conditioned. The second most consequential is the proxy gap: hit
rate can be bought past the point where it converts to speed.

## 9. Future work

- **Verify/draft budget balancing (open).** At B=8 the draft is slack
  (9.46 ms round ≪ verify), so a "fill the verify window" model predicts
  bigger budgets are free — yet F=4 costs −5.1%. The simple model is
  missing a term (candidate hypotheses: hit-quality dilution §5.4,
  pipeline hit latency, cache-slot pressure). Instrument the gap, then
  size the budget online so draft time ≈ verify time per round.
- **Value-weighted gains (open).** Replace P(hit) with
  E[tokens | hit] in the allocator's objective, spending the .900-hit
  headroom on throughput (acts on §5.4).
- **Tree-of-trees conditions (open).** Characterize regimes where the
  draft's second-best is near-miss rather than diffuse (e.g.,
  low-entropy forks in code), where the lossless forking machinery
  should pay.

---
*Figures: fig1 (scaling), fig2 (32B ladder), fig3 (estimator sweep),
fig4 (round time vs K), fig5 (hit edge + entropy curve), fig6
(matched-budget matrix + Pareto) in `bench/figures/`. Every number's
provenance: `bench/RESULTS_QUICK.md` (tables) and `OPTIMIZATIONS.md`
(the ledger, including everything that lost).*
