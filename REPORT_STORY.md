# The Story — report & talk spine

Per the writing guidance: question first, approach second, data WITH the
simple model that explains it, honest conclusions. Every beat below names
its evidence (table/figure) and its one-line insight model. WRITEUP.md
holds the numbers; this file holds the narrative.

## 0. The setup (research area → the unexplored question)

Speculative decoding makes big models faster by letting a small draft
model guess and the big model verify — exactly, with no change to the
output distribution. SSD (Saguaro) removed the last serial cost: the
draft pre-speculates all possible verification outcomes on its own GPU
*during* verification, so on a cache hit, drafting is free.

But SSD left two things fixed that control its two levers:
1. **Where the speculation budget goes** — a constant fan-out grid
   (K+1)×F, the same for every request, position, and round, even though
   acceptance varies wildly per token. Its own theory (Thm 12) offers
   only a *static* geometric schedule needing pretuned workload
   parameters.
2. **What a unit of budget costs** — the draft's tree attention
   materializes a boolean mask whose cost grows with depth (24→70 ms
   over K=4→10), so deeper speculation gets artificially expensive.

**The question: how much of SSD's remaining headroom is algorithmic
(allocate the budget by an online probability model) vs. systems (make
budget cheap and depth-invariant) — and can each be captured with no
pretuning and no loss of exactness?**

Widom's five intro questions, answered in order: (1) problem = the two
fixed things above; (2) interesting because hit rate and round time are
the only two levers of the dominant serving speedup, and SSD's own
theory says allocation matters but answers it only statically; (3) hard
because the naive fixes fail measurably — offline-tuned constants are
workload-dependent, the theoretically optimal static schedule only ties
a constant, offline acceptance modeling is redundant, and tree attention
"needs" a mask; (4) unsolved because the paper left allocation static
(Thm 12) and never touched the draft's kernels; ours differs by being
online with zero knobs, and mask-free with zero loss; (5) components =
the two pillars, results = the headline numbers, stated limitations =
one model pair, A100s, kernels hidden at 32B B=1, batch_global parity.
End the intro with a contributions bullet list pointing at sections
(Widom: clear contribution by page 3).

Goals / non-goals / constraints (Fatahalian): GOALS exact outputs at any
temperature, zero pretuning, same hardware budget as SSD. NON-GOALS:
changing the draft or target models (no EAGLE/Medusa-style training),
changing sampling semantics, distributed/multi-node serving. CONSTRAINT:
every comparison same engine, same box, same instrument.

Central insights, one sentence each (Fatahalian: name the organizing
observation; methods novelty alone is not the contribution):
- **Allocator**: the draft model already computes, for free and per
  token, a well-calibrated estimate of its own acceptance — chaining
  those into a stopping distribution turns budget allocation into an
  exact concave optimization with no knobs.
- **Kernels**: the SSD tree mask has so much structure it never needs to
  exist — prefix, staircase, and diagonals become loop bounds and
  log-sum-exp merges.

## Act 1 — the probability model (the dynamic scheduler)

Beat 1 · *Static allocation has no headroom in shape, only in level.*
The Thm-12 geometric optimum, given its best budget, only ever TIES the
best constant (245.4≈245.9 … 1239.5≈1240.7 at every B; again at 32B
725.7≈726.3). Insight model: budget (K) choice is everything; shaping a
static schedule is a wash → if allocation is to help, it must be online
and per-token. [cross-batch grid; 32B grid]

Beat 2 · *The model.* α̂(j) per speculated token → telescoped stopping
distribution P(stop at k) → bonus-token match probability g(k,m) →
expected payoff G = P·g → exact two-level top-k (concave ⇒ greedy
optimal). No knobs (f_max sweep FLAT).

Beat 3 · *Which α̂? The estimator sweep* — five probability models, two
temperatures, end-to-end [fig3; ★ ESTIMATOR ABLATION]:
raw confidence 752.7/.878 > γ·c 741.3 > γ-EMA 736.2 > offline
entropy-binned rank-CDF table 729.5 > flat ᾱ 728.2 (T=0.7 same order,
raw-c 607.6). Insight models, one per loss:
- flat ᾱ loses ⇒ per-token SHAPE is essential;
- γ·c loses ⇒ the calibration target (prefix-acceptance ᾱ) is biased
  low — everything after the first miss counts as rejected — so
  calibration under-allocates depth. Our own original design was wrong;
- the offline oracle loses ⇒ the draft's confidence already carries the
  entropy signal online (rank-1 coverage 98%→11% across entropy bins,
  fig5-right), computed for free every token. One line of code with no
  knobs matches offline acceptance modeling.

Beat 4 · *What the allocator is worth on the UNMODIFIED engine.*
Drop-in, pure algorithm: +7.8% at the authors' default (594.0 vs 550.9),
+1.6% at their best config, hit ceiling .879–.884 — invariant to batch,
budget, and engine path. [2×2 factorial]

Act-1 cliffhanger: the allocator's conversion of hit rate into
throughput is capped by what a unit of budget COSTS — and on vanilla,
depth is expensive (mask cost grows with K). Enter Act 2.

## Act 2 — the kernels (Flash-SSD)

Beat 1 · *The limitation.* Vanilla materializes the tree-attention mask
(prefix block | glue staircase | per-step diagonals); building/reading
it dominates draft rounds and grows with K: 24.2→50.5→69.9 ms at
K=4/8/10. The draft becomes the long leg exactly when speculating
deeper. [fig4]

Beat 2 · *The approach.* Three mask-free stages — the mask's structure
becomes loop bounds: (1) shared-prefix attention once per round, ONE
query row per request (split-KV + log-sum-exp merge); (2)+(3) glue
staircase (col ≤ parent k) and per-step tree decode with the same
running-softmax merge trick as FlashAttention. Exactness preserved
(byte-level gates). Dispatch to FlashInfer where its tiles win (≳3k
context) so the shipped path never loses at any shape.

Beat 3 · *What it's worth.* Rounds flat at 11–13 ms at every K ⇒ the
end-to-end kernel gain GROWS with depth: +25.4/+29.5/+30.7% over vanilla
at K=4/5/6, hit rate untouched (losslessness visible in the data —
vanilla and flash hit rates match at every budget). [matrix; fig4]

Beat 4 · *Where it shows and where it hides (overlap economics).* At
B=1-14B the draft is the long leg → kernels +15%; at 32B the verify
dominates → kernels nil at B=1, +7% at B=8. Simple model: kernels buy
draft-side time; they pay where drafting is nearest the critical path.
[32B grid; §4 draft/verify leg measurements]

## Act 3 — composition (the full stack)

- 2×2 factorial: contributions independent and additive (+25% kernels in
  both contexts; +6pt hit allocator in both contexts). Neither is an
  artifact of the other.
- Matched-budget matrix: every system peaks at the same budget (K=4 F=3)
  ⇒ the optimum is a model-pair property; the full stack owns the entire
  hit/throughput Pareto frontier. [fig6]
- Headlines: 14B 2.16/2.17/2.05/1.91/1.60× AR at B=1..16, +15–27% over
  the best TUNED static baseline; the paper's own 32B model: baseline
  replicated (2.28× vs their 2.29×), full stack 2.01× AR, +47% vs their
  default; externals 1.54× vLLM AR. [fig1; fig2]

## Honest conclusions (what we learned, including what failed)

1. Our original calibrated estimator was WORSE than no calibration — the
   measured acceptance rate is prefix-biased; we shipped the simpler
   model and said why.
2. Offline acceptance modeling is redundant with the draft's own
   confidence — kills our own "fit a proper model" hypothesis.
3. Tree-of-trees: three controlled negatives (position-0 beams, comb
   forks, fork-win hedging). Mechanism: when the draft's best token is
   wrong, its 2nd-best is diffuse, not near-miss — breadth beats depth.
   Lossless machinery ships flag-off with when-it-pays analysis.
4. Saguaro-C sampling knob: loses in BOTH directions on this pair.
5. batch_global: hit-positive, overhead-bound — parity class; the
   epsilon theory predicted is real but never repays its CPU cost here.
6. The allocator optimizes a PROXY (hit probability, not expected
   tokens): it keeps buying hit rate (.900 at F=4) after throughput has
   peaked, because marginal hits sit on diffuse chains that accept less.
7. Two upstream engine bugs found/fixed en route (admission thrash;
   TP KV-pool asymmetry) — infrastructure honesty.

## Next steps (from the data, not speculation)

1. **Draft/verify budget balancing**: at B=8 the draft is slack
   (round 9.46 ms ≪ verify), so a "fill the verify window" model says
   bigger budget is free — yet F=4 LOST 5%. The simple model is missing
   a term (cache/slot pressure? hit-quality dilution? pipeline hit
   latency max(1,T_p)?). Instrument the gap, then size the budget online
   so draft time ≈ verify time per round.
2. **Value-weighted gains**: replace P(hit) with E[tokens | hit] in G —
   spend the .900-hit headroom on throughput instead (fixes conclusion 6).
3. Tree-of-trees conditions: regimes where 2nd-best is near-miss
   (code-completion-like, low-entropy forks) — the when-it-pays table.

## Writing prescriptions adopted (Widom + Fatahalian)

- **Abstract**: problem, approach, contributions; minimal background; not
  repeated verbatim anywhere.
- **Evaluation covers Widom's four comparisons**: absolute (tok/s, × over
  AR), vs naive (vanilla SSD at default AND at its tuned best — the
  dual-baseline rule), vs prior work (the paper's published ratios,
  replicated 2.28×≈2.29× before being beaten; vLLM externals), and among
  our own variants (estimator sweep, matched-budget matrix, hillclimb,
  2×2 factorial).
- **Fatahalian's responsibility test**: every key design decision gets an
  ablation showing IT drives the result — estimator choice (5-way sweep),
  allocator on/off (factorial, both engine paths), kernels on/off
  (factorial), budget (matrix + hillclimb), objective (log vs flat vs
  floor), backup policy (b* measurement). Alternatives are discussed per
  decision ("should", not just "can").
- **Related work placement**: brief positioning in the intro (SD, SSD,
  FlashAttention/FlashInfer, trained-draft methods as non-goals); full
  comparisons live in a late "Discussion and Related Work" since they
  need our technical content (Thm-12 tie, Saguaro-C negative).
- **Conclusions**: short, concrete numbers, NOT an abstract repeat; the
  honest-negatives list stays in the evaluation, not hidden.
- **Future work**: bullets, flagged as in-progress vs open (ours: open).
- Mechanics: notation defined before use; figures at top of page near
  first reference; no nonreferential "this"; print once before submit.

## Figure map

fig1 headline scaling · fig2 32B ladder · fig3 estimator sweep ·
fig4 kernel rounds vs K · fig5 allocator hit edge + entropy curve ·
fig6 matched-budget matrix + Pareto. Report sections above name their
figures; the talk is Act 0 (1 slide) → Act 1 (3) → Act 2 (3) → Act 3 (2)
→ honest conclusions + next steps (2).
