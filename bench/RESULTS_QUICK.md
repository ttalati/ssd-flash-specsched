# Results — 4× A100-SXM4-40GB (ee339), Qwen3-14B TP=2 + Qwen3-0.6B draft

## ★ FULL-STACK PROMOTION + MATCHED-BUDGET MATRIX (2026-11-09, post-rawc;
## all cells this box, 131k instrument, fail-fast chains)

**HEADLINE CHANGE: "ours" = kernels + intra allocator at K=4 (full stack).**
Under the shipped raw-c prior, intra at the optimal budget is positive at
both temperatures and at both model scales; the old −1.9% K=4 inversion
was a γ-prior artifact.

Full-stack batch row (intra K=4 F=3, raw-c, this box; kernels-only anchor
in parens):
| B | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| tok/s | 144.6 (145.1) | 284.7 (282.3) | 531.1 (535.8) | **941.1** (930.6) | **1486.2** (1463.7) |
| hit | .883 (.822) | .884 (.824) | .884 (.825) | .884 (.822) | .883 (.821) |

= 2.16/2.17/2.05/1.91/1.60× AR; +15.0/+15.8/+26.9/+26.1/+19.8% vs best
static; hit pinned at .883–.884 at EVERY batch (allocator holds its
ceiling regardless of B). T=0 throughput vs kernels-only: parity within
noise below B=8 (−0.9..+0.8%), +1.1/+1.5% at B=8/16.

Deciders for the promotion:
- **T=0.7 pair (K=4 B=8)**: kernels 788.7 (.809) vs full stack **798.7
  (.869)** — +1.3%, +6.1pt.
- **32B (K=4 B=8, TP=4+draft)**: kernels 778.4 (.795) vs full stack
  **793.1 (.861)** — +1.9%, +6.6pt → **2.01× AR, +47.0% vs authors'
  default at the paper's model**. (32B B=1 remains quoted at the measured
  kernels-only 115.0; full-stack B=1 at 32B not run — 14B says parity.)

**MATCHED-BUDGET MATRIX (B=8, T=0, 12 cells, one box)** — tok/s (hit):
| budget | vanilla SSD | + Flash kernels | + intra (full stack) |
|---|---|---|---|
| K=4 F=3 | 742.3* (.823) | 930.6 (.822) | **941.1 (.884)** |
| K=4 F=4 | 726.3 (.855) | 909.1 (.855) | 893.6 (.900) |
| K=5 F=3 | 633.1 (.812) | 819.6 (.811) | 814.5 (.880) |
| K=6 F=3 | 550.9 (.804) | 719.9 (.804) | 752.7 (.878) |

(*published cell; this-box anchors within 1%.) References: AR 493.0,
sync-SD 457.8 — every cell beats both. Findings:
1. **Kernel gain grows with K** at matched budget: +25.4/+25.2/+29.5/+30.7%
   over vanilla at K4F3/K4F4/K5F3/K6F3 — the round-time story (fig4)
   measured end-to-end. Vanilla and flash hit rates match at every budget
   (same policy, speed-only change — losslessness visible in the data).
2. **Every system peaks at K=4 F=3**: the optimal budget is a property of
   the model pair, not the system; the allocator does not move it, it adds
   +4.5–7pt hit at whatever budget you run.
3. **Hillclimb with the allocator on**: F=4 −5.1% (hit .900, best ever),
   K=5 −13.5% → K=4 F=3 + intra is the local optimum.
4. **2×2 FACTORIAL (allocator × kernels, B=8)** — intra WITHOUT our
   kernels, on the authors' materialized-mask path:
   | | vanilla | + intra | intra effect |
   |---|---|---|---|
   | K=4 | 742.3 (.823) | **754.3 (.884)** | +1.6%, +6.1pt |
   | K=6 | 550.9 (.804) | **594.0 (.879)** | **+7.8%**, +7.5pt |
   Compare the flash context (+1.1% K=4, +4.6% K=6): the contributions
   are independent and roughly additive; intra's throughput edge is
   LARGER on vanilla because vanilla's slow draft rounds put drafting
   nearer the critical path, so hits are worth more. Standalone claim:
   **the allocator is a pure-algorithm, drop-in +7.8% on the authors'
   unmodified engine at their default config** (and +1.6% at their best
   config), hit ceiling .879–.884 regardless of path or budget.
5. **Hits are not all equal (proxy-objective finding)**: intra maximizes
   hit probability, not expected tokens — the marginal hits it buys sit on
   diffuse positions whose chains accept fewer tokens, so its throughput
   edge scales with how MISallocated the static grid is (+4.6% at K=6,
   +1.1% at K=4, ~0 when over-provisioned at F=4/K=5 where only the proxy
   gap and ~1% alloc overhead remain). Future work: weight gains by
   E[tokens | hit] to spend the .900-hit headroom on throughput.

## ★ 32B SAME-MODEL GRID (2026-11-09, the paper's original target:
## Qwen3-32B TP=4 + 0.6B draft on 5 GPUs of the 8×A100 box; 131k
## instrument, T=0, fast backup, same fixed engine; night32.sh chain,
## 10/10 cells clean)

B=8:
| config | tok/s | hit |
|---|---|---|
| AR (TP=4) | 394.2 | — |
| vanilla K=6 (authors' default) | 539.6 | .772 |
| vanilla K=4 (best constant) | 726.3 | .794 |
| best geometric (K4-budget [6,4,2,2,1]) | 725.7 | .799 |
| flash K=6 (kernels only) | 705.0 | .771 |
| flash+intra K=6 (raw-c default) | 736.8 | **.853** |
| **ours: flash K=4** | **778.4** | .795 |

B=1: AR 50.4; vanilla K=4 114.9 (.796); ours flash K=4 115.0 (.795).

Ratios at B=8: ours = **1.97× AR**, **+44.3% vs authors' default**, +7.2%
vs best static. At B=1: **2.28× AR** (paper's headline regime; its
SSD/SD-class claim is 1.49×).

32B findings: (1) **intra no-regression control CLOSED as a win**: at
matched K=6, flash 705.0 (.771) → flash+intra 736.8 (.853) = **+4.5%
tok/s, +8.2 pt hit** — same shape as 14B post-rawc (+4.6%), now at the
paper's model; intra + kernels recover nearly the whole mis-chosen-budget
penalty (539.6 → 736.8, +36.6% at K=6). (2) Geometric again exactly ties
best constant (725.7 vs 726.3) — the shaping-is-a-wash finding replicates
at 32B. (3) Kernel gains shrink as the target grows: +7.2% at B=8 and
+0.05% (nil) at B=1, vs +25%/+15% at 14B — verify at TP=4-32B dominates
rounds, so draft-side savings are hidden by overlap (b*/overlap economics
confirmed at scale); kernels-only at K=6 still +30.7% over the default.
(4) Speculation is relatively MORE valuable at 32B: best vanilla is
2.28× AR at B=1 (vs 1.88× at 14B) — the paper's model flatters the
method; our additions stack mostly via the allocator at this scale.

## ★ CROSS-BATCH GRID (2026-11-09, 8×A100 shared box ee339-team, 131k
## instrument, T=0, fast backup, fixed engine — see ledger: admission
## watermark + TP-pool min-reduce; cross-box anchors: AR B=8 487.4 vs 493.0,
## ours B=8 930.6/939.0 vs 929.6, van B=2 182.7 vs night-sweep 181.2)

| tok/s (hit) | B=1* | B=2 | B=4 | B=8* | B=16 |
|---|---|---|---|---|---|
| AR (TP=2) | 67.0 | 131.2 | 258.9 | 493.0 | 926.6 |
| sync-SD K=5 | 92.1 | 163.7 | 278.4 | 457.8 | 724.6 |
| vanilla K=6 (authors' default) | — | 182.7 (.804) | 303.5 (.806) | 550.9 (.804) | 885.8 (.802) |
| vanilla K=4 (best constant) | 125.7 (.823) | 245.9 (.824) | 418.6 (.825) | 742.3 (.823) | 1240.7 (.822) |
| best geometric (3 lists, incl. K4-budget) | — | 245.4 (.818) | 399.9 (.818) | 746.1 (.816) | 1239.5 (.816) |
| flash K=6 (kernels only) | — | 243.9 (.804) | 440.2 (.806) | 719.9 (.804) | 1084.4 (.804) |
| flash+intra K=6 (allocator) | — | 242.9 (**.856**) | 443.5 (**.856**) | 716.9 (**.856**) | 1099.8 (**.855**) |
| **ours: flash K=4** | **145.1** (.822) | **282.3** (.824) | **535.8** (.825) | **929.6** (.822) | **1463.7** (.821) |

\* B=1 and B=8 from the published grid (old box); every other cell this box,
single engine version. Ratios, ours vs: AR 2.17/2.15/2.07/1.89/1.58×;
sync-SD 1.58/1.72/1.92/2.03/2.02×; authors' default +54.5/+76.5/+68.7/+65.2%
(B2/B4/B8/B16); best static +14.8/+28.0/+25.2/+18.0%.

Cross-batch findings: (1) geometric K4-budget TIES best constant at every B
(245.4≈245.9, 399.9≈418.6, 746.1≈742.3, 1239.5≈1240.7) — Thm-12's shaping is
a wash, the budget choice is everything, and it retro-explains the published
B=8 "geometric 737.8 ≈ van4 742.3" (the lost lists were K4-budget). (2)
Kernels-only gains +33/+45/+31/+22% over default at B=2/4/8/16, hit
unchanged. (3) Allocator: +5.1-5.2pt hit at EVERY B at T=0 with throughput
delta growing monotonically with batch (−0.4% → +0.8% → ~0 → +1.4%). (4)
sync-SD crosses below AR between B=4 (278.4 > 258.9) and B=8 (457.8 < 493).
(5) b* recheck post-fix: ours_b2 fast 282.3 vs jit 261.8 → b* ∈ (1,2) stands.

## ★ ESTIMATOR ABLATION (#26, 2026-11-09, flash+intra K=6 F=3 B=8, 131k
## instrument, solo lane GPUs 4,5,6 — what should α̂(j) be?)

T=0 (greedy):
| prior | α̂(j) | tok/s | hit |
|---|---|---|---|
| **raw-c** | clip(c(j)) — shape only, no calibration | **752.7** | **.8782** |
| γ·c (shipped) | clip(γ·c(j)), γ=ᾱ/c̄ per round | 741.3 | .8561 |
| γ-EMA·c | γ with 0.85-EMA'd c̄ | 736.2 | .8584 |
| table blend | offline entropy-binned rank-CDF (39,498 outcomes) | 729.5 | .8561 |
| ᾱ flat | per-request EMA, no shape | 728.2 | .8386 |
| (logging pass) | γ·c + outcome logging | 701.5 | (tax ~5%) |

T=0.7:
| prior | tok/s | hit |
|---|---|---|
| **raw-c** | **607.6** | **.8681** |
| γ-EMA·c | 590.9 | .8453 |
| γ·c (shipped) | 586.7 | .8434 |
| table blend | 583.3 | .8366 |

Findings: (1) **shape is essential** — flat ᾱ gives up 2–4 pt hit vs any
confidence-shaped prior. (2) **Level calibration hurts**: raw draft
confidence beats γ·c at BOTH temperatures (+1.5%/+2.2pt at T=0,
+3.6%/+2.5pt at T=0.7). Mechanism consistent with the prefix-acceptance
bias: ᾱ counts everything after the first miss as rejected, so the
calibration target is biased low, γ drags α̂ down, and P(k) products
under-allocate depth; raw c(j) is the less-biased per-token estimate.
(3) **Offline oracle adds nothing**: the fitted table has strong entropy
structure (rank-1 coverage 98%→11% across the 8 entropy bins) yet blending
it in is ≤ shipped at both temps — the draft's confidence already carries
the entropy signal online, for free. (4) **B=16 confirmation pair (same lane, back-to-back)**: γ·c 1096.5
(.8551) — reproduces the grid's 1099.8 — vs raw-c **1119.3 (.8794)**:
+2.1% tok/s, +2.4 pt hit. Raw-c wins all four cells (two batch sizes ×
two temperatures) → **SSD_ALLOC_PRIOR default flipped to rawc**. The
grid's flash+intra rows above were measured under γ·c and are therefore
conservative relative to the shipped default (γ·c stays available for A/B).

## ★ FINAL REPORTABLE GRID (2026-11-02..04, 131k-token instrument: 512
## prompts interleaved across 4 datasets × 256 tok; dual static baselines
## per the baseline rule; user decision: 14B)

| B=8 | T=0 tok/s (hit) | T=0.7 tok/s (hit) |
|---|---|---|
| AR (TP=2) | 493.0 | 491.8 |
| sync-SD K=5 (paper's SD; gpus 2) | 457.8 | 430.5 |
| vanilla SSD K=6 (authors' default) | 550.9 (.804) | 466.6 (.791) |
| vanilla SSD K=4 (best constant static) | 742.3 (.823) | 648.4 (.811) |
| vanilla geometric, best Thm-12 of 2 lists | 737.8 (.817) | 643.3 (.804) |
| flash K=6 (kernels only) | 719.9 (.804) | 573.7 (.788) |
| flash+intra K=6 (allocator row) | 716.9 (**.856**) | 576.4 (**.843**) |
| **ours: flash K=4** | **929.6** (.822) | **776.2** (.809) |

| B=1, T=0 | tok/s |
|---|---|
| AR | 67.0 |
| sync-SD K=5 | 92.1 |
| vanilla SSD K=4 | 125.7 (.823) |
| **ours (flash K=4)** | **145.1** (.822) |

B=1 ratio chain: vanilla SSD is 1.88× AR / 1.36× SD here (paper reports
2.29×/1.49× on 32B — lower as Thm 7 predicts for a smaller target); OURS
is 2.17× AR / **1.58× SD, beating the paper's own SSD/SD ratio**, and
+15.4% over vanilla SSD like-for-like.

**Headline ratios**: T=0 B=8: **1.89× AR, 2.03× sync-SD, +68.7% vs authors'
default, +25.2% vs best static**. T=0.7: 1.58× AR, 1.80× sync-SD, +66.4% vs
default, +19.7% vs best static. B=1: **2.17× AR, 1.58× sync-SD — beats the
paper's own 1.49× SSD/SD in its regime**. Supporting findings baked into the
grid: the Thm-12 geometric optimum loses to plain constant-F at every
headline cell (Def-11 power-law fails); sync-SD sits BELOW AR at batch 8
(batched verification kills synchronous speculation — the async story);
the allocator rows show +5.2pt hit at throughput parity in-regime (its
wins: hit rate everywhere, T>0/heterogeneity, no pretuning — f_max flat).

## EXTERNAL BASELINES — FULL INSTRUMENT (2026-12-01, vLLM 0.32.0, the
## tab:grid instrument: 512 prompts x 256 tok greedy, ignore_eos, B=8,
## TP=2, nst SWEPT; supersedes the 128-prompt check below)

| system | tok/s | ours vs it |
|---|---|---|
| **ours (full stack, tab:grid)** | **941.1** | — |
| vLLM AR (TP=2) | 557.2 | **1.69×** |
| vLLM SD nst=1 (its best) | 497.5 | **1.89×** |
| vLLM SD nst=2 | 313.9 | 3.00× |
| vLLM SD nst=3 | 247.9 | 3.80× |
| vLLM SD nst=4 | 200.3 | 4.70× |
| vLLM SD nst=5 | 172.7 | 5.45× |

vLLM SD declines monotonically with depth and NEVER beats vLLM AR at
B=8. nst=6 not run (lane contention; trend settled). Consistency check:
vLLM AR = 557.2 here vs 557.4 on the old 128-prompt run. Raw JSONs in
bench/results/vllm_full/; runner bench/run_vllm_full_baseline.py.

## EXTERNAL BASELINES (2026-11-02, vLLM 0.32.0, SUPERSEDED by the full
## instrument above; shorter run: 128
## prompts interleaved x 256 tok, greedy, ignore_eos, max_num_seqs=8)

| system | tok/s | ours vs it |
|---|---|---|
| **ours (flash K=4, TP=2 target + 1 draft GPU)** | **855.9** (hit .821) | — |
| vLLM AR (TP=2) | 557.4 | **1.54×** |
| vLLM SD (draft Qwen3-0.6B, nst=4, TP=2) | 242.5 | 3.53× |
| this repo's AR (TP=2) | ~488 | 1.75× |

vLLM's production AR is +14% over the repo's AR — the honest strongest AR
baseline — and ours clears it by +54% (with one extra GPU for the draft,
stated). vLLM's own draft-model speculation is SLOWER than its AR at
batch 8 (242.5), consistent with draft-model spec degrading at concurrency;
reported as measured. T=0.7 fresh duals: ours 733.2 vs authors'-default
462.8 (+58.4%) vs best-static vanilla K4 619.6 (+18.3%).

## PER-DATASET SPLITS (2026-11-02, B=8, T=0, 32×256 each; ours = flash K=4
## fast, van = authors' code-default K=6 fast)

| dataset | ours tok/s (hit) | vanilla tok/s (hit) | gain |
|---|---|---|---|
| gsm | 671.2 (.895) | 546.6 (.876) | **+22.8%** |
| humaneval | 736.5 (.893) | 615.5 (.887) | **+19.7%** |
| alpaca | 581.8 (.770) | 413.8 (.750) | **+40.6%** |
| ultrafeedback | 552.2 (.783) | 379.6 (.770) | **+45.5%** |

Wins every dataset; the gain is LARGEST on the low-acceptance datasets —
cheap rounds + K=4 matter most where misses are common.

## PER-DATASET SCHEDULER SPLIT (2026-12-01, B=8, T=0, 32×256 each;
## VANILLA kernels K=4 fast, control vs +intra_seq — isolates the scheduler)

| dataset | control tok/s (hit, tok/hit) | sched tok/s (hit, tok/hit) | Δ tok/s | Δ hit |
|---|---|---|---|---|
| gsm | 836 (.897, 3.60) | 824 (.937, 3.59) | −1.4% | +4.1pt |
| humaneval | 900 (.901, 3.77) | 872 (.929, 3.75) | −3.1% | +2.8pt |
| alpaca | 621 (.769, 2.92) | 628 (.842, 2.91) | +1.1% | +7.3pt |
| ultrafeedback | 588 (.783, 2.75) | 585 (.853, 2.73) | −0.5% | +7.0pt |

- Scheduler raises hit rate on EVERY dataset, most on the open-ended two
  (+7pt vs +3–4pt) — its signal concentrates on high-entropy traffic.
- Throughput flat (−3.1%..+1.1%): accepted length per hit unchanged, so
  the added hits are the cheap ones (sec:proxy measured directly); alloc
  adds ~2.2–2.4ms CPU per round (visible only in sched arms' sections).
- First-ever run of sched + VANILLA kernels; all 8 cells rc=0, ~50s each.
- tok/s from "Final Decode Throughput"; hit = Avg Cache Hits; tok/hit =
  Avg Tokens per step on Cache Hit. Logs: bench/results/perds_split/
  (local, gitignored) + box /tmp/perds_logs/. Not comparable in absolute
  terms to the 128-prompt grid rows (different numseqs).

## b* CROSSOVER MEASURED (#23, 2026-11-02; flash K=4, --all 8×256/B cells)

| B | jit (accurate) | fast | winner |
|---|---|---|---|
| 1 | 141.2 (hit .802) | 139.9 (.821) | jit +0.9% |
| 2 | 244.3 (.811) | 266.5 (.825) | fast +9.1% |
| 4 | 378.4 (.810) | 452.5 (.824) | fast +19.6% |

**b\* ∈ (1, 2)** on the full stack — the #23 hypothesis (our lower T_p +
higher p_hit push b* UP) is measured FALSE in direction: flash made wasted
rounds so cheap that the accurate fallback stops paying beyond B=1, and
even at B=1 its edge is ~1%. Paper story: Thm 17's b* exists and we locate
it; the engineering moves it toward 1, simplifying deployment (fast
everywhere is near-optimal).

## PILLAR 3 CLOSED (2026-11-02): tree-of-trees = lossless mechanism +
## measured negative with controls — full grid in OPTIMIZATIONS.md
## (Mode B ≤ intra at every beam_tau {.1/.25/.5} and T {0.7, 1.0};
## fork wins are 1.6-2% of seq-steps vs a 2-8pt beam-slot hit cost;
## v2 second-tree hedging converts 73% of fork wins, ceiling +1%, parked)

## RATIO TABLE (2026-11-01, 32-prompt instrument, B=8, current code)

| config | T=0 tok/s | ratio vs AR | ratio vs SD |
|---|---|---|---|
| AR (TP=2) | 488.4 | 1.00× | — |
| sync-SD (paper's K=5) | 567.3 | 1.16× | 1.00× |
| **flash+TritonS1, K=4 (ours)** | **898.7** | **1.84×** | **1.58×** |

Paper references (Qwen3-32B, TP=4/5, B=1): SSD/AR 2.29×, SSD/SD 1.49×.
**Our SSD/SD beats the paper's (1.58 vs 1.49)** — the speculative-vs-
speculative comparison; the AR ratio is lower as predicted in the audit
(smaller target at TP=2 leaves less verify latency to hide; B differs).
T=0.7: AR 487.0, SD 535.1, vanilla SSD 466.6 (fresh), fi 563.0 — ours
+20.7% vs vanilla SSD, +5.2% vs sync-SD (T>0 target overheads compress the
async edge — open note). B=1 (the paper's regime, fresh): AR 66.8, sync-SD
96.1, ours (flash K=4) 134.3 — now **145.11 after D2 + split-KV v2
(2026-11-02): 2.17x vs AR, 1.51x vs SD — beats the paper's 1.49 SSD/SD in
its own B=1 regime**. Chain: 135.18 base → 136.29 (+0.8%, D2 glue shrink,
byte-identical; far below the +15-25% estimate — the glue forward is
kernel-fixed-cost-bound ~2.4-3 ms/replay, not row-bound; loses at B=8 →
gated SSD_D2=auto, B==1 only) → **145.11 (+6.4%, split-KV Stage-1 S8
replacing FlashInfer at B=1, byte-identical; dsteps −0.18 ms each)**.
B=8 keeps v1 stage-1 (S2 loses 1.5% at short L, wins L 512-2048:
SSD_S1_SPLITS=2 for long-context). Ledger has both full verdicts.

## SAGUARO-C CLOSED (#19, 2026-11-01): the knob loses on this model pair in
## BOTH directions, for BOTH systems — controls complete

T=0.7, K=6, B=8: fi plain 563.0 (hit .84) vs fi with C ∈ {0.25,0.5,0.75}:
470.1/468.7/465.8 (hit .84-.85, UNMOVED). Vanilla control: plain ~486.6 vs
C=0.5: 402.7 (hit .79). The hit-rate gain C is designed to buy (Thm 15)
does not materialize on Qwen3-14B/0.6B at this temperature, while the
acceptance cost is fully real (~-16%). Together with the earlier x>1 sweep
(invalid direction), Saguaro sampling is measured unprofitable here in both
directions with controls — reported as a negative with the mechanism note.

## HEADLINE 4 (2026-11-02 morning): best-vs-best, +24.6% — and +60.9% vs default

K=4 is the ratio-1 operating point for BOTH systems on this workload (131k
tok, B=8, greedy; draft round 9.46 ms << verify ⇒ now verify-bound):

| config @ its best K | tok/s | note |
|---|---|---|
| **flash + TritonStage1, K=4** | **947.0** | draft round 9.46 ms |
| flash + intra + TritonStage1, K=4 | 938.7 | hit 0.87 vs 0.83; parity within noise — intra's edge lives at K≥6 and T>0 |
| vanilla @ its best K (4) | 760.2 | round 24.6 ms |
| vanilla @ K=6 (authors' released-code default) | 588.6 | |

Best-vs-best: **+24.6%**; vs the authors' code-default config: **+60.9%**.
(The paper itself states K=5 for its SD baseline and leaves SSD's K unstated;
K=6 is the default of the authors' released implementation — label accordingly.)

**Budget sweep at the verify-bound point** (full stack, 131k): (K=4, F=3) is
the measured optimum — K4F4 919.2 (hit 0.86), K4F6 875.2 (hit 0.90), K5F3
817.4, K5F4 811.0, all with draft rounds flat ~9.5 ms. Extra budget raises
hit rate but net throughput falls even though the draft is "free" —
second-order target-side cost per step; needs target-section data to fully
attribute (open note for the tuning pass).

## HEADLINE 3 (2026-11-01, Triton Stage-1 landed): +26.7% over the paper

Long workload (131k tok, B=8, K=6, greedy; lossless per AUDIT D10 —
deterministic, divergences from vanilla are verified fp ties):

| config | tok/s | vs vanilla | hit |
|---|---|---|---|
| **flash+intra+TritonStage1 (full stack)** | **745.6** | **+26.7%** | 0.87 |
| flash+TritonStage1 | 740.2 | +25.8% | 0.81 |
| flash+intra (FlashInfer stage-1) | 697.7 | +18.5% | 0.86 |
| flash (FlashInfer stage-1) | 685.4 | +16.5% | 0.81 |
| vanilla (paper's Saguaro) | 588.6 | — | 0.81 |

Stage-1 swap: step period 36.7→34.1 ms (tree steps 4.55→4.1 ms each, build
6.6→5.9 — the −2.6 ms accounts exactly). Draft decode GPU now 25.4 ms.

## HEADLINE 2 (2026-11-01, later): flash+intra passes flash — Pillars 1+2 stack

Long workload (--all, 64 seqs × 512 tok = 131k tok, B=8, K=6, F=3, fast backup,
greedy; byte-identical across configs; draft sections are GPU-true CUDA-event
times, commit 6417dd6):

| config | tok/s | vs vanilla | hit | draft decode GPU |
|---|---|---|---|---|
| **flash+intra (Pillars 1+2)** | **697.7** | **+18.5%** | 0.86 | 27.3 ms |
| flash (Pillar 2) | 685.4 | +16.5% | 0.81 | 27.3 ms |
| flash+intra before sync-free allocator | 672.8 | +14.3% | 0.86 | 27.3 ms |
| vanilla+intra (Pillar 1 alone) | 594.2 | +1.0% | 0.86 | 35.4 ms |
| vanilla (paper's Saguaro) | 588.6 | — | 0.81 | 35.2 ms |

Full 2×2 (same workload, byte-identical outputs): intra now wins on BOTH
attention paths after the sync-free allocator (ledger 17b) — +1.0% on
vanilla, +1.8% on flash — and the pillars compound: flash removes the
mask-path tax that used to make vanilla+intra a net loss.

Vanilla on this workload is draft-CPU-pinned (idle 4.8 ms/round vs our 24.9) and
its decode is 35.2 vs our 27.3 ms GPU; its per-step profile: dstep0 8.5 ms (mask
build + plan on the step-0 path), dstep1-5 ≈ 5.2 ms each.

Why it flipped: the draft GPU is SATURATED (busy ≈ the whole step period), so
intra's round-time adder converts 1:1 into step time. The sync-free allocator +
fork-topk sharing cut that adder 2.27 → 0.23 ms while keeping the +4.4%
tokens/step from the higher hit rate ⇒ net +1.8% over flash. Per-section
(flash → flash+intra): service 2.24→2.34, build 6.59→6.72 (alloc 0.63 inside,
offset by the fork topk it replaces), decode 27.28 both, idle ~24.9 both.

Draft decode comparison vs the paper's system (perf-gate workload, GPU-true):
vanilla masked-attention decode 31.8 ms vs flash tree decode 24.5 ms (−23%);
vanilla's draft CPU is pinned (idle 4.5 ms/round) vs flash idle 29.5 ms.

## GEOMETRIC-STATIC BASELINE (Thm 12) — does the paper's theoretical static
## optimum beat constant-F? NO (2026-11-01; 32-prompt workload, K=6, T=0, B=8)

Three Thm-12-shaped lists at the same total budget (MQ=21), bracketing the
decay-rate family (the paper gives no experimental F_k lists; its released
code defaults to constant):

| fan-out list | vanilla | flash |
|---|---|---|
| constant [3×7] | (control queued) | **681.1** |
| geo [8,5,3,2,1,1,1] | 553.4 (hit .81) | 675.6 (hit .81) |
| geo [6,4,3,3,2,2,1] | 553.5 (hit .82) | 669.6 (hit .82) |
| geo [5,4,4,3,2,2,1] | 553.6 (hit .81) | 672.2 (hit .81) |

Geometric is a wash-to-worse (−0.8..−1.7% on flash) at every decay rate, and
hit rates don't move — the Thm-12 shape is calibrated to a power-law hit
curve (Def 11) that the measured curve evidently doesn't follow. Takeaway
for the allocator claim: SpecSched++ needs NO shape assumption; the strongest
static opponent is the constant list the authors shipped.

## NIGHT SWEEP (2026-11-01, 31 runs, 32-prompt × 256-tok iteration workload)

**K-scaling — the keystone figure.** Vanilla's draft round explodes with K
(mask build/read cost); flash stays flat. fi = flash+intra:

| K | van tok/s (round ms) | flash (round) | fi (round) | fi vs van |
|---|---|---|---|---|
| 4 | 710.9 (24.2) | 793.0 (11.2) | **821.8** (11.1) | +15.6% |
| 8 | 445.8 (**50.5**) | 488.9 (12.0) | **510.7** (12.9) | +14.6% |
| 10 | 344.6 (**69.9**) | 374.5 (12.9) | **391.8** (14.4) | +13.7% |

Round-time advantage grows 2.2× → 4.2× → **5.4×** with K; end-to-end optimum
K on this short workload is 4 for every config (acceptance decay beats depth);
flash's flat rounds are what let K grow when workloads warrant it.

**Temperature (K=6, B=8).** intra's regime appears at mid-T as predicted:

| T | van | flash | fi | note |
|---|---|---|---|---|
| 0.3 | 501.7 | **574.0** | 571.5 | fi hit 0.86 vs 0.80 |
| 0.7 | 486.6 | 552.3 | **569.7** | **fi +3.1% over flash**, +17.1% over van |
| 1.0 | 468.2 | **522.7** | 516.6 | hit 0.81 vs 0.77 |

**Batch scaling (K=6, T=0).** fi > flash > van at every B:

| B | van | flash | fi |
|---|---|---|---|
| 2 | 181.2 | 212.0 | **220.0** (+21.4% vs van) |
| 4 | 322.5 | 379.3 | **385.9** |
| 16 | 874.4 | 992.6 | **1010.3** (+15.5%) |

**Saguaro-x (T=0.7, x ∈ {2, 4}): SWEEP RAN THE KNOB BACKWARDS.** The paper's
coefficient (Definition 14, "C") lives in [0, 1] and DOWNWEIGHTS the top-F
draft tokens so the recovery residual concentrates on the cached candidates
(Theorem 15: hit rate rises as C -> 0, acceptance falls). We swept x > 1 —
outside the paper's domain, worsening BOTH sides of the trade — hence the
uniform loss (flash 440/439 vs 552; fi 449/445 vs 570) with flat hit rates.
Caught by a reading of the paper on 2026-11-01 (user). #19 redo queued:
x ∈ {0.25, 0.5, 0.75} on fi + a vanilla control, same workload.

## HEADLINE (2026-11-01): Flash-SSD beats vanilla Saguaro end-to-end

Full workload (4 datasets × 32 prompts, 256 tok, B=8, fast backup, byte-identical
outputs; all numbers same-session, synchronized where stated):

| | vanilla (paper's SSD) | flash (ours) | delta |
|---|---|---|---|
| Throughput | 556.2 tok/s | **629.1 tok/s** | **+13.1%** |
| Target full step | 43.1 ms | 38.0 ms | −12% |
| Draft round (sync'd) | 31.5 ms | **27.0 ms** (10.2 CPU-side) | −14% |
| stage23 kernel | — | 9.2 µs (50.5% of ceiling) | 7.3× vs its v1 |
| Target wait on draft | 0.25 ms | 0.24 ms | parity |
| Draft prefill (one-time) | 1,183 ms | 125 ms | −89% |

Note on the perf-gate workload: its short GSM-only runs amortize vanilla's
1.2 s one-time draft-prefill cost poorly and understate flash by ~8–10%; the
gate remains the REGRESSION instrument (same-run deltas), the full workload is
the COMPARISON instrument. flash+intra long-run measurement in flight.


32 prompts/dataset × 4 datasets × 256 decode tokens, K=6, F=3 (MQ_LEN=21),
f_max=8. Iteration-grade numbers (noisy); reportable numbers come from the full
`baseline`/`ablation` runbook. Date: 2026-11-01.

## Speedup chain (B=1, T=0, jit backup)

| config | tok/s | vs AR |
|---|---|---|
| AR (TP=2)            | 66.4  | 1.00× |
| sync-SD (k=6)        | 92.0  | 1.38× |
| vanilla SSD (async)  | 110.7 | 1.67× |
| + SpecSched++ intra  | 107.2 | 1.61× |

Paper (Qwen3-32B, 5×H100): SSD/AR ≈ 2.3×. Lower here as expected: a 14B
target leaves less verify latency to hide behind drafting.

## Head-to-heads: vanilla vs intra_seq

| regime | vanilla tok/s | intra tok/s | p_hit van | p_hit intra | draft ms van | draft ms intra |
|---|---|---|---|---|---|---|
| B=1  T=0   jit  | 110.7 | 107.2 | 0.78 | 0.84 | 29.3 | 30.5 |
| B=8  T=0   jit  | 446.7 | 445.1 | 0.78 | —    | 54.3 | 54.6 |
| B=8  T=0.7 jit  | 409.7 | 407.0 | —    | —    | 63.0 | 63.6 |
| B=8  T=0   fast | 557.9 | 541.4 | 0.80 | 0.85 | 36.3 | 39.1 |

E[tokens/round], fast backup: vanilla 0.80·3.64 + 0.20·1.00 = 3.11;
intra 0.85·3.63 + 0.15·1.00 = 3.24 (**+4%**).

## Findings

1. **The allocator math is validated**: +5–6 pts cache-hit rate in every
   head-to-head, worth +4% tokens/round under fast backup — the regime the
   Level-1/2 objective targets.
2. **Under jit backup hit-rate gains cannot convert**: misses still yield
   2.8–2.95 tokens vs ~3.7 on hits, so +6 pts p_hit moves tokens/round ≤1.5%.
   Head-to-heads vs vanilla must use `--backup fast` at B≥2 (consistent with
   the paper's Theorem 17).
3. **Current net is −3% because of implementation overhead, not math**:
   +2.8 ms/draft-step at B=8 from riding the legacy mask path (per-round
   counts D2H sync, NumPy mask packing, per-step replan). This is exactly the
   overhead Pillar 2 (Flash-SSD mask-free kernel, plan-once-per-round)
   removes; wiring it is the next milestone, after which this table gets
   re-measured (ablation rungs 2 and 2+3).
4. One real bug found & fixed by the B=8 sweep: dynamic counts needed padding
   to the CUDA-graph batch size (commit 87b8237).

## Flash-SSD kernel wiring v1 (ablation rung 2, status)

- **Correctness: PASSED.** `--flash-ssd` greedy generations are byte-identical
  to vanilla (losslessness holds through the scratchpad/staircase/merge path).
- Profile on B=1 (draft = Qwen3-0.6B, 28 layers):
  | mode | tree step | glue (build_tree) |
  |---|---|---|
  | vanilla, CUDA graphs | ~5ms effective (33ms whole round) | — |
  | vanilla, eager | 47.2ms | 46.0ms |
  | flash-ssd, eager (v1) | 71.0ms | 54.0ms |
- Reading: ~46ms/step is shared eager-dispatch tax (~1.6ms/layer of small
  kernels with no graph replay); flash v1 adds ~24ms/step of pure launch
  overhead (~24 extra tiny ops/layer: Stage-1 run, Triton launch, LSE-merge
  elementwise chain, scratch writes — each ~35µs dispatch, negligible GPU
  time). The design's GPU work is small; the dispatch is not.
- **Unlock: CUDA-graph capture of the flash tree step** (per-round Stage-1
  plan already sits outside the step by construction). Once captured, the
  dispatch tax — both the model's and the merge chain's — collapses, which is
  where the mask-free path should beat vanilla's graphed 33ms rounds. Two
  capture options: K small graphs per batch size (step baked in), or a single
  graph with t_cur read from a device scalar inside the Triton kernel.
