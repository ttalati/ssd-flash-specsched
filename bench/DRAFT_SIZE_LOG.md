# Draft-size ablation — working log (Sara)

Working notes for the draft-model-size experiment. Numbers here are copied
from run logs as they finish; the auto-generated table is
`bench/DRAFT_SIZE_RESULTS.md` (`python scripts/draft_size_table.py`).
Nothing here is in the paper yet.

## Question

Every result in the paper uses the Qwen3-0.6B draft. Do the two
contributions (Flash-SSD kernels, dynamic scheduler) hold with a different
draft, and does the paper's "kernels pay where drafting is near the critical
path" explanation predict what happens with a slower draft?

## Setup

- Target Qwen3-32B, TP=4 + 1 draft GPU (GPUs 3-7 of the shared 8xA100-40GB box).
- Drafts: Qwen3-0.6B (paper's) vs Qwen3-1.7B. Both run on the same commit.
- Instrument: 512 prompts (128 x 4 datasets, interleaved), 256 output tokens
  = 131,072 tokens; greedy; K=4, F=3; `--backup fast`.
- Branch `sara/draft-size` (off `main`); launcher `scripts/draft_size.sh`;
  env `/tmp/specsched-env`; NCCL forced to sockets (host default `gIB` fails).
- Exact commit and args are in the first two lines of each log under
  `bench/runs/draftsize/`.

## Results (2026-11-27 UTC; all planned 32B cells done)

tok/s as mean of two runs [run 1 / run 2], cache-hit rate in brackets.
Cells marked (1 run) were run once.

### B=8

| system | 0.6B draft | 1.7B draft |
|---|---|---|
| vanilla SSD | 702.8 [705.4 / 700.3] (.796) | 607.5 [608.2 / 606.8] (.853) |
| + scheduler only | 715.4 [713.9 / 716.9] (.860) | 598.1 [609.5 / 586.8] (.902) |
| + kernels only | 754.2 [759.3 / 749.2] (.794) | 718.3 [713.8 / 722.8] (.852) |
| full stack (kernels + scheduler) | 776.0 [775.7 / 776.3] (.859) | 724.5 [720.0 / 728.9] (.903) |
| *kernels vs vanilla* | +7.3% | +18.2% |
| *scheduler vs vanilla* | +1.8% | -1.5% |
| *full stack vs vanilla* | +10.4% | +19.3% |
| *scheduler on top of kernels* | +2.9% | +0.9% |

Avg draft step (ms), run 1 / run 2:

| system | 0.6B draft | 1.7B draft |
|---|---|---|
| vanilla | 25.2 / 25.4 | 32.9 / 33.0 |
| scheduler only | 26.1 / 26.0 | 34.1 / 35.8 |
| kernels only | 10.1 / 10.7 | 12.2 / 12.0 |
| full stack | 11.5 / 11.2 | 13.3 / 13.0 |

Target verify time (vanilla): 22.6 ms (0.6B), 22.5 ms (1.7B).

### B=1

| system | 0.6B draft | 1.7B draft |
|---|---|---|
| vanilla SSD | 111.7 (.796) (1 run) | 98.1 [96.7 / 99.4] (.851) |
| + kernels only | 111.5 (.796) (1 run) | 109.4 [109.3 / 109.5] (.852) |
| *kernels vs vanilla* | -0.2% | +11.6% (per pair: +13.1%, +10.2%) |

Avg draft step (ms): 0.6B 20.2 -> 10.4; 1.7B 27.0 / 26.1 -> 11.6 / 11.5.
Target verify time (vanilla): 21.4 ms for both drafts.

Run-to-run spread: under 1.5% in every cell except 1.7B scheduler-only at
B=8 (3.8%) and 1.7B vanilla at B=1 (2.8%).

## Budget follow-up (2026-11-29 UTC; 1.7B draft; Julian's suggestion)

At K=4 F=3 the 1.7B vanilla draft round is longer than a verify pass, which
is outside the regime the SSD paper's theory assumes. Budget = (K+1) x F.

### Probe: which budgets keep draft < verify? (vanilla, short 8k-token runs)

| K | F | budget | B=1 draft / verify (ms) | fits | B=8 draft / verify (ms) | fits |
|---|---|---|---|---|---|---|
| 4 | 3 | 15 | 25.8 / 21.3 | no | 34.4 / 23.0 | no |
| 4 | 2 | 10 | 25.5 / 21.3 | no | 31.7 / 22.5 | no |
| 3 | 3 | 12 | 20.4 / 21.2 | yes | 25.1 / 22.5 | no (+2.6) |
| 3 | 2 | 8 | 21.0 / 21.3 | yes | 25.3 / 22.2 | no (+3.1) |
| 2 | 3 | 9 | 15.5 / 21.2 | yes | 17.9 / 21.9 | yes |
| 2 | 2 | 6 | 16.4 / 21.2 | yes | 18.7 / 21.9 | yes |

Draft-step time is set by K, not F (F=3 -> 2 changes it by <3 ms) while F=2
costs 5-7 pt of hit rate, so F=2 was dropped. Largest budget that fits:
K=3 F=3 at B=1, K=2 F=3 at B=8.

### Full runs, B=8, 1.7B draft (131k tokens; K=3 and K=2 are single runs)

tok/s (hit rate) [avg draft step, ms]

| system | K=2 F=3 (fits) | K=3 F=3 (+2.7 ms over) | K=4 F=3 (+10 ms over) |
|---|---|---|---|
| vanilla SSD | 671.6 (.882) [17.9] | 682.1 (.867) [25.0] | 607.5 (.853) [32.9] |
| + kernels only | 667.6 (.883) [11.3] | 771.3 (.866) [11.6] | 718.3 (.852) [12.1] |
| full stack | 665.7 (.920) [12.0] | 779.3 (.910) [12.4] | 724.5 (.903) [13.1] |
| *kernels vs vanilla* | -0.6% | +13.1% | +18.2% |
| *full stack vs vanilla* | -0.9% | +14.2% | +19.3% |

Verify pass: ~22.0-22.3 ms in all of these.

- In the regime the theory assumes (K=2, draft < verify) kernels buy
  nothing: -0.6%. The gain appears exactly when the vanilla draft round
  exceeds the verify pass and grows with the overshoot (+13.1% at +2.7 ms,
  +18.2% at +10 ms).
- Each system at its own best budget: vanilla peaks at K=3 (682.1), kernels
  at K=3 (771.3), full stack at K=3 (779.3) -> **+13.1% / +14.2% best vs
  best.** So the K=4 comparison overstated the gain (+18-19%), but a large
  gain survives budget tuning.
- What kernels change is the value of budget: going K=2 -> K=3 is worth
  +15.5% with kernels (667.6 -> 771.3) and only +1.6% on vanilla
  (671.6 -> 682.1), because vanilla pays for the extra depth in draft time.
- With its budget retuned to K=3, the 1.7B draft catches up with the 0.6B
  draft's K=4 numbers: full stack 779.3 vs 776.0, kernels 771.3 vs 754.2
  (vanilla 682.1 vs 702.8). The 0.6B draft was not re-swept at K=3, so this
  is not yet a best-vs-best comparison across drafts.
- Scheduler on top of kernels: +1.0% at K=3, -0.3% at K=2 (hit rate +4 pt
  in both) — within noise, as at K=4.

### Full runs, B=1, 1.7B draft (K=3 is a single run; K=4 is the mean of two)

| system | K=3 F=3 (fits, by 0.5 ms) | K=4 F=3 (+5 ms over) |
|---|---|---|
| vanilla SSD | 107.8 (.867) [20.8] | 98.1 (.851) [26.5] |
| + kernels only | 114.0 (.868) [11.1] | 109.4 (.852) [11.6] |
| *kernels vs vanilla* | +5.8% | +11.6% |

Verify pass: 21.3 ms.

- Best vs best at B=1 (both peak at K=3): kernels **+5.8%** (114.0 vs 107.8),
  down from +11.6% at K=4.
- The prediction "draft fits -> no kernel gain" is only partly right here:
  the *average* vanilla draft step (20.8 ms) is under the verify pass
  (21.3 ms) but by just 0.5 ms, and kernels still give +5.8%. Compare the
  0.6B draft at K=4: 20.2 ms vs 21.4 ms (1.2 ms of slack) -> -0.2%. So the
  boundary is soft: with little slack some rounds still overshoot (and the
  averaged step time is not the whole draft round). Single run; B=1
  run-to-run spread has been up to 2.8%.
- With K retuned, the 1.7B draft with kernels (114.0) edges past the 0.6B
  draft with kernels at K=4 (111.5); vanilla does not (107.8 vs 111.7).
  (0.6B at K=3 is below; its best K is 4.)

### Summary of the follow-up

| 1.7B draft, kernels vs vanilla | at K=4 F=3 | each at its best K |
|---|---|---|
| B=1 | +11.6% | +5.8% (K=3) |
| B=8 | +18.2% | +13.1% (K=3) |
| B=8, draft inside verify window (K=2) | — | -0.6% |

Budget tuning roughly halves the B=1 gain and trims the B=8 gain; a real
gain remains, and it vanishes when the draft round is well inside the
verify window.

### 0.6B draft at K=3 F=3 (2026-11-29 UTC, single runs)

| system | B=8, K=3 | B=8, K=4 (mean of 2) | B=1, K=3 | B=1, K=4 |
|---|---|---|---|---|
| vanilla SSD | 696.0 (.811) [19.9] | 702.8 (.796) [25.3] | 102.1 (.810) [16.1] | 111.7 (.796) [20.2] |
| + kernels only | 702.4 (.810) [10.3] | 754.2 (.794) [10.4] | 102.0 (.810) [9.3] | 111.5 (.796) [10.4] |
| full stack | 709.1 (.868) [10.9] | 776.0 (.859) [11.4] | — | — |
| *kernels vs vanilla* | +0.9% | +7.3% | -0.2% | -0.2% |

The 0.6B draft is best at K=4 in every system (so the paper's K=4 choice
holds for it); at K=3 its draft round is inside the verify window at both
batch sizes and kernels give nothing, as predicted.

### Drafts compared, each at its best K

| | 0.6B (best K) | 1.7B (best K) | 1.7B vs 0.6B |
|---|---|---|---|
| B=8 vanilla | 702.8 (K=4) | 682.1 (K=3) | -2.9% |
| B=8 kernels | 754.2 (K=4) | 771.3 (K=3) | +2.3% |
| B=8 full stack | 776.0 (K=4) | 779.3 (K=3) | +0.4% |
| B=1 vanilla | 111.7 (K=4) | 107.8 (K=3) | -3.5% |
| B=1 kernels | 111.5 (K=4) | 114.0 (K=3) | +2.2% |

On the vanilla engine the smaller draft wins by ~3%; with kernels the larger
draft ties or wins by ~2%. Differences are small and several cells are
single runs, so: "kernels remove the penalty for a larger draft", not
"the larger draft is better".

### One relationship behind all nine kernel comparisons

x = vanilla draft step minus verify pass (ms); y = kernels vs vanilla.

| config | draft - verify (ms) | kernel gain |
|---|---|---|
| 0.6B, B=1, K=3 | -5.2 | -0.2% |
| 1.7B, B=8, K=2 | -4.0 | -0.6% |
| 0.6B, B=8, K=3 | -2.5 | +0.9% |
| 0.6B, B=1, K=4 | -1.2 | -0.2% |
| 1.7B, B=1, K=3 | -0.5 | +5.8% |
| 1.7B, B=8, K=3 | +2.8 | +13.1% |
| 0.6B, B=8, K=4 | +2.8 | +7.3% |
| 1.7B, B=1, K=4 | +5.2 | +11.6% |
| 1.7B, B=8, K=4 | +10.4 | +18.2% |

Kernel gain is ~0 whenever the vanilla draft round has a millisecond or more
of slack inside the verify pass, turns on around zero slack, and grows with
the overshoot — across two drafts, two batch sizes and three depths.
Candidate figure for the paper.

## Findings

1. **Prediction confirmed at B=1.** Kernels give nothing with the 0.6B draft
   (-0.2%; paper reports 114.9 vs 115.0) and +11.6% with the 1.7B draft
   (+10.2% and +13.1% in the two pairs). The threshold is visible in the
   timings: one verify pass takes 21.4 ms. The 0.6B vanilla draft step
   (20.2 ms) fits inside it, so speeding it up buys nothing; the 1.7B one
   (26-27 ms) does not, so it sets the pace. With kernels both drafts are
   well inside the window (10.4 / 11.6 ms).
2. **At B=8 the kernel gain more than doubles with the larger draft:**
   +7.3% -> +18.2%. Verify is 22.6 ms and both vanilla draft steps exceed
   it (25.2 / 32.9 ms), so kernels pay for both drafts and more for the
   slower one.
3. **Kernels are almost the whole full-stack gain with the 1.7B draft**
   (+18.2% of +19.3%).
4. **The scheduler's hit-rate gain carries over to the new draft, its
   throughput gain does not.** Hit rate: +6.3 pt with 0.6B (.796 -> .860),
   +4.9 pt with 1.7B (.853 -> .902). Throughput: +1.8% alone and +2.9% on
   top of kernels with 0.6B; -1.5% alone (noisy: +0.2% / -3.3%) and +0.9%
   on top of kernels with 1.7B, i.e. within noise. Consistent with the
   paper's proxy-objective finding (hit rate bought past the point where it
   converts to speed); the draft step is also 1-3 ms longer with the
   scheduler on the vanilla path.
5. **0.6B is the better draft at K=4 F=3** (see the budget follow-up: with
   K retuned the 1.7B draft catches up at B=8).
   At K=4 F=3: 1.7B raises hit rate ~5-6 pt but is
   slower in every cell: -13.6% vanilla and -6.6% full stack at B=8, -1.9%
   with kernels at B=1.
6. Kernels do not change hit rate in any cell (losslessness visible in data).

## Open questions / caveats

- Two runs per cell at B=8 and for the B=1 1.7B pair; the B=1 0.6B pair is
  one run (it reproduces the paper's published pair).
- Unexplained: at B=1 with kernels, 1.7B has a higher hit rate (.852 vs .796)
  and a hidden draft step, yet is 1.9% slower than 0.6B (109.4 vs 111.5).
  At B=8 the 1.7B full stack has the higher hit rate too and is 6.6% slower.
  Something besides the per-step time costs more with the larger draft
  (per-section draft timings are in the logs: "Draft sections avg ms").
- 1.7B scheduler-only at B=8 is the noisiest cell (609.5 vs 586.8).
- Absolute numbers sit a little below the paper's (e.g. 776.0 here vs 793.1
  for the comparable 32B B=8 cell): different host setup, socket NCCL.
- Stage-1 kernel dispatch rule was tuned on the 0.6B draft; not re-tuned.
- Scheduler prior (raw confidence) was not re-ablated for the 1.7B draft.
- Only the 32B target (Qwen3-14B is not on the box).

## Run queue

- [x] B=8 scheduler-only and kernels-only, both drafts
- [x] Repeat the B=1 1.7B pair
- [x] Repeat all B=8 cells
- [x] **Budget follow-up (Julian, 11-27):** with the 1.7B draft at K=4 F=3 the
      vanilla draft round (27-33 ms) is longer than one verify pass (21-23 ms),
      outside the regime the SSD paper's theory assumes. Probe smaller budgets
      (`draft_size.sh probe`), take the largest (K+1)xF where draft < verify
      for each batch size, rerun vanilla / kernels / full stack there in full
      (`draft_size.sh budget`), and compare each system at its best budget.
- [x] 0.6B draft at K=3 F=3 (B=8 and B=1), so the two drafts can be compared
      each at its best budget
- [ ] Repeats of the K=3 / K=2 cells (single runs so far)
- [ ] Optional: K=6 at B=8; 14B target (needs ~30 GB download); look into
      the unexplained 1.7B slowdown from the per-section timings

## Run history

| when (UTC) | stage | outcome |
|---|---|---|
| 11-27 05:30 | smoke32 | pass (1.7B draft runs on vanilla and full stack) |
| 11-27 05:57-06:12 | 32b8 (van, full) | 4/4 done |
| 11-27 06:13-07:37 | 32b1 (van, kernels) | 4/4 done |
| 11-27 07:50 | — | 8 logs + `DRAFT_SIZE_RESULTS.md` committed from the VM (13fa17b) |
| 11-27 07:57-08:13 | 32b8 (sched, kernels) | 4/4 done |
| 11-27 08:13-08:57 | 32b1 repeat, 1.7B pair | 2/2 done |
| 11-27 08:57-09:29 | 32b8 repeat, all cells | 8/8 done |
| 11-29 19:5x-20:14 | probe (12 short runs) | 12/12 done |
| 11-29 20:20-20:43 | budget, B=8, K=3 and K=2 | 6/6 done |
| 11-29 20:43-21:24 | budget, B=1, K=3 | 2/2 done |
| 11-29 21:41-22:37 | 0.6B at K=3, B=8 and B=1 | 5/5 done |
