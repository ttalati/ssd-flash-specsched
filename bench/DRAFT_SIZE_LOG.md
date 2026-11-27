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
5. **0.6B remains the better draft.** 1.7B raises hit rate ~5-6 pt but is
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
- [ ] **Budget follow-up (Julian, 11-27):** with the 1.7B draft at K=4 F=3 the
      vanilla draft round (27-33 ms) is longer than one verify pass (21-23 ms),
      outside the regime the SSD paper's theory assumes. Probe smaller budgets
      (`draft_size.sh probe`), take the largest (K+1)xF where draft < verify
      for each batch size, rerun vanilla / kernels / full stack there in full
      (`draft_size.sh budget`), and compare each system at its best budget.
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
