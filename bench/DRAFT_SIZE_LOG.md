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

## Results so far (single runs, 2026-11-27 UTC)

tok/s (cache-hit rate) [avg draft step, ms]

### B=8

| system | 0.6B draft | 1.7B draft |
|---|---|---|
| vanilla SSD | 705.4 (.796) [25.2] | 608.2 (.853) [32.9] |
| + scheduler only | pending | pending |
| + kernels only | pending | pending |
| full stack (kernels + scheduler) | 775.7 (.859) [11.5] | 720.0 (.903) [13.3] |
| *full stack vs vanilla* | +10.0% | +18.4% |

### B=1

| system | 0.6B draft | 1.7B draft |
|---|---|---|
| vanilla SSD | 111.7 (.796) [20.2] | 96.7 (.851) [27.0] |
| + kernels only | 111.5 (.796) [10.4] | 109.3 (.852) [11.6] |
| *kernel effect* | -0.2% | +13.1% |
| *target verify time, vanilla (ms)* | 21.4 | 21.4 |

Target verify time at B=8 (vanilla): 22.6 ms (0.6B), 22.5 ms (1.7B).

## Findings (provisional)

1. **Prediction confirmed at B=1.** Kernels give nothing with the 0.6B draft
   (-0.2%; paper reports 114.9 vs 115.0) and +13.1% with the 1.7B draft. The
   1.7B vanilla draft step (27.0 ms) no longer hides behind verification;
   kernels bring it to 11.6 ms and recover almost all of the loss.
   The threshold is visible in the timings: one verify pass takes 21.4 ms.
   The 0.6B vanilla draft step (20.2 ms) fits inside it, so speeding it up
   buys nothing; the 1.7B one (27.0 ms) does not fit, so it sets the pace.
   With kernels both drafts are well inside the window (10.4 / 11.6 ms).
   Same story at B=8: verify is 22.6 ms and both vanilla draft steps exceed
   it (25.2 / 32.9 ms), which is why kernels pay there for both drafts and
   pay more for the slower one.
2. **Full-stack gain grows with draft size at B=8:** +10.0% -> +18.4%.
3. **Scheduler hit-rate gain holds with a different draft:** about +6 pt
   (0.6B) and +5 pt (1.7B) at B=8. (Full stack vs vanilla; scheduler-only
   cells pending.)
4. **0.6B remains the better draft.** 1.7B raises hit rate ~5 pt but is
   slower in every cell (B=8: 608 vs 705 vanilla, 720 vs 776 full stack).
5. Kernels do not change hit rate (B=1: .796/.796 and .851/.852).

## Open questions / caveats

- Single runs. Paper quotes ~1% run-to-run variance; repeats pending.
- B=8 "full stack" does not separate kernels from scheduler yet.
- Unexplained: at B=1 with kernels, 1.7B has a higher hit rate (.852 vs .796)
  and a hidden draft step, yet is 2% slower than 0.6B (109.3 vs 111.5).
- Absolute numbers sit a little below the paper's (e.g. 775.7 here vs 793.1
  for the comparable 32B B=8 cell): different host setup, socket NCCL.
- Stage-1 kernel dispatch rule was tuned on the 0.6B draft; not re-tuned.
- Only the 32B target so far (Qwen3-14B is not on the box).

## Run queue

- [ ] B=8 scheduler-only and kernels-only, both drafts (4 runs)
- [ ] Repeat the B=1 1.7B pair (headline number)
- [ ] Repeat all B=8 cells
- [ ] Optional: K=6 at B=8; 14B target (needs ~30 GB download)

## Run history

| when (UTC) | stage | outcome |
|---|---|---|
| 11-27 05:30 | smoke32 | pass (1.7B draft runs on vanilla and full stack) |
| 11-27 05:57-06:12 | 32b8 (van, full) | 4/4 done |
| 11-27 06:13-07:37 | 32b1 (van, kernels) | 4/4 done |
| 11-27 07:50 | — | 8 logs + `DRAFT_SIZE_RESULTS.md` committed from the VM (13fa17b) |
