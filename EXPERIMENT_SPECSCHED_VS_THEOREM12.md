# SpecSched++ vs. Theorem 12 at a shared budget

## Research question

At the same draft branch-row budget, does SpecSched++ `intra_seq` use the
budget more effectively than Theorem 12's static allocation? The primary
outcome is the paired difference in end-to-end generated tokens per second
at one shared, profiled operating point per batch size. Cache hits and
accepted draft tokens per request-round explain how each policy used its rows.

## Fixed setup

| Control | Setting |
| --- | --- |
| Verifier | Qwen3-32B, tensor parallelism across four GPUs |
| Drafter | Qwen3-0.6B on a separate fifth GPU |
| CUDA rank assignment | Verifier ranks 0–3, drafter rank 4 |
| Batch sizes | 1, 2, 4, 8, 16 |
| Decoding | Greedy, temperature zero, 256 generated tokens per evaluation prompt, EOS ignored |
| Backup | JIT at batch size 1, fast at batch sizes 2–16 |
| Attention | Existing masked-attention path in both arms, Flash-SSD disabled |
| SpecSched++ | Per-request `intra_seq` allocation with the `rawc` prior |
| Static baseline | Fixed Theorem 12 fan-out with the same lookahead and row budget as SpecSched++ |

Reserve all five GPUs on one node and use the same ordered device list for
every run. Keep the model snapshots, tokenizer, runtime, and CUDA placement
fixed throughout. At batch size 1 the JIT service cost is tracked
separately from the draft work that overlaps target verification.

## Workload

Use the processed HumanEval, Alpaca, GSM8K, and UltraFeedback datasets.
Interleave the four datasets in this order. Per dataset, use the following
zero-based row ranges.

| Phase | Rows | Prompts across all four datasets |
| --- | --- | --- |
| Held-out evaluation | 0–127 | 512 |
| Timing profile | 128–143 | 64 |
| Theorem 12 calibration | 144–159 | 64 |
| Warmup | 160–163 | 16 |

The evaluation workload generates 131,072 tokens per run. Use raw prompts
without a chat template. The runner checks for overlap across phases before
and after tokenization and fails on missing input. The short pilot uses
profiling rows 128–131, pilot evaluation rows 132–135, calibration rows
144–147, and the same warmup set. It generates 64 tokens per prompt at batch
sizes 1 and 16 to exercise both backup modes and the masked path.

## Profile and freeze the shared budget

1. For each batch size, profile SpecSched++ at `(K, F)` equal to `(2,3)`,
   `(4,3)`, `(4,4)`, `(6,3)`, and `(6,4)`. Here `F` encodes the total
   budget `MQ = (K+1) × F`, giving 9, 15, 20, 21, and 28 branch rows per
   request, respectively. The shared prefix is outside this count. Both
   arms used a cap of eight rows per outcome in the original experiment.
2. Time the drafter with CUDA events from the end of sending its response to
   completion of the next cache population. Time verifier rank 0 from the
   start of target verification through the acceptance decision, including
   the TP work on that path. Compare the medians from post-warmup rounds at
   the configured full batch size. Record draft service and backup timings
   separately.
3. Select the draft-to-verifier median time ratio closest to 1 from strictly
   below it. Break ties by choosing fewer rows, then smaller `K`. If no
   candidate qualifies, record that batch size as unresolved and omit its
   held-out comparison. Freeze all selections before generating on the
   held-out prompts.

## Construct the static baseline

Fit separate calibration parameters for the JIT and fast backup regimes,
using batch sizes 1 and 2 respectively. Use constant-fan-out probes at
`K=4` and `F ∈ {2,3,4,6,8}`. On requests served by the primary draft
cache, estimate the stationary token acceptance probability `a` as the
fraction accepted among verified draft tokens up to and including the
first rejection or lookahead limit. Estimate the miss exponent `r` from
next-round cache lookups for those same requests. Regress the log miss
rate against log fan-out with the intercept fixed at zero, weighting each
probe by lookup count and smoothing each miss proportion with a
half-count on both hits and misses.

For outcomes `j < K`, Theorem 12 uses weights `(1-a) × a^j`; the final,
all-accepted outcome has weight `a^K`. Start at one row per outcome and
assign each remaining row where it most reduces the modeled miss
objective `Σ w_j × f_j^(-r)`, breaking ties toward the earlier outcome.
This gives the bounded integer optimum with the exact shared budget.
Within each batch size, use the resulting fixed fan-out for both current
cache hits and misses. Archive the calibration counts, fitted parameters,
and final list. Earlier hand-selected geometric schedules are historical
results. [Original SSD paper and Theorem 12](https://arxiv.org/html/2603.03251v2#S4.Thmtheorem12)

## Evaluate and report

- Run five paired repetitions per resolved batch size. Alternate which
  arm runs first, and use the same warmup, ordered prompts, output length,
  and seed within each pair.
- Require each arm to finish the complete workload with identical prompt
  tokens and verified runtime branch-row accounting. Compare greedy output
  tokens exactly first. If they differ, replay both arms and require each
  to reproduce its measured stream. At the first divergence of every
  affected prompt, require both choices to be among the two highest target
  logits in both replays and an exact tie between those choices in at least
  one replay. Archive the verifier evidence. Exclude replay timings from
  the throughput comparison. Keep failed attempts' logs and rerun the
  whole pair when resuming.
- Report per-arm throughput and the paired absolute and relative throughput
  differences. Include individual repetitions, the standard deviation of
  paired differences, and a 95% percentile bootstrap interval over paired
  run-level differences. Report request-weighted cache hit rate, accepted
  draft tokens per request-round, draft overlap, verifier time, draft service
  and backup timing, and time the verifier waits for the draft.
- Treat the pilot as a validation run. A pilot with a qualifying budget
  must pass both arms at that budget before the full evaluation. If the
  pilot finds no qualifying budget, inspect its timing and correctness
  evidence before collecting held-out measurements.

## Pilot budgets

The pilot profiled on five A100s at commit `d4ce924` using 16 prompts
and 64 generated tokens per run. The timings are medians over full-batch
rounds on the pilot profiling split.

| Batch | Backup | K | Branch rows per request | Draft overlap (ms) | Verifier (ms) | Draft / verifier | Theorem 12 fan-out |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | JIT | 4 | 15 | 20.846 | 21.276 | 0.9798 | `[4, 3, 3, 2, 3]` |
| 16 | Fast | 2 | 9 | 18.697 | 23.165 | 0.8071 | `[3, 2, 4]` |

The batch-size-1 pair passed the greedy-output and branch-row checks.
Both batch-size-16 arms used nine rows per request, and their greedy output
hashes differed. Independent replays reproduced both output streams. At the
first divergence of each of four affected prompts, both arms ranked the same
two tokens highest. One arm had an exact BF16 tie and the other separated
the tokens by 0.125, one representable BF16 step at these scores.

| Pilot prompt index | First differing output token index | SpecSched++ top-two margin | Theorem 12 top-two margin |
| ---: | ---: | ---: | ---: |
| 2 | 4 | 0 | 0.125 |
| 3 | 63 | 0.125 | 0 |
| 4 | 19 | 0 | 0.125 |
| 10 | 61 | 0 | 0.125 |

The indices are zero-based. This is the numerical case covered by the
repository's [D10 tie-adjudication rule](AUDIT_AND_DEVIATIONS.md#d10--byte-identity-at-t0-is-tie-conditional-not-an-invariant-2026-11-01).
The batch-size-16 pilot pair passes D10. The full comparison uses the same
rule and profiles its own budgets on the larger workload.

On this host, the run used the project environment's Ninja binary and set
`NCCL_NET_PLUGIN=none`, `NCCL_IB_DISABLE=1`, and `NCCL_NET=Socket`.

## Full experiment results

Both calibration sweeps and all 25 profiling cases completed at commit
`d1af59d`. The full run froze one shared budget per batch size. The first
held-out pair failed the approved D10 correctness gate, and the runner stopped
before accepting any held-out pair. The run produced no confirmatory throughput
comparison or confidence interval.

| Batch | Lookahead `K` | Rows per request | Draft overlap (ms) | Verifier (ms) | Draft / verifier | Theorem 12 fan-out |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 4 | 15 | 21.249 | 21.261 | 99.94% | `[3, 3, 3, 2, 4]` |
| 2 | 4 | 15 | 21.369 | 21.514 | 99.32% | `[3, 3, 3, 2, 4]` |
| 4 | 2 | 9 | 15.500 | 21.674 | 71.52% | `[3, 2, 4]` |
| 8 | 2 | 9 | 17.395 | 21.878 | 79.51% | `[3, 2, 4]` |
| 16 | 2 | 9 | 18.490 | 22.909 | 80.71% | `[3, 2, 4]` |

At batch sizes 4, 8, and 16, nine rows was the only tested budget that fit
inside the verifier's time. The grid left budgets from 10 to 14 unmeasured.
The JIT fit gave acceptance 0.7859 and miss exponent 1.2790. The fast-backup
fit gave acceptance 0.7711 and miss exponent 1.2249.

### First held-out pair (batch size 1)

Both timed arms generated all 131,072 tokens with `K=4` and 15 branch rows
per request. These measurements are diagnostic because the pair failed D10.

| Policy | Throughput (tokens/s) | Wall time (s) | Cache hit rate | Accepted draft tokens per request-round |
| --- | ---: | ---: | ---: | ---: |
| SpecSched++ | 113.89 | 1,150.89 | 84.49% | 2.0553 |
| Theorem 12 | 116.07 | 1,129.22 | 77.02% | 2.0543 |

In that attempt, SpecSched++ had 7.47 percentage points more cache hits and
1.88% lower throughput. Both arms reproduced their own output streams on
replay. Of 512 prompts, 25 had different outputs. D10 verified an exact tie
at the first divergence for 23 prompts. In the two remaining prompts, the
verifier favored a different token in each arm with a 0.125 margin on both
sides.

| Prompt index | First differing token index | Theorem 12 winner | SpecSched++ winner |
| ---: | ---: | ---: | ---: |
| 39 | 194 | `12945` (27.250 vs. 27.125) | `6583` (27.125 vs. 27.000) |
| 269 | 80 | `785` (19.875 vs. 19.750) | `10061` (19.875 vs. 19.750) |

Indices are zero-based. The raw timings and gate evidence are in the local
run artifacts `bench/results/theorem12/selections.json` and
`bench/results/theorem12/evaluation-b1-r0-attempt1/greedy-adjudication.json`.

## Integer budget refinement

The follow-up sweep uses the same models, GPUs, and backups. Batch size 1
uses 64 profiling prompts. Batch sizes 2, 4, 8, and 16 use 24 prompts, with
six from each dataset. The sweep runs a separate integer binary search at
each lookahead from `K=2` through `K=6`. Batch size 1 also has a `K=1`
reference. Each lookahead stays fixed when comparing adjacent row counts.
With the default uncapped allocation, the search doubles the initial trial
until it finds a budget that exceeds the timing threshold, then bisects
the integer interval. It moves on as soon as a budget's confirmed median
ratio is strictly above 99% and below 100%. `--max-rows` optionally sets a
total search limit.

Each candidate is judged by the existing strict draft-to-verifier timing
ratio cutoff of 1. Candidates initially within two percentage points of
the cutoff and both available endpoints of the final boundary get three
measurements. The median of the three ratios determines whether the budget
fits or meets the 99% target. For each batch size, the reported budget is
the largest qualifying budget found across the five lookaheads, with ties
resolved in favor of smaller `K`. If the search reaches the 99% target,
it reports that fit without requiring the next integer to fail. If the
target is skipped between adjacent integers, the sweep records the fitting
budget and the next failing integer. Binary search assumes a single
fit-to-fail transition at each fixed lookahead.

Report every `(batch size, K)` boundary, even when another lookahead fits
more rows. For a fitting budget of `M` rows, report `M/(K+1)` as the
equivalent average fan-out and `floor(M/(K+1))` as the uniform integer
fan-out that this budget can cover at every outcome. SpecSched++ still allocates the
integer row budget dynamically. Use `--f-max N` to set a per-outcome
cap and bound the candidate-gain tensor. Reprofiling is needed when the
cap changes because the candidate set and row allocation can change even
at the same total budget.

Run the 24-prompt refinement with
`python bench/profile_draft_budget.py --prompts-per-dataset 6 --batches 2 4 8 16`.
Raw logs and timing evidence are written to
`bench/results/theorem12-budget-refinement-k2-6-uncapped-target99-p24/`. The earlier
cap-eight and cap-sixteen measurements are archived separately. At batch
size 1 and `K=2`, the cap-sixteen probe with 25 rows fit at 68.05% of the
verifier's time.

The accepted budgets, nearest lower probes, and lowest observed failures
are recorded for each search. [Draft budget test results](budget_test.md)

### Profiling prompt-count validation

Use the 64-prompt boundaries at batch size 1 and `K=1, 2, 4` as references.
Complete the pending `K=4` reference first and measure `K=1` on the same
64 prompts. Then run independent searches using the first two profiling
prompts from each dataset. If all three selected row counts match exactly,
repeat with the first prompt from each dataset. Use the smallest split that
matches all three references for the rest of profiling. Keep the 64-prompt
split if the eight-prompt comparison fails. The timing rule, repetitions,
model snapshots, and 256-token output length are shared across the trials.

The reduced splits use dataset rows 128–129 or row 128 in the original
interleaved order. When a batch is larger than the selected prompt set,
repeat the set in order to fill that batch and record the unique prompt and
request counts. This keeps full-batch timing available. The held-out split
uses its original prompt count.

The validation and subsequent sweep write to
`bench/results/theorem12-profiling-short-split/`.

The eight-prompt split reproduced the 64-prompt selection at `K=4` only.

| `B=1` lookahead | Rows with 64 prompts | Rows with 8 prompts | Exact match |
| ---: | ---: | ---: | --- |
| 1 | 819 | 786 | No |
| 2 | 381 | 375 | No |
| 4 | 15 | 15 | Yes |

The four-prompt check was skipped under the validation rule above. The
remaining probes use a 24-prompt split at the user's direction, with six
prompts per dataset from zero-based rows 128–133. The completed 64-prompt
`B=1` results and partial `B=2` results remain separate. No 64-prompt timing
is reused to choose a budget on the 24-prompt split.

### Refined timing boundaries

Each ratio is the median of three full profiling runs. The selected row
count is the largest qualifying budget found across the five lookaheads.
Uniform F is derived as floor(rows / (K+1)) for the reported row budget.
Profile tokens/s is the median for SpecSched++ at the fitting
budget on the profiling split.

| Batch | Lookahead | Fitting rows | Avg. F | Uniform F | Profile tokens/s | Draft / verifier | Next rows | Draft / verifier | Selected |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 2 | 192 | 64.000 | 64 | 182.07 | 99.19% | — | — | Yes |
| 2 | 3 | 38 | 9.500 | 9 | 226.92 | 99.52% | — | — |  |
| 2 | 4 | 16 | 3.200 | 3 | 238.01 | 98.61% | 17 | 111.18% |  |
| 2 | 5 | — | — | — | — | — | 6 | 117.09% |  |
| 2 | 6 | — | — | — | — | — | 7 | 133.93% |  |
| 4 | 2 | 96 | 32.000 | 32 | 335.81 | 98.00% | 97 | 104.44% | Yes |
| 4 | 3 | 24 | 6.000 | 6 | 386.32 | 98.53% | 25 | 102.01% |  |
| 4 | 4 | 6 | 1.200 | 1 | 414.17 | 99.53% | — | — |  |
| 4 | 5 | — | — | — | — | — | 6 | 116.30% |  |
| 4 | 6 | — | — | — | — | — | 7 | 131.73% |  |
| 8 | 2 | 48 | 16.000 | 16 | 595.88 | 97.49% | 49 | 103.52% | Yes |
| 8 | 3 | 13 | 3.250 | 3 | 653.69 | 99.30% | — | — |  |
| 8 | 4 | — | — | — | — | — | 5 | 108.32% |  |
| 8 | 5 | — | — | — | — | — | 6 | 130.25% |  |
| 8 | 6 | — | — | — | — | — | 7 | 152.59% |  |
| 16 | 2 | 17 | 5.667 | 5 | 852.70 | 98.32% | 18 | 101.17% | Yes |
| 16 | 3 | 5 | 1.250 | 1 | 896.79 | 96.07% | 6 | 102.99% |  |
| 16 | 4 | — | — | — | — | — | 5 | 106.45% |  |
| 16 | 5 | — | — | — | — | — | 6 | 115.86% |  |
| 16 | 6 | — | — | — | — | — | 7 | 143.14% |  |

### Theorem 12 at the refined budgets

Theorem 12 used static geometric fan-out at the four selected operating
points, all at `K=2`. Each setting ran three times on the same 24
profiling prompts, with the same per-repetition seeds, model snapshots,
and five-GPU placement as the SpecSched++ sweep. The fitted fast-backup
parameters were `a = 0.771058` and `r = 1.224876`. They came from the
batch-size-2 calibration at `K=4` on 64 separate prompts, using uniform
fan-outs of 2, 3, 4, 6, and 8. The integer allocator used the full row
budget with no per-outcome cap. The listed fan-outs correspond to
accepting zero, one, and two draft tokens.

| Batch | Rows per request | Theorem 12 fan-out | Theorem 12 tokens/s | SpecSched++ tokens/s | Throughput difference | Theorem 12 draft / verifier |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2 | 192 | `[56, 50, 86]` | 186.84 | 182.07 | +2.62% | 98.35% |
| 4 | 96 | `[28, 25, 43]` | 346.05 | 335.81 | +3.05% | 97.80% |
| 8 | 48 | `[14, 12, 22]` | 562.67 | 595.88 | -5.57% | 96.94% |
| 16 | 17 | `[5, 4, 8]` | 877.64 | 852.70 | +2.92% | 98.95% |

Throughput values are medians of three runs. The difference is relative
to the archived SpecSched++ median. These profiles were collected in
separate runs on the profiling split. The paired held-out D10 comparison
at the refined budgets remains pending.

Local measurements are in
`bench/results/theorem12-static-refined-budgets-p24/`.

## Run commands

The experiment has its own runner. The existing benchmark CLI and test
files remain available for their original workloads. The repository's
earlier 32B runs used the same four-verifier-plus-one-drafter topology.
[Historical 32B runs](bench/RESULTS_QUICK.md#-32b-same-model-grid-2026-11-09-the-papers-original-target)

Inspect the matrix without loading models or accessing CUDA.

```bash
python bench/run_theorem12.py --plan
```

After the GPUs are released, use the project Python environment and set
`SSD_HF_CACHE`, `SSD_DATASET_DIR`, and `CUDA_VISIBLE_DEVICES` to the
reserved device list in verifier-then-drafter order. Run the short pilot
and review its results before starting the full experiment.

```bash
python bench/run_theorem12.py --pilot
python bench/run_theorem12.py
```

The default output directories are `bench/results/theorem12-pilot/` and
`bench/results/theorem12/`. Each contains a manifest, raw logs, calibration
counts, frozen selections, and summary JSON. Reusing the output directory
resumes completed blocks when the manifest matches. A pilot directory
cannot be resumed as a full experiment.

**Status** — The pilot passed and the full run locked all five budgets.
The full run stopped at the first held-out pair after two divergences
failed D10. No held-out pair qualified for the confirmatory comparison.
