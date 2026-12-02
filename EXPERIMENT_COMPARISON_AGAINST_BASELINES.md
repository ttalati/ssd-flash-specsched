# Comparison against baselines

Compare end-to-end decoding throughput and speculation-cache hit rate for four
SSD configurations. Use one timed repetition per arm. For each batch size,
choose the largest lookahead that fits for the four primary arms. The
supplementary no-Flash arm uses those same `K` values. At that common `K`,
use each arm's maximum fitting branch-row budget. The uniform and geometric
budgets use the no-Flash sweep values, which the user's latest sweep found to
match exactly.

The supplementary no-Flash SpecSched++ comparison uses the same held-out
prompts and batch groups as the four-arm run. It uses the no-Flash
`intra_seq` scheduler and its sweep budget at each batch size, then compares
timed output tokens against the already-recorded uniform run. It does not
rerun the other arms or add a correctness replay.

## Experiment arms

| Arm | Branch allocation | Draft attention |
| --- | --- | --- |
| Uniform fan-out | Static equal fan-out at every outcome | Masked |
| Geometric fan-out | Static Theorem 12 fan-out | Masked |
| SpecSched++ without Flash-SSD | Per-request `intra_seq`, same prior | Masked |
| SpecSched++ with Flash-SSD | Per-request `intra_seq`, same prior | Flash-SSD |
| SpecSched++ with global auction and Flash-SSD | `batch_global`, shipped auction | Flash-SSD |

## Fixed setup

| Control | Setting |
| --- | --- |
| Verifier | Qwen3-32B, tensor parallelism across four GPUs |
| Drafter | Qwen3-0.6B on a separate fifth GPU |
| CUDA rank assignment | Verifier ranks 0–3, drafter rank 4 |
| Batch sizes | 1, 2, 4, 8, 16 |
| Decoding | Greedy, temperature zero, 256 generated tokens per evaluation prompt, EOS ignored |
| Backup | JIT at batch size 1, fast at batch sizes 2–16 |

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
| Held-out evaluation | 0–31 | 128 |
| Timing profile | 128–143 | 64 |
| Theorem 12 calibration | 144–159 | 64 |
| Warmup | 160–163 | 16 |

Each arm uses the same 128 held-out prompts, 32 per dataset, and generates
256 output tokens per prompt (32,768 tokens per run). Use raw prompts without
a chat template. The runner checks for overlap across phases before and after
tokenization and fails on missing input.

Freeze each batch by taking consecutive groups of `B` prompts from that
interleaved order. Submit one group at a time with no cross-group refill.
Reuse the same groups across arms. Verify the
batch manifest against these SHA-256 fingerprints of the nested raw-prompt
lists, using the existing runner's compact JSON serialization.

| Batch size | Groups | Manifest SHA-256 |
| ---: | ---: | --- |
| 1 | 128 | `1ebb2811363cc5d55ebf9b64f6654a879d6494399561443caa91990a793fbc90` |
| 2 | 64 | `8c7f59c1d375c4008d15728a70d9cc36a75428da7e277745d3fd6db87a1222b5` |
| 4 | 32 | `c1bc22665d1f97326c4625e0bc48f487baf40138f145b4771fd7a9477de549c8` |
| 8 | 16 | `4ae354059ab6e86b2d4ad4ef11230f9bbd9866c437ea6b584d4c687b5fab03a7` |
| 16 | 8 | `107741c33babff43a78182b8fe9633742c7934b9bef59576f71792a957d98e2c` |

## Scheduler budgets

Use the largest `K` that fits for all four primary arms, then use each arm's maximum
fitting row count at that `K`, from the [three-category budget sweep](budget_test.md#full-three-category-budget-comparison-main-2026-11-30).
`K` is shared within a batch size; `MQ` is arm-specific. These are optimal
operating-point comparisons, not matched-budget comparisons.

| Batch size | Common `K` | Uniform `MQ` | Geometric `MQ` | SpecSched no-Flash `MQ` | SpecSched Flash `MQ` | Global auction Flash `MQ` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 6 | 6 | 6 | 72 | 60 |
| 2 | 3 | 16 | 16 | 16 | 118 | 120 |
| 4 | 3 | 12 | 12 | 12 | 64 | 60 |
| 8 | 3 | 8 | 8 | 8 | 32 | 32 |
| 16 | 2 | 15 | 15 | 15 | 20 | 21 |

The static controls' budgets use the matching no-Flash sweep values at the
shared `K`. Global auction may redistribute the round budget of
`active_requests × MQ` across requests. Record actual branches and unused
capacity. Exclude the shared prefix from the budget.

### Per-step verifier acceptance follow-up

Run the uniform fan-out control, Flash-SSD `intra_seq` SpecSched, and
Flash-SSD `batch_global` auction on 128 held-out prompts, generating 256
tokens per prompt. At batch size 1, run every common fitting `K` (`1–4`). At
batch sizes 2, 4, and 8, use `K=3`, the largest value that also fits the
uniform no-Flash control; at batch size 16 use `K=2`.

| Batch size | K | Uniform MQ | SpecSched Flash MQ | Global auction Flash MQ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 640 | 864 | 864 |
| 1 | 2 | 256 | 400 | 384 |
| 1 | 3 | 32 | 240 | 197 |
| 1 | 4 | 6 | 72 | 60 |
| 2 | 3 | 16 | 118 | 120 |
| 4 | 3 | 12 | 64 | 60 |
| 8 | 3 | 8 | 32 | 32 |
| 16 | 2 | 15 | 20 | 21 |

In addition to throughput and cache hit rate, record acceptance by 1-based
draft position. A token at position `j` is counted accepted only when the
verifier accepts the full draft prefix through `j`; the target recovery token
is excluded. Report both accepted-token fraction of all verifier request-rounds
and conditional acceptance among rounds that reached the position. Preserve
actual per-request, per-outcome allocation vectors. After the measurements,
create `bench/results/global_fairness_acceptance_128/branch_allocation_profiles.ipynb`
with one allocation-profile bar-chart cell for each batch-size/K combination.

- **Uniform fan-out.** Use equal widths wherever `MQ` divides by `K+1`.
  For indivisible budgets, use a fixed near-uniform integer allocation.
  Assign `MQ // (K+1)` branches to every outcome and one extra branch to
  each of the first `MQ % (K+1)` outcomes in increasing `k` order. Archive the
  exact vector because the remainder favors earlier outcomes.
- **Geometric fan-out.** Use the capped geometric allocation in Theorem 12 of
  the original SSD paper, with a separate all-accepted weight. Fit acceptance
  probability `a` and miss exponent `r` on the calibration split. Use weights
  `w_k = (1-a) × a^k` for `k<K` and `w_K = a^K`, corresponding to continuous
  fan-out proportional to `w_k^(1/(1+r))`. Use the existing bounded integer
  allocation to minimize `Σ w_k × f_k^(-r)` at the exact shared budget. Record
  calibration inputs, fitted parameters, and the frozen fan-out vector.

Both policies come from Section 4.1 of the
[original SSD paper](paper/Speculative%20Speculative%20Decoding.pdf).

## Correctness check

Run only the four arms on the held-out workload. After their timed runs,
compare every generated token against the uniform arm and save the exact
mismatch counts by arm and batch size. Do not run a separate gate workload or
gate replays. Treat an arm as exactly correct only when all 128 output streams
match the uniform arm token for token. Keep all arm timings and mark any
nonmatching arm as failing exact equivalence; do not relabel a mismatch as a
verified tie without additional evidence.

## Evaluate and report

- Run one timed pass per arm per batch size using the same prompts, warmup,
  generation settings, and seed. Randomize arm order. Check exact output
  equivalence from those timed results, without separate gate runs or replays.
  A single pass does not estimate run-to-run
  timing variance; report point estimates without repetition-based confidence
  intervals.
  Require complete runs and verified branch accounting. Retain logs for failed
  runs. Report measured timings for all completed arms, but treat a nonmatching
  arm as exploratory and do not make a speedup claim for it.
- Report end-to-end generated tokens per second over the timed decoding window
  and pooled speculation-cache hit rate (hits divided by eligible request
  lookups). Include the raw token, elapsed time, hit, and lookup totals per
  repetition. Report paired throughput differences and cache-hit percentage
  point differences against both static baselines. Also compare the global
  auction with per-request allocation under Flash-SSD.
- Report the percentage of scheduler batch rounds with at least one cache
  miss. Count one round per target verification iteration and mark it stalled
  when any active request in that round missed the speculation cache. Report
  stalled rounds and total measured rounds as well as the percentage; do not
  infer this from the pooled per-request hit rate.
- For each of the two SpecSched++ arms, record the realized branch-count
  vector `[n_0, …, n_K]` per request and cache-build round. Count each real
  branch once at the outcome where it starts. Here `k` is the number of
  previously proposed tokens accepted in that outcome. Include zero-count bins
  and exclude padding. For example, with `K=3` and a 20-branch allocation,
  `[8, 6, 4, 2]` means 8 branches start at `k=0`, 6 at `k=1`, 4 at `k=2`,
  and 2 at `k=3`.
- Check that each vector sums to the actual branch count for that request
  and that batch totals respect the shared budget. Report per-depth totals
  and shares of all realized branches by arm, batch size, lookahead, budget,
  and repetition. Archive the per-request vectors so auction redistribution
  can be inspected. Collect the detailed trace in the timed run.

## Prior two-arm experiment

The sections below record the earlier masked comparison of per-request
SpecSched++ and Theorem 12. The revised four-arm comparison is complete; see
the [results report](EXPERIMENT_COMPARISON_AGAINST_BASELINES_RESULTS.md).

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
