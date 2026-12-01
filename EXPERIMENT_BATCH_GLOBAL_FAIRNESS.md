# Batch-global priority boosts as a replacement for the per-request floor

## Research question

At the same batch branch budget, can a priority boost for requests with
fewer branches outperform the shipped `batch_global` auction with its
hardcoded per-request floor? Compare throughput, realized cache coverage,
and the frequency and consequences of giving requests zero branches.

Prior heterogeneous B=16 runs observed higher hit rate and lower throughput for
the floored log auction than for `intra_seq`. Earlier unfloored log auctions
lost both hit rate and throughput. Use the shipped floored auction to test
whether weighting can replace the floor, and an unfloored unweighted auction
to measure whether weighting recovers any losses from removing it.
[Prior auction results](OPTIMIZATIONS.md#kernel-hill-climb-log-chronological-every-hypothesis-recorded)

## Allocation definition

The shipped allocator reserves `floor = min(K + 1, mq_len)` branches per
request, then distributes the remaining `B * (mq_len - floor)` slots by
successive log-hit-curve increments (`delta_log`). The floor is a total count.
Several floor branches may go to the same stopping position. Each policy
assigns exactly `B * mq_len` slots for the live batch and selects prefixes of
candidates within each stopping position.

In every weighted arm and its unfloored control, initialize all request
counts to zero and auction all `B * mq_len` slots. A request can finish
with zero branches. Let `n_i` be the number of branches already assigned
to request `i` and `d_i` its next eligible `delta_log` increment.

- **Fixed below-median boost.** Multiply `d_i` by `1 + beta` for eligible
  requests with `n_i < median(n)` among currently eligible requests.
  Recompute the median and tier sequentially after every slot assignment.
  Requests at capacity leave the eligible set.
- **Dynamic ratio scaling.** Multiply `d_i` by
  `1 + ((n_max + 1) / (n_i + 1)) * alpha`, where `n_max` is the maximum
  `n_j` among currently eligible requests (with `+1` smoothing so `n_i = 0`
  is finite). Recompute sequentially after every slot assignment.
- **Future optimization direction.** Both the below-median tier and the
  `n_max`-ratio rule depend on global batch state and are evaluated
  sequentially during the experiment. As a future optimization (not
  implemented for this run), the sequential loop can be fused into a
  single-block Triton kernel, or `n_max` can be replaced with the fixed
  uniform budget `mq_len` so `score[i, n]` is static and solvable with one
  `torch.topk`.

Keep the shipped bypass eligibility and capacity fallback. In the shipped
control, the floor applies before bypass penalties. In the unfloored arms,
apply the same bypass priority from the first slot. Use non-bypassed capacity
first, then use bypassed capacity if needed to fill the exact budget. Keep
the bypass threshold and n-gram configuration fixed, and log bypass separately
from n-gram hits and from zero allocation to otherwise eligible requests.

Use the exact shipped implementation as the control with `SSD_BG_OBJ` unset.
The shipped `torch.topk` does not guarantee flattened-index order for ties.
For the experimental scorers, define exact ties by request index followed by
the prospective count within a request, and use the same within-request
candidate ordering as the control when comparing budget policies. For tie
diagnostics, compare the experimental scorer with the shipped path with
weighting disabled and its original floor restored. Report tie-induced
differences in budgets and branch sets. If these affect coverage, include
the tie-matched floored reference in trace analysis.

## Arms

The experiment tests four arm groups:

| Arm | Allocation and comparison |
| --- | --- |
| 1. Shipped floored auction | Current batch-global log-utility allocator with `min(K + 1, mq_len)` reserved per request. Primary comparison for floor replacement. |
| 2. Unfloored unweighted auction | Same `delta_log` marginal and deterministic tie rule as the weighted arms, with zero reserved slots and no boost. |
| 3. Fixed below-median boost | Three arms with `beta = 0.05, 0.10, 0.20` applied to eligible requests with `n_i < median(n)`, starting from zero reserved slots. |
| 4. Dynamic ratio scaling | Three arms with `alpha = 0.05, 0.20, 0.50` using `1 + ((n_max + 1) / (n_i + 1)) * alpha`, starting from zero reserved slots. |

Screen the weighted arms on tuning data/traces or pilot runs if needed to
advance the strongest `beta` and `alpha` policies alongside both unweighted
controls (Arms 1 and 2) to the full held-out grid, or evaluate all arms
directly if runtime permits (accounting for multiple comparisons). Record any
arm skipped and why.

## Workload and controls

Use the same model snapshots, tokenizer, hardware placement, and processed
datasets as the historical batch-global evaluation. Run all arms on the
optimized engine with Flash-SSD enabled (`--flash-ssd`, or `flash_ssd=True`
in the benchmark configuration) and the optimized TP=4 verifier kernels
enabled. Record the engine revision and effective kernel settings. Check
that each pilot and timed run uses the expected optimized paths. Keep ragged
attention dispatch identical across matched auction arms. The shipped
`intra_seq` deployment reference uses its optimized fixed-layout path.
Archive the exact configuration, prompt token IDs and batch grouping, and
seeds. Check counts by dataset so a loader fallback cannot silently
substitute random prompts.

- **Batch sizes and `(K, mq_len)` grid.** Test `B ∈ {1, 2, 4, 8, 16}` (`B=1`
  as a no-effect check on non-bypassed requests). At each batch size, use the
  two largest fitting `K` values and their optimal branch-row budgets from the
  `batch_global` + Flash-SSD sweep ([budget_test.md](budget_test.md)):
  - `B=1`: `K=4 (mq_len=60)` and `K=3 (mq_len=197)`
  - `B=2`: `K=4 (mq_len=35)` and `K=3 (mq_len=120)`
  - `B=4`: `K=4 (mq_len=22)` and `K=3 (mq_len=60)`
  - `B=8`: `K=4 (mq_len=14)` and `K=3 (mq_len=32)`
  - `B=16`: `K=2 (mq_len=21)` and `K=1 (mq_len=60)` Use a common effective candidate width across
  matched ragged arms within each cell and record any cap effect.
- **Batch composition.** Construct homogeneous and heterogeneous batches from
  the same prompt pool within each split. Use pilot data to verify that mixing
  changes the within-batch spread in acceptance or predicted gains. Record
  context lengths, live batch size, and actual row concentration. Keep batch
  grouping, prompt order, backup mode, decoding settings, and output limits
  identical across arms within a block.
- **Splits and decoding.** Use disjoint warmup (for CUDA/Triton/graph warmup),
  tuning, and held-out prompt sets. The held-out workload is the **131k-token
  set: 512 prompts × 256 output tokens**, partitioned into **4 paired blocks
  of 128 prompts** (32 per dataset per block) with **3 repeats per arm**. Run
  at greedy decoding with the same completed prompts and generated-token
  counts. If sampled decoding is evaluated, prespecify it as a separate
  comparison with multiple seeds and a distributional correctness check.

## Measurements

- **Deployment outcome.** End-to-end generated tokens per second (`tok/s`) on
  the fixed output workload for **every arm and `(B, K)` cell** (to track
  scaling across batch sizes and budgets), paired by prompt block and run
  repetition.
- **Coverage outcome.** Record cache hit rate (pooled cache hit rate and
  mean per-request cache hit rate), cache hits, and eligible request-rounds
  for **every arm** in every timed run alongside throughput so throughput and
  hit-rate scaling can be compared directly. Report paired hit-rate changes in
  percentage points. Define eligibility and account
  for first rounds without prior drafts, backup, and n-gram hits explicitly.
  Join the hit outcome to the round that produced the candidate cache. Report
  accepted draft tokens per request-round excluding the recovery token.
- **Lower-tail coverage.** Define a low-coverage stratum using the shipped
  control reference before inspecting candidate results. Compare each
  request's paired change and report lower-tail hit rate, accepted tokens,
  and counts of requests or shared trace rounds gaining and losing hits.
  Track zero-branch request-rounds, their hit and backup outcomes, and
  consecutive rounds with zero branches per request.
  Report branch-count dispersion, fraction of rounds with a changed
  allocation, and number of slots moved as diagnostics.
- **Mechanism and cost.** Report predicted hit mass, allocation latency, draft
  and verifier service time, overlap, verifier wait, and ragged planning
  cost. Record exact-budget, floor, capacity, and prefix violations. Collect
  detailed traces and synchronizing profiles in separate runs from the
  end-to-end throughput measurements.

## Procedure and analysis

1. **Validate the policies.** Check equal and zero gains, one dominant
   request, a budget that leaves the shipped control no surplus, B=1, mixed
   and all-bypassed batches, and capacity exhaustion. Verify exact totals,
   reservation rules, capacity, prefix validity, and tie handling. Confirm
   that an eligible request can receive zero rows and that ragged planning,
   cache lookup, and backup handle that case through a full decode round.
   Verify that `alpha = 0` and `beta = 0` both reproduce the unfloored
   unweighted reference under the same tie rule.
2. **Screen on matched traces.** Capture gain curves, candidate lists, live
   request IDs, and verifier stop and recovery-token feedback for the
   corresponding cache-producing round. Replay each policy on the same inputs
   and score a hit when the realized recovery token at the observed stop
   falls inside the selected prefix. Use tuning traces to quantify coverage
   transfers and identify why requests gain or lose hits. This estimates
   immediate candidate coverage on the recorded states. Online confirmation
   measures changes in later states, accepted tokens, and runtime.
3. **Pilot online and frozen decision thresholds.** Check correctness, budget
   accounting, allocator latency, and timing variance at each selected batch
   size and budget. The following decision thresholds are frozen before
   opening held-out results:
   - **Primary confirmatory cells:** `B=16, K=2 (mq_len=21)` and
     `B=8, K=3 (mq_len=32)` on heterogeneous batches (all other `(B, K)` cells
     and homogeneous batches are secondary/scaling checks).
   - **Minimum worthwhile throughput gain:** `>= +1.0%` paired `tok/s` over
     the shipped floored auction (Arm 1), with greedy correctness passing.
   - **Low-coverage stratum and lower-tail gate:** Bottom quartile (25%) of
     requests by cache hit rate under the shipped floored control; maximum
     allowable lower-tail regression of `-1.0 pp`.
   - **Held-out sample plan:** 4 paired blocks of 128 prompts (`512 × 256`),
     3 repeats per arm per block.
4. **Gate on greedy correctness.** Verify repeatability within each arm.
   For first differing tokens across arms, replay the common prompt and
   generated prefix against the verifier reference and record the competing
   tokens and logit margins. Use the existing greedy adjudication procedure
   and retain the evidence. Resolve unexplained divergences before accepting
   the corresponding throughput measurements.
   [Prior greedy correctness results](EXPERIMENT_COMPARISON_AGAINST_BASELINES.md#full-experiment-results)
5. **Confirm on multiple held-out prompt blocks.** Randomize or balance arm
   order within each paired timing block. Retain individual runs and
   failed-run logs. If a run is invalidated, rerun its full paired comparison.
   Report paired throughput changes and an interval that uses prompt blocks as
   the independent unit, keeping repeats paired within blocks. Report timing
   repeatability separately. Pair request-level outcomes by prompt. Label the
   other cells and contrasts exploratory unless the analysis prespecifies how
   to account for multiple confirmatory comparisons.
6. **Interpret coverage and deployment separately.** A coverage win requires
   a held-out improvement in realized hits or the prespecified lower-tail
   outcome. A throughput win requires a practically meaningful held-out gain
   (`>= +1.0%`) over the shipped floored auction, correctness, and an
   acceptable lower-tail result (`>= -1.0 pp`). Also report the contrast with
   the unweighted unfloored auction (Arm 2) to quantify the effect of adding
   the boost. Report uncertainty against the frozen thresholds. If coverage
   improves and throughput falls, quantify the tradeoff with accepted tokens,
   verifier wait, and allocator latency.

## Interpretation limits

The fitted gain model estimates recovery coverage. Branch-count equality and
predicted log utility are diagnostics for how each policy allocates slots.
The experiment tests whether changes in those allocations translate to
realized request outcomes and end-to-end performance on the measured
workloads. Results apply to the tested floor, batch budgets, candidate cap,
model pair, and serving configuration.
