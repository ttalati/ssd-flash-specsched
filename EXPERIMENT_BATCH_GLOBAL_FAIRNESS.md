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

- **Fixed least-count boost.** Multiply `d_i` by `1 + beta` for requests
  with the minimum `n_i` among eligible requests. Recompute that tier after
  every assignment. Requests at capacity leave the eligible set.
- **Share-aware boost.** Use `delta_log[i, n] / (n + 1)^eta` for the
  prospective allocation from `n` to `n + 1`, starting at zero. The
  offset gives a finite first bid and reserves no branches. Any common
  normalization by the average smoothed count cancels when comparing bids.
  For `eta >= 0`, the scores are
  non-increasing along each request's marginal curve. One global top-k
  implements the same allocation as sequential selection under the same tie
  rule. Apply the bypass penalty after weighting.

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
candidate ordering as the control when comparing budget policies. Compare
`eta = 0` through the experimental scorer with an unweighted, unfloored
reference. For tie diagnostics, compare the experimental scorer with the
shipped path with weighting disabled and its original floor restored.
Report tie-induced differences in budgets and branch sets. If these affect
coverage, include the tie-matched floored reference in trace analysis.

## Arms

| Arm | Allocation and comparison |
| --- | --- |
| Shipped floored auction | Current batch-global log-utility allocator with `min(K + 1, mq_len)` reserved per request. Primary comparison for floor replacement. |
| Unfloored unweighted auction | Same log-hit marginal and tie rule as the weighted arms, with zero reserved slots and no boost. |
| Equal budgets on the ragged path | Assign `mq_len` to each request using the same candidates, within-request gain order, and ragged attention path. This reference deliberately gives bypassed rows the same fixed quota. Report bypass prevalence and show the no-bypass comparison in trace replay. |
| Unfloored raw gains | Rank raw marginal gains from zero with the same bypass handling. The existing `SSD_BG_OBJ=flat` skips the bypass penalty in selection. |
| Fixed 5%, 10%, and 20% | Three least-count-tier arms with `beta = 0.05, 0.10, 0.20` and zero reserved slots. Measure the cost of updating the tier. |
| Share-aware mild and proportional | Screen `eta = 0.5` and `eta = 1` from zero using the global scorer. |
| Shipped `intra_seq` | Time the production fixed-layout path at the same total budget as a deployment reference. The equal-budget ragged arm is the layout-matched comparison. |
| Coverage-based boost | Exploratory and unfloored. Weight bids by predicted coverage at a common reference budget. Use that budget to estimate coverage without assigning any reserved slots. Check calibration on an independent trace split before timing this arm. |

Screen the core arms on tuning traces and time all three fixed boosts in the
online pilot. Use `beta = 0.50` and `eta = 2` as optional dose-response
points. Advance one weighted policy selected on tuning data, both unweighted
auction controls, the equal-budget ragged arm, and the unfloored raw-gain arm
to held-out online evaluation. Include shipped `intra_seq` as the deployment
reference. Record any arm skipped and why.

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

- Use at least two batch sizes greater than one, including the largest
  stable size on the setup. Use B=1 for a no-effect check on non-bypassed
  requests.
- At each selected batch size, choose two branch budgets on tuning
  data while holding `K` fixed. Use a common effective candidate width
  across matched ragged arms within each cell and record it, including any
  effect of a cap. Include a check with `mq_len <= K + 1`, where the shipped
  control assigns the whole budget through its floor and the unfloored arms
  still auction every slot.
- Construct homogeneous and heterogeneous batches from the same prompt pool
  within each split. Use pilot data to verify that mixing changes the
  within-batch spread in acceptance or predicted gains. Record context
  lengths, live batch size, and actual row concentration. Keep batch grouping,
  prompt order, backup mode, decoding settings, and output limits identical
  across arms within a block.
- Use disjoint warmup, tuning, and held-out prompt sets. Run the main comparison
  at greedy decoding with the same completed prompts and generated-token
  counts. If sampled decoding is evaluated, prespecify it as a separate
  comparison with multiple seeds and a distributional correctness check.

## Measurements

- **Deployment outcome.** End-to-end generated tokens per second on a fixed
  output workload, paired by prompt block and run repetition.
- **Coverage outcome.** Record cache hits and eligible request-rounds for
  every timed run. Report pooled cache hit rate and the mean of per-request
  cache hit rates alongside throughput and timing for each arm, batch size,
  and budget. Report paired hit-rate changes in percentage points. Define
  eligibility and account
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
   Compare share-aware top-k to a sequential reference under the same tie rule
   and confirm that `eta = 0` reproduces the unfloored unweighted reference.
2. **Screen on matched traces.** Capture gain curves, candidate lists, live
   request IDs, and verifier stop and recovery-token feedback for the
   corresponding cache-producing round. Replay each policy on the same inputs
   and score a hit when the realized recovery token at the observed stop
   falls inside the selected prefix. Use tuning traces to quantify coverage
   transfers and identify why requests gain or lose hits. This estimates
   immediate candidate coverage on the recorded states. Online confirmation
   measures changes in later states, accepted tokens, and runtime.
3. **Pilot online and freeze the design.** Check correctness, budget
   accounting, allocator latency, and timing variance at each selected batch
   size and budget. Choose one bonus policy on tuning data using coverage,
   lower-tail performance, and end-to-end cost. Before opening held-out
   results, freeze the winner, primary workload and budget cell, all remaining
   contrasts, the minimum worthwhile throughput gain, the allowable
   lower-tail regression, and the planned number of blocks and repeats.
4. **Gate on greedy correctness.** Verify repeatability within each arm.
   For first differing tokens across arms, replay the common prompt and
   generated prefix against the verifier reference and record the competing
   tokens and logit margins. Use the existing greedy adjudication procedure
   and retain the evidence. Resolve unexplained divergences before accepting
   the corresponding throughput measurements.
   [Prior greedy correctness results](EXPERIMENT_COMPARISON_AGAINST_BASELINES.md#full-experiment-results)
5. **Confirm on multiple held-out prompt blocks.** Randomize or balance arm
   order within each paired timing block. Use pilot timing variance to choose
   repetitions and use multiple distinct held-out prompt blocks for workload
   variability. Retain individual runs and failed-run logs. If a run is
   invalidated, rerun its full paired comparison. Report paired throughput
   changes and an interval that uses prompt blocks as the independent unit,
   keeping repeats paired within blocks. Report timing repeatability
   separately. Pair request-level outcomes by prompt. Label the other
   cells and contrasts exploratory unless the analysis prespecifies how to
   account for multiple confirmatory comparisons.
6. **Interpret coverage and deployment separately.** A coverage win requires
   a held-out improvement in realized hits or the prespecified lower-tail
   outcome. A throughput win requires a practically meaningful held-out gain
   over the shipped floored auction, correctness, and an acceptable lower-tail
   result. Also report the contrast with the unweighted unfloored auction to
   quantify the effect of adding the boost. Report performance against shipped
   `intra_seq` as well so a win
   over the auction can be placed in the context of the production default.
   Report uncertainty against the frozen thresholds. If coverage improves and
   throughput falls, quantify the tradeoff with accepted tokens, verifier
   wait, and allocator latency.

## Interpretation limits

The fitted gain model estimates recovery coverage. Branch-count equality and
predicted log utility are diagnostics for how each policy allocates slots.
The experiment tests whether changes in those allocations translate to
realized request outcomes and end-to-end performance on the measured
workloads. Results apply to the tested floor, batch budgets, candidate cap,
model pair, and serving configuration.
