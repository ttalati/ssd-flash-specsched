# Underallocated-request bonus for batch-global allocation

## Research question

Does increasing the priority of the next branch for requests with fewer
surplus branches improve realized batch hit rate or end-to-end throughput,
compared with the current `batch_global` allocator, at the same total branch
budget?

The proposed policies are fairness heuristics. They may trade predicted
marginal value for broader request coverage, so evaluate both realized
outcomes and the cost of computing the allocation.

## Allocation definition

The current allocator reserves a per-request floor
`floor = min(K + 1, mq_len)`, then distributes the batch surplus. The floor
is a total branch count per request; it does not reserve one branch at every
stopping position. The surplus allocator ranks each request's successive
log-hit-curve increments (`delta_log`).

For the experiment, retain this floor and total budget. Let `n_i` be the
number of branches already assigned to request `i`, including its reserved
floor, and let `N = sum_i n_i`. Let `d_i` be the request's next eligible
`delta_log` increment. At each surplus assignment, choose the request with
the largest weighted priority, update its branch count, then recompute
priorities before assigning the next branch.

Test two weighting rules:

```text
fixed least-count boost: priority(i) = d_i * (1 + beta), if s_i is minimal
                         priority(i) = d_i, otherwise

share-aware boost:       priority(i) = d_i * (1 / (B * p_i))^eta
                         p_i = n_i / N
```

Here `p_i` is the request's share of all branches allocated so far, and `B`
is the batch size. Thus `B * p_i` is 1 when allocation is evenly split:
`eta = 0` recovers the unweighted priority, while positive `eta` boosts
below-average shares and discounts above-average shares. The fixed rule tests
the prior 1.2-style idea; the share-aware rule tests the proportional
hypothesis. Resolve exact priority ties with the current allocator's
deterministic flattened-index order.

Bypassed requests keep the current behavior and are not eligible while a
non-bypassed request has capacity. Preserve the existing fallback behavior
when non-bypassed capacity is exhausted. The final allocation must contain
exactly `B * mq_len` branches, meet every request's existing floor, and use
prefixes of candidates within each stopping position.

## Arms

Run these arms on identical batches and inputs:

| Arm | Surplus allocation |
| --- | --- |
| Control | Current `batch_global` log-utility allocator (`beta = 0`) |
| Fixed mild | Least-allocated-tier boost, `beta = 0.10` |
| Fixed 20% | Least-allocated-tier boost, `beta = 0.20` |
| Fixed strong | Least-allocated-tier boost, `beta = 0.50` |
| Share-aware mild | Share-aware weight, `eta = 0.5` |
| Share-aware proportional | Share-aware weight, `eta = 1` |
| Share-aware strong | Share-aware weight, `eta = 2` |

The control must reproduce the existing implementation exactly. Do not change
the gain model, floor, bypass threshold, candidate cap, decoding settings, or
attention path between arms. The bonus applies to surplus allocation only;
the reserved floor is identical in every arm. If resources are limited,
prioritize control, fixed 20%, share-aware `eta = 0.5`, and share-aware
`eta = 1`; use the remaining arms as tuning points rather than silently
dropping them.

## Workload and controls

Use the same model snapshots, tokenizer, hardware placement, runtime settings,
and processed prompt datasets as the current batch-global evaluation. Include
at least two batch sizes greater than one, including the largest stable batch
size supported by the setup; batch size one has no cross-request allocation
and is useful only as a no-effect sanity check. Use fixed prompt order, output
length, and random seed within paired runs. Keep `K`, `mq_len`, and `f_max`
fixed per batch size, selecting them before held-out evaluation. Ensure every
arm processes the same complete prompts and generated-token counts.

Use separate warmup, allocation-tuning, and held-out prompt splits. Do not
select `beta` or `eta` using held-out results. If the allocator runs on the
critical path, retain the baseline and bonus arms' full end-to-end timings so
any allocation overhead is included in the decision.

## Measurements

Primary outcomes:

- End-to-end generated tokens per second, paired by batch size and repetition.
- Realized request-weighted cache hit rate and accepted draft tokens per
  request-round.

Diagnostic and guardrail outcomes:

- Distribution of final branches per request: minimum, median, maximum,
  standard deviation, and Gini coefficient.
- Distribution of realized hit rate and accepted tokens by request, including
  lower-tail request performance.
- Predicted hit objective, total branch count, per-request floor violations,
  prefix validity, and exact-budget validity.
- Allocator latency, draft overlap, verifier time, draft service time, and
  verifier wait time.
- Greedy output agreement against the control, with deterministic replay
  evidence for any divergence.

The principal fairness diagnostic is the association between a request's
surplus allocation and its realized hit rate. Report it alongside aggregate
hit rate so that greater equality in branch counts is not mistaken for
better coverage.

## Procedure and analysis

1. Validate the implementation on synthetic gain curves, including equal
   gains, one dominant request, insufficient surplus, bypassed rows, and
   capacity exhaustion. Confirm fixed total budget, floor, prefix, and
   deterministic tie behavior. Check that `beta = 0` matches the current
   control allocation exactly.
2. Run a short pilot on tuning prompts at each selected batch size. Confirm
   correctness and budget accounting, measure allocator latency, and remove
   any `beta` or `eta` value that causes a material throughput regression or
   breaks allocation invariants. Freeze all remaining settings before
   evaluation.
3. Run five paired repetitions per arm and batch size, alternating arm order.
   Reuse prompt order, output length, and seed within each pair. Keep failed
   run logs; rerun the full pair if a run must be resumed.
4. Compare paired throughput differences against the control. Report each
   repetition, mean and median paired change, standard deviation, and a 95%
   percentile bootstrap interval over paired run-level differences. Report
   request-level outcomes and allocator cost for the same runs.
5. Treat the bonus as promising only if held-out throughput or realized hit
   rate improves without a meaningful regression in the other primary
   outcome, while preserving exact budget and correctness invariants. If
   aggregate performance is unchanged, prefer the control unless the bonus
   gives a clear, repeatable improvement in lower-tail request outcomes that
   justifies its added allocator cost.

## Interpretation limits

The weights change the cross-request objective and generally remove the
current allocator's optimality guarantee for its original objective. The
experiment tests an empirical tradeoff, not a new optimum. The existing floor
already prevents requests from starting with zero branch slots, so this
experiment specifically tests whether redistributing the *surplus* toward
requests currently behind in allocation share helps. The share-aware policy
assumes a more even row share is useful; the results must show whether that
assumption improves realized coverage and throughput.
