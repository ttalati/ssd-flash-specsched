# SpecSched++ architecture experiments

## Research question

Which changes increase generated tokens per second on the optimized TP=4
engine, and do they work by shortening the round or by advancing more tokens
per round? Start with greedy Flash-SSD and `intra_seq`. Keep the verifier
semantics and row budget fixed within each initial comparison.

## What the current path spends time on

The draft responds with the selected cache row while the target is waiting.
It then uses the verifier window to run glue, score candidate branches,
allocate rows, roll the branches out for K steps, and publish the next cache.
A faster allocator or rollout helps end-to-end throughput if it reduces
exposed wait or makes a more productive budget feasible. CPU dispatch time,
GPU work, and exposed wait can move differently.
[Draft loop](ssd/engine/draft_runner.py#L1867) ·
[Response wait instrumentation](ssd/engine/speculator_async.py#L304)

On an eligible Flash-SSD cache hit, the glue fast path already restores the
winning KV strip and reuses logits at positions 0 through K-1. It still runs a
fresh forward for position K and assembles the logits for candidate scoring.
The default gate uses this path at B=1. Earlier measurements showed +0.8%
throughput at B=1 and a slower glue section at B=8, where strip copies, logit
assembly, and the low fraction of all-hit rounds limited the return.
[Glue reuse](ssd/engine/draft_runner.py#L1069) ·
[Measured results](OPTIMIZATIONS.md#measured-deltas-of-landed-changes-regression-audit-2026-11-01)

## A. Token-only greedy response

**Hypothesis.** Removing the full draft-logits response shortens the target's
wait for the draft. The async handshake sends a B × K × V tensor even in
the all-greedy case. The verifier's greedy result uses proposal token IDs and
target argmax. The proposal distribution is needed by the ratio and residual
sampling path.
[Async receive](ssd/engine/speculator_async.py#L304) ·
[Verification math](ssd/utils/verify.py#L39)

Compare the production handshake with a negotiated token-only response for
standard non-EAGLE, all-greedy async decoding without tree-reject, sampler-x,
or n-gram fallback. Require both draft and target temperatures to be zero for
the whole eligible run. Use the same hit mask and proposal token IDs,
including the existing fast-miss placeholders and JIT backup proposals.
Keep selected logits local if glue consumes them and keep the full protocol
for other modes. Changes to miss placeholder generation, verifier
synchronizations, and logit-cache storage are independent follow-ups.

Measure bytes per response, time from request to proposal availability,
target forward start, target exposed wait, and throughput. Check matching
request and response counts, hit masks, proposal IDs, accepted lengths,
recovery tokens, and final outputs. Exercise first-round misses, mixed hits
and misses, JIT backup, and shrinking batches. Also exercise fallback to the
unchanged protocol for a nonzero target or draft temperature.

### Token-only pilot result

The pilot used one paired block of 16 prompts and 64 generated tokens per
prompt at each batch size. Both arms used the optimized engine with Flash-SSD.
All five pairs produced identical greedy outputs and cache hit rates.

| Batch size | Throughput change | Verifier response wait, full → token-only (ms) |
| ---: | ---: | ---: |
| 1 | +0.29% | 0.210 → 0.121 |
| 2 | +0.40% | 0.213 → 0.121 |
| 4 | +0.77% | 0.203 → 0.118 |
| 8 | +0.28% | 0.194 → 0.120 |
| 16 | +1.58% | 0.215 → 0.120 |

Token-only transport is the default for eligible all-greedy async batches.
Set `SSD_GREEDY_TOKEN_ONLY=0` to select the full-logits response for a paired
comparison. Sampled or mixed-temperature batches use the full response.
These performance figures are from the pilot. Held-out confirmation is pending.

## B. Fuse candidate scoring and test compact cache reuse

**Hypothesis.** The useful reuse unit is the top candidate list plus the
normalizer and proposed-token score. The allocator currently runs a
vocabulary-wide top-k and FP32 log-sum-exp. The same normalizer supplies the
proposed token's confidence and masked candidate gains. Greedy rollout only
needs argmax, so eagerly normalizing all speculative rows just to save the
confidence calculation would add work to rows the verifier never selects.
[Candidate scoring](ssd/engine/spec_sched.py#L393) ·
[Greedy tree rollout](ssd/engine/draft_runner.py#L1465)

| Arm | Change |
| --- | --- |
| Production | Current scorer and glue path. |
| Fused scoring on demand | For the logits the allocator would otherwise score, produce the top `f_max+1` IDs and values, the full-vocabulary log-sum-exp, and the proposed-token logit in a fused implementation. Preserve masked renormalization and leave the stopping estimator unchanged. |
| Compact metadata on cache hits | Add top candidate IDs and values, the normalizer, and the proposed-token logit to rows during rollout. Read only the winning row's metadata on eligible hits. Score fresh position K and fallback rows on demand. Compare against the fused on-demand arm to charge the rollout cost of producing metadata for all rows. |

Benchmark the fused arm on captured logits at the actual vocabulary size
and candidate widths before integrating it. Check candidate order, the
rejected-token exclusion below K, confidences, normalized gains, and chosen
branches, including near ties. A reduction may differ in floating-point
rounding. Record changed allocations and adjudicate their cause before
claiming equivalent dispatch. Keep rank-CDF disabled for the main comparison.
In the compact arm, reuse metadata only when the matching cached logits
would have supplied those positions in the control. Keep the full glue path
for misses and when provenance or KV state differs.

Measure scorer runtime, vocabulary bytes read or materialized, GPU launches,
draft rollout overhead, metadata footprint, glue assembly cost, and exposed
wait. At B=1, cross the winning scorer with glue reuse on and off to see
whether reducing scoring or reducing glue is responsible. A mixed hit/miss
glue prototype is a follow-up only if traces show enough eligible work.
Compare production full glue, the existing all-hit gate, and a mixed path
that compacts misses and reuses hit strips. Include gather, scatter, graph
padding, and position-K work in the comparison.

## C. Weight branches by stopping depth and downstream value

**Hypothesis.** The current gain `P(stop=k) * g(k,m)` values immediate cache
coverage. A hit can be worth different amounts of time or next-round
progress under fast and JIT backup. Higher k already means more tokens were
accepted in the round now being verified. Adding a branch at k changes
the cache prepared for the next round. The verifier independently decides
the acceptance outcome of the current proposal.

Compare the production gain with these fixed-budget rules:

- **Depth boost.** Multiply gains at stopping position k by
  `1 + lambda * k / K`. Screen `lambda = 0.25, 0.5, 1.0` on tuning data.
  Keep k=0 as the reference and report rows moved from early stops.
- **Measured value of a hit.** Multiply by a positive, shrunk estimate of
  the downstream cost saved or progress gained when the same realized key
  is served by a cached branch versus backup. Estimate by depth and backup
  mode via controlled cache-hit versus forced-miss replay from matched
  states. Use baseline time per generated token to convert incremental
  progress and time saved to a common unit if using both. Freeze the
  estimate on tuning data and use the neutral weight where there is
  insufficient evidence. Treat observational hit/miss differences as
  diagnostics because misses can be correlated with difficulty.

Replay tuning traces using the realized verifier pair (stop, recovery token)
and the same candidate lists for each allocator. Report coverage by stop,
hit transfers, and how often branches actually move. Replay measures
immediate coverage. Online pairs measure downstream tokens and time. Record
elapsed time and newly emitted tokens per round, plus accepted draft tokens
by hit status and stopping position. Advance at most one depth or value
weight to the primary held-out comparison.

## D. Reduce draft work on the verifier's critical path

**Hypothesis.** Moving speculative rollout work off the response stream can
reduce queueing delay where the next response is blocked behind work it
does not need. Historical measurements attributed a fan-out regression to
draft stream ordering, including time that surfaced during target-side
proposal handling. Recheck the dependency on the current runtime.
[Prior attribution](OPTIMIZATIONS.md#kernel-hill-climb-log-chronological-every-hypothesis-recorded)

Compare the current stream ordering with a separate draft rollout stream
and explicit events for cache readiness and scratch ownership. Try stream
priority as an additional setting only after the dependency graph allows
independent work to progress. Timestamp request arrival, cache readiness,
response completion, and target forward start in a common timeline. Check
whether wait is caused by pending cache production, queued independent
work, or transport. A stream split cannot serve a cache row before the
producer has published it. Use independent buffers where work overlaps and
verify that cache rows cannot be read early or overwritten in flight.

Keep K and rows fixed for this comparison. After a systems arm wins, repeat
the budget search on both implementations and compare their independently
tuned configurations on held-out prompts. This measures extra throughput
available from reinvesting verified time savings into better proposals.

## Shared evaluation

1. **Profile the baseline first.** Use the optimized TP=4 Qwen3-32B verifier
   and Qwen3-0.6B draft with the current Flash-SSD path. Use B=1/K=4/6 rows
   (JIT) and the fast-backup cells B=2/K=3/16 rows, B=4/K=3/12 rows,
   B=8/K=3/8 rows, and B=16/K=3/4 rows, from the
   [optimized-engine sweep](https://github.com/ttalati/ssd-flash-specsched/blob/main/budget_test.md).
   Confirm the baseline timing on the exact runtime and add one
   lower-pressure budget or shallower K on tuning data to test whether
   effects persist when drafting has slack.
2. **Freeze each paired cell.** Keep prompt tokens and order, output
   length, GPU placement, model revisions, K, exact rows per request,
   effective candidate width, context mix, and backup mode fixed within
   each comparison. Record hit and miss fractions and graph padding.
   Warm up all paths. Use separate GPU-event or timeline profiling runs,
   and time clean runs with detailed diagnostics disabled.
3. **Measure throughput and explain the change.** Use total generated tokens
   divided by wall time on the same completed workload as the primary
   measure. Report decode-only throughput, time per emitted token, time
   per round, tokens emitted per round, draft and verifier timing, exposed
   wait, cache coverage by depth, and memory footprint. Split service
   timings by backup mode and cache status. Report paired changes across
   independent prompt blocks with arm order balanced, repetitions sized
   from pilot variance, and uncertainty reported at the prompt-block level.
4. **Gate on correctness.** For systems-only arms compare proposal tokens,
   cache keys, and branch allocations on matched states and check full
   greedy outputs. For changes to allocation policy, allow branch sets to
   change and verify generated outputs, branch budgets, and candidate
   masking. Replay first token divergences against a shared verifier prefix
   and use the established greedy adjudication rules before interpreting
   timings.
   [Prior correctness evidence](EXPERIMENT_COMPARISON_AGAINST_BASELINES.md#full-experiment-results)
5. **Prioritize the cheapest evidence.** Screen A and B with baseline
   traces and kernel timings. Evaluate C on the same allocation traces in
   parallel with those measurements. Implement D if the timeline shows
   exposed wait that stream ordering can avoid. Freeze a primary cell and
   minimum worthwhile throughput gain using the pilot before held-out
   timing. Carry individual winners forward, then run a 2×2 comparison
   of the best systems change and the best allocation policy to check
   their interaction. Treat a kernel-only gain as component evidence
   until a paired throughput gain is measured.
