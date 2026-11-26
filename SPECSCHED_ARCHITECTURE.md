# SpecSched++ Architecture and Improvement Guide

SpecSched++ replaces the fixed number of speculative branches assigned to each draft position with an online allocation. On every draft round, it estimates which possible verification outcomes are likely and which candidate tokens are useful, then spends a fixed branch budget where the predicted payoff is highest. The allocator runs on the draft GPU and feeds the existing tree construction, cache, and verifier paths. This guide explains that flow and identifies improvements that can be evaluated without changing the core exactness requirements.

## 1. Where SpecSched++ fits

Speculative decoding lets a small draft model propose a tree of tokens. The target model verifies the proposals and returns how many tokens were accepted and, when a token is rejected, a recovery token. The next round can reuse cached draft work when the observed outcome matches a branch that was prepared in advance.

Vanilla SSD uses a static fan-out schedule: each possible stopping position gets a fixed number of branches, shared across requests and rounds. SpecSched++ replaces that schedule with per-request counts for each stopping position. It changes how the tree budget is distributed; it does not replace target verification.

The main implementation is [`ssd/engine/spec_sched.py`](ssd/engine/spec_sched.py). [`ssd/engine/draft_runner.py`](ssd/engine/draft_runner.py) receives verifier feedback, calls the allocator, builds the corresponding tree, and carries its counts into the draft and mask paths. Dynamic allocation is opt-in through `dynamic_mode`; the default is `none` in [`ssd/config.py`](ssd/config.py).

```mermaid
flowchart TD
    A[Verifier feedback from prior round] --> B[Update per-request acceptance state]
    C[Current glue logits and sampled tokens] --> D[Candidate probabilities and token confidences]
    B --> E[Stopping-position probabilities]
    D --> E
    E --> F[Marginal gain per branch slot]
    F --> G[Allocate counts across positions]
    G --> H[Construct speculative tree and cache entries]
    H --> I[Target verifies proposals]
    I --> A
```

## 2. Inputs and state

For a batch of `B` requests and lookahead depth `K`, the allocator consumes:

| Input | Shape | Meaning |
|---|---:|---|
| `glue_logits` | `[B, K+1, V]` | Draft logits at each possible stopping position, over vocabulary size `V` |
| `returned_tokens` | `[B, K+1]` | Recovery token followed by the `K` sampled spine tokens; used to exclude the token that would have been rejected |
| `token_confidences` | `[B, K]` or `None` | Draft probabilities of the sampled spine tokens; computed from the logits when absent |
| `seq_ids` | `[B]` | Request identities used to find per-request online state |

State is stored in fixed-size device tensors indexed by `seq_id % max_seqs`: an acceptance numerator EMA, denominator EMA, round count, and optional confidence EMA. A slot must be reset when it is assigned to a new request; `reset_slot` handles this. The modulo mapping is compact but means lifecycle correctness depends on the runner resetting reused slots.

The accepted-token feedback is a delayed observation: it describes the prior draft round. `update_acceptance` ignores invalid or missing feedback and excludes special tree-reject outcome encodings. The optional rank-CDF calibration path also matches next-round verifier feedback with the candidate list saved for the prior round.

## 3. Probability model

### 3.1 Acceptance prior and stopping position

The allocator estimates a per-token probability `alpha_hat[i,j]` that the target accepts the `j`th sampled spine token. The historical estimate is a ratio of EMAs:

```text
n <- beta*n + (1-beta)*k_accepted
d <- beta*d + (1-beta)*min(k_accepted + 1, K)
alpha_bar = n / d
```

The first three observed rounds use a faster EMA (`beta=0.3`); later updates use `beta=0.85`. The ratio tracks accepted tokens per exposed verification trial. It avoids treating `k_accepted / K` as a per-token rate, which would bias the stopping distribution toward early rejection.

The live prior is selected by `SSD_ALLOC_PRIOR`:

- `rawc` (the shipped default): use the current sampled-token confidences, clipped to `[0.01, 0.999]`.
- `gamma`: rescale current confidences so their mean matches the historical `alpha_bar`.
- `gamma_ema`: calibrate against a slower EMA of mean confidence.
- `abar`: use the same historical rate at every depth.

Given `alpha_hat`, the probability that verification stops after accepting exactly `k` spine tokens is:

```text
P(k) = (product of alpha_hat[1..k]) * (1 - alpha_hat[k+1])   for k < K
P(K) = product of alpha_hat[1..K]
```

These probabilities sum to one. `P(k)` determines how often branches at position `k` would be useful under this model.

### 3.2 Candidate gain at one position

At position `k`, the draft distribution provides candidate bonus tokens. If the verifier stopped there because the next spine token was rejected, that rejected token cannot be the recovery token. The allocator excludes it from the candidate set and renormalizes the remaining draft probabilities. At `k = K`, there is no next spine token to exclude, so all tokens are eligible.

Let `g[i,k,m]` be the probability of the `m`th candidate in descending probability order after this masking and renormalization. This is a draft-based estimate of recovery-token coverage, not a guarantee that the target will choose that token. Optionally, the implementation blends these probabilities with an offline empirical rank-CDF table indexed by draft entropy. The table is projected so its marginal increments do not increase with rank.

Example: if the draft assigns `A=.50, B=.30, C=.20` and `B` is the just-rejected token, the remaining mass is `.70`. The eligible candidate probabilities become `A=.50/.70=.714` and `C=.20/.70=.286`.

Each additional branch at `(i,k)` has predicted marginal value:

```text
G[i,k,m] = P[i,k] * g[i,k,m]
```

The sequence of gains at a position is non-increasing. Therefore, taking a prefix of candidates from that position is optimal, and its cumulative predicted hit curve is concave.

## 4. Allocation modes

### `intra_seq`

Each request receives the same total budget `MQ_LEN`. The allocator flattens its gains across all `K+1` stopping positions, selects the largest `MQ_LEN` gains, and counts how many selected candidates belong to each position. This is an exact optimum for the model's per-request objective and fixed budget. It uses one `topk` per request over a small `[K+1, f_max]` tensor.

By default, each outcome can receive the entire request budget if its candidates have the highest estimated gains. Use `--f-max N` to limit candidates and eligible branches at each outcome, or set `f_max=N` in the Python engine configuration. This option reduces the width of the per-outcome candidate and gain tensors. Batch-global allocation uses the available batch budget as the default candidate bound and keeps its existing per-request floor.

### `batch_global`

The batch has a fixed total budget `B * MQ_LEN`, but requests can receive different budgets. It first builds each request's hit curve, then allocates extra branches using log utility so weakly covered requests are not starved by requests with already high predicted coverage. A floor reserves branches for every request before distributing the surplus. Low-acceptance requests can be bypassed after warm-up and filled through n-gram lookup.

This mode creates ragged request trees, so it requires `--flash-ssd`. The runner preserves the total output shape required by the communication path and passes per-row counts into tree construction. In the current implementation, bypassed rows are heavily deprioritized but may still receive budget if other rows cannot use the remaining capacity.

Flash-SSD selects the branch layout when it captures its CUDA graphs. Fixed per-request budgets use the original Triton prefix kernels with constant-stride row indexing. Batch-global allocation uses a separate Triton specialization that reads per-request branch counts and offsets. When FlashInfer supplies prefix attention, its query offsets describe the selected layout. Both paths reuse the same attention kernels for glue and branch history, which already take a request index for each branch.

### `tree_beam` and `tree_reject`

These modes start with the intra-request allocation. When a position receives enough branches and its top candidate dominates, some sibling guesses can be converted into a small beam below that candidate.

- `tree_beam` chooses a single draft-side winning path and uses a greedy gate; its behavior is intended for greedy decoding.
- `tree_reject` exposes the beam paths to the verifier using multi-round rejection handling and is designed to preserve sampling semantics.

These modes add tree-layout, cache-key, and verifier interactions beyond the basic allocator. Their correctness conditions are documented in [`AUDIT_AND_DEVIATIONS.md`](AUDIT_AND_DEVIATIONS.md) and the runner code.

## 5. Per-round execution

1. **Consume feedback.** The draft runner updates each live request's acceptance EMAs from verifier feedback for the previous round. Missing feedback is ignored.
2. **Run the draft and form logits.** The draft produces the spine and the glue logits used both for candidate ranking and confidence calculation.
3. **Calculate candidate data.** `candidate_gains` computes top candidates, masks the would-be-rejected token for positions below `K`, renormalizes probabilities, and returns the candidate IDs for reuse by the fork helper. It computes the full-vocabulary log-sum-exp once and analytically corrects it after masking.
4. **Estimate stopping probabilities.** `calibrated_alpha` selects the configured prior, and `stopping_distribution` converts it into probabilities over outcomes `0..K`.
5. **Allocate.** `allocate` weights candidate gains by stopping probability and selects branch counts according to the active mode. Optional beam conversion and bypass decisions are also made here.
6. **Build the tree.** `draft_runner.py` translates counts into outcome indices and branch rows, reuses the selected token IDs, populates tree/cache buffers, and passes counts to dynamic mask construction or the Flash-SSD path.
7. **Verify and repeat.** The target verifies the tree. Its outcome becomes feedback for the next allocation round.

For `intra_seq`, the row counts sum to `MQ_LEN` for each request. `batch_global` allows variable row sums while keeping the batch total fixed. The fixed tensor shapes matter because the engine uses static buffers and communication layouts even when the logical tree is ragged.

## 6. Correctness and performance properties

- **Exact optimization is conditional on the model.** The top-k selection is mathematically optimal for the supplied marginal gains and budgets. It does not prove that the acceptance prior or draft candidate probabilities perfectly predict target outcomes.
- **Candidate semantics must match tree construction.** The just-rejected token is excluded both in gain scoring and fork candidate selection for `k < K`. A mismatch would spend budget on an impossible cache branch.
- **Online state follows request identity.** Slot reset and feedback alignment are required to prevent one request's history from influencing another.
- **The candidate computation avoids duplicate full-vocabulary work.** It reuses the logits' log-sum-exp for confidence and masked normalization; the selected candidate IDs are also consumed by the fork helper.
- **The allocation is small relative to model execution, but not free.** It includes top-k/sort operations and optional calibration/state updates. `batch_global` also has ragged-row planning overhead. Measure end-to-end latency, not allocator kernel time alone.
- **N-gram bypass must preserve verifier semantics.** Deterministic fallback proposals need one-hot proposal distributions so stochastic verification and residual sampling remain correct.

## 7. Improvement opportunities

These are engineering directions to investigate, not claims that a change will improve throughput or quality. The project’s benchmark and audit records should be used to set a baseline for each.

### Priority 1: improve the payoff model with calibration diagnostics

The allocator optimizes its own predicted gains exactly, but model error can make the chosen allocation poor. Add a low-overhead evaluation mode that logs predicted versus realized acceptance and recovery-token rank by depth, entropy, and request cohort. Report calibration error and top-`f_max` coverage, not only aggregate hit rate. Use these measurements to decide whether raw confidence, gamma calibration, or rank-CDF blending should be used for each workload.

**Why it may help:** a calibration error localized to deep positions or high-entropy logits can alter allocation even when average acceptance looks accurate.

**Cost/risk:** instrumentation and offline fitting add complexity; too many bins can overfit or produce noisy estimates. Keep fitting offline and validate on held-out prompts.

### Priority 2: make state lifecycle explicit

The state table is keyed by modulo slot, so correctness depends on reset behavior and correct association of delayed feedback. Document that contract at the runner boundary and add diagnostics for slot reuse, missing feedback, and stale outcomes. Consider a generation counter or explicit slot epoch if the surrounding request lifecycle can expose one cheaply.

**Why it may help:** stale state can silently bias early allocations after slot reuse, and is difficult to notice from throughput measurements alone.

**Cost/risk:** extra metadata or checks can touch a latency-sensitive path. A generation counter is useful only if it can be propagated without synchronization or protocol churn.

### Priority 3: profile allocation kernels on the full path

Measure `candidate_gains`, sorting/top-k, dynamic mask packing, tree construction, cache lookup, and host/device synchronization separately and end-to-end across `B`, `K`, `f_max`, and vocabulary size. Then optimize the dominant term. Candidate top-k currently requests `f_max+1` so it can remove one token and still return `f_max`; alternative fused selection is worth considering only if profiling shows this path is material.

**Why it may help:** local kernel speedups can be erased by ragged planning, Python dispatch, or graph-capture constraints.

**Cost/risk:** profiling can perturb timing; use warmed-up runs and report latency distributions as well as means.

### Priority 4: evaluate budget objectives and floors by workload

For `batch_global`, compare the current log-utility plus per-request floor against other fairness-aware objectives using identical prompts and total branch budgets. Track request-level hit rates and tail behavior, not just batch averages. Tune or derive the floor from measured coverage requirements rather than assuming one setting suits all batch sizes.

**Why it may help:** a batch-level objective can trade off request-level outcomes differently, especially when predicted gains are miscalibrated across requests.

**Cost/risk:** changing the objective can shift budget toward or away from difficult requests and may affect throughput. Preserve the fixed total-budget invariant and compare both accepted tokens per second and quality/acceptance measures.

### Priority 5: simplify mode interactions and make invariants executable

The allocator, fork helper, dynamic mask builder, cache protocol, and verifier share invariants about candidate order, counts, and special outcomes. Consolidate those invariants in a small interface description and keep mode-specific state local where possible. Add focused checks for: count sums, candidate prefix ordering, rejected-token exclusion, feedback-key decoding, and sampling-equivalent tree-reject behavior.

**Why it may help:** many regressions arise at component boundaries rather than in the gain formula itself.

**Cost/risk:** broad refactors can disturb CUDA graph capture and static buffer assumptions. Change one boundary at a time and compare against the current path.

### Priority 6: reduce dense feedback-state memory when scaling requests

The optional rank-CDF fit mode stores candidate IDs for every sequence slot and stopping position. If larger `max_seqs`, `K`, or `f_max` makes this significant, accumulate compact rank statistics or sample a subset of rows instead of retaining every candidate list. Keep the default runtime path free of fit-only buffers where possible.

**Why it may help:** fit instrumentation can otherwise scale with `max_seqs * (K+1) * f_max`.

**Cost/risk:** compact aggregation must preserve the association between a round's candidate list and delayed verifier feedback.

## 8. Suggested evaluation sequence

1. Record a stable baseline for `dynamic_mode=none` and `intra_seq` at the same model, hardware, prompts, batch size, and lookahead.
2. Compare allocation quality: realized hit rate, recovery-token coverage by rank, and branch count by stopping position.
3. Attribute runtime cost across allocator, tree construction, mask/planning, and target verification.
4. Change one model or systems component at a time, keeping the total branch budget and verifier semantics fixed.
5. Evaluate `batch_global`, bypass, and tree modes separately before combining them; report both latency/throughput and request-level outcome distributions.

Useful source references: [`DESIGN.md`](DESIGN.md) for the broader system design, [`REPORT.md`](REPORT.md) for paper claims and evaluations, [`OPTIMIZATIONS.md`](OPTIMIZATIONS.md) for measured changes and open work, and [`AUDIT_AND_DEVIATIONS.md`](AUDIT_AND_DEVIATIONS.md) for correctness corrections and known deviations.
