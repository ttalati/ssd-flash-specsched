# Flash-SSD & SpecSched++ — Design Document

Builds on Saguaro / Speculative-Speculative Decoding (Kumar, Dao, May — arXiv
2603.03251, code: tanishqkumar/ssd). This is the working design, i.e. the
original blueprint **amended with the corrections found during the math/systems
audit**; every amendment is tagged `[Dn]` and justified in
[AUDIT_AND_DEVIATIONS.md](AUDIT_AND_DEVIATIONS.md).

Target hardware: 4× NVIDIA A100 (sm_80, `SSD_CUDA_ARCH=8.0`). Primary eval:
Qwen3-14B target (TP=2, GPUs 0–1) + Qwen3-0.6B async draft (GPU 2), `--gpus 3`
`[D5]`. All speedups are reported as same-hardware ratios vs AR / sync-SD /
vanilla Saguaro, never as absolute comparisons against the paper's H100 runs.

## Background: what vanilla Saguaro does

The draft GPU anticipates the target's verification outcome (k tokens accepted,
bonus token t\*) before verification finishes. For each sequence it populates a
speculation cache keyed by (seq, k, t\*): for every position k it guesses the
top-F candidate bonus tokens and rolls out a K-token chain for each
(F×(K+1) = MQ_LEN branches per sequence, decoded in parallel with a custom 2D
attention mask over step-major interleaved KV). On a cache hit the next
speculation is returned instantly; on a miss it falls back (JIT or fast).
Fan-out F_k per position is **static** (`config.fan_out_list`, Theorem 12's
geometric schedule at best), identical for every request and every round.

## Pillar 1 — SpecSched++: two-level dynamic branch allocator

Replace the static schedule with a per-round, per-request, per-position
allocation computed on the draft GPU in two exact topk passes.

**Acceptance prior.** Each request tracks its per-token acceptance rate with
numerator/denominator EMAs over verifier feedback:
`n ← βn + (1−β)k_accepted`, `d ← βd + (1−β)·min(k_accepted+1, K)`,
`ᾱ = n/d`, with warm-up β = 0.3 for the first 3 rounds, 0.85 after.
`[D1]` — the original blueprint's EMA of `k_accepted/K` conflates the
*fraction of the lookahead accepted* with the *per-token* acceptance rate
(E[k/K] ≈ 0.70 when true α = 0.9, K = 6) and systematically skews the
stopping distribution toward early positions; the n/d estimator is consistent.

**Token-level calibration.** The live draft confidences c_{i,j} (probability of
each sampled chain token) are rescaled to the request's historical level:
γ_i = ᾱ_i / mean_j c_{i,j}, α̂_{i,j} = clip(γ_i·c_{i,j}, 0.01, 0.999).

**Stopping distribution.** P_i(k) = (1−α̂_{i,k+1})·∏_{j≤k} α̂_{i,j} for k < K,
P_i(K) = ∏ α̂; telescopes to exactly 1.

**Candidate gains.** g_{i,k}(m) = m-th largest masked renormalized draft
probability at glue position k (optionally 0.5/0.5-blended with an offline
entropy-binned rank-CDF table, isotonically projected so increments are
non-increasing `[D9]`). The token the verifier would have just rejected is
masked at positions k < K — its residual probability is exactly 0 — and
nothing is masked at k = K. Marginal gain of the m-th branch at (i,k):
G[i,k,m] = P_i(k)·g_{i,k}(m), non-increasing in m ⇒ hit curves are concave.

**Level 1 (intra-request).** One `torch.topk` over the flattened
[K+1, F_max] gains selects the request's budget exactly (greedy on concave
separable objectives is optimal; prefix-closedness holds because gains decrease
within each position). Cumsum of sorted gains gives the full hit curve
P_hit,i(b) for every budget b.

**Level 2 (inter-request, batch_global mode).** The batch advances only when
*every* request hits, so maximize Σ_i log(ε + P_hit,i(b_i)) s.t. Σ b_i =
B_draft. log∘concave is concave ⇒ the per-branch log-marginals decrease ⇒ one
global topk over all Δlog values is exactly optimal. Requests with ᾱ below the
breakeven threshold (0.25) are bypassed: budget 0, their next-round draft
tokens filled by n-gram prompt lookup, with **one-hot q-logits** sent to the
verifier so ratio acceptance stays lossless at T > 0 (accept w.p. p(s);
residual = p with s masked; composition is exactly p_target) `[D4]`. NCCL
shapes stay fixed at [B, K+1] throughout — bypassed rows still occupy their
slots.

Cost: two topk launches over tiny tensors plus one small D2H for the
FlashInfer plan (≤ B·(K+2) ints) — tens of µs against ~30 ms draft rounds
`[D8 softened the blueprint's "<8 µs, zero sync" claims]`.

## Pillar 2 — Flash-SSD: mask-free 3-stage split attention

Vanilla Saguaro's draft critical path is dominated by the custom 2D mask
(rebuilt/packed every round, materialized in HBM), per-step FlashInfer
`plan()` calls, and strided step-major KV reads (15/16 of each 16-wide tile
wasted at MQ_LEN=16). By softmax associativity, split each draft-step's
attention over [Prefix | Glue | Branch] into:

- **Stage 1 — ragged prefix (FlashInfer, planned once per round):** all
  branch queries attend densely, unmasked, to their sequence's verified paged
  prefix. The prefix is frozen for the whole K-step rollout, so `plan()` runs
  once per round, not per step. Returns O₁ and base-2 LSE₁. Zero-budget
  sequences have empty query ranges and are skipped natively.
- **Stage 2+3 — fused Triton kernel, no masks:** per branch, the glue buffer
  K_glue[seq, 0:parent_k+1] (staircase enforced by a single register
  comparison `col ≤ parent_k`) and the branch's own contiguous scratchpad
  strip K_scratch[m, 0:t+1] — at most 2K+1 KV vectors, fully coalesced
  because the scratchpad is **branch-major** [M_total, K, H_kv, d] per layer
  `[D9: buffers carry a layer dimension]`. Returns O₂₃, base-2 LSE₂₃.
- **Exact merge:** O = (2^LSE₁·O₁ + 2^LSE₂₃·O₂₃)/(2^LSE₁+2^LSE₂₃), computed
  with LSE_max subtracted. Validated bit-close against monolithic attention on
  A100 (fp32/bf16); FlashInfer's base-2 LSE convention confirmed on-device.

**Almost-zero-prefill commit `[D2]`.** On a cache hit for (k\*, t\*) with
winning branch m\*: device-copy glue[0:k\*+1] onto the paged prefix, promote
K_scratch[m\*, 0:K] to glue[0:K], then run a **1-token glue decode of s_K** —
the last drafted token's KV and the fork logits after it do not exist yet, so
the glue pass shrinks from K+1 tokens to 1 (≈86% at K=6) rather than the
blueprint's claimed 100%; the other K fork-logit rows are replayed from the
round-T speculation cache. Misses run the full glue pass as before.

## Pillar 3 — Tree-of-Trees (beam inside an outcome)

When Level 1/2 assigns W > 1 slots to a single dominant outcome (i, k, t\*),
fork a mini token-tree inside it (shared root t\*, top-W second tokens, rolled
to depth K; forking is a ≤K−1-vector scratchpad copy, after which Stage 2+3
runs unchanged).

- **Mode A (draft-side selection, zero verifier changes):** commit the single
  root-to-leaf path with highest cumulative draft log-prob.
  **Restricted to temperature-0 requests `[D3]`** — best-of-W selection
  changes the proposal distribution away from the q the verifier scores, which
  silently breaks SD's losslessness at T > 0. (At T = 0 greedy verification is
  exact-match and any proposal is lossless.)
- **Mode B (full tree verification):** ship the W-path tree with a
  [K_tree, K_tree] parent mask and verify with tree attention + multi-round
  rejection sampling — lossless at all temperatures; this is the T > 0 path.

## Repository map

| Path | Role |
|---|---|
| `ssd/engine/spec_sched.py` | SpecSched++ allocator, EMAs, n-gram lookup (new) |
| `ssd/engine/flash_ssd_attn.py` | Triton stage-2+3 kernel, LSE merge, scratchpad, Stage-1 wrapper (new) |
| `ssd/engine/draft_runner.py` | allocator integration; Flash-SSD wiring lands here next |
| `ssd/engine/helpers/mask_helpers.py`, `cudagraph_helpers.py` | dynamic-counts mask builders (eager + CUDA-graph paths) |
| `ssd/utils/async_helpers/async_spec_helpers.py` | fork selector takes per-round counts |
| `ssd/config.py`, `bench/bench.py` | `--dynamic-mode {none,intra_seq,batch_global,tree_beam}`, `--f-max`, `--flash-ssd`, `--ngram-fallback` |
| `tests/` | allocator-vs-bruteforce exactness, telescoping, estimator bias, split-vs-full attention, dynamic/static equivalence, FlashInfer LSE base |
| `scripts/a100_bench.sh` | quick / baseline / ablation runbooks |
| `AUDIT_AND_DEVIATIONS.md` | the full audit: what was verified, what was corrected, what must be re-verified on hardware |

`[D7]` corrects the blueprint's file map: the draft-side mask/tree-decode
machinery lives in draft_runner/model_runner/mask_helpers/attention — not in
`speculator_async.py` (target-side sender, minor changes only).

## Implementation & ablation status

Ablation ladder (cumulative): (1) vanilla Saguaro → (2) +Flash-SSD kernel →
(3) +SpecSched++ intra_seq → (4) +batch_global & n-gram → (5) +tree_beam (T=0).

- Rung 3 (intra_seq) is implemented end-to-end and gated by `--dynamic-mode`;
  measured against rung 1 first (they compose independently of the kernel).
- Rung 2's kernel is written and numerically validated on A100; the engine
  call-site rewiring in `draft_runner`/`attention` is the active work item.
- Rungs 4–5 require rung 2's ragged Stage 1 (per-request budgets change row
  counts) and are gated in config until then.
