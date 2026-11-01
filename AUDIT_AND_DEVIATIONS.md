# Flash-SSD & SpecSched++ Blueprint — Verification Audit & Recorded Deviations

Audited against: `2603.03251v3` (Speculative Speculative Decoding / Saguaro, Kumar, Dao, May)
and this repo (`tanishqkumar/ssd` @ `d7eb8fa`). Date: 2026-10-31.

**Verdict: the design is sound overall.** The core dynamic-batching math (two-level
allocator) is correct and exactly optimal given its inputs. Five issues were found —
two correctness bugs (D1, D3), one overstated architectural claim (D2), one infeasible
hardware config (D5), and assorted factual/spec corrections (D4, D6–D9). None is
pathological to the design; all are fixed in this implementation and recorded below.

---

## 1. What was verified CORRECT (no change)

**M1. Stopping-distribution telescoping (blueprint §3.1/§7.1).**
P_i(k) = (1−α̂_{i,k+1})·∏_{j≤k} α̂_{i,j} for k<K, P_i(K)=∏_{j≤K} α̂_{i,j};
Σ_k P_i(k) = 1 identically (telescoping). Toy numbers in §7.1 all re-derived exactly
(0.0100/0.0495/0.7524/0.1881, sum 1.0000). ✓

**M2. Level-1 allocator exactness.** Within a request, marginal gains
G[i,k,m] = P_i(k)·g_{i,k}(m) are non-increasing in m for each k (sorted top-F mass ⇒
concave h). Greedy selection of the B largest marginals is the classic exact solution
for separable concave maximization under a cardinality budget, and a single flattened
`torch.topk` implements greedy exactly (prefix property holds because gains decrease
within each k). Cumsum of sorted gains = exact hit curve P_hit_curve[i,b]. ✓
(§7.2 numerics re-derived: top-5 = 0.7806, uniform = 0.5026. ✓)

**M3. Level-2 allocator exactness.** log of a concave increasing function is concave ⇒
Δlog[i,b] strictly decreasing in b ⇒ a single topk over all Δlog values = greedy =
globally optimal for max Σ_i log(P_hit,i(b_i)) s.t. Σ b_i = B_draft. The log-utility
is the right objective because batch advance requires ALL requests to hit
(P(batch hit) = ∏ P_hit,i, and log turns the product into a sum). §7.3 numerics ✓.

**M4. LSE split-attention merge (§4.2/§7.4).** The base-2 LSE recombination
O = (2^{LSE1}·O1 + 2^{LSE23}·O23)/(2^{LSE1}+2^{LSE23}), stabilized by subtracting
LSE_max, is the exact softmax-associativity identity. Bit-for-bit equivalence modulo
float rounding. The 1.44269504 = log2(e) scale in the Triton kernel is correct, and
FlashInfer's `return_lse=True` does return base-2 LSE (must still be unit-tested on
the box; see D8). ✓

**M5. Rejected-token masking in the candidate selector (§3.2 / edge case 1).**
Given a rejection of s_{k+1} at step k<K, the residual r(v) ∝ max(p_t(v)−p_d(v),0)
has r(s_{k+1}) = 0 exactly (rejection implies p_t < p_d there). Masking it from
bonus candidates at k<K, and NOT masking at k=K, is correct. The repo already does
exactly this (`async_spec_helpers.get_forked_recovery_tokens_from_logits` scatters
−inf at returned tokens for the first K positions only). ✓

**M6. Paper math independently re-derived.** Theorem 7 speedup model, Theorem 18
Lagrangian conditions, and Theorem 12's geometric schedule
F_k = F_0·a_p^{k/(1+r)}, F_K = F_0·a_p^{K/(1+r)}·(1−a_p)^{−1/(1+r)} all check out.
The blueprint's criticism of Theorem 12 (stationary scalar a_p, power-law r, uniform
across tokens/positions/requests) is an accurate reading of Def. 11 + Thm. 12. ✓

**M7. Repo claims verified in code.** Step-major interleaved KV writes
(`draft_runner._compute_step_positions_and_slot_maps`: position stride = MQ_LEN per
step ⇒ branch-major reads are strided gathers; 15/16 = 93.75% wasted for MQ_LEN=16);
per-step `FlashInfer.plan()` with a freshly materialized custom mask
(`model_runner.eager_tree_decode_plan` + `mask_helpers.get_custom_mask`, with
`.item()` syncs); rigid NCCL shapes (fused response B + B·K int64, logits [B,K,V],
speculations [B,K+1]) so dropping a request mid-batch would break the protocol;
fan-out today is static (`config.fan_out_list`, same MQ_LEN for every request, and
`sum(fan_out_list_miss) == sum(fan_out_list)` is asserted). ✓

---

## 2. DEVIATIONS from the blueprint (bugs fixed / claims corrected)

### D1 (math bug, fixed): EMA conflates "fraction of K accepted" with per-token acceptance rate
Blueprint §3.1 updates ᾱ_i ← β·ᾱ_i + (1−β)·(k_accepted/K) and then uses ᾱ_i as a
*token-level* acceptance prior via γ_i = ᾱ_i / mean_j(c_{i,j}). These are different
quantities: with true per-token acceptance α and lookahead K, E[k_accepted]/K =
(α(1−α^K)/(1−α))/K, e.g. α=0.9, K=6 ⇒ E[k/K] ≈ 0.70 ≠ 0.9. Meanwhile mean(c) tracks
the *per-token* scale (≈0.9 for a calibrated draft), so γ systematically deflates
α̂ and skews P_i(k) toward early stopping.
**Fix implemented:** estimate the per-token rate directly. Each round, k accepted out
of min(k+1, K) attempted Bernoulli trials (k acceptances + 1 rejection unless all K
accepted). Maintain numerator/denominator EMAs:
  n_i ← β·n_i + (1−β)·k,  d_i ← β·d_i + (1−β)·min(k+1, K),  ᾱ_i = n_i/d_i.
This is a consistent estimator of the per-token acceptance rate and lives on the same
scale as c_{i,j}, so γ_i = ᾱ_i / mean_j(c_{i,j}) is now a like-for-like calibration.
(Warm-up β schedule 0.3→0.85 kept as specified.)

### D2 (overstated claim, corrected): Zero-Prefill Commit does not "100% eliminate" the glue pass
Blueprint §4.1: on a cache hit, copy K_glue[i, 0:k*+1] → paged prefix and
K_scratch[m*, 0:K] → K_glue[i, 0:K], "eliminating the Glue & Recurrence prefill
forward pass entirely." Two things are still missing after those copies:
1. **KV of the last drafted token s_K.** The winning branch's scratchpad holds KV for
   its *inputs* [t*, s_1, …, s_{K−1}] (K vectors). Glue slot K (the KV of s_K, needed
   by next-round branches with parent_k = K) was never computed — s_K was sampled but
   never fed back.
2. **Fork logits after s_K.** The K+1 candidate-fork distributions for round T+1 are
   the logits after each glue token. Logits after [t*, s_1, …, s_{K−1}] can be
   replayed from the round-T speculation cache (`tree_cache_logits` for the winning
   branch), but the logits after s_K require one forward position.
**Fix implemented:** on a cache hit the glue pass shrinks from a (K+1)-token
multi-query decode to a **1-token decode** (feed s_K, produce its KV + its logits),
with the other K fork-logit rows replayed from the cached branch logits. That is a
~(K+1)→1 reduction (≈86% at K=6), not 100%. All downstream claims adjusted. On a
cache miss the full glue pass runs as before. (EAGLE mode additionally needs prenorm
replay; out of scope for v1 — Flash-SSD path asserts non-EAGLE for now, see D7.)

### D3 (correctness bug, fixed): Tree-of-Trees Mode A is not lossless at T > 0
Blueprint §5 Mode A rolls out W > 1 sub-branches inside an outcome and commits the
single path with highest cumulative draft log-prob. At temperature 0 this is safe
(greedy verification = exact argmax match; any proposal is lossless). At T > 0 it is
NOT: SD's acceptance rule min(1, p/q) is only exact when the proposed chain is
actually sampled from q. "Best-of-W by log-prob" is a different proposal distribution
(selection bias toward high-q paths), and the verifier can't compute it ⇒ output
distribution ≠ p_target ⇒ losslessness broken.
**Fix implemented:** Mode A's beam selection is gated to greedy requests
(temperature == 0). For T > 0 requests the allocator falls back to one sampled chain
per outcome (vanilla), until Mode B (true tree verification with multi-round
rejection sampling, which IS lossless) is implemented.

### D4 (spec gap, fixed): n-gram fallback needs an explicit q for lossless T > 0 verification
Blueprint §3.4 populates bypassed requests' K draft tokens by n-gram lookup but never
says what q-logits accompany them. The verifier applies ratio acceptance using
logits_q; garbage q breaks exactness. A deterministic proposal IS lossless under the
standard rule if declared as q = one-hot(s): accept with min(1, p(s)/1) = p(s);
residual max(p − 1[s], 0) renormalized = p with s removed — total law is exactly p.
**Fix implemented:** n-gram-filled rows send one-hot q-logits (large logit at the
n-gram token), reusing the existing ratio-verify path unchanged. (At T=0 the greedy
path ignores q anyway.) Equivalently these rows could be flagged cache_miss and take
the greedy path, but one-hot q keeps hit/miss semantics untouched.

### D5 (hardware config error, fixed): Llama-3.1-70B is not runnable on 4×A100-80GB in async mode
Blueprint §2 lists "Llama-3.1-70B (70 GB/GPU in BF16 on 80GB A100)" under TP=2.
70B in BF16 is ~140 GB of weights ⇒ 70 GB/GPU at TP=2, which exceeds the KV/activation
headroom (repo defaults gpu_memory_utilization 0.7–0.9 ⇒ 56–72 GB budget; weights
alone blow it or leave no KV). TP=3 is impossible (8 KV heads, 8 mod 3 ≠ 0); TP=4
+ 1 async draft needs 5 GPUs — not available on a 4-GPU node (this is exactly why the
paper used 5×H100). **Primary eval config is therefore Qwen3-32B (TP=2, ~32 GB/GPU)
+ Qwen3-0.6B draft — which also matches the paper's Appendix F setup.** Optional
secondary: Llama-3.1-8B TP=1 + Llama-3.2-1B draft (frees a GPU for DP=2 draft).
Llama-70B runs only in sync-SD/AR mode (TP=4, no draft GPU) for reference numbers.

**D5 addendum (2026-11-01, measured):** the actual school box (`ee339-ttalati`)
has 4× A100-SXM4-**40GB**, not 80GB (plus 48 vCPU, 334 GB RAM, ~84 GB free disk,
no CUDA toolkit — driver only). That rules out Qwen3-32B TP=2 as well
(~33 GB/GPU of weights leaves no KV room on 40 GB). **Primary eval downsizes to
Qwen3-14B (TP=2, ~14 GB/GPU) + Qwen3-0.6B draft** — same Qwen3 family and
8-KV-head GQA layout as the paper's 32B, so the algorithmic story carries; the
absolute tok/s ceiling is higher and T_p (draft/verify ratio) larger, which if
anything makes SSD's job harder and the comparison more conservative. Disk also
rules out hosting the 32B checkpoint (66 GB > 84 GB free alongside envs).

### D6 (factual corrections to blueprint, no code impact)
- Repo `--gpus` default is **1**, not 5 (`bench/bench.py`). "5" is the paper's H100
  experimental setup (TP=4 + 1 draft). The A100 fix (`--gpus 3` ⇒ TP=2 + 1 draft,
  `draft_rank = num_gpus − 1`) is confirmed correct against `llm_engine.py`.
- Masks: the eager path builds them with torch (partly on GPU); the CUDAGraph
  fast path does pack all K masks per round with NumPy on CPU
  (`cudagraph_helpers.py`), so the blueprint's "NumPy packing" was right for
  that path. The real costs either way: per-step plan/replan, mask
  materialization into HBM, and host-side packing/syncs.
- There is no "Python heapq on CPU" in the repo — the heap referred to the earlier
  SpecSched draft design, not shipped code. Static fan-out lists are the actual
  baseline being replaced.

### D7 (file-map correction): the draft-side changes land in draft_runner/model_runner/attention, not speculator_async
Blueprint §6 routes "replace Figure-8 mask packing + interleaved KV writes" into
`ssd/engine/speculator_async.py` — but that file is the *target-side* request sender.
The mask packing, tree decode, per-step plan, and KV writes live in
`ssd/engine/draft_runner.py`, `ssd/engine/model_runner.py`,
`ssd/engine/helpers/mask_helpers.py`, and `ssd/layers/attention.py`.
**Actual modification map:**
- `ssd/engine/spec_sched.py` (NEW): SpecSched++ allocator (with D1/D3/D4 fixes).
- `ssd/engine/flash_ssd_attn.py` (NEW): branch-major scratchpad + 3-stage split
  attention (Stage 1 FlashInfer ragged prefix w/ LSE; Stage 2+3 fused Triton kernel;
  exact base-2 LSE merge) + zero-(ish)-prefill commit per D2.
- `ssd/engine/draft_runner.py` (MOD): swap `_decode_tree`/glue path to Flash-SSD,
  consume dynamic allocations.
- `ssd/engine/model_runner.py` (MOD): retire per-step replan for the Flash-SSD path
  (Stage 1 plans once per round — prefix KV is frozen during the K-step rollout).
- `ssd/layers/attention.py` (MOD): route draft tree-decode through FlashSSDAttention.
- `ssd/engine/speculator_async.py` (MOD, minor): budget/allocation metadata in the
  handshake; n-gram-bypass population.
- `bench/bench.py` (MOD): `--dynamic-mode {none,intra_seq,batch_global,tree_beam}`,
  `--flash-ssd-kernel`, `--ngram-fallback`, per-round telemetry (P_hit, batch hit
  rate, draft step time t_step, tok/s).

### D8 (verify-at-runtime list — cannot be confirmed without an A100 box)
- FlashInfer LSE base: expected base-2; if Stage 1 ever falls back to
  sgl_kernel flash_attn (`softmax_lse`, base-e), scale by log2(e). Unit test asserts
  split-vs-full bitwise closeness (atol ≤ 1e-2 bf16 / 1e-5 fp32).
- FlashInfer skips zero-length qo intervals (B_i* = 0 bypass): covered by unit test.
- `sgl_kernel` wheel must have sm_80 support with `SSD_CUDA_ARCH=8.0`; else swap the
  prefill/verify calls to `flash-attn` (FA2) — interface-compatible here.
- CUDAGraph + per-round replan with varying qo_indptr *contents* (fixed shapes):
  FlashInfer supports fixed-size indptr buffers under CUDA graphs; integration test
  required, fallback = eager Stage 1 (one launch per round, cheap).
- "< 8 µs" allocator and "zero CPU-GPU sync": the two topk's are tiny but realistic
  end-to-end cost is tens of µs, and FlashInfer `plan()` requires host-visible indptr
  ⇒ one small D2H (≤ B·(K+2) ints) per round. Both immaterial vs ~1.5 ms draft steps;
  claims softened accordingly.

### D9 (spec clarifications folded into implementation)
- Glue/scratch buffers are per layer: K/V shape [L, B, K+1, H_kv, d] and
  [L, B_draft, K, H_kv, d] (blueprint omitted the layer dim). For Qwen3-0.6B
  (28 layers, 8 KV heads... actual: H_kv=8, d=128) at B_draft=256: ≈ 2·28·256·6·8·128·2B
  ≈ 352 MB — fine on the draft A100.
- H_CDF_TABLE must be isotonically projected at calibration time (non-increasing
  marginal increments in F) so the 0.5/0.5 blended h_{i,k}(F) is guaranteed concave —
  otherwise Level-1 greedy loses its exactness guarantee. h(0) = 0 enforced; ε = 1e−4
  in logs (blueprint already had ε).
- Allocation unit cost is uniform (every branch occupies one scratch slot and one
  query row for all K steps) — this is what makes the unit-cost knapsack/topk exact.

---

### D10 — Byte-identity at T=0 is tie-conditional, not an invariant (2026-11-01)

The perf gate's byte-compare (flash text == vanilla text, greedy) FAILED for
the first time when the Triton Stage-1 kernel replaced FlashInfer — one of 10
generations diverged at char 690/721, both continuations coherent. Forensics:

- **Margin probe**: the target's top-2 logits at the divergence point are
  EXACTLY equal (42.7500 == 42.7500 bf16; margin 0.000000) — a literal fp tie.
- **AR control**: pure AR greedy differs from VANILLA itself in 3/10
  generations (4/10 vs flash) on this workload — the paper's own system never
  byte-matched true greedy either.
- **Determinism**: flash and flash+intra (same draft numerics) are
  byte-identical to each other; reruns reproduce exactly.

Mechanism: at T=0 verification is exact argmax-compare (ssd/utils/verify.py),
so the committed text is the target's greedy path — but the target's logits
carry last-bit noise that depends on the acceptance trajectory (verify-batch
KV-length profile → attention scheduling), and at an exact tie the argmax can
break either way. Any change to draft numerics (here: a faster Stage-1 kernel
with different rounding) shifts trajectories and can surface a tie.

Amended criterion: at T=0 a config is LOSSLESS iff its outputs are
(a) deterministic across reruns, and (b) byte-identical to the reference
except at positions where the target's top-2 logit margin is 0 (verified fp
tie). The gate still byte-compares (strictest-first); a FAIL is adjudicated
with the margin probe before any revert. Rows in perf_history.csv marked FAIL
with a ledger PASS-TIES note went through this adjudication.

### D11 — Tree-of-Trees Mode B wiring: lossless tree verification (2026-11-01)

Mode B (`--dynamic-mode tree_reject`, flag-gated and OFF by default — every
other mode runs byte-identical code) ships the beam paths Mode A built to the
VERIFIER instead of committing one draft-side, which removes D3's greedy gate:
the whole scheme is lossless at every temperature.

Tree shape (reuses Mode A machinery end to end): converted outcomes' slots
ranks >= 2 fork from candidate 0 at chain position 0 with deterministically
ranked step-0 tokens, then continue by normal temperature sampling. Populate
keeps ALL paths under the shared cache key with a rank column (no winner
keep); a hit returns up to W paths (rank-ordered topk over key matches).

Target forward: one window [r | spine(K) | W-1 paths (K each)], RoPE
positions repeat across paths (token t of every path at n+1+t). Attention =
two passes merged by natural-log LSE (exactly the Flash-SSD stage-merge
algebra): pass A = paged trunk, causal=False, `flash_attn_with_kvcache(...,
return_softmax_lse=True)` (lse layout [Hq, total_q], convention pinned
against a dense reference); pass B = in-window torch attention under a static
[Lw, Lw] tree mask. Fully CUDA-graph captured per batch bucket.

Verification is a three-stage composition, each stage exactly law-preserving:
1. Spine: stock verify() (ratio on q-sampled tokens / greedy argmax).
2. If the spine dies AT THE FORK (accept_until == 0): verify() now returns
   the exact residual it would sample recovery from; the W-1 fork tokens run
   one-hot multi-round rejection against it (ssd/utils/tree_verify.py — the
   D4 one-hot rule generalized; candidates are deterministic so the one-hot
   proposal is the correct q). Accept prob telescopes to sum of residual
   masses; a chosen path's emitted token is distributed exactly as the
   residual, and total rejection samples the masked residual.
3. A chosen path's continuation is stock verify() on the shifted window
   (its tokens ARE q-sampled; its own q logits ship with it).
Monte-Carlo checks: multi_candidate_accept alone AND the wired composition
(spine ratio -> one-hot rounds -> masked recovery) emit ~ p within TV 1.5%
at T=1; exact argmax at T=0 (tests/test_tree_verify.py). Pad path slots are
copies of path 0's fork token: once path 0 is rejected its residual mass is
zero, so a pad can never be chosen — padding is law-invisible.

Two state-consistency hazards found and fixed in the wiring:
- TARGET KV: beam-path KV lands in scratch slots past the spine; on a fork
  win the accepted tokens' KV is copied into the canonical spine slots
  (`compact_kv`, runs on every TP rank; src/dst disjoint by construction).
- DRAFT trunk KV: committed beam tokens never passed through a glue row, so
  the draft's paged trunk holds the rejected spine's KV at those positions —
  permanently, since glue rows only write at the tip. The next spec request
  ships the committed tokens (fixup segment + meta flag); the draft re-ingests
  them in one eager [B, K] forward (pad slots -1 so store_kvcache skips them;
  diag alignment cache_seqlens = nt-1-m+K so real tokens see exactly their
  prefixes), after the response send so the target's verify overlaps it. The
  same request forces a cache miss (k = -9, masked in update_acceptance): the
  draft's new tree was rooted on the spine, so its entries are mis-conditioned
  for the committed path. (Even a key collision would stay lossless — a
  mis-conditioned chain is just a bad proposal whose q is still its true
  sampling law — but the forced miss keeps metrics honest.)

Cost model: the verify window grows K+1 -> 1+W*K tokens (5 -> 13 at K=4,
W=3); the 14B TP=2 verify is weights-streaming dominated at these sizes, so
the forward cost is near-flat — measured numbers go in OPTIMIZATIONS.md.

## 3. A100 benchmarking notes (vs the paper's H100 numbers)
- Paper baselines (H100): Llama-70B TP=4 AR 54.7 tok/s, SD ~162, SSD ~256;
  Qwen3-32B AR 88.8, SD ~137, SSD ~204. These are NOT comparable to 4×A100
  absolute numbers (different TP degree, HBM bandwidth 3.35 vs ~2.0 TB/s, no FA3).
- Protocol: re-measure ALL baselines (AR, sync-SD, vanilla Saguaro SSD) on the same
  4×A100 box with `SSD_CUDA_ARCH=8.0`, Qwen3-32B TP=2 + Qwen3-0.6B draft, greedy +
  T∈{0.3,0.7,1.0}, B∈{1,2,4,8,16}, 128 prompts × 4 datasets (GSM8K, HumanEval,
  Alpaca, UltraFeedback), 512 decode tokens; report tok/s, cache hit rate, E_hit,
  draft step time (SSD_PROFILE_DRAFT=1), and speedup RATIOS vs same-hardware baselines.
- Expectation to sanity-check: SSD/AR ratio should be in the same ballpark as the
  paper's Qwen ratios (~2.3×); absolute tok/s will be lower. A slower verifier
  (TP=2 A100 vs TP=4 H100) *lowers* T_p (draft time relative to verify), which per
  Theorem 7 slightly favors SSD — don't be surprised if ratios look a bit better.
- Ablation ladder (as blueprint §8): vanilla → +Flash-SSD kernel →
  +SpecSched++ intra-seq → +batch-global+n-gram → +tree modes (A per D3 /
  B per D11, reported win or loss).
- BASELINE RULE (user-set, 2026-11-01): every headline/showcase table carries
  BOTH static baselines — (a) constant-F, the authors' released-code default,
  and (b) the best Thm-12 geometric list at the same budget, the paper's
  theoretical static optimum. Measured so far (K=6, T=0, B=8, 32k): geometric
  never beats constant (flash 669.6-675.6 vs 681.1; vanilla flat at 553.4-.6),
  so reporting both shows we beat the theory-optimal static AND that the
  theory-optimal static underperforms the shipped default (power-law hit-curve
  assumption, Def 11, doesn't hold). Replicate the geometric rows at the final
  grid's headline cells (K=4; T=0.7; 131k instrument) before printing.
