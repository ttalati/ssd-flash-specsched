"""Flash-SSD: mask-free 3-stage split attention + branch-major KV scratchpad.

Replaces the custom-2D-mask tree-decode path (Figure 8 of the Saguaro paper)
for the async draft model. Attention over [Prefix | Glue | Branch] is split by
softmax associativity into:

  Stage 1  (ragged):   dense, unmasked attention of all branch queries against
                       their sequence's verified prefix (paged KV). Shapes are
                       ragged across requests only; within a round the prefix is
                       frozen, so FlashInfer is planned ONCE per round, not per
                       step. Returns O_1 and base-2 LSE_1.
  Stage 2+3 (uniform): a fused Triton kernel over the glue buffer (staircase
                       enforced by the one-register rule col <= parent_k — no
                       materialized mask) and the branch-major scratchpad (each
                       branch reads only its own contiguous slots 0..t). Returns
                       O_23 and base-2 LSE_23.
  Merge   (exact):     O = (2^LSE1 * O1 + 2^LSE23 * O23) / (2^LSE1 + 2^LSE23),
                       computed with the max subtracted — bit-exact softmax
                       recombination (AUDIT M4).

DEVIATION D2 (vs the blueprint): the cache-hit commit is *almost* zero-prefill.
The winning branch's scratchpad holds KV for its inputs [t*, s_1 .. s_{K-1}]
(K vectors) — the KV of the last drafted token s_K and the fork logits after
s_K do not exist yet. So on a hit the glue pass shrinks from a (K+1)-token
multi-query decode to a 1-token decode of s_K (plus replaying the K cached
fork-logit rows); it is not eliminated 100%.

All LSEs in this module are base-2. FlashInfer returns base-2 LSE; if Stage 1
is ever served by sgl-kernel flash-attn (base-e `softmax_lse`), scale by
log2(e) before merging. Unit tests in tests/test_flash_ssd_attn.py assert
split==full equivalence; run them on the GPU box before benchmarking (D8).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

try:  # GPU-only deps; keep importable on CPU boxes for the torch references.
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False

LOG2E = 1.4426950408889634


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


# --------------------------------------------------------------------------- #
# Stage 2+3 fused Triton kernel                                               #
# --------------------------------------------------------------------------- #

if _HAS_TRITON:

    @triton.jit
    def _stage23_kernel(
        Q, KG, VG, KS, VS, O, LSE,
        PARENT_K, SEQ_SLOT,
        O1, LSE1,              # Stage-1 outputs; used when FUSE_MERGE
        stride_qm, stride_qh,
        stride_kgb, stride_kgt, stride_kgh,
        stride_ksm, stride_kst, stride_ksh,
        stride_om, stride_oh,
        stride_lm,
        stride_o1m, stride_o1h,
        stride_l1m,
        t_cur,
        sm_scale_log2e,
        G: tl.constexpr,       # GQA group size = H_q // H_kv
        D: tl.constexpr,       # head dim
        KP1: tl.constexpr,     # glue slots (K+1)
        GLUE_P2: tl.constexpr,
        SCR_P2: tl.constexpr,
        FUSE_MERGE: tl.constexpr,  # ledger item 15: emit the final merged O
    ):
        m = tl.program_id(0)   # branch
        h = tl.program_id(1)   # query head
        hk = h // G
        pk = tl.load(PARENT_K + m)
        sid = tl.load(SEQ_SLOT + m)
        dvec = tl.arange(0, D)

        q = tl.load(Q + m * stride_qm + h * stride_qh + dvec).to(tl.float32)

        # ---- issue ALL loads up front (ncu: 57.7 warp cycles/instr stalled on
        # serialized load->reduce->load chains; four independent streams in
        # flight hide the ~200-cycle L2 latency) -------------------------------
        gi = tl.arange(0, GLUE_P2)
        gmask = (gi < KP1) & (gi <= pk)
        si = tl.arange(0, SCR_P2)
        smask = si <= t_cur
        g_off = sid * stride_kgb + gi[:, None] * stride_kgt + hk * stride_kgh + dvec[None, :]
        s_off = m * stride_ksm + si[:, None] * stride_kst + hk * stride_ksh + dvec[None, :]
        kg = tl.load(KG + g_off, mask=gmask[:, None], other=0.0)
        ks = tl.load(KS + s_off, mask=smask[:, None], other=0.0)
        vg = tl.load(VG + g_off, mask=gmask[:, None], other=0.0)
        vs = tl.load(VS + s_off, mask=smask[:, None], other=0.0)

        # ---- Stage 2: glue staircase, mask is a single register comparison ----
        sg = tl.sum(kg.to(tl.float32) * q[None, :], axis=1) * sm_scale_log2e
        sg = tl.where(gmask, sg, float("-inf"))

        # ---- Stage 3: own-branch history, contiguous, no mask at all ----------
        ss = tl.sum(ks.to(tl.float32) * q[None, :], axis=1) * sm_scale_log2e
        ss = tl.where(smask, ss, float("-inf"))

        # ---- base-2 softmax over the union -----------------------------------
        mx = tl.maximum(tl.max(sg, axis=0), tl.max(ss, axis=0))
        pg = tl.where(gmask, tl.math.exp2(sg - mx), 0.0)
        ps = tl.where(smask, tl.math.exp2(ss - mx), 0.0)
        denom = tl.sum(pg, axis=0) + tl.sum(ps, axis=0)
        acc = (tl.sum(pg[:, None] * vg.to(tl.float32), axis=0)
               + tl.sum(ps[:, None] * vs.to(tl.float32), axis=0))

        if FUSE_MERGE:
            # exact base-2 LSE merge with Stage 1, in registers (no O23/LSE23
            # round-trip through HBM — AUDIT M4 math, ledger item 15)
            o23 = acc / denom
            lse23 = mx + tl.math.log2(denom)
            o1 = tl.load(O1 + m * stride_o1m + h * stride_o1h + dvec).to(tl.float32)
            l1 = tl.load(LSE1 + m * stride_l1m + h).to(tl.float32)
            m_tot = tl.maximum(l1, lse23)
            w1 = tl.math.exp2(l1 - m_tot)
            w23 = tl.math.exp2(lse23 - m_tot)
            merged = (w1 * o1 + w23 * o23) / (w1 + w23)
            tl.store(O + m * stride_om + h * stride_oh + dvec,
                     merged.to(O.dtype.element_ty))
        else:
            tl.store(O + m * stride_om + h * stride_oh + dvec, acc / denom)
            tl.store(LSE + m * stride_lm + h, mx + tl.math.log2(denom))


@torch.inference_mode()
def stage23_attention(
    q: torch.Tensor,          # [M, H_q, D]
    k_glue: torch.Tensor,     # [B, K+1, H_kv, D] (this layer's slice)
    v_glue: torch.Tensor,     # [B, K+1, H_kv, D]
    k_scratch: torch.Tensor,  # [M, K, H_kv, D]
    v_scratch: torch.Tensor,  # [M, K, H_kv, D]
    parent_k: torch.Tensor,   # [M] int32, glue visibility = cols 0..parent_k
    seq_slot: torch.Tensor,   # [M] int32, batch row of each branch
    t_cur: int,               # current draft step; scratch slots 0..t_cur valid
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Stage 2+3. Returns (O_23 [M, H_q, D] fp32, LSE_23 [M, H_q] fp32, base-2)."""
    assert _HAS_TRITON and q.is_cuda, "stage23_attention requires triton + CUDA"
    M, Hq, D = q.shape
    B, KP1, Hkv, _ = k_glue.shape
    G = Hq // Hkv
    o = torch.empty(M, Hq, D, dtype=torch.float32, device=q.device)
    lse = torch.empty(M, Hq, dtype=torch.float32, device=q.device)
    _stage23_kernel[(M, Hq)](
        q, k_glue, v_glue, k_scratch, v_scratch, o, lse,
        parent_k, seq_slot,
        o, lse,  # unused placeholders (FUSE_MERGE=False)
        q.stride(0), q.stride(1),
        k_glue.stride(0), k_glue.stride(1), k_glue.stride(2),
        k_scratch.stride(0), k_scratch.stride(1), k_scratch.stride(2),
        o.stride(0), o.stride(1),
        lse.stride(0),
        o.stride(0), o.stride(1),
        lse.stride(0),
        t_cur,
        sm_scale * LOG2E,
        G=G, D=D, KP1=KP1,
        GLUE_P2=_next_pow2(KP1), SCR_P2=_next_pow2(max(t_cur + 1, 1)),
        FUSE_MERGE=False,
    )
    return o, lse


if _HAS_TRITON:

    @triton.jit
    def _stage23_kernel_v2(
        Q, KG, VG, KS, VS, O,
        PARENT_K, SEQ_SLOT,
        O1, LSE1,
        stride_qm, stride_qh,
        stride_kgb, stride_kgt, stride_kgh,
        stride_ksm, stride_kst, stride_ksh,
        stride_om, stride_oh,
        stride_o1m, stride_o1h,
        stride_l1m,
        t_cur,
        sm_scale_log2e,
        HQ: tl.constexpr,      # query heads (all processed by ONE program)
        HKV: tl.constexpr,     # kv heads; G = HQ // HKV
        D: tl.constexpr,
        KP1: tl.constexpr,
        GLUE_P2: tl.constexpr,
        SCR_P2: tl.constexpr,
    ):
        """One program per BRANCH (ledger 16 + roofline fix): KV rows load once
        and serve the whole GQA group; 168 blocks instead of 2688. Merge with
        Stage 1 fused (always), output in O's dtype."""
        m = tl.program_id(0)
        pk = tl.load(PARENT_K + m)
        sid = tl.load(SEQ_SLOT + m)
        dvec = tl.arange(0, D)
        G: tl.constexpr = HQ // HKV

        gi = tl.arange(0, GLUE_P2)
        gmask = (gi < KP1) & (gi <= pk)
        si = tl.arange(0, SCR_P2)
        smask = si <= t_cur

        for hk in tl.static_range(HKV):
            kg = tl.load(
                KG + sid * stride_kgb + gi[:, None] * stride_kgt
                + hk * stride_kgh + dvec[None, :],
                mask=gmask[:, None], other=0.0).to(tl.float32)
            vg = tl.load(
                VG + sid * stride_kgb + gi[:, None] * stride_kgt
                + hk * stride_kgh + dvec[None, :],
                mask=gmask[:, None], other=0.0).to(tl.float32)
            ks = tl.load(
                KS + m * stride_ksm + si[:, None] * stride_kst
                + hk * stride_ksh + dvec[None, :],
                mask=smask[:, None], other=0.0).to(tl.float32)
            vs = tl.load(
                VS + m * stride_ksm + si[:, None] * stride_kst
                + hk * stride_ksh + dvec[None, :],
                mask=smask[:, None], other=0.0).to(tl.float32)

            for g in tl.static_range(G):
                h = hk * G + g
                q = tl.load(Q + m * stride_qm + h * stride_qh + dvec).to(tl.float32)
                sg = tl.sum(kg * q[None, :], axis=1) * sm_scale_log2e
                sg = tl.where(gmask, sg, float("-inf"))
                ss = tl.sum(ks * q[None, :], axis=1) * sm_scale_log2e
                ss = tl.where(smask, ss, float("-inf"))
                mx = tl.maximum(tl.max(sg, axis=0), tl.max(ss, axis=0))
                pg = tl.where(gmask, tl.math.exp2(sg - mx), 0.0)
                ps = tl.where(smask, tl.math.exp2(ss - mx), 0.0)
                denom = tl.sum(pg, axis=0) + tl.sum(ps, axis=0)
                acc = (tl.sum(pg[:, None] * vg, axis=0)
                       + tl.sum(ps[:, None] * vs, axis=0))
                o23 = acc / denom
                lse23 = mx + tl.math.log2(denom)
                o1 = tl.load(O1 + m * stride_o1m + h * stride_o1h + dvec).to(tl.float32)
                l1 = tl.load(LSE1 + m * stride_l1m + h).to(tl.float32)
                m_tot = tl.maximum(l1, lse23)
                w1 = tl.math.exp2(l1 - m_tot)
                w23 = tl.math.exp2(lse23 - m_tot)
                merged = (w1 * o1 + w23 * o23) / (w1 + w23)
                tl.store(O + m * stride_om + h * stride_oh + dvec,
                         merged.to(O.dtype.element_ty))


@torch.inference_mode()
def stage23_merged_attention(
    q: torch.Tensor,          # [M, H_q, D]
    k_glue: torch.Tensor, v_glue: torch.Tensor,
    k_scratch: torch.Tensor, v_scratch: torch.Tensor,
    parent_k: torch.Tensor, seq_slot: torch.Tensor,
    t_cur: int, sm_scale: float,
    o1: torch.Tensor,         # [M, H_q, D] Stage-1 output (any float dtype)
    lse1: torch.Tensor,       # [M, H_q] Stage-1 base-2 LSE
) -> torch.Tensor:
    """Stage 2+3 with the exact LSE merge fused into the epilogue (ledger 15).

    Returns the FINAL attention output [M, H_q, D] in q.dtype — O23/LSE23 never
    touch HBM and no separate merge pass runs.
    """
    assert _HAS_TRITON and q.is_cuda
    M, Hq, D = q.shape
    _, KP1, Hkv, _ = k_glue.shape
    o = torch.empty(M, Hq, D, dtype=q.dtype, device=q.device)
    lse_dummy = torch.empty(1, 1, dtype=torch.float32, device=q.device)
    # v1 grid + fused merge. The per-branch v2 grid measured WORSE (98 vs 67us
    # GPU-true): 168 blocks x 4 warps leaves ~6 resident warps/SM and
    # serializes 16 head computations per block — occupancy loss beat the KV
    # reuse win (the 6.4MB working set is L2-resident anyway, so the kernel is
    # latency-bound, not bandwidth-bound). v2 kept above for reference; next
    # redesign goes through ncu counters, not theory. (perf_history: v1-fused
    # 67us; v2 98us.)
    _stage23_kernel[(M, Hq)](
        q, k_glue, v_glue, k_scratch, v_scratch, o, lse_dummy,
        parent_k, seq_slot,
        o1, lse1,
        q.stride(0), q.stride(1),
        k_glue.stride(0), k_glue.stride(1), k_glue.stride(2),
        k_scratch.stride(0), k_scratch.stride(1), k_scratch.stride(2),
        o.stride(0), o.stride(1),
        lse_dummy.stride(0),
        o1.stride(0), o1.stride(1),
        lse1.stride(0),
        t_cur,
        sm_scale * LOG2E,
        G=Hq // Hkv, D=D, KP1=KP1,
        GLUE_P2=_next_pow2(KP1), SCR_P2=_next_pow2(max(t_cur + 1, 1)),
        FUSE_MERGE=True,
        # Measured sweep (perf_history 'kernel-num-warps-1'): 1 warp = 9.2us,
        # 4 warps = 67us. The tile is ~13x128; one warp owns it with shuffle
        # reductions and no cross-warp barriers, and 4x more blocks fit per SM.
        num_warps=1,
    )
    return o


# --------------------------------------------------------------------------- #
# Exact LSE merge                                                             #
# --------------------------------------------------------------------------- #

@torch.inference_mode()
def merge_lse(
    o1: torch.Tensor, lse1: torch.Tensor,
    o23: torch.Tensor, lse23: torch.Tensor,
) -> torch.Tensor:
    """Exact softmax recombination of two attention partitions (base-2 LSEs).

    o*: [M, H, D]; lse*: [M, H]. An empty partition is lse = -inf and merges to
    a weight of exactly 0. Returns [M, H, D] in o23's dtype-promoted fp32.
    """
    lse_max = torch.maximum(lse1, lse23)
    # guard the all-empty (both -inf) case; weights become 0/0 otherwise
    lse_max = torch.where(torch.isinf(lse_max) & (lse_max < 0),
                          torch.zeros_like(lse_max), lse_max)
    w1 = torch.exp2((lse1 - lse_max).clamp_min(-126.0)).unsqueeze(-1)
    w23 = torch.exp2((lse23 - lse_max).clamp_min(-126.0)).unsqueeze(-1)
    w1 = torch.where(torch.isfinite(lse1).unsqueeze(-1), w1, torch.zeros_like(w1))
    w23 = torch.where(torch.isfinite(lse23).unsqueeze(-1), w23, torch.zeros_like(w23))
    return (w1 * o1.float() + w23 * o23.float()) / (w1 + w23)


# --------------------------------------------------------------------------- #
# Torch references (CPU-runnable) for unit tests                              #
# --------------------------------------------------------------------------- #

@torch.inference_mode()
def ref_attention_with_lse(
    q: torch.Tensor,      # [H_q, D]
    k: torch.Tensor,      # [N, H_kv, D]
    v: torch.Tensor,      # [N, H_kv, D]
    sm_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain softmax attention returning (O [H_q, D], base-2 LSE [H_q])."""
    Hq, D = q.shape
    N, Hkv, _ = k.shape
    if N == 0:
        return (torch.zeros(Hq, D, dtype=torch.float32),
                torch.full((Hq,), float("-inf")))
    G = Hq // Hkv
    kq = k.repeat_interleave(G, dim=1)  # [N, H_q, D]
    vq = v.repeat_interleave(G, dim=1)
    s = torch.einsum("hd,nhd->hn", q.float(), kq.float()) * sm_scale * LOG2E
    mx = s.max(dim=1, keepdim=True).values
    p = torch.exp2(s - mx)
    denom = p.sum(dim=1, keepdim=True)
    o = torch.einsum("hn,nhd->hd", p / denom, vq.float())
    lse = (mx.squeeze(1) + torch.log2(denom.squeeze(1)))
    return o, lse


@torch.inference_mode()
def ref_stage23(
    q, k_glue, v_glue, k_scratch, v_scratch, parent_k, seq_slot, t_cur, sm_scale
):
    """Torch mirror of the Triton kernel (same signature semantics, CPU-safe)."""
    M, Hq, D = q.shape
    o = torch.empty(M, Hq, D, dtype=torch.float32)
    lse = torch.empty(M, Hq, dtype=torch.float32)
    for m in range(M):
        sid, pk = int(seq_slot[m]), int(parent_k[m])
        krows = torch.cat([k_glue[sid, : pk + 1], k_scratch[m, : t_cur + 1]], dim=0)
        vrows = torch.cat([v_glue[sid, : pk + 1], v_scratch[m, : t_cur + 1]], dim=0)
        o[m], lse[m] = ref_attention_with_lse(q[m], krows, vrows, sm_scale)
    return o, lse


@torch.inference_mode()
def ref_full_attention(
    q, k_prefix, v_prefix, k_glue, v_glue, k_scratch, v_scratch,
    parent_k, seq_slot, prefix_lens, t_cur, sm_scale,
):
    """Monolithic attention over [Prefix | Glue(<=parent_k) | OwnBranch(<=t)].

    The ground truth the 3-stage split must match bit-for-bit (modulo fp
    rounding). k_prefix/v_prefix: [B, L_max, H_kv, D] with per-seq valid length
    prefix_lens[b].
    """
    M, Hq, D = q.shape
    o = torch.empty(M, Hq, D, dtype=torch.float32)
    for m in range(M):
        sid, pk = int(seq_slot[m]), int(parent_k[m])
        L = int(prefix_lens[sid])
        krows = torch.cat(
            [k_prefix[sid, :L], k_glue[sid, : pk + 1], k_scratch[m, : t_cur + 1]], dim=0
        )
        vrows = torch.cat(
            [v_prefix[sid, :L], v_glue[sid, : pk + 1], v_scratch[m, : t_cur + 1]], dim=0
        )
        o[m], _ = ref_attention_with_lse(q[m], krows, vrows, sm_scale)
    return o


@torch.inference_mode()
def ref_stage1(q, k_prefix, v_prefix, seq_slot, prefix_lens, sm_scale):
    """Torch stand-in for the FlashInfer ragged-prefix stage (testing only)."""
    M, Hq, D = q.shape
    o = torch.zeros(M, Hq, D, dtype=torch.float32)
    lse = torch.full((M, Hq), float("-inf"))
    for m in range(M):
        sid = int(seq_slot[m])
        L = int(prefix_lens[sid])
        o[m], lse[m] = ref_attention_with_lse(
            q[m], k_prefix[sid, :L], v_prefix[sid, :L], sm_scale
        )
    return o, lse


# --------------------------------------------------------------------------- #
# Per-forward payload carried on the attention Context                        #
# --------------------------------------------------------------------------- #

@dataclass
class FlashSSDPayload:
    """Carried on Context.flash_ssd for the draft model's Flash-SSD paths.

    mode "glue_capture": the glue decode runs its normal paged attention, and
      each token's rotated K/V is also written into the glue buffer at
      (seq_slot[n], glue_col[n]).
    mode "tree": mask-free tree-decode step. The step's rotated K/V is written
      to scratch slot `step` for every branch, then attention = merge of
      Stage 1 (planned-per-round FlashInfer run against the paged prefix,
      base-2 LSE) and the fused Stage 2+3 Triton kernel.
    """
    mode: str
    scratchpad: "FlashSSDScratchpad"
    step: int = 0
    seq_slot: torch.Tensor | None = None   # [N] int32/int64 batch row per token
    parent_k: torch.Tensor | None = None   # tree: [N] glue cols 0..parent_k visible
    glue_col: torch.Tensor | None = None   # glue_capture: [N] glue column per token
    stage1_wrapper: object | None = None   # FlashInfer wrapper, planned per round


# --------------------------------------------------------------------------- #
# Branch-major scratchpad + glue buffers                                      #
# --------------------------------------------------------------------------- #

class FlashSSDScratchpad:
    """Owns the per-layer glue and branch-major KV buffers on the draft GPU.

    Glue:    K/V [L, B, K+1, H_kv, D] — the K+1 tokens undergoing verification.
    Scratch: K/V [L, M_total, K, H_kv, D] — branch m's rollout KV written
             contiguously at [l, m, t] during draft step t (branch-major: a
             branch's history is one contiguous [K, D] strip per head, so
             Stage 3 reads are fully coalesced and need no mask).
    """

    def __init__(self, num_layers: int, max_seqs: int, K: int, m_total: int,
                 num_kv_heads: int, head_dim: int, dtype: torch.dtype,
                 device: torch.device):
        self.K = K
        shape_glue = (num_layers, max_seqs, K + 1, num_kv_heads, head_dim)
        shape_scr = (num_layers, m_total, K, num_kv_heads, head_dim)
        self.k_glue = torch.zeros(shape_glue, dtype=dtype, device=device)
        self.v_glue = torch.zeros(shape_glue, dtype=dtype, device=device)
        self.k_scratch = torch.zeros(shape_scr, dtype=dtype, device=device)
        self.v_scratch = torch.zeros(shape_scr, dtype=dtype, device=device)

    def write_glue(self, layer: int, seq_slots: torch.Tensor, col: torch.Tensor,
                   k: torch.Tensor, v: torch.Tensor):
        """k, v: [N, H_kv, D] for glue column `col[n]` of sequence seq_slots[n]."""
        self.k_glue[layer, seq_slots, col] = k
        self.v_glue[layer, seq_slots, col] = v

    def write_scratch(self, layer: int, t: int, k: torch.Tensor, v: torch.Tensor):
        """k, v: [M_total, H_kv, D], the KV of every branch's step-t input."""
        self.k_scratch[layer, :, t] = k
        self.v_scratch[layer, :, t] = v

    def write_scratch_rows(self, layer: int, t: int, k: torch.Tensor, v: torch.Tensor):
        """k, v: [N, H_kv, D] for this round's N = B*MQ_LEN live branches.

        Branch m's scratch row is its query row (flat b*MQ_LEN + slot), so the
        Stage 2+3 kernel can index scratch by program id directly.
        """
        n = k.shape[0]
        self.k_scratch[layer, :n, t] = k
        self.v_scratch[layer, :n, t] = v

    @torch.inference_mode()
    def commit_hit(self, seq_slot: int, winning_branch: int, k_star: int,
                   paged_copy_fn):
        """Cache-hit commit (DEVIATION D2: 'almost' zero-prefill).

        1. Glue columns 0..k_star (the k_star+1 verified tokens) are appended to
           the paged prefix KV via `paged_copy_fn(k_glue_rows, v_glue_rows)` —
           a device-to-device copy, no forward pass. [L, k*+1, H, D] per call.
        2. The winning branch's scratch strip [L, 0:K] becomes glue columns
           0..K-1 for the next round ([t*, s_1 .. s_{K-1}]).
        3. Glue column K (the KV of s_K) is NOT available — the caller must run
           the 1-token glue decode of s_K, which also produces the fork logits
           after s_K. This is the K+1 -> 1 reduction, not elimination.
        """
        paged_copy_fn(
            self.k_glue[:, seq_slot, : k_star + 1],
            self.v_glue[:, seq_slot, : k_star + 1],
        )
        self.k_glue[:, seq_slot, : self.K] = self.k_scratch[:, winning_branch, :]
        self.v_glue[:, seq_slot, : self.K] = self.v_scratch[:, winning_branch, :]


# --------------------------------------------------------------------------- #
# Stage 1: ragged prefix attention via FlashInfer (planned once per round)    #
# --------------------------------------------------------------------------- #

class Stage1Prefix:
    """Thin wrapper: unmasked ragged attention of branch queries vs paged prefix.

    The prefix KV is frozen during a round's K draft steps, so plan() runs once
    per round and run() K times (CUDAGraph-capturable). Zero-budget sequences
    get qo_indptr[i] == qo_indptr[i+1] and are skipped natively by FlashInfer
    (verify on-box, D8).
    """

    def __init__(self, workspace_buffer, num_qo_heads, num_kv_heads, head_dim,
                 page_size, dtype):
        import flashinfer  # GPU box only

        self._wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace_buffer, "NHD"
        )
        self._cfg = (num_qo_heads, num_kv_heads, head_dim, page_size, dtype)

    def plan_round(self, qo_indptr, kv_indptr, kv_indices, kv_last_page_len):
        num_qo_heads, num_kv_heads, head_dim, page_size, dtype = self._cfg
        self._wrapper.plan(
            qo_indptr, kv_indptr, kv_indices, kv_last_page_len,
            num_qo_heads, num_kv_heads, head_dim, page_size,
            causal=False,           # prefix is wholly in the past: solid block
            custom_mask=None,       # mask-free by construction
            q_data_type=dtype, kv_data_type=dtype,
        )

    def run(self, q, paged_kv):
        """Returns (O_1, LSE_1) with LSE in base 2 (FlashInfer convention)."""
        return self._wrapper.run(q, paged_kv, return_lse=True)


# --------------------------------------------------------------------------- #
# Stage 1 (Triton): tiny-tile paged-prefix attention                          #
# --------------------------------------------------------------------------- #
# Census + microbench (ledger): FlashInfer's prefill kernel is fixed-cost
# bound at our shapes (43-44 µs flat from L=320 to L=704 vs a 12-18 µs KV-read
# floor; ~20 CTAs on 108 SMs). This kernel uses the stage23 recipe instead:
# one small program per (request, kv-head, q-tile), GQA pair handled in-tile,
# online base-2 softmax over BLOCK_N-sized paged chunks. Same output contract
# as Stage1Prefix.run: O1 in q.dtype, LSE1 fp32 base-2 incl. sm_scale.

if _HAS_TRITON:

    @triton.jit
    def _stage1_prefix_kernel(
        Q, KC, VC, DBT, PLEN, ROFF, RCNT, O1, LSE1,
        stride_qm, stride_qh,
        stride_kb, stride_kt, stride_kh,
        stride_vb, stride_vt, stride_vh,
        stride_dbt,
        stride_o1m, stride_o1h,
        stride_l1m,
        sm_scale_log2e,
        MQ: tl.constexpr,        # branch rows per request (uniform mode)
        TQ: tl.constexpr,        # branch rows per q-tile
        G: tl.constexpr,         # GQA group size = H_q // H_kv
        TQG: tl.constexpr,       # TQ * G (tl.dot M-dim, >= 16)
        D: tl.constexpr,
        PAGE: tl.constexpr,      # KV page size; BLOCK_N must divide PAGE
        BLOCK_N: tl.constexpr,
        RAGGED: tl.constexpr,    # ledger #10: per-request row counts vary
    ):
        b = tl.program_id(0)
        hk = tl.program_id(1)
        qt = tl.program_id(2)

        i = tl.arange(0, TQG)
        br = qt * TQ + i // G            # branch row within the request
        gh = hk * G + i % G              # query head
        if RAGGED:
            # batch_global: request b owns rows [ROFF[b], ROFF[b]+RCNT[b]).
            # Grid covers the per-request MAXIMUM tile count; surplus tiles
            # exit before any load (data-dependent, graph-safe like plen).
            rcnt = tl.load(RCNT + b)
            if qt * TQ >= rcnt:
                return
            roff = tl.load(ROFF + b)
            qmask = br < rcnt
            mrow = roff + br             # row in Q / O1 / LSE1 (flat ragged)
        else:
            qmask = br < MQ
            mrow = b * MQ + br           # row in Q / O1 / LSE1
        dvec = tl.arange(0, D)

        qoff = mrow * stride_qm + gh * stride_qh
        q = tl.load(Q + qoff[:, None] + dvec[None, :],
                    mask=qmask[:, None], other=0.0).to(tl.bfloat16)

        plen = tl.load(PLEN + b)
        nchunk = tl.cdiv(plen, BLOCK_N)

        m_i = tl.full((TQG,), float("-inf"), tl.float32)
        l_i = tl.zeros((TQG,), tl.float32)
        acc = tl.zeros((TQG, D), tl.float32)
        nvec = tl.arange(0, BLOCK_N)

        for c in range(0, nchunk):
            t0 = c * BLOCK_N
            page = tl.load(DBT + b * stride_dbt + t0 // PAGE)
            tin = t0 % PAGE + nvec
            tmask = (t0 + nvec) < plen
            k = tl.load(KC + page * stride_kb + tin[:, None] * stride_kt
                        + hk * stride_kh + dvec[None, :],
                        mask=tmask[:, None], other=0.0)
            v = tl.load(VC + page * stride_vb + tin[:, None] * stride_vt
                        + hk * stride_vh + dvec[None, :],
                        mask=tmask[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2e
            s = tl.where(tmask[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16),
                                                v.to(tl.bfloat16)).to(tl.float32)
            m_i = m_new

        o = acc / l_i[:, None]
        lse = m_i + tl.math.log2(l_i)
        tl.store(O1 + qoff[:, None] + dvec[None, :],
                 o.to(O1.dtype.element_ty), mask=qmask[:, None])
        tl.store(LSE1 + mrow * stride_l1m + gh, lse, mask=qmask)

    # ------------------------------------------------------------------ v2
    # Split-KV Stage-1 (ledger: long-context item). v1's serial chunk loop is
    # ~3.15us per 64-token chunk, so latency grows linearly with L while
    # FlashInfer stays ~flat (crossover L~1.2-1.5k) — and at B=1 the v1 grid
    # is 24 CTAs on 108 SMs (78% idle). v2 fans SPLITS CTAs over the chunk
    # range per (request, kv-head, q-tile), each writing a normalized partial
    # (O_sp, LSE_sp); a second kernel LSE-merges the S partials. Both kernels
    # are fixed-grid and branch only on plen (data-dependent, graph-safe):
    # prefixes with nchunk <= DIRECT_NC take the exact v1 single-pass path
    # from split 0 (others exit; merge exits) so short-L cost is v1 + one
    # ~empty launch, and there is no capture-time L decision to get wrong.

    @triton.jit
    def _stage1_split_kernel(
        Q, KC, VC, DBT, PLEN, ROFF, RCNT, O1, LSE1, OP, LSEP,
        stride_qm, stride_qh,
        stride_kb, stride_kt, stride_kh,
        stride_vb, stride_vt, stride_vh,
        stride_dbt,
        stride_o1m, stride_o1h,
        stride_l1m,
        stride_ops, stride_opm, stride_oph,
        stride_lps, stride_lpm,
        sm_scale_log2e,
        MQ: tl.constexpr,
        TQ: tl.constexpr,
        G: tl.constexpr,
        TQG: tl.constexpr,
        D: tl.constexpr,
        PAGE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        RAGGED: tl.constexpr,
        SPLITS: tl.constexpr,
        DIRECT_NC: tl.constexpr,  # <= this many chunks: v1 path, no merge
    ):
        pid0 = tl.program_id(0)
        b = pid0 // SPLITS
        sp = pid0 % SPLITS
        hk = tl.program_id(1)
        qt = tl.program_id(2)

        i = tl.arange(0, TQG)
        br = qt * TQ + i // G
        gh = hk * G + i % G
        if RAGGED:
            rcnt = tl.load(RCNT + b)
            if qt * TQ >= rcnt:
                return
            roff = tl.load(ROFF + b)
            qmask = br < rcnt
            mrow = roff + br
        else:
            qmask = br < MQ
            mrow = b * MQ + br
        dvec = tl.arange(0, D)

        plen = tl.load(PLEN + b)
        nchunk = tl.cdiv(plen, BLOCK_N)
        direct = nchunk <= DIRECT_NC

        if direct & (sp != 0):
            return
        # direct: whole range from split 0; split path: contiguous chunk span
        cps = tl.cdiv(nchunk, SPLITS)
        c0 = tl.where(direct, 0, sp * cps)
        c1 = tl.where(direct, nchunk, tl.minimum((sp + 1) * cps, nchunk))
        if c0 >= c1:
            # empty split: park -inf so the merge gives it zero weight
            # (OP is zero-initialized at alloc; 0-weight x finite = 0)
            tl.store(LSEP + sp * stride_lps + mrow * stride_lpm + gh,
                     tl.full((TQG,), float("-inf"), tl.float32),
                     mask=qmask)
            return

        qoff = mrow * stride_qm + gh * stride_qh
        q = tl.load(Q + qoff[:, None] + dvec[None, :],
                    mask=qmask[:, None], other=0.0).to(tl.bfloat16)

        m_i = tl.full((TQG,), float("-inf"), tl.float32)
        l_i = tl.zeros((TQG,), tl.float32)
        acc = tl.zeros((TQG, D), tl.float32)
        nvec = tl.arange(0, BLOCK_N)

        for c in range(c0, c1):
            t0 = c * BLOCK_N
            page = tl.load(DBT + b * stride_dbt + t0 // PAGE)
            tin = t0 % PAGE + nvec
            tmask = (t0 + nvec) < plen
            k = tl.load(KC + page * stride_kb + tin[:, None] * stride_kt
                        + hk * stride_kh + dvec[None, :],
                        mask=tmask[:, None], other=0.0)
            v = tl.load(VC + page * stride_vb + tin[:, None] * stride_vt
                        + hk * stride_vh + dvec[None, :],
                        mask=tmask[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2e
            s = tl.where(tmask[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16),
                                                v.to(tl.bfloat16)).to(tl.float32)
            m_i = m_new

        o = acc / l_i[:, None]
        lse = m_i + tl.math.log2(l_i)
        if direct:
            tl.store(O1 + qoff[:, None] + dvec[None, :],
                     o.to(O1.dtype.element_ty), mask=qmask[:, None])
            tl.store(LSE1 + mrow * stride_l1m + gh, lse, mask=qmask)
        else:
            opoff = sp * stride_ops + mrow * stride_opm + gh * stride_oph
            tl.store(OP + opoff[:, None] + dvec[None, :], o,
                     mask=qmask[:, None])
            tl.store(LSEP + sp * stride_lps + mrow * stride_lpm + gh, lse,
                     mask=qmask)

    @triton.jit
    def _stage1_merge_kernel(
        PLEN, ROFF, RCNT, O1, LSE1, OP, LSEP,
        stride_o1m, stride_o1h,
        stride_l1m,
        stride_ops, stride_opm, stride_oph,
        stride_lps, stride_lpm,
        MQ: tl.constexpr,
        TQ: tl.constexpr,
        G: tl.constexpr,
        TQG: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        RAGGED: tl.constexpr,
        SPLITS: tl.constexpr,
        DIRECT_NC: tl.constexpr,
    ):
        b = tl.program_id(0)
        hk = tl.program_id(1)
        qt = tl.program_id(2)

        plen = tl.load(PLEN + b)
        nchunk = tl.cdiv(plen, BLOCK_N)
        if nchunk <= DIRECT_NC:
            return  # split 0 already wrote the final O1/LSE1

        i = tl.arange(0, TQG)
        br = qt * TQ + i // G
        gh = hk * G + i % G
        if RAGGED:
            rcnt = tl.load(RCNT + b)
            if qt * TQ >= rcnt:
                return
            roff = tl.load(ROFF + b)
            qmask = br < rcnt
            mrow = roff + br
        else:
            qmask = br < MQ
            mrow = b * MQ + br
        dvec = tl.arange(0, D)

        # pass 1: global max of the per-split LSEs (base-2 domain)
        m_star = tl.full((TQG,), float("-inf"), tl.float32)
        for sp in range(SPLITS):
            lse_sp = tl.load(LSEP + sp * stride_lps + mrow * stride_lpm + gh,
                             mask=qmask, other=float("-inf"))
            m_star = tl.maximum(m_star, lse_sp)
        # pass 2: weights + weighted O accumulation
        l_star = tl.zeros((TQG,), tl.float32)
        acc = tl.zeros((TQG, D), tl.float32)
        for sp in range(SPLITS):
            lse_sp = tl.load(LSEP + sp * stride_lps + mrow * stride_lpm + gh,
                             mask=qmask, other=float("-inf"))
            w = tl.math.exp2(lse_sp - m_star)
            opoff = sp * stride_ops + mrow * stride_opm + gh * stride_oph
            o_sp = tl.load(OP + opoff[:, None] + dvec[None, :],
                           mask=qmask[:, None], other=0.0)
            l_star += w
            acc += o_sp * w[:, None]

        o = acc / l_star[:, None]
        lse = m_star + tl.math.log2(l_star)
        o1off = mrow * stride_o1m + gh * stride_o1h
        tl.store(O1 + o1off[:, None] + dvec[None, :],
                 o.to(O1.dtype.element_ty), mask=qmask[:, None])
        tl.store(LSE1 + mrow * stride_l1m + gh, lse, mask=qmask)


class TritonStage1:
    """Drop-in replacement for Stage1Prefix at Flash-SSD's fixed shapes.

    Duck-typed to the FlashInfer wrapper call in attention.py:
    `run(q, (k_cache, v_cache), return_lse=True) -> (o1, lse1)`.
    plan_round() is two async H2D buffer copies (no FlashInfer plan).
    Graph-capturable: fixed grid, loop bound read from a device tensor.
    """

    # Sweep (graph-timed, GPU-true; eager timing is dispatch-bound at ~65us):
    # (64,2,2) 15.8us @ L=320 / 34.7us @ L=704 vs FlashInfer 41/40us flat.
    # (128,4,3) is 31.5us at L=704; split-KV is the next iteration for long L.
    TQ = 8          # branch rows per tile; TQ*G must be >= 16 for tl.dot
    BLOCK_N = 64    # KV rows per chunk; must divide the page size
    NUM_WARPS = 2
    NUM_STAGES = 2
    DIRECT_NC = 6   # split-KV v2: <= this many chunks (L<=384) runs the v1
                    # single-pass path in-kernel; above it, SPLITS CTAs share
                    # the chunk loop and a merge kernel combines partials
    ragged = False

    def __init__(self, bs, mq, num_qo_heads, num_kv_heads, head_dim,
                 page_size, max_blocks, device, dtype, splits: int = 1):
        assert page_size % self.BLOCK_N == 0
        self.bs, self.mq = bs, mq
        self.hq, self.hkv, self.d = num_qo_heads, num_kv_heads, head_dim
        self.g = num_qo_heads // num_kv_heads
        assert self.TQ * self.g >= 16, "tl.dot needs M >= 16"
        self.page = page_size
        self.sm_scale = head_dim ** -0.5
        self.plen = torch.ones(bs, dtype=torch.int32, device=device)
        self.dbt = torch.zeros(bs, max_blocks, dtype=torch.int32, device=device)
        self.o1 = torch.empty(bs * mq, num_qo_heads, head_dim,
                              dtype=dtype, device=device)
        self.lse1 = torch.empty(bs * mq, num_qo_heads,
                                dtype=torch.float32, device=device)
        self.max_rows = mq
        # Unused pointer arguments in the fixed-budget kernel specialization.
        self.roff = self.rcnt = self.plen
        # Split-KV v2 partials (zero-init: empty splits park -inf LSE and the
        # merge multiplies their O by weight 0 — must never be NaN)
        self.splits = max(1, int(splits))
        if self.splits > 1:
            M = bs * mq
            self.o_p = torch.zeros(self.splits, M, num_qo_heads, head_dim,
                                   dtype=torch.float32, device=device)
            self.lse_p = torch.full((self.splits, M, num_qo_heads),
                                    float("-inf"), dtype=torch.float32,
                                    device=device)

    def plan_round(self, prefix_cpu: torch.Tensor, dbt_cpu: torch.Tensor):
        """Stage [bs] prefix lengths and [bs, <=max_blocks] block tables."""
        self.plen.copy_(prefix_cpu, non_blocking=True)
        self.dbt[:, : dbt_cpu.shape[1]].copy_(dbt_cpu, non_blocking=True)

    @torch.inference_mode()
    def run(self, q, paged_kv, return_lse=True):
        kc, vc = paged_kv
        qtiles = triton.cdiv(self.max_rows, self.TQ)
        if self.splits > 1:
            grid = (self.bs * self.splits, self.hkv, qtiles)
            _stage1_split_kernel[grid](
                q, kc, vc, self.dbt, self.plen, self.roff, self.rcnt,
                self.o1, self.lse1, self.o_p, self.lse_p,
                q.stride(0), q.stride(1),
                kc.stride(0), kc.stride(1), kc.stride(2),
                vc.stride(0), vc.stride(1), vc.stride(2),
                self.dbt.stride(0),
                self.o1.stride(0), self.o1.stride(1),
                self.lse1.stride(0),
                self.o_p.stride(0), self.o_p.stride(1), self.o_p.stride(2),
                self.lse_p.stride(0), self.lse_p.stride(1),
                self.sm_scale * LOG2E,
                MQ=self.mq, TQ=self.TQ, G=self.g, TQG=self.TQ * self.g,
                D=self.d, PAGE=self.page, BLOCK_N=self.BLOCK_N,
                RAGGED=self.ragged, SPLITS=self.splits,
                DIRECT_NC=self.DIRECT_NC,
                num_warps=self.NUM_WARPS, num_stages=self.NUM_STAGES,
            )
            _stage1_merge_kernel[(self.bs, self.hkv, qtiles)](
                self.plen, self.roff, self.rcnt,
                self.o1, self.lse1, self.o_p, self.lse_p,
                self.o1.stride(0), self.o1.stride(1),
                self.lse1.stride(0),
                self.o_p.stride(0), self.o_p.stride(1), self.o_p.stride(2),
                self.lse_p.stride(0), self.lse_p.stride(1),
                MQ=self.mq, TQ=self.TQ, G=self.g, TQG=self.TQ * self.g,
                D=self.d, BLOCK_N=self.BLOCK_N,
                RAGGED=self.ragged, SPLITS=self.splits,
                DIRECT_NC=self.DIRECT_NC,
                num_warps=self.NUM_WARPS, num_stages=1,
            )
            return self.o1, self.lse1
        grid = (self.bs, self.hkv, qtiles)
        _stage1_prefix_kernel[grid](
            q, kc, vc, self.dbt, self.plen, self.roff, self.rcnt,
            self.o1, self.lse1,
            q.stride(0), q.stride(1),
            kc.stride(0), kc.stride(1), kc.stride(2),
            vc.stride(0), vc.stride(1), vc.stride(2),
            self.dbt.stride(0),
            self.o1.stride(0), self.o1.stride(1),
            self.lse1.stride(0),
            self.sm_scale * LOG2E,
            MQ=self.mq, TQ=self.TQ, G=self.g, TQG=self.TQ * self.g,
            D=self.d, PAGE=self.page, BLOCK_N=self.BLOCK_N,
            RAGGED=self.ragged,
            num_warps=self.NUM_WARPS, num_stages=self.NUM_STAGES,
        )
        return self.o1, self.lse1


class RaggedTritonStage1(TritonStage1):
    """Batch-global variant with its own compiled row-addressing kernels."""

    ragged = True

    def __init__(self, bs, mq, num_qo_heads, num_kv_heads, head_dim,
                 page_size, max_blocks, device, dtype, *, max_rows, splits=1):
        super().__init__(bs, mq, num_qo_heads, num_kv_heads, head_dim,
                         page_size, max_blocks, device, dtype, splits=splits)
        self.max_rows = min(max_rows, bs * mq)
        self.roff = torch.arange(bs, dtype=torch.int32, device=device) * mq
        self.rcnt = torch.full((bs,), mq, dtype=torch.int32, device=device)

    def plan_round(self, prefix_cpu, dbt_cpu, row_totals_cpu=None):
        counts = torch.full((self.bs,), self.mq, dtype=torch.int32)
        if row_totals_cpu is not None:
            batch = row_totals_cpu.numel()
            if (row_totals_cpu.ndim != 1 or not 0 < batch <= self.bs
                    or (row_totals_cpu < 0).any() or (row_totals_cpu > self.max_rows).any()
                    or row_totals_cpu.sum() != batch * self.mq):
                raise ValueError("Batch-global branch counts do not match the captured budget")
            counts[:batch] = row_totals_cpu
        # Padding requests consume MQ rows each against their dummy prefix.
        offsets = counts.cumsum(0, dtype=torch.int32) - counts
        super().plan_round(prefix_cpu, dbt_cpu)
        self.rcnt.copy_(counts, non_blocking=True)
        self.roff.copy_(offsets, non_blocking=True)
