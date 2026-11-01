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
