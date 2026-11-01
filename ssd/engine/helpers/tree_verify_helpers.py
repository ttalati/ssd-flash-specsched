"""Pillar 3 Mode B target-side helpers (AUDIT D11).

The tree-verify window per sequence is

    [ r | s_1 .. s_K | b^1_1 .. b^1_K | ... | b^{W-1}_1 .. b^{W-1}_K ]

(Lw = 1 + W*K tokens): the recovery token r, the spine chain, and W-1 beam
paths that fork from r at chain position 0 (they are alternatives to s_1, each
continuing independently to depth K). RoPE positions therefore REPEAT across
paths: r at n, every path's token t at n + 1 + t.

Attention is computed in two passes and merged by LSE (same algebra as the
Flash-SSD stage merge, natural-log base here):
  pass A: window queries vs the committed paged trunk ([0..n)), causal=False
          — every window token legitimately sees the whole committed prefix;
  pass B: window queries vs the window's own fresh K/V under the static tree
          mask below (torch ops, graph-capturable).
"""

import torch


def build_tree_mask(K: int, W: int, device=None) -> torch.Tensor:
    """[Lw, Lw] bool, True = visible. Row/col 0 is r; spine occupies 1..K;
    beam path w (1-indexed extra, w=1..W-1) occupies 1+w*K .. (w+1)*K."""
    Lw = 1 + W * K
    # path id per window index: r -> 0, spine -> 1, extras -> 2..W
    idx = torch.arange(Lw, device=device)
    path = (idx + K - 1) // K  # idx 0 -> 0; 1..K -> 1; K+1..2K -> 2; ...
    # depth within path (position offset above r): r -> 0; token t -> t+1
    depth = idx - (path - 1).clamp(min=0) * K
    qp, kp = path.unsqueeze(1), path.unsqueeze(0)
    qd, kd = depth.unsqueeze(1), depth.unsqueeze(0)
    same_path = qp == kp
    visible = (kp == 0) | (same_path & (kd <= qd))
    return visible


def window_positions(K: int, W: int, device=None) -> torch.Tensor:
    """[Lw] int64 position offsets relative to r's position n (add n to use):
    r -> 0, every path's token t -> t + 1."""
    Lw = 1 + W * K
    idx = torch.arange(Lw, device=device)
    path = (idx + K - 1) // K
    depth = idx - (path - 1).clamp(min=0) * K
    return depth


def tree_window_attention(
    q: torch.Tensor,        # [B, Lw, Hq, D] post-rotary
    k: torch.Tensor,        # [B, Lw, Hkv, D] post-rotary
    v: torch.Tensor,        # [B, Lw, Hkv, D]
    mask: torch.Tensor,     # [Lw, Lw] bool, True = visible
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass B: in-window attention under the tree mask.

    Returns (o [B, Lw, Hq, D] fp32 locally-normalized output,
             lse [B, Lw, Hq] fp32 natural-log LSE of the in-window scores),
    the pair merge_attn expects. Every window row sees at least column 0, so
    the local mass is strictly positive and lse is finite.
    """
    B, Lw, Hq, D = q.shape
    Hkv = k.shape[2]
    G = Hq // Hkv
    qf = q.float()
    kf = k.float().repeat_interleave(G, dim=2)
    vf = v.float().repeat_interleave(G, dim=2)
    # [B, Hq, Lw, Lw]
    scores = torch.einsum("bqhd,bkhd->bhqk", qf, kf) * scale
    scores = scores.masked_fill(~mask.view(1, 1, Lw, Lw), float("-inf"))
    m = scores.amax(dim=-1, keepdim=True)  # [B, Hq, Lw, 1]; finite (col 0)
    p = torch.exp(scores - m)
    l = p.sum(dim=-1, keepdim=True)
    o = torch.einsum("bhqk,bkhd->bqhd", p / l, vf)  # [B, Lw, Hq, D]
    lse = (m + torch.log(l)).squeeze(-1).transpose(1, 2)  # [B, Lw, Hq]
    return o, lse


def merge_attn(
    o_a: torch.Tensor,    # [B, Lw, Hq, D] pass-A output (normalized)
    lse_a: torch.Tensor,  # [B, Lw, Hq] fp32 natural-log LSE of pass A
    o_b: torch.Tensor,    # [B, Lw, Hq, D] pass-B output (normalized)
    lse_b: torch.Tensor,  # [B, Lw, Hq] fp32
) -> torch.Tensor:
    """Exact two-block softmax merge; returns [B, Lw, Hq, D] in o_a's dtype
    semantics (fp32; caller casts). Handles lse_a = -inf (empty block)."""
    lse = torch.logaddexp(lse_a, lse_b)  # [B, Lw, Hq]
    wa = torch.exp(lse_a - lse).unsqueeze(-1)
    wb = torch.exp(lse_b - lse).unsqueeze(-1)
    wa = torch.nan_to_num(wa, nan=0.0)  # -inf - -inf guard
    wb = torch.nan_to_num(wb, nan=0.0)
    return o_a.float() * wa + o_b.float() * wb


def dense_tree_reference(
    q: torch.Tensor,          # [B, Lw, Hq, D]
    k_trunk: torch.Tensor,    # [B, N, Hkv, D]
    v_trunk: torch.Tensor,    # [B, N, Hkv, D]
    k_win: torch.Tensor,      # [B, Lw, Hkv, D]
    v_win: torch.Tensor,      # [B, Lw, Hkv, D]
    mask: torch.Tensor,       # [Lw, Lw]
    scale: float,
    trunk_lens: torch.Tensor,  # [B] valid trunk length per row
) -> torch.Tensor:
    """Test-only dense reference: single softmax over [trunk | window] with
    the tree mask on the window part. Returns [B, Lw, Hq, D] fp32."""
    B, Lw, Hq, D = q.shape
    Hkv = k_trunk.shape[2]
    G = Hq // Hkv
    N = k_trunk.shape[1]
    kf = torch.cat([k_trunk, k_win], dim=1).float().repeat_interleave(G, dim=2)
    vf = torch.cat([v_trunk, v_win], dim=1).float().repeat_interleave(G, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), kf) * scale
    # trunk visibility: col j < trunk_lens[b]
    cols = torch.arange(N, device=q.device).view(1, 1, 1, N)
    trunk_vis = cols < trunk_lens.view(B, 1, 1, 1)
    win_vis = mask.view(1, 1, Lw, Lw).expand(B, 1, Lw, Lw)
    vis = torch.cat([trunk_vis.expand(B, 1, Lw, N), win_vis], dim=-1)
    scores = scores.masked_fill(~vis, float("-inf"))
    p = torch.softmax(scores, dim=-1)
    return torch.einsum("bhqk,bkhd->bqhd", p, vf)
