"""Dynamic speculation scheduler: two-level, GPU-native fan-out allocator.

Replaces the static ``config.fan_out_list`` with a per-round, per-request,
per-position allocation of bonus-token branches, computed entirely on the draft
GPU from tensors that are already resident (glue logits and sampled-token
confidences).

Math summary:
  - Per-token acceptance estimate: alpha_hat_{i,j} = clip(c_{i,j}, lo, hi),
    where c_{i,j} is the draft's softmax probability of its j-th proposed token.
  - Stopping distribution over verification outcomes k in {0..K}:
      P_i(k) = (1 - alpha_hat_{i,k+1}) * prod_{j<=k} alpha_hat_{i,j}   (k < K)
      P_i(K) = prod_{j<=K} alpha_hat_{i,j}
    which telescopes to exactly 1.
  - Branch hit score: candidate m at position k has marginal gain
      G[i,k,m] = P_i(k) * g_{i,k}(m),
    where g_{i,k}(m) is the m-th largest masked, renormalized draft probability
    at glue position k (the rejected token s_{i,k+1} is masked at k < K).
    Because g is non-increasing in m, top-k selection is exact.
  - Level 1 (intra_seq): one top-k over [B, (K+1)*f_max] grabs the mq_len best
    outcomes per request.
  - Level 2 (batch_global): every request keeps a floor of min(K+1, mq_len)
    branches; surplus slots are auctioned across the batch to maximize
    sum_i log(eps + P_hit_i(b)) subject to sum_i b_i = B * mq_len.
"""

from __future__ import annotations

import torch

ALPHA_CLIP_LO = 0.01
ALPHA_CLIP_HI = 0.999
EPS_LOG = 1e-4


@torch.inference_mode()
def _row_repeat_index(counts: torch.Tensor, out_len: int) -> torch.Tensor:
    """Per-row repeat_interleave(arange(K+1), counts[b]) without a Python loop.

    counts: [B, K+1] int64, each row summing to out_len.
    Returns [B, out_len] int64 mapping each row slot to its outcome index k.
    """
    csum = counts.cumsum(dim=1)  # [B, K+1]
    q = torch.arange(out_len, device=counts.device)  # [out_len]
    q = q.unsqueeze(0).expand(counts.shape[0], out_len).contiguous()
    return torch.searchsorted(csum, q, right=True)


class SpecSchedAllocator:
    """Two-level exact vectorized allocator. All state and compute on-device.

    Modes:
      - "intra_seq":    fixed budget per request (mq_len), dynamic over k.
      - "batch_global": fixed total budget (B * mq_len), dynamic over (i, k),
                        with a per-request floor of min(K+1, mq_len).
    """

    def __init__(
        self,
        max_seqs: int,
        K: int,
        mq_len: int,
        device: torch.device,
        mode: str = "intra_seq",
        f_max: int | None = None,
        bypass_threshold: float = 0.25,
        warmup_rounds: int = 3,
        beta_warmup: float = 0.3,
        beta_steady: float = 0.85,
        cold_start_alpha: float = 0.7,
        max_batch_size: int | None = None,
        vocab_size: int | None = None,
    ):
        assert mode in ("intra_seq", "batch_global"), f"unknown mode {mode}"
        self.K = K
        self.mq_len = mq_len
        self.mode = mode
        self.f_max = mq_len * (max_batch_size or max_seqs) if mode == "batch_global" else mq_len
        if f_max is not None:
            self.f_max = min(f_max, self.f_max)
        if vocab_size is not None:
            self.f_max = min(vocab_size - 1, self.f_max)
        if self.f_max < 1 or not 1 <= mq_len <= self.f_max * (K + 1):
            raise ValueError(
                f"Budget {mq_len} cannot fit {K + 1} outcomes with {self.f_max} candidates each"
            )
        self.device = device
        self.bypass_threshold = bypass_threshold
        self.warmup_rounds = warmup_rounds
        self.beta_warmup = beta_warmup
        self.beta_steady = beta_steady
        self.cold_start_alpha = cold_start_alpha

        # Per-sequence-slot acceptance state (used by batch_global bypass).
        self.max_seqs = max_seqs
        self._ema_num = torch.full((max_seqs,), cold_start_alpha, device=device)
        self._ema_den = torch.ones(max_seqs, device=device)
        self._rounds = torch.zeros(max_seqs, dtype=torch.int64, device=device)

    # ------------------------------------------------------------------ state

    def reset_slot(self, slots: torch.Tensor):
        self._ema_num[slots] = self.cold_start_alpha
        self._ema_den[slots] = 1.0
        self._rounds[slots] = 0

    @torch.inference_mode()
    def update_acceptance(self, seq_ids: torch.Tensor, k_accepted: torch.Tensor):
        """Update per-token acceptance EMAs from verifier feedback (sync-free)."""
        valid = (k_accepted >= 0) & (k_accepted <= self.K)  # [B]
        slots = seq_ids.long() % self.max_seqs
        k = k_accepted.to(self._ema_num.dtype).clamp(0, self.K)
        attempted = torch.clamp(k + 1.0, max=float(self.K))
        beta = torch.where(
            self._rounds[slots] < self.warmup_rounds,
            torch.full_like(k, self.beta_warmup),
            torch.full_like(k, self.beta_steady),
        )
        beta = torch.where(valid, beta, torch.ones_like(beta))
        self._ema_num[slots] = beta * self._ema_num[slots] + (1 - beta) * k
        self._ema_den[slots] = beta * self._ema_den[slots] + (1 - beta) * attempted
        self._rounds[slots] += valid.to(self._rounds.dtype)

    def alpha_bar(self, seq_ids: torch.Tensor) -> torch.Tensor:
        slots = seq_ids.long() % self.max_seqs
        return (self._ema_num[slots] / self._ema_den[slots]).clamp(
            ALPHA_CLIP_LO, ALPHA_CLIP_HI
        )

    # ------------------------------------------------------------ probability

    @torch.inference_mode()
    def stopping_distribution(self, alpha_hat: torch.Tensor) -> torch.Tensor:
        """alpha_hat: [B, K] per-token acceptance estimates -> P [B, K+1]."""
        B, K = alpha_hat.shape
        assert K == self.K
        cum = torch.cumprod(alpha_hat, dim=1)  # [B, K]
        ones = torch.ones(B, 1, device=alpha_hat.device, dtype=alpha_hat.dtype)
        cum_incl0 = torch.cat([ones, cum], dim=1)  # [B, K+1]
        stop = cum_incl0[:, :-1] * (1.0 - alpha_hat)  # k = 0..K-1
        return torch.cat([stop, cum_incl0[:, -1:]], dim=1)  # [B, K+1]

    @torch.inference_mode()
    def acceptance_prior(self, token_confidences: torch.Tensor) -> torch.Tensor:
        """Clipped raw draft confidence c(j) in [ALPHA_CLIP_LO, ALPHA_CLIP_HI]."""
        return token_confidences.clamp(ALPHA_CLIP_LO, ALPHA_CLIP_HI)

    @torch.inference_mode()
    def candidate_gains(
        self,
        glue_logits: torch.Tensor,      # [B, K+1, V]
        returned_tokens: torch.Tensor,  # [B, K+1] (recovery + K sampled tokens)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Per-candidate conditional hit gains g[i, k, m], sorted desc in m.

        Single full-vocab pass: takes topk(f_max + 1) and unmasked logsumexp
        once, removes the rejected token s_{k+1} analytically via
          lse_masked = lse + log1p(-exp(logit_s - lse)),
        and returns (gains [B, K+1, width], cand_idx [B, K+1, width],
        token_conf [B, K]).
        """
        logits = glue_logits
        width = min(self.f_max, logits.size(-1) - 1)
        if width < 1 or width * (self.K + 1) < self.mq_len:
            raise ValueError(
                "Draft vocabulary cannot supply enough distinct candidates for the row budget"
            )
        topv, topi = torch.topk(logits, width + 1, dim=-1)
        topv = topv.float()
        lse = torch.logsumexp(logits.float(), dim=-1, keepdim=True)  # [B, K+1, 1]

        s_tok = returned_tokens[:, 1:]  # [B, K]
        s_logit = logits[:, :-1, :].gather(2, s_tok.unsqueeze(2)).float()  # [B, K, 1]
        lse_masked = lse.clone()
        delta = s_logit - lse[:, :-1]
        token_conf = torch.exp(delta).squeeze(2)  # [B, K]
        delta = delta.clamp(max=-1e-7)
        lse_masked[:, :-1] = lse[:, :-1] + torch.log1p(-torch.exp(delta))

        is_s = torch.zeros_like(topv, dtype=torch.bool)
        is_s[:, :-1] = topi[:, :-1] == s_tok.unsqueeze(2)
        topv = topv.masked_fill(is_s, float("-inf"))
        topv, perm = torch.sort(topv, dim=-1, descending=True)
        cand_idx = topi.gather(2, perm)[..., :width]
        topv = topv[..., :width]
        live = torch.exp(topv - lse_masked)
        live = torch.nan_to_num(live, nan=0.0, posinf=0.0, neginf=0.0)
        return live, cand_idx, token_conf

    # -------------------------------------------------------------- allocation

    @torch.inference_mode()
    def allocate(
        self,
        glue_logits: torch.Tensor,               # [B, K+1, V]
        returned_tokens: torch.Tensor,           # [B, K+1]
        token_confidences: torch.Tensor | None,  # [B, K]; None -> computed
        seq_ids: torch.Tensor,                   # [B]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute this round's fan-out.

        Returns (counts, bypass, fork_idx):
          counts:   [B, K+1] int64 branches per outcome position.
          bypass:   [B] bool low-acceptance indicator (batch_global only).
          fork_idx: [B, K+1, width] candidate token ids desc by masked logit.
        """
        B = glue_logits.shape[0]
        Kp1 = self.K + 1

        g, fork_idx, conf = self.candidate_gains(glue_logits, returned_tokens)
        if token_confidences is None:
            token_confidences = conf
        alpha_hat = self.acceptance_prior(token_confidences)  # [B, K]
        P = self.stopping_distribution(alpha_hat)             # [B, K+1]
        width = g.shape[-1]
        G = (P.unsqueeze(-1) * g).reshape(B, Kp1 * width)

        if self.mode == "intra_seq":
            counts = self._level1_counts(G, None, uniform_budget=self.mq_len)
            bypass = torch.zeros(B, dtype=torch.bool, device=G.device)
            return counts, bypass, fork_idx

        # batch_global: Level 1 curves + Level 2 floored log-utility auction.
        slots = seq_ids.long() % self.max_seqs
        warm = self._rounds[slots] >= self.warmup_rounds
        bypass = warm & (self.alpha_bar(seq_ids) < self.bypass_threshold)  # [B]
        B_draft = B * self.mq_len
        b_cap = min(width * Kp1, B_draft)

        vals, order = torch.sort(G, dim=1, descending=True)  # [B, (K+1)*width]
        vals_c = vals[:, :b_cap]
        hit_curve = EPS_LOG + torch.cumsum(vals_c, dim=1)
        prev = hit_curve - vals_c
        delta_log = torch.log1p(vals_c / prev)
        delta_log = delta_log.masked_fill(bypass.unsqueeze(1), -1e30)

        floor = min(self.K + 1, self.mq_len)
        surplus = B_draft - B * floor
        budgets = torch.full((B,), floor, dtype=torch.int64, device=G.device)
        if surplus > 0:
            free = delta_log[:, floor:]
            _, flat_idx = torch.topk(free.reshape(-1), k=surplus)
            budgets.scatter_add_(
                0,
                flat_idx // free.shape[1],
                torch.ones_like(flat_idx, dtype=torch.int64),
            )
        counts = self._level1_counts(G, budgets, sorted_idx=order)
        return counts, bypass, fork_idx

    @torch.inference_mode()
    def _level1_counts(
        self,
        G: torch.Tensor,
        budgets: torch.Tensor | None,
        uniform_budget: int | None = None,
        sorted_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact per-request allocation of `budgets[i]` branches by marginal gain."""
        B = G.shape[0]
        Kp1 = self.K + 1
        width = G.shape[1] // Kp1
        counts = torch.zeros(B, Kp1, dtype=torch.int64, device=G.device)
        if uniform_budget is not None:
            b = min(uniform_budget, G.shape[1])
            if b == 0:
                return counts
            _, idx = torch.topk(G, k=b, dim=1)  # [B, b]
            k_of_idx = idx // width
            counts.scatter_add_(1, k_of_idx, torch.ones_like(k_of_idx))
            return counts
        if sorted_idx is not None:
            idx = sorted_idx
        else:
            _, idx = torch.topk(G, k=G.shape[1], dim=1)
        keep = (
            torch.arange(idx.shape[1], device=G.device).unsqueeze(0)
            < budgets.unsqueeze(1)
        )
        k_of_idx = idx // width
        ones = torch.ones_like(k_of_idx)
        counts.scatter_add_(
            1, k_of_idx.masked_fill(~keep, 0), ones.masked_fill(~keep, 0)
        )
        return counts
