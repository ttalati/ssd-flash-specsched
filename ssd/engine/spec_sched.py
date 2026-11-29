"""SpecSched++: two-level, GPU-native, non-stationary dynamic fan-out allocator.

Replaces the static ``config.fan_out_list`` with a per-round, per-request,
per-position allocation of bonus-token branches, computed entirely on the draft
GPU from tensors that are already resident (glue logits, sampled-token
confidences, verifier feedback carried in the spec-request handshake).

Math summary (audited against the Saguaro paper, see AUDIT_AND_DEVIATIONS.md):
  - Per-token acceptance prior alpha_hat_{i,j} = clip(gamma_i * c_{i,j}, lo, hi)
    where c_{i,j} is the draft's live confidence in its j-th sampled token and
    gamma_i = alpha_bar_i / mean_j(c_{i,j}) calibrates it to the request's
    historical per-token acceptance rate alpha_bar_i.
    DEVIATION D1: alpha_bar_i is a ratio of numerator/denominator EMAs over
    (k_accepted, tokens_attempted=min(k+1, K)) — NOT an EMA of k/K, which lives
    on a different scale than per-token acceptance and systematically deflates
    the prior (E[k/K] ~= 0.70 when true per-token alpha = 0.9 at K = 6).
  - Stopping distribution over verification outcomes k in {0..K}:
      P_i(k) = (1 - alpha_hat_{i,k+1}) * prod_{j<=k} alpha_hat_{i,j}   (k < K)
      P_i(K) = prod_{j<=K} alpha_hat_{i,j}
    which telescopes to exactly 1.
  - Branch hit curve: candidate m at position k has marginal gain
      G[i,k,m] = P_i(k) * g_{i,k}(m),
    where g_{i,k}(m) is the m-th largest masked, renormalized draft probability
    at glue position k (optionally blended with an offline rank-CDF table that
    must be isotonically non-increasing in m). g is non-increasing in m, so the
    per-request hit curve (cumsum of sorted gains) is concave and greedy
    selection by topk is EXACTLY optimal.
  - Level 1 (intra_seq): one topk over [B, (K+1)*F_max] grabs the mq_len best
    marginals per request — exact integer allocation.
  - Level 2 (batch_global): request budgets maximize sum_i log(eps + P_hit_i(b))
    s.t. sum_i b_i = B_draft. log of a concave increasing curve is concave, so
    the per-branch log-marginals are decreasing and one global topk is exact.

Losslessness notes:
  - The rejected token s_{i,k+1} is masked from candidates at positions k < K
    (its residual probability is exactly 0); at k = K all tokens are eligible.
    The repo's fork helper already enforces this; the gain model must match it.
  - DEVIATION D4: n-gram fallback tokens must be declared to the verifier with
    one-hot q logits (see ``ngram_lookup`` docstring) to stay lossless at T > 0.
"""

from __future__ import annotations

import json
import os

import torch

ALPHA_CLIP_LO = 0.01
ALPHA_CLIP_HI = 0.999
EPS_LOG = 1e-4


@torch.inference_mode()
def _row_repeat_index(counts: torch.Tensor, out_len: int) -> torch.Tensor:
    """Per-row repeat_interleave(arange(K+1), counts[b]) without a Python loop.

    counts: [B, K+1] int64, each row summing to out_len.
    Returns [B, out_len] int64: for each row, position q maps to the outcome
    index k whose block of counts[b, k] slots contains q.
    """
    csum = counts.cumsum(dim=1)  # [B, K+1]
    q = torch.arange(out_len, device=counts.device)  # [out_len]
    # row_idx[b, q] = number of cumsum entries <= q  == searchsorted(csum, q, right)
    q = q.unsqueeze(0).expand(counts.shape[0], out_len).contiguous()
    return torch.searchsorted(csum, q, right=True)


@torch.inference_mode()
def beam_ranks(counts_b: torch.Tensor, k_flat: torch.Tensor, mq_len: int) -> torch.Tensor:
    """Within-outcome-block rank of each branch row (0 = the greedy sibling).

    counts_b: [B, K+1] int64; k_flat: [B, MQ] outcome index per row (from
    _row_repeat_index on the same counts). Returns [B, MQ] int64, sync-free.
    """
    csum = counts_b.cumsum(dim=1)
    block_start = csum.gather(1, k_flat) - counts_b.gather(1, k_flat)
    return torch.arange(mq_len, device=counts_b.device).unsqueeze(0) - block_start


@torch.inference_mode()
def beam_winner_keep(group_id: torch.Tensor, in_beam: torch.Tensor,
                     cum_logp: torch.Tensor, rank: torch.Tensor,
                     num_groups: int) -> torch.Tensor:
    """Keep mask over rows: every non-beam row, plus the best-cum-logp row of
    each beam group (Pillar 3 Mode A commit rule; ties -> lowest rank, i.e.
    the greedy path). group_id: [N] int64 in [0, num_groups); in_beam: [N]
    bool; cum_logp: [N] float; rank: [N] int64. Sync-free.
    """
    score = cum_logp - rank.to(cum_logp.dtype) * 1e-6
    neg = torch.finfo(score.dtype).min
    s = torch.where(in_beam, score, torch.full_like(score, neg))
    best = torch.full((num_groups,), neg, dtype=s.dtype, device=s.device)
    best.scatter_reduce_(0, group_id, s, reduce="amax", include_self=True)
    return (~in_beam) | (s >= best.gather(0, group_id))


class SpecSchedAllocator:
    """Two-level exact vectorized allocator. All state and compute on-device.

    Modes:
      - "intra_seq":     fixed budget per request (mq_len), dynamic over k.
      - "batch_global":  fixed total budget (B * mq_len), dynamic over (i, k),
                         with low-acceptance bypass (budget 0 + n-gram fill).
      - "tree_beam":     intra_seq allocation, plus Pillar 3 Mode A: dominant
                         outcomes convert sibling slots into a beam under the
                         top candidate (per-round mask in self._beam_convert;
                         greedy-gating is the caller's job, AUDIT D3).
      - "tree_reject":   same tree shape as tree_beam, but the verifier sees
                         ALL beam paths and resolves the fork with one-hot
                         multi-round rejection (Mode B, AUDIT D11) — lossless
                         at every temperature, so NO greedy gate applies.
    All keep sum of each row's counts static-shaped for the NCCL protocol and
    scratch buffers; batch_global rows may sum to anything in [0, F_max*(K+1)]
    while the batch total is exactly B * mq_len.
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
        cdf_table: torch.Tensor | None = None,
        cdf_blend: float = 0.5,
        cold_start_alpha: float = 0.7,
        beam_tau: float = 0.5,
        max_batch_size: int | None = None,
        vocab_size: int | None = None,
    ):
        assert mode in ("intra_seq", "batch_global", "tree_beam", "tree_reject"), f"unknown mode {mode}"
        self.beam_tau = beam_tau
        self._beam_convert = None  # [B, K+1] bool, set per round in tree modes
        self.K = K
        self.mq_len = mq_len  # per-request budget (and per-request row length)
        self.mode = mode
        self.candidate_scoring = os.environ.get("SSD_CANDIDATE_SCORING", "reference")
        if self.candidate_scoring not in {"reference", "fused", "compact"}:
            raise ValueError("Unknown candidate scoring mode")
        if self.candidate_scoring != "reference" and (
            mode != "intra_seq" or os.environ.get("SSD_CDF_TABLE")
            or cdf_table is not None or os.environ.get("SSD_LOG_RANKCDF")
        ):
            raise ValueError("Experimental scoring requires intra_seq without rank-CDF")
        depth_boost = float(os.environ.get("SSD_ALLOC_DEPTH_BOOST", "0"))
        if not 0 <= depth_boost < float("inf") or (depth_boost and (K == 0 or mode != "intra_seq")):
            raise ValueError("Depth boost requires finite non-negative weight and intra_seq with K > 0")
        self._depth_weights = None
        if measured_weights := os.environ.get("SSD_ALLOC_HIT_WEIGHTS"):
            weights = json.loads(measured_weights)
            if (
                depth_boost or mode != "intra_seq" or not isinstance(weights, list)
                or len(weights) != K + 1
                or any(not isinstance(weight, (int, float)) or not 0 < weight < float("inf")
                       for weight in weights)
            ):
                raise ValueError("Use one positive finite hit-value weight per stop with intra_seq")
            self._depth_weights = torch.tensor(weights, device=device, dtype=torch.float32)
        elif depth_boost:
            self._depth_weights = 1 + depth_boost * torch.arange(K + 1, device=device) / K
        # A single outcome can receive every available row. For batch-global
        # allocation the rows can come from the entire live batch.
        self.f_max = mq_len * (max_batch_size or max_seqs) if mode == "batch_global" else mq_len
        if f_max is not None:
            self.f_max = min(f_max, self.f_max)
        if vocab_size is not None:
            self.f_max = min(vocab_size - 1, self.f_max)
        if self.f_max < 1 or not 1 <= mq_len <= self.f_max * (K + 1):
            raise ValueError(f"Budget {mq_len} cannot fit {K + 1} outcomes with {self.f_max} candidates each")
        self.device = device
        self.bypass_threshold = bypass_threshold
        self.warmup_rounds = warmup_rounds
        self.beta_warmup = beta_warmup
        self.beta_steady = beta_steady
        self.cdf_blend = float(os.environ.get("SSD_CDF_BLEND", cdf_blend))
        if not 0 <= self.cdf_blend <= 1:
            raise ValueError("SSD_CDF_BLEND must be between 0 and 1")
        self.cold_start_alpha = cold_start_alpha

        # Estimator ablation (#26). SSD_ALLOC_PRIOR selects the per-depth
        # acceptance prior: rawc (SHIPPED default: uncalibrated clipped draft
        # confidence — won the 4-way ablation at B=8 and B=16, T=0 and T=0.7;
        # ᾱ is a prefix-acceptance rate, biased low, so γ-calibration
        # under-allocates depth), gamma (γ=ᾱ/c̄-calibrated live confidence —
        # the pre-ablation default, kept for A/B), gamma_ema (calibrate
        # against an EMA of mean confidence instead of this round's mean),
        # abar (level only, depth-flat). SSD_CDF_TABLE=<path.pt> loads an
        # offline-fit {"table": [nbins, F], "edges": [nbins-1] | None} when
        # the ctor got none; with edges present the blend bins entropy by
        # fixed edges instead of the legacy batch-relative rule.
        # SSD_LOG_RANKCDF=<path> accumulates (entropy-bin,
        # rank-of-target-token) counts for fitting.
        self._prior_mode = os.environ.get("SSD_ALLOC_PRIOR", "rawc")
        assert self._prior_mode in ("gamma", "gamma_ema", "abar", "rawc"), (
            f"SSD_ALLOC_PRIOR={self._prior_mode!r} unknown"
        )
        self.cdf_edges = None
        if cdf_table is None and os.environ.get("SSD_CDF_TABLE"):
            _blob = torch.load(os.environ["SSD_CDF_TABLE"], map_location="cpu")
            cdf_table = _blob["table"].float()
            if _blob.get("edges") is not None:
                self.cdf_edges = _blob["edges"].float().to(device)

        if cdf_table is not None:
            # [num_entropy_bins, F_max] empirical rank-CDF. DEVIATION D9: project
            # isotonically so increments are non-increasing in F — concavity of
            # the blended h is what makes greedy/topk exact.
            cdf_table = self._isotonic_concave(cdf_table.to(device))
        self.cdf_table = cdf_table

        # Per-sequence-slot acceptance state, keyed by seq_id % max_seqs slot.
        self.max_seqs = max_seqs
        self._ema_num = torch.full((max_seqs,), cold_start_alpha, device=device)
        self._ema_den = torch.ones(max_seqs, device=device)
        self._rounds = torch.zeros(max_seqs, dtype=torch.int64, device=device)
        # gamma_ema state: EMA of per-round mean draft confidence (0 = unseeded).
        self._ema_cbar = torch.zeros(max_seqs, device=device)
        # Rank-CDF logging state (fit pass only; ~zero cost when disabled).
        self._log_rankcdf = os.environ.get("SSD_LOG_RANKCDF")
        if self._log_rankcdf:
            self._rc_width = int(os.environ.get("SSD_RANKCDF_LOG_WIDTH", self.f_max))
            if not 1 <= self._rc_width <= (vocab_size - 1 if vocab_size else self._rc_width):
                raise ValueError("SSD_RANKCDF_LOG_WIDTH is outside the candidate vocabulary")
            self._rc_edges = torch.tensor(
                [0.1, 0.25, 0.5, 1.0, 1.75, 3.0, 5.0], device=device
            )  # 8 bins over per-position entropy (nats)
            self._rc_counts = torch.zeros(8, self._rc_width + 1, device=device)
            self._rc_cand = torch.zeros(
                max_seqs, K + 1, self._rc_width, dtype=torch.int64, device=device
            )
            self._rc_ent = torch.zeros(max_seqs, K + 1, device=device)
            self._rc_valid = torch.zeros(max_seqs, dtype=torch.bool, device=device)
            self._last_seq_slots = None
            self._rc_calls = 0
            self._rc_outcomes = torch.zeros((), dtype=torch.int64, device=device)
            self._rc_calibrate = os.environ.get("SSD_RANKCDF_CALIBRATION") == "1"
            if self._rc_calibrate:
                if self._rc_width != self.f_max:
                    raise ValueError("Calibration requires logging the exact allocation width")
                self._rc_live = torch.zeros_like(self._rc_cand, dtype=torch.float32)
                self._rc_strata = torch.zeros(16, self._rc_width + 1, device=device)
                self._rc_live_sum = torch.zeros(16, self._rc_width, device=device)
                if self.cdf_table is not None and self.cdf_blend == 0.0:
                    self._rc_zero_rows = 0
                    self._rc_zero_mismatches = torch.zeros((), dtype=torch.int64, device=device)

        # Allocation-distribution logging (SSD_ALLOC_LOG=<path>): per-round
        # sums of the model's stopping distribution P, the allocated branch
        # counts per outcome position, a [K+1, f_max+1] histogram of the
        # per-position counts, and the verifier's realized stop positions.
        # Same periodic-dump pattern as the rank-CDF logger (the draft process
        # is terminate()d at shutdown, so atexit alone never fires there).
        # Zero cost when disabled; a few sync-free device adds when enabled.
        self.trace = None
        if trace_path := os.environ.get("SSD_ARCHITECTURE_TRACE"):
            from ssd.engine.spec_sched_trace import SpecSchedTrace

            self.trace = SpecSchedTrace(trace_path)
        self._log_alloc = os.environ.get("SSD_ALLOC_LOG")
        if self._log_alloc:
            self._al_P = torch.zeros(K + 1, dtype=torch.float64, device=device)
            self._al_counts = torch.zeros(
                K + 1, dtype=torch.float64, device=device
            )
            self._al_hist = torch.zeros(K + 1, self.f_max + 1, device=device)
            self._al_stops = torch.zeros(K + 1, device=device)
            self._al_rows = 0
            self._al_calls = 0
            import atexit

            atexit.register(self._dump_alloc)

    # ------------------------------------------------------------------ state

    @staticmethod
    def _isotonic_concave(table: torch.Tensor) -> torch.Tensor:
        """Force non-increasing increments along the last dim (keeps monotone)."""
        inc = torch.diff(table, dim=-1, prepend=torch.zeros_like(table[..., :1]))
        inc = torch.cummin(inc.clamp(min=0.0), dim=-1).values
        return inc.cumsum(dim=-1)

    def reset_slot(self, slots: torch.Tensor):
        self._ema_num[slots] = self.cold_start_alpha
        self._ema_den[slots] = 1.0
        self._rounds[slots] = 0
        self._ema_cbar[slots] = 0.0
        if self._log_rankcdf:
            self._rc_valid[slots] = False

    @torch.inference_mode()
    def update_acceptance(self, seq_ids: torch.Tensor, k_accepted: torch.Tensor):
        """Update per-token acceptance EMAs from verifier feedback.

        k_accepted: number of draft tokens the verifier accepted this round, in
        [0, K]. The round exposed min(k_accepted + 1, K) Bernoulli trials
        (k acceptances then one rejection, unless all K were accepted).

        Rows with k_accepted < 0 (first round: no feedback yet) are no-ops,
        handled by masking so callers never need a `.any()` / boolean-index
        sync on the just-received feedback tensor.
        """
        # Fork-win keys (Mode B v2: k = 1000 + m) are path acceptance, not
        # spine acceptance — excluded like v1's -9 sentinel (k < 0).
        valid = (k_accepted >= 0) & (k_accepted <= self.K)  # [B]
        slots = seq_ids.long() % self.max_seqs
        k = k_accepted.to(self._ema_num.dtype).clamp(0, self.K)
        attempted = torch.clamp(k + 1.0, max=float(self.K))
        beta = torch.where(
            self._rounds[slots] < self.warmup_rounds,
            torch.full_like(k, self.beta_warmup),
            torch.full_like(k, self.beta_steady),
        )
        # Invalid rows: effective beta 1.0 -> EMA unchanged, round not counted.
        beta = torch.where(valid, beta, torch.ones_like(beta))
        self._ema_num[slots] = beta * self._ema_num[slots] + (1 - beta) * k
        self._ema_den[slots] = beta * self._ema_den[slots] + (1 - beta) * attempted
        self._rounds[slots] += valid.to(self._rounds.dtype)
        if self._log_alloc:
            self._al_stops.index_add_(
                0, k_accepted.long().clamp(0, self.K), valid.float()
            )

    def alpha_bar(self, seq_ids: torch.Tensor) -> torch.Tensor:
        slots = seq_ids.long() % self.max_seqs
        return (self._ema_num[slots] / self._ema_den[slots]).clamp(
            ALPHA_CLIP_LO, ALPHA_CLIP_HI
        )

    @torch.inference_mode()
    def log_rank_outcome(
        self,
        seq_ids: torch.Tensor,
        k_accepted: torch.Tensor,
        rec_tokens: torch.Tensor,
    ):
        """Rank-CDF fit pass: score feedback (k*, t*) against the candidate
        lists stashed by the round the feedback refers to. Sync-free: invalid
        rows contribute weight 0 instead of being boolean-indexed out."""
        if not self._log_rankcdf or self._last_seq_slots is None:
            return
        slots = seq_ids.long() % self.max_seqs
        valid = (
            (k_accepted >= 0) & (k_accepted <= self.K) & self._rc_valid[slots]
        )
        k = k_accepted.long().clamp(0, self.K)
        cand = self._rc_cand[slots, k]
        hitpos = cand == rec_tokens.long().unsqueeze(1)
        rank = hitpos.float().argmax(dim=1)
        rank = torch.where(
            hitpos.any(dim=1), rank, torch.full_like(rank, float(self._rc_width))
        ).long()
        b = torch.bucketize(self._rc_ent[slots, k], self._rc_edges)
        idx = b * (self._rc_width + 1) + rank
        self._rc_counts.view(-1).index_add_(0, idx, valid.float())
        if self._rc_calibrate:
            stratum = 2 * b + (k == self.K).long()
            self._rc_strata.view(-1).index_add_(
                0, stratum * (self._rc_width + 1) + rank, valid.float()
            )
            self._rc_live_sum.index_add_(0, stratum, self._rc_live[slots, k] * valid[:, None])
        self._rc_outcomes += valid.sum()
        # Keep partial checkpoints in case the draft process exits abruptly.
        self._rc_calls += 1
        if self._rc_calls % 500 == 0:
            self._dump_rankcdf()

    def _alloc_log_add(self, P: torch.Tensor, counts: torch.Tensor):
        """Accumulate one round into the SSD_ALLOC_LOG state (sync-free)."""
        self._al_P += P.sum(0).double()
        self._al_counts += counts.sum(0).double()
        flat = (
            torch.arange(counts.shape[1], device=counts.device).unsqueeze(0)
            * (self.f_max + 1)
            + counts.clamp(max=self.f_max)
        ).reshape(-1)
        self._al_hist.view(-1).index_add_(
            0, flat, torch.ones(flat.shape, device=flat.device)
        )
        self._al_rows += counts.shape[0]
        self._al_calls += 1
        if self._al_calls % 200 == 0:
            self._dump_alloc()

    def _dump_alloc(self):  # pragma: no cover - instrumentation side effect
        try:
            torch.save(
                {
                    "P_sum": self._al_P.cpu(),
                    "counts_sum": self._al_counts.cpu(),
                    "counts_hist": self._al_hist.cpu(),
                    "stops": self._al_stops.cpu(),
                    "rows": self._al_rows,
                    "K": self.K,
                    "f_max": self.f_max,
                },
                self._log_alloc,
            )
            print(f"[spec_sched] alloc-distribution log saved to {self._log_alloc}")
        except Exception as e:
            print(f"[spec_sched] alloc log dump failed: {e}")

    def _dump_rankcdf(self, final=False):  # pragma: no cover - fit-pass side effect
        try:
            diagnostics = {}
            if self._rc_calibrate:
                diagnostics = {"stratum_counts": self._rc_strata.cpu(),
                               "live_cdf_sum": self._rc_live_sum.cpu()}
                if self.cdf_table is not None and self.cdf_blend == 0.0:
                    diagnostics.update(zero_checked_rows=self._rc_zero_rows,
                                       zero_mismatched_rows=int(self._rc_zero_mismatches.item()))
            torch.save(
                {
                    "counts": self._rc_counts.cpu(),
                    "edges": self._rc_edges.cpu(),
                    "f_max": self._rc_width,
                    "valid_outcomes": int(self._rc_outcomes.item()),
                    "feedback_calls": self._rc_calls,
                    "final": final,
                    **diagnostics,
                },
                self._log_rankcdf,
            )
            print(f"[spec_sched] rank-CDF counts saved to {self._log_rankcdf}")
        except Exception as e:
            if final:
                raise
            print(f"[spec_sched] rank-CDF dump failed: {e}")

    # ------------------------------------------------------------ probability

    @torch.inference_mode()
    def stopping_distribution(
        self, alpha_hat: torch.Tensor
    ) -> torch.Tensor:
        """alpha_hat: [B, K] per-token acceptance priors -> P [B, K+1].

        P[:, k] = (1 - a_{k+1}) * prod_{j<=k} a_j for k < K; P[:, K] = prod a_j.
        Telescopes to exactly 1 per row.
        """
        B, K = alpha_hat.shape
        assert K == self.K
        cum = torch.cumprod(alpha_hat, dim=1)  # [B, K], prod_{j<=k}
        ones = torch.ones(B, 1, device=alpha_hat.device, dtype=alpha_hat.dtype)
        cum_incl0 = torch.cat([ones, cum], dim=1)  # [B, K+1], prod_{j<=k}, k=0..K
        stop = cum_incl0[:, :-1] * (1.0 - alpha_hat)  # k = 0..K-1
        return torch.cat([stop, cum_incl0[:, -1:]], dim=1)  # [B, K+1]

    @torch.inference_mode()
    def calibrated_alpha(
        self, token_confidences: torch.Tensor, seq_ids: torch.Tensor
    ) -> torch.Tensor:
        """token_confidences: [B, K] draft probability of each sampled token."""
        abar = self.alpha_bar(seq_ids)  # [B]
        mean_c = token_confidences.mean(dim=1).clamp_min(1e-6)  # [B]
        mode = self._prior_mode
        if mode == "abar":  # level only: depth-flat prior
            return (
                abar.unsqueeze(1)
                .expand_as(token_confidences)
                .clamp(ALPHA_CLIP_LO, ALPHA_CLIP_HI)
            )
        if mode == "rawc":  # shape only: uncalibrated live confidence
            return token_confidences.clamp(ALPHA_CLIP_LO, ALPHA_CLIP_HI)
        if mode == "gamma_ema":
            # Calibrate against a slow EMA of mean confidence, so a genuinely
            # hard round lowers the predictions instead of being renormalized.
            slots = seq_ids.long() % self.max_seqs
            prev = self._ema_cbar[slots]
            cbar = torch.where(prev > 0, 0.85 * prev + 0.15 * mean_c, mean_c)
            self._ema_cbar[slots] = cbar
            gamma = (abar / cbar.clamp_min(1e-6)).unsqueeze(1)
            return (gamma * token_confidences).clamp(ALPHA_CLIP_LO, ALPHA_CLIP_HI)
        gamma = (abar / mean_c).unsqueeze(1)  # [B, 1]
        return (gamma * token_confidences).clamp(ALPHA_CLIP_LO, ALPHA_CLIP_HI)

    def score_candidates(self, logits):
        width = min(self.f_max, logits.size(-1) - 1) + 1
        from ssd.engine.fused_candidate_scores import candidate_scores

        return candidate_scores(logits, width)

    @torch.inference_mode()
    def candidate_gains(
        self,
        glue_logits: torch.Tensor,  # [B, K+1, V] logits after each glue token
        returned_tokens: torch.Tensor,  # [B, K+1] (recovery + K sampled tokens)
        candidate_stats=None,
    ) -> torch.Tensor:
        """Per-candidate conditional hit gains g[i, k, m], sorted desc in m.

        Masks the would-be-rejected token s_{i,k+1} at positions k < K (residual
        probability is exactly 0 there) — mirrors the fork helper's masking so
        the gain model scores the same candidate set that gets cached.
        Returns (gains [B, K+1, f_max] non-increasing in m => concave hit
        curves, cand_idx [B, K+1, f_max] the corresponding token ids desc by
        masked logit — reusable as the fork-token topk, token_conf [B, K] the
        draft probability of each spec token s_{k+1} = exp(s_logit - lse) —
        the same full-V lse, so callers need no second logsumexp pass).

        Ledger 17: single full-vocab pass. Instead of clone + scatter(-inf) +
        a second logsumexp over the masked tensor, take topk(f_max+1) and the
        unmasked logsumexp ONCE, then correct analytically:
          lse_masked = lse + log1p(-exp(logit_s - lse))
        and drop the masked token from the candidate list where it appears.
        """
        logits = glue_logits  # no clone, no full-V fp32 materialization
        width = min(self.f_max, logits.size(-1) - 1)
        if width < 1 or width * (self.K + 1) < self.mq_len:
            raise ValueError("Draft vocabulary cannot supply enough distinct candidates for the row budget")
        if self.candidate_scoring == "reference":
            topv, topi = torch.topk(logits, width + 1, dim=-1)
            topv = topv.float()
            lse = torch.logsumexp(logits.float(), dim=-1, keepdim=True)
        else:
            topv, topi, normalizer = (
                self.score_candidates(logits) if candidate_stats is None else candidate_stats[:3]
            )
            lse = normalizer.unsqueeze(-1)

        # masked token per position: s_{k+1} at k<K; nothing at k=K
        s_tok = returned_tokens[:, 1:]  # [B, K]
        s_logit = (
            logits[:, :-1, :].gather(2, s_tok.unsqueeze(2)).float()
            if candidate_stats is None else candidate_stats[3]
        )
        lse_masked = lse.clone()
        delta = s_logit - lse[:, :-1]
        token_conf = torch.exp(delta).squeeze(2)  # [B, K] p_draft(s_{k+1})
        delta = delta.clamp(max=-1e-7)
        lse_masked[:, :-1] = lse[:, :-1] + torch.log1p(-torch.exp(delta))

        # drop s from candidates where present (k<K): mark -inf then re-sort.
        # Keep the index permutation: the sorted candidate ids double as the
        # fork-token topk (same masking semantics), so the fork helper can skip
        # its own full-vocab clone+scatter+topk and its k_max .item() sync.
        is_s = torch.zeros_like(topv, dtype=torch.bool)
        is_s[:, :-1] = topi[:, :-1] == s_tok.unsqueeze(2)
        topv = topv.masked_fill(is_s, float("-inf"))
        topv, perm = torch.sort(topv, dim=-1, descending=True)
        cand_idx = topi.gather(2, perm)[..., :width]
        topv = topv[..., :width]
        live = torch.exp(topv - lse_masked)
        live = torch.nan_to_num(live, nan=0.0, posinf=0.0, neginf=0.0)

        if self._log_rankcdf and self._last_seq_slots is not None:
            # Stash this round's sorted candidates + per-position entropy;
            # next round's feedback (k*, t*) is scored against this stash.
            probs_l = torch.exp(logits.float() - lse)
            ent_l = -(
                probs_l * torch.where(probs_l > 0, probs_l.log(), probs_l)
            ).sum(-1)
            if self._rc_width > width:
                # Keep the exact allocation prefix, including ties, then extend
                # it with ranked candidates that the allocator did not inspect.
                remaining = logits.clone()
                remaining.scatter_(2, cand_idx, float("-inf"))
                remaining[:, :-1].scatter_(2, s_tok.unsqueeze(2), float("-inf"))
                tail = remaining.topk(self._rc_width - width, dim=2).indices
                logged_candidates = torch.cat((cand_idx, tail), dim=2)
            else:
                logged_candidates = cand_idx[..., :self._rc_width]
            self._rc_cand[self._last_seq_slots] = logged_candidates
            if self._rc_calibrate:
                self._rc_live[self._last_seq_slots] = live.cumsum(dim=-1)
            self._rc_ent[self._last_seq_slots] = ent_l
            self._rc_valid[self._last_seq_slots] = True

        if self.cdf_table is None:
            return live, cand_idx, token_conf

        # Blend with offline rank-CDF table indexed by step entropy bin.
        probs = torch.exp(logits - lse)
        ent = -(probs * torch.where(probs > 0, probs.log(), probs)).sum(-1)
        nbins = self.cdf_table.shape[0]
        if self.cdf_edges is not None:
            # Offline-fit table carries its own fixed entropy edges (nats).
            bins = torch.bucketize(ent, self.cdf_edges).clamp(0, nbins - 1)
        else:
            bins = (ent / (ent.max().clamp_min(1e-6)) * (nbins - 1)).long().clamp(0, nbins - 1)
        table_h = self.cdf_table[bins][..., :width]
        table_g = torch.diff(
            table_h, dim=-1, prepend=torch.zeros_like(table_h[..., :1])
        )
        # A fitted table supplies no empirical increment beyond its last rank.
        blended = (1 - self.cdf_blend) * live
        blended[..., :table_g.shape[-1]] += self.cdf_blend * table_g
        if self._log_rankcdf and self._rc_calibrate and self.cdf_blend == 0.0:
            # Fork IDs and stopping probabilities use the same inputs in
            # both paths. Identical gains therefore give the same allocation.
            self._rc_zero_rows += live.shape[0]
            self._rc_zero_mismatches += (blended != live).any(dim=(1, 2)).sum()
        return blended, cand_idx, token_conf

    # -------------------------------------------------------------- allocation

    @torch.inference_mode()
    def allocate(
        self,
        glue_logits: torch.Tensor,  # [B, K+1, V]
        returned_tokens: torch.Tensor,  # [B, K+1]
        token_confidences: torch.Tensor | None,  # [B, K]; None -> computed
        seq_ids: torch.Tensor,  # [B]
        candidate_stats=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute this round's fan-out.

        Returns (counts, bypass, fork_idx):
          counts: [B, K+1] int64 branches per outcome position. In intra_seq
                  mode every row sums to mq_len. In batch_global mode the batch
                  total sums to B * mq_len and bypassed rows sum to 0.
          bypass: [B] bool — rows that should be filled by n-gram fallback.
          fork_idx: [B, K+1, f_max] candidate token ids desc by masked logit —
                  the fork helper's topk, computed once here.
        """
        B = glue_logits.shape[0]
        Kp1 = self.K + 1

        if self._log_rankcdf:
            self._last_seq_slots = seq_ids.long() % self.max_seqs
        g, fork_idx, conf = self.candidate_gains(glue_logits, returned_tokens, candidate_stats)
        if token_confidences is None:
            token_confidences = conf  # same exp(s_logit - lse), computed once
        alpha_hat = self.calibrated_alpha(token_confidences, seq_ids)  # [B, K]
        P = self.stopping_distribution(alpha_hat)  # [B, K+1]
        width = g.shape[-1]
        weighted_P = P if self._depth_weights is None else P * self._depth_weights
        G = (weighted_P.unsqueeze(-1) * g).reshape(B, Kp1 * width)

        if self.mode in ("intra_seq", "tree_beam", "tree_reject"):
            # Uniform budget: pass the Python int so no .item() sync is needed
            # (the old torch.full + budgets.max().item() drained the stream
            # every round — ~3.6 ms CPU block measured in the alloc section).
            counts = self._level1_counts(G, None, uniform_budget=self.mq_len)
            bypass = torch.zeros(B, dtype=torch.bool, device=G.device)
            if self.mode in ("tree_beam", "tree_reject"):
                # Pillar 3 Mode A: outcomes holding W>=3 slots whose top
                # candidate dominates (2nd gain < tau * 1st) convert slots
                # 3..W (ranks >= 2) from sibling guesses into a beam under
                # candidate 1 — the first TWO sibling guesses are always kept
                # (measured: converting rank 1 too cost hit rate 0.90->0.77,
                # a net loss). Stored as per-round state (same idiom as
                # config._current_counts_b); the caller must AND it with its
                # per-request greedy mask (AUDIT D3).
                self._beam_convert = counts >= 3
                if width >= 3:
                    g3 = G.view(B, Kp1, width)
                    self._beam_convert &= g3[:, :, 1] < self.beam_tau * g3[:, :, 0]
            if self._log_alloc:
                self._alloc_log_add(P, counts)
            if self.trace is not None:
                self.trace.record(seq_ids, glue_logits, returned_tokens, fork_idx, g, P, counts)
            return counts, bypass, fork_idx

        # batch_global: Level 1 curves + Level 2 log-utility knapsack.
        # Bypass never fires before the acceptance EMA has warmup data — a
        # single universal-miss round (k=0 for every row, e.g. round 1 with an
        # empty cache) would otherwise crater every alpha below threshold and
        # bypass the whole batch (found as a device-side assert, ledger #10).
        slots = seq_ids.long() % self.max_seqs
        warm = self._rounds[slots] >= self.warmup_rounds
        bypass = warm & (self.alpha_bar(seq_ids) < self.bypass_threshold)  # [B]
        B_draft = B * self.mq_len
        b_cap = min(width * Kp1, B_draft)

        # #13 overhead trim: one sort shared with _level1_counts (was a sort
        # here + a full-width topk there), and the log-curve chain fused to
        # sub/div/log1p — exactly log(hit_curve_b) - log(hit_curve_{b-1})
        # with hit_curve_{-1} = EPS_LOG (prev[:,0] == EPS_LOG by algebra),
        # finite by construction (vals >= 0, prev >= EPS_LOG), so the old
        # cat/log/diff/nan_to_num chain's guards are structural here.
        vals, order = torch.sort(G, dim=1, descending=True)  # [B, (K+1)*f_max]
        vals_c = vals[:, :b_cap]
        hit_curve = EPS_LOG + torch.cumsum(vals_c, dim=1)  # [B, b_cap], concave
        prev = hit_curve - vals_c
        delta_log = torch.log1p(vals_c / prev)  # [B, b_cap], decreasing in b
        # Finite penalty, NOT -inf: the batch total must be EXACTLY B_draft
        # (the ragged engine maps bake output_size = B*MQ_LEN), so bypassed
        # rows are deprioritized — funded only when non-bypassed capacity
        # runs short — never excluded in a way that shrinks the total.
        delta_log = delta_log.masked_fill(bypass.unsqueeze(1), -1e30)

        _bg_obj = os.environ.get("SSD_BG_OBJ")
        if _bg_obj in ("flat", "flat_cal"):
            if _bg_obj == "flat_cal":
                # Calibration-lite: deflate each row's predicted gains by its
                # realized-vs-predicted acceptance ratio (both tracked online)
                # so cross-row LEVELS become comparable. Only meaningful for
                # the sum objective — log-differences are scale-invariant, so
                # per-row multiplicative calibration cannot move the log
                # allocation at all (which also means the unfloored collapse
                # was the log objective over-feeding DIFFUSE rows' relative
                # marginals, not sharp rows' inflated levels).
                pred = token_confidences.mean(dim=1).clamp_min(1e-3)   # [B]
                ratio = (self.alpha_bar(seq_ids) / pred).clamp(0.25, 4.0)
                G = G * ratio.unsqueeze(1)
            # ABLATION: flat-sum objective — one global topk over the raw
            # per-slot gains (optimal for sum-of-hit-value IF cross-row gain
            # calibration held; contrast with log [bgL2 cells] and log+floor
            # [bgF cells/default]). Picks (row, k, rank) slots directly;
            # prefix-closed within each k-block by the gains' ordering.
            _, flat_idx = torch.topk(G.reshape(-1), k=B_draft)
            counts = torch.zeros(B, Kp1, dtype=torch.int64, device=G.device)
            rows_f = flat_idx // G.shape[1]
            k_f = (flat_idx % G.shape[1]) // width
            counts.index_put_((rows_f, k_f),
                              torch.ones_like(rows_f), accumulate=True)
            return counts, bypass, fork_idx

        # Hedging floor (measured 2026-11-01: the unconstrained knapsack
        # over-concentrates — batch hit rate fell 0.83 -> 0.67-0.71 and tok/s
        # -17..-19% in every cell. The gain model over-credits deep hedges on
        # favored rows while starved rows' recovery misses dominate). Every
        # row keeps `floor` rows unconditionally; the knapsack redistributes
        # only the surplus, picking from each row's marginal curve BEYOND its
        # floor. Totals stay exactly B_draft.
        floor = min(self.K + 1, self.mq_len)
        surplus = B_draft - B * floor
        budgets = torch.full((B,), floor, dtype=torch.int64, device=G.device)
        if surplus > 0:
            free = delta_log[:, floor:]  # marginals past the floor
            _, flat_idx = torch.topk(free.reshape(-1), k=surplus)
            budgets.scatter_add_(
                0, flat_idx // free.shape[1],
                torch.ones_like(flat_idx, dtype=torch.int64),
            )
        counts = self._level1_counts(G, budgets, sorted_idx=order)
        if self._log_alloc:
            self._alloc_log_add(P, counts)
        return counts, bypass, fork_idx

    @torch.inference_mode()
    def _level1_counts(self, G: torch.Tensor, budgets: torch.Tensor | None,
                       uniform_budget: int | None = None,
                       sorted_idx: torch.Tensor | None = None) -> torch.Tensor:
        """Exact per-request allocation of `budgets[i]` branches by marginal gain.

        G: [B, (K+1)*f_max] flattened marginal gains; within each k-block gains
        are non-increasing in m, so taking the top-b entries per row yields a
        valid (prefix-closed) allocation. Returns counts [B, K+1].

        uniform_budget: every row gets exactly this many branches — the
        intra_seq fast path, fully sync-free (no .item()).
        """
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
        # Static full-width topk (G is only (K+1)*f_max wide): no
        # budgets.max().item() sync on the draft loop. The bg caller already
        # sorted G for its hit curves and shares the order (#13 trim).
        if sorted_idx is not None:
            idx = sorted_idx
        else:
            _, idx = torch.topk(G, k=G.shape[1], dim=1)  # [B, (K+1)*f_max]
        keep = (
            torch.arange(idx.shape[1], device=G.device).unsqueeze(0)
            < budgets.unsqueeze(1)
        )
        k_of_idx = idx // width  # outcome position of each selected branch
        ones = torch.ones_like(k_of_idx)
        counts.scatter_add_(1, k_of_idx.masked_fill(~keep, 0),
                            ones.masked_fill(~keep, 0))
        return counts


@torch.inference_mode()
def ngram_lookup(
    token_ids: torch.Tensor,  # [B, L] verified token history (left-aligned)
    lens: torch.Tensor,  # [B] valid lengths
    suffix_last: torch.Tensor,  # [B] the newly verified bonus token t*
    K: int,
    max_n: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-stall n-gram prompt-lookup fallback (vectorized, draft GPU).

    Finds the longest n-gram (n in {max_n..1}) equal to the history suffix
    ending at t*, earlier in the history, and copies the following K tokens.
    Returns (tokens [B, K], found [B] bool). Rows with found=False should keep
    whatever other fallback the caller uses.

    Losslessness (DEVIATION D4): tokens produced here are a DETERMINISTIC
    proposal, so the verifier must treat q as one-hot at these tokens — then
    acceptance prob is min(1, p(s)/1) = p(s) and the residual is p with s
    masked, which composes to exactly p_target. Callers must emit one-hot
    q-logits for n-gram-filled rows (greedy/T=0 ignores q entirely).
    """
    B, L = token_ids.shape
    device = token_ids.device
    out = torch.zeros(B, K, dtype=token_ids.dtype, device=device)
    found = torch.zeros(B, dtype=torch.bool, device=device)

    # Append t* logically: history_b = token_ids[b, :lens[b]] + [t*_b].
    hist = torch.cat([token_ids, torch.zeros(B, 1, dtype=token_ids.dtype, device=device)], dim=1)
    hist[torch.arange(B, device=device), lens] = suffix_last
    hlens = lens + 1

    for n in range(max_n, 0, -1):
        todo = (~found) & (hlens >= n + 1)
        if not todo.any():
            continue
        rows = todo.nonzero(as_tuple=True)[0]
        for b in rows.tolist():  # bounded loop; B is small and this is the slow-path
            hl = int(hlens[b])
            h = hist[b, :hl]
            pat = h[hl - n:]
            # candidate start positions strictly before the suffix occurrence
            starts = torch.arange(0, hl - n, device=device)
            if starts.numel() == 0:
                continue
            windows = h.unfold(0, n, 1)[: hl - n]  # [hl-n, n]
            match = (windows == pat.unsqueeze(0)).all(dim=1)
            if match.any():
                # latest match wins (most recent context)
                s = int(match.nonzero(as_tuple=True)[0][-1]) + n
                take = min(K, hl - s)
                if take > 0:
                    out[b, :take] = h[s: s + take]
                    if take < K:
                        out[b, take:] = h[hl - 1]  # pad with last token
                    found[b] = True
    return out, found
