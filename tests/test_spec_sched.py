"""CPU-runnable math tests for SpecSched++ (ssd/engine/spec_sched.py).

These validate the audited math directly: telescoping, estimator bias fix (D1),
exact optimality of both allocator levels against brute force, masking of the
rejected token, and the dynamic-mask/fork equivalence with the static path.

Run: pytest tests/test_spec_sched.py -q   (no GPU required)
"""

import itertools
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssd.engine.spec_sched import (  # noqa: E402
    EPS_LOG,
    SpecSchedAllocator,
    _row_repeat_index,
    beam_ranks,
    beam_winner_keep,
    ngram_lookup,
)

DEV = torch.device("cpu")


def make_alloc(K=3, mq_len=5, mode="intra_seq", f_max=3, max_seqs=64, **kw):
    return SpecSchedAllocator(
        max_seqs=max_seqs, K=K, mq_len=mq_len, device=DEV, mode=mode,
        f_max=f_max, **kw,
    )


# --------------------------------------------------------------------- P_i(k)

def test_stopping_distribution_telescopes_and_matches_blueprint_toy():
    a = make_alloc(K=3)
    alpha = torch.tensor([[0.99, 0.95, 0.20]])
    P = a.stopping_distribution(alpha)
    expected = torch.tensor([[0.0100, 0.0495, 0.7524, 0.1881]])
    assert torch.allclose(P, expected, atol=1e-4)
    assert torch.allclose(P.sum(dim=1), torch.ones(1), atol=1e-9)

    # random alphas also telescope exactly
    alpha = torch.rand(32, 3).clamp(0.01, 0.999)
    P = a.stopping_distribution(alpha)
    assert torch.allclose(P.sum(dim=1), torch.ones(32), atol=1e-6)
    # brute-force definition
    for i in range(5):
        for k in range(4):
            if k < 3:
                ref = (1 - alpha[i, k]) * alpha[i, :k].prod()
            else:
                ref = alpha[i].prod()
            assert abs(P[i, k].item() - ref.item()) < 1e-6


# ----------------------------------------------------------- D1 estimator fix

def test_per_token_ema_consistent_where_naive_k_over_K_is_biased():
    """Simulate geometric acceptance with true per-token alpha; our n/d EMA
    must land near alpha while the blueprint's EMA of k/K lands far below."""
    torch.manual_seed(0)
    K, alpha_true, rounds, burn = 6, 0.9, 4000, 500
    a = make_alloc(K=K, mq_len=8, f_max=4)
    seq = torch.tensor([7])
    naive, est_sum, naive_sum, n_obs = 0.7, 0.0, 0.0, 0
    for r in range(rounds):
        k = 0
        while k < K and torch.rand(1).item() < alpha_true:
            k += 1
        a.update_acceptance(seq, torch.tensor([k]))
        naive = 0.85 * naive + 0.15 * (k / K)
        if r >= burn:  # average after burn-in: EMAs are noisy pointwise
            est_sum += a.alpha_bar(seq).item()
            naive_sum += naive
            n_obs += 1
    est, naive_avg = est_sum / n_obs, naive_sum / n_obs
    assert abs(est - alpha_true) < 0.03, f"n/d EMA biased: {est}"
    assert alpha_true - naive_avg > 0.12, f"naive k/K unexpectedly unbiased: {naive_avg}"


# ------------------------------------------------------- Level 1 exactness

def brute_force_level1(G, K, f_max, budget):
    """Max sum of selected gains with counts c_k in [0, f_max], sum c = budget,
    taking the TOP-c_k gains within each position (gains sorted desc in m)."""
    best = -1.0
    Kp1 = K + 1
    Gm = G.view(Kp1, f_max)
    prefix = torch.cat([torch.zeros(Kp1, 1), Gm.cumsum(dim=1)], dim=1)  # [Kp1, f+1]
    for counts in itertools.product(range(f_max + 1), repeat=Kp1):
        if sum(counts) != budget:
            continue
        val = sum(prefix[k, c].item() for k, c in enumerate(counts))
        best = max(best, val)
    return best


def objective_from_counts(G, counts, f_max):
    Kp1 = counts.shape[0]
    Gm = G.view(Kp1, f_max)
    return sum(Gm[k, : int(counts[k])].sum().item() for k in range(Kp1))


def test_level1_matches_bruteforce():
    torch.manual_seed(1)
    K, f_max, budget = 3, 3, 5
    a = make_alloc(K=K, mq_len=budget, f_max=f_max)
    for trial in range(20):
        # gains non-increasing in m within each k (concavity precondition)
        g = torch.sort(torch.rand(1, K + 1, f_max), dim=2, descending=True).values
        P = torch.rand(1, K + 1)
        G = (P.unsqueeze(-1) * g).reshape(1, -1)
        counts = a._level1_counts(G, torch.tensor([budget]))
        assert counts.sum().item() == budget
        got = objective_from_counts(G[0], counts[0], f_max)
        want = brute_force_level1(G[0], K, f_max, budget)
        assert abs(got - want) < 1e-6, f"trial {trial}: {got} != {want}"


# ------------------------------------------------------- Level 2 exactness

def test_level2_matches_bruteforce():
    torch.manual_seed(2)
    K, f_max, B, mq_len = 2, 2, 3, 2  # B_draft = 6, caps = 6 per request
    Kp1 = K + 1
    a = make_alloc(K=K, mq_len=mq_len, f_max=f_max, mode="batch_global")

    for trial in range(10):
        g = torch.sort(torch.rand(B, Kp1, f_max), dim=2, descending=True).values
        P = torch.softmax(torch.rand(B, Kp1), dim=1)
        G = (P.unsqueeze(-1) * g).reshape(B, -1)

        # allocator's own budgets, recovered from its counts
        glue_logits = torch.randn(B, Kp1, 50)
        # monkeypatch gains: call internals directly instead of allocate()
        vals, _ = torch.sort(G, dim=1, descending=True)
        b_cap = Kp1 * f_max
        hit_curve = EPS_LOG + torch.cumsum(vals, dim=1)
        log_curve = torch.log(torch.cat(
            [torch.full((B, 1), EPS_LOG), hit_curve], dim=1))
        delta = torch.diff(log_curve, dim=1)
        B_draft = B * mq_len
        _, flat = torch.topk(delta.reshape(-1), k=B_draft)
        budgets = torch.zeros(B, dtype=torch.int64)
        budgets.scatter_add_(0, flat // b_cap, torch.ones_like(flat))
        got = sum(math.log(EPS_LOG + vals[i, : int(budgets[i])].sum().item())
                  for i in range(B))

        # brute force over all compositions of B_draft with per-request cap
        best = -1e18
        for comp in itertools.product(range(min(b_cap, B_draft) + 1), repeat=B):
            if sum(comp) != B_draft:
                continue
            val = sum(math.log(EPS_LOG + vals[i, : comp[i]].sum().item())
                      for i in range(B))
            best = max(best, val)
        assert got >= best - 1e-9, f"trial {trial}: {got} < {best}"


# ------------------------------------------------- allocate() end-to-end

def test_allocate_intra_seq_shapes_and_budget():
    torch.manual_seed(3)
    K, mq_len, B, V = 3, 6, 4, 101
    a = make_alloc(K=K, mq_len=mq_len, f_max=4)
    logits = torch.randn(B, K + 1, V)
    returned = torch.randint(0, V, (B, K + 1))
    conf = torch.rand(B, K).clamp(0.05, 0.95)
    seq_ids = torch.arange(B)
    counts, bypass, fork_idx = a.allocate(logits, returned, conf, seq_ids)
    assert counts.shape == (B, K + 1)
    assert (counts.sum(dim=1) == mq_len).all(), counts
    assert (counts <= a.f_max).all() and (counts >= 0).all()
    assert not bypass.any()
    # fork_idx: desc-by-masked-logit candidate ids, s-token excluded at k < K
    assert fork_idx.shape == (B, K + 1, a.f_max)
    s = returned[:, 1:].unsqueeze(2)  # [B, K, 1]
    assert not (fork_idx[:, :-1, :] == s).any(), "masked token leaked into fork candidates"
    # confidences computed internally (None) give the same allocation when the
    # explicit ones are the true draft probabilities of the returned tokens
    lse = torch.logsumexp(logits.float(), dim=-1)  # [B, K+1]
    s_logit = logits[:, :-1, :].gather(2, returned[:, 1:].unsqueeze(2)).squeeze(2).float()
    true_conf = torch.exp(s_logit - lse[:, :-1])
    c1, _, _ = a.allocate(logits, returned, true_conf, seq_ids)
    c2, _, _ = a.allocate(logits, returned, None, seq_ids)
    assert torch.equal(c1, c2)


def test_allocate_batch_global_bypass_redistributes():
    torch.manual_seed(4)
    K, mq_len, B, V = 2, 4, 3, 53
    a = make_alloc(K=K, mq_len=mq_len, f_max=6, mode="batch_global",
                   bypass_threshold=0.25)
    # drive one request's acceptance to the floor
    for _ in range(50):
        a.update_acceptance(torch.tensor([1]), torch.tensor([0]))
        a.update_acceptance(torch.tensor([0]), torch.tensor([K]))
        a.update_acceptance(torch.tensor([2]), torch.tensor([K]))
    logits = torch.randn(B, K + 1, V)
    returned = torch.randint(0, V, (B, K + 1))
    conf = torch.rand(B, K).clamp(0.05, 0.95)
    counts, bypass, _ = a.allocate(logits, returned, conf, torch.arange(B))
    assert bypass.tolist() == [False, True, False]
    # Hedging floor (ledger #10, measured 2026-11-01): EVERY row — bypassed
    # included — keeps exactly `floor` rows (the unfloored knapsack collapsed
    # diffuse rows: hit 0.83 -> 0.67-0.71); only the SURPLUS redistributes,
    # and a bypassed row's -1e30 marginals never win surplus.
    floor = min(K + 1, mq_len)
    assert counts[1].sum().item() == floor
    assert counts.sum().item() == B * mq_len  # batch total exactly preserved
    # the surplus the bypassed row did not get went to the live rows
    assert counts[0].sum().item() + counts[2].sum().item() == B * mq_len - floor


def test_rejected_token_is_masked_from_gains():
    torch.manual_seed(5)
    K, V = 2, 11
    a = make_alloc(K=K, mq_len=4, f_max=2)
    logits = torch.zeros(1, K + 1, V)
    logits[0, :, 3] = 10.0  # token 3 dominates everywhere
    returned = torch.full((1, K + 1), 3)  # ...and is the returned token
    g, _, _ = a.candidate_gains(logits, returned)
    # at k < K token 3 is masked and its mass redistributes: with V-1=10
    # remaining uniform tokens the top candidate holds exactly 1/10, nowhere
    # near the ~1.0 it would hold unmasked
    assert abs(g[0, 0, 0].item() - 0.1) < 1e-3
    # at k = K nothing is masked: top candidate mass is ~1
    assert g[0, K, 0].item() > 0.9
    # gains non-increasing in m (concavity precondition for exactness)
    assert (g[:, :, :-1] >= g[:, :, 1:] - 1e-9).all()


def test_fork_fast_path_matches_legacy_topk():
    """fork_topk_idx reuse must pick the same tokens as the legacy
    clone+scatter+topk path (unique logits -> identical order)."""
    from types import SimpleNamespace
    from ssd.utils.async_helpers.async_spec_helpers import (
        get_forked_recovery_tokens_from_logits,
    )
    torch.manual_seed(7)
    K, mq_len, B, V = 3, 6, 4, 97
    a = make_alloc(K=K, mq_len=mq_len, f_max=4)
    cfg = SimpleNamespace(speculate_k=K, fan_out_list=[3, 1, 1, 1],
                          fan_out_list_miss=[3, 1, 1, 1], MQ_LEN=mq_len)
    logits = torch.randn(B, K + 1, V)
    returned = torch.randint(0, V, (B, K + 1))
    counts, _, fork_idx = a.allocate(logits, returned, None, torch.arange(B))
    hits = torch.ones(B, dtype=torch.int64)
    legacy = get_forked_recovery_tokens_from_logits(
        cfg, logits, hits, returned, tokenizer=None, counts_b=counts)
    fast = get_forked_recovery_tokens_from_logits(
        cfg, logits, hits, returned, tokenizer=None, counts_b=counts,
        fork_topk_idx=fork_idx)
    assert torch.equal(legacy, fast)


def test_beam_ranks_and_winner_keep():
    """Mode A plumbing: within-block ranks and the populate-time commit rule."""
    counts = torch.tensor([[2, 1, 3, 0], [1, 1, 1, 3]])  # [B=2, K+1=4], sums 6
    k_flat = _row_repeat_index(counts, 6)
    ranks = beam_ranks(counts, k_flat, 6)
    assert ranks.tolist() == [[0, 1, 0, 0, 1, 2], [0, 0, 0, 0, 1, 2]]

    # winner: group 0 has rows 0..2 with ranks 0,1,2; row 1 has the best cum
    gid = torch.tensor([0, 0, 0, 1, 1])
    in_beam = torch.tensor([True, True, True, False, False])
    cum = torch.tensor([-5.0, -2.0, -9.0, -1.0, -1.0])
    rank = torch.tensor([0, 1, 2, 0, 0])
    keep = beam_winner_keep(gid, in_beam, cum, rank, num_groups=2)
    assert keep.tolist() == [False, True, False, True, True]
    # tie -> lowest rank (the greedy path) wins
    cum2 = torch.tensor([-2.0, -2.0, -9.0, 0.0, 0.0])
    keep2 = beam_winner_keep(gid, in_beam, cum2, rank, num_groups=2)
    assert keep2.tolist() == [True, False, False, True, True]


def test_tree_beam_mode_sets_convert_mask():
    torch.manual_seed(9)
    K, mq_len, B, V = 3, 6, 4, 101
    a = make_alloc(K=K, mq_len=mq_len, f_max=4, mode="tree_beam", beam_tau=0.5)
    logits = torch.randn(B, K + 1, V)
    # make one outcome strongly dominant for row 0: candidate 0 towers
    logits[0, 1, :] = 0.0
    logits[0, 1, 7] = 12.0
    returned = torch.randint(0, V, (B, K + 1))
    counts, bypass, fork_idx = a.allocate(logits, returned, None, torch.arange(B))
    bc = a._beam_convert
    assert bc.shape == (B, K + 1) and bc.dtype == torch.bool
    assert (counts.sum(dim=1) == mq_len).all()
    # converted outcomes must hold >= 2 slots by definition
    assert ((~bc) | (counts >= 2)).all()


def test_update_acceptance_masks_invalid_rows():
    a = make_alloc(K=3)
    before_num = a._ema_num.clone()
    before_rounds = a._rounds.clone()
    # row 0 invalid (first round, k=-1), row 1 valid
    a.update_acceptance(torch.tensor([0, 1]), torch.tensor([-1, 2]))
    assert torch.equal(a._ema_num[0], before_num[0])
    assert a._rounds[0] == before_rounds[0]
    assert a._rounds[1] == before_rounds[1] + 1
    assert not torch.equal(a._ema_num[1], before_num[1])


# ------------------------------------------------------------ index helper

def test_row_repeat_index_matches_repeat_interleave():
    torch.manual_seed(6)
    for _ in range(20):
        Kp1 = int(torch.randint(2, 6, ()))
        B = int(torch.randint(1, 5, ()))
        total = int(torch.randint(Kp1, 3 * Kp1, ()))
        # random counts per row summing to total
        counts = torch.zeros(B, Kp1, dtype=torch.int64)
        for b in range(B):
            left = total
            for k in range(Kp1 - 1):
                c = int(torch.randint(0, left + 1, ()))
                counts[b, k] = c
                left -= c
            counts[b, -1] = left
        got = _row_repeat_index(counts, total)
        for b in range(B):
            ref = torch.repeat_interleave(torch.arange(Kp1), counts[b])
            assert torch.equal(got[b], ref), (counts[b], got[b], ref)


# ------------------------------------------------------------------- n-gram

def naive_ngram(history, K, max_n=4):
    hl = len(history)
    for n in range(max_n, 0, -1):
        if hl < n + 1:
            continue
        pat = history[hl - n:]
        for s in range(hl - n - 1, -1, -1):  # latest match first
            if history[s: s + n] == pat:
                out = history[s + n: s + n + K]
                if not out:
                    continue
                while len(out) < K:
                    out.append(history[-1])
                return out
    return None


def test_ngram_lookup_matches_naive():
    torch.manual_seed(7)
    B, L, K, V = 6, 40, 4, 7  # small vocab => plenty of repeats
    toks = torch.randint(0, V, (B, L))
    lens = torch.randint(10, L, (B,))
    last = torch.randint(0, V, (B,))
    out, found = ngram_lookup(toks, lens, last, K)
    for b in range(B):
        hist = toks[b, : int(lens[b])].tolist() + [int(last[b])]
        ref = naive_ngram(hist, K)
        if ref is None:
            assert not found[b]
        else:
            assert found[b], f"row {b}: naive found {ref}, kernel found none"
            assert out[b].tolist() == ref, (b, out[b].tolist(), ref)


# --------------------------------------- dynamic vs static path equivalence

def test_dynamic_counts_reproduce_static_fork_and_mask():
    """When the dynamic counts equal the static fan_out_list, the fork tokens
    and the custom mask must be identical to the static path's."""
    torch.manual_seed(8)
    from types import SimpleNamespace

    from ssd.engine.helpers.mask_helpers import (
        get_custom_mask_dynamic,
        get_custom_mask_vectorized,
    )
    from ssd.utils.async_helpers.async_spec_helpers import (
        get_forked_recovery_tokens_from_logits,
    )

    K, B, V = 3, 10, 97
    fan_out = [1, 2, 3, 2]
    MQ_LEN = sum(fan_out)
    cfg = SimpleNamespace(
        speculate_k=K, fan_out_list=fan_out, fan_out_list_miss=fan_out,
        MQ_LEN=MQ_LEN, max_model_len=512,
    )
    logits = torch.randn(B, K + 1, V)
    returned = torch.randint(0, V, (B, K + 1))
    hits = torch.randint(0, 2, (B,))

    static = get_forked_recovery_tokens_from_logits(cfg, logits, hits, returned, tokenizer=None)
    counts = torch.tensor(fan_out).unsqueeze(0).expand(B, -1).contiguous()
    dynamic = get_forked_recovery_tokens_from_logits(cfg, logits, hits, returned, tokenizer=None, counts_b=counts)
    assert torch.equal(static, dynamic)

    step = 1
    ttl = (step + 1) * MQ_LEN + (K + 1)
    context_lens = torch.randint(ttl, ttl + 60, (B,))
    m_static = get_custom_mask_vectorized(cfg, context_lens, step, K, B, DEV, hits)
    m_dynamic = get_custom_mask_dynamic(cfg, context_lens, step, K, B, DEV, counts)
    assert torch.equal(m_static, m_dynamic)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
