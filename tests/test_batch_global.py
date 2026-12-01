"""Ledger #10: batch_global ragged-row machinery + n-gram fallback.

Run: pytest tests/test_batch_global.py -q   (CPU)
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssd.engine.spec_sched import SpecSchedAllocator, _row_repeat_index  # noqa: E402
from ssd.utils.async_helpers.async_spec_helpers import ngram_lookup_fill  # noqa: E402


def _ragged_maps(counts, MQ):
    """The draft_runner's ragged b_flat / k_flat / within-row formulas."""
    B, Kp1 = counts.shape
    row_totals = counts.sum(dim=1)
    b_flat = torch.repeat_interleave(
        torch.arange(B, dtype=torch.int64), row_totals, output_size=B * MQ)
    k_flat = torch.repeat_interleave(
        torch.arange(Kp1, dtype=torch.int64).repeat(B), counts.reshape(-1),
        output_size=B * MQ)
    row_offsets = row_totals.cumsum(0) - row_totals
    within = (torch.arange(B * MQ, dtype=torch.int64)
              - torch.repeat_interleave(row_offsets, row_totals, output_size=B * MQ))
    return b_flat, k_flat, within


def test_ragged_maps_reduce_to_uniform():
    """With per-row sums == MQ, the ragged formulas must equal the uniform
    machinery (_row_repeat_index + expand)."""
    B, K, MQ = 4, 6, 21
    counts = torch.tensor([[3, 3, 3, 3, 3, 3, 3]] * B, dtype=torch.int64)
    b_flat, k_flat, within = _ragged_maps(counts, MQ)
    b_ref = torch.arange(B, dtype=torch.int64)[:, None].expand(B, MQ).flatten()
    k_ref = _row_repeat_index(counts, MQ).flatten()
    assert torch.equal(b_flat, b_ref)
    assert torch.equal(k_flat, k_ref)
    assert torch.equal(within, torch.arange(MQ).repeat(B))


def test_ragged_maps_varied_counts():
    """Varied per-row totals (incl. a bypassed row) keep the fixed batch total
    and row-major (b, k, rank) ordering."""
    MQ = 21
    counts = torch.tensor([
        [8, 5, 3, 2, 1, 1, 1],   # 21
        [0, 0, 0, 0, 0, 0, 0],   # bypassed
        [10, 10, 8, 5, 5, 3, 1],  # 42 (took the bypassed row's budget)
        [6, 5, 4, 3, 2, 1, 0],   # 21
    ], dtype=torch.int64)
    B = counts.shape[0]
    assert counts.sum() == B * MQ
    b_flat, k_flat, within = _ragged_maps(counts, MQ)
    assert b_flat.shape == (B * MQ,)
    # reference by explicit loops
    b_ref, k_ref, w_ref = [], [], []
    for b in range(B):
        w = 0
        for k in range(counts.shape[1]):
            for _ in range(int(counts[b, k])):
                b_ref.append(b)
                k_ref.append(k)
                w_ref.append(w)
                w += 1
    assert b_flat.tolist() == b_ref
    assert k_flat.tolist() == k_ref
    assert within.tolist() == w_ref


def test_batch_global_allocator_invariants():
    """allocate() in batch_global: batch total exactly B*mq_len, bypassed rows
    zero, per-row counts within f_max."""
    torch.manual_seed(0)
    B, K, MQ, V = 4, 6, 21, 64
    alloc = SpecSchedAllocator(max_seqs=16, K=K, mq_len=MQ, device="cpu",
                               mode="batch_global", f_max=12,
                               bypass_threshold=0.0)  # no bypass this test
    logits = torch.randn(B, K + 1, V)
    toks = torch.randint(0, V, (B, K + 1))
    counts, bypass, fork_idx = alloc.allocate(logits, toks, None,
                                              torch.arange(B))
    assert int(counts.sum()) == B * MQ
    assert (counts <= 12).all()
    assert fork_idx.shape[:2] == (B, K + 1)


def test_batch_global_total_survives_universal_miss():
    """The round-1 universal miss (k=0 for every row) cratered every alpha
    below the bypass threshold and zeroed the whole batch's budget — the
    device-assert bug (ledger #10). The total must hold B*mq_len through
    warmup, mass-bypass, and the all-bypassed regime."""
    torch.manual_seed(1)
    B, K, MQ, V = 8, 6, 21, 64
    alloc = SpecSchedAllocator(max_seqs=64, K=K, mq_len=MQ, device="cpu",
                               mode="batch_global", f_max=8)
    sid = torch.arange(B)
    # round 1 feedback: masked, then universal miss (k=0) for many rounds —
    # alphas sink below threshold for every row
    alloc.update_acceptance(sid, torch.full((B,), -2))
    for _ in range(10):
        logits = torch.randn(B, K + 1, V)
        toks = torch.randint(0, V, (B, K + 1))
        counts, bypass, _ = alloc.allocate(logits, toks, None, sid)
        assert int(counts.sum()) == B * MQ, \
            (int(counts.sum()), bypass.tolist(), counts.sum(1).tolist())
        alloc.update_acceptance(sid, torch.zeros(B, dtype=torch.int64))
    # by now rows are warm and low-alpha: bypass may fire, total must hold
    logits = torch.randn(B, K + 1, V)
    toks = torch.randint(0, V, (B, K + 1))
    counts, bypass, _ = alloc.allocate(logits, toks, None, sid)
    assert int(counts.sum()) == B * MQ
    assert bool(bypass.any()), "low-alpha warm rows should bypass"


def _row_curves(alloc, G):
    """Per-row concave value curves V_i(b) the Level-2 objective is built on
    (same construction as allocate: sorted-gain prefix sums + EPS)."""
    B = G.shape[0]
    b_cap = min(alloc.f_max * (alloc.K + 1), G.shape[1])
    vals, _ = torch.sort(G, dim=1, descending=True)
    vals = vals[:, :b_cap]
    curves = 1e-9 + torch.cumsum(vals, dim=1)          # V_i(b), b = 1..b_cap
    return torch.cat([torch.full((B, 1), 1e-9), curves], dim=1)  # b = 0..b_cap


def _dp_optimal(curves, total, objective):
    """Exact DP over budget splits: maximize sum(objective(V_i(b_i))),
    sum b_i = total. Small instances only."""
    import math
    B, Bc = curves.shape[0], curves.shape[1] - 1
    f = [objective(curves[0, min(b, Bc)].item()) if b <= Bc else -math.inf
         for b in range(total + 1)]
    for i in range(1, B):
        g = [-math.inf] * (total + 1)
        for t in range(total + 1):
            for b in range(0, min(t, Bc) + 1):
                v = f[t - b] + objective(curves[i, b].item())
                if v > g[t]:
                    g[t] = v
        f = g
    return f[total]


def test_level2_log_objective_is_optimal():
    """The greedy over concave log-diffs must achieve the DP-optimal
    sum-of-log value (exactness claim of the Level-2 knapsack)."""
    import math
    torch.manual_seed(3)
    B, K, MQ, V = 3, 2, 4, 32
    alloc = SpecSchedAllocator(max_seqs=8, K=K, mq_len=MQ, device="cpu",
                               mode="batch_global", f_max=4)
    for trial in range(20):
        logits = torch.randn(B, K + 1, V) * (1 + trial % 3)
        toks = torch.randint(0, V, (B, K + 1))
        counts, _, _ = alloc.allocate(logits, toks, None, torch.arange(B))
        # Rebuild G exactly as allocate does to score the result
        g, _, conf = alloc.candidate_gains(logits, toks)
        a = alloc.calibrated_alpha(conf, torch.arange(B))
        P = alloc.stopping_distribution(a)
        G = (P.unsqueeze(-1) * g).reshape(B, (K + 1) * alloc.f_max)
        curves = _row_curves(alloc, G)
        budgets = counts.sum(1)
        achieved = sum(math.log(curves[i, int(budgets[i])].item())
                       for i in range(B))
        # DP with the floor respected (allocator reserves K+1 per row)
        floor = K + 1
        floored = curves[:, floor:]
        opt_surplus = _dp_optimal(floored, B * MQ - B * floor, math.log) \
            if B * MQ - B * floor > 0 else 0.0
        # Compare against DP over the SAME feasible set (floor..b_cap)
        assert achieved >= opt_surplus - 1e-6, (trial, achieved, opt_surplus)


def test_flat_objective_is_optimal():
    """SSD_BG_OBJ=flat: the global topk must achieve the DP-optimal SUM of
    hit values (trivially true for sorted prefix curves; verified anyway)."""
    import os as _os
    torch.manual_seed(4)
    B, K, MQ, V = 3, 2, 4, 32
    alloc = SpecSchedAllocator(max_seqs=8, K=K, mq_len=MQ, device="cpu",
                               mode="batch_global", f_max=4)
    _os.environ["SSD_BG_OBJ"] = "flat"
    try:
        for trial in range(20):
            logits = torch.randn(B, K + 1, V) * (1 + trial % 3)
            toks = torch.randint(0, V, (B, K + 1))
            counts, _, _ = alloc.allocate(logits, toks, None, torch.arange(B))
            g, _, conf = alloc.candidate_gains(logits, toks)
            a = alloc.calibrated_alpha(conf, torch.arange(B))
            P = alloc.stopping_distribution(a)
            G = (P.unsqueeze(-1) * g).reshape(B, (K + 1) * alloc.f_max)
            curves = _row_curves(alloc, G)
            budgets = counts.sum(1)
            achieved = sum(curves[i, int(budgets[i])].item() for i in range(B))
            opt = _dp_optimal(curves, B * MQ, lambda x: x)
            assert achieved >= opt - 1e-6, (trial, achieved, opt)
    finally:
        _os.environ.pop("SSD_BG_OBJ", None)


def test_ngram_lookup_fill():
    K = 4
    # "the cat sat" ... "the cat" -> should propose "sat" and what followed
    ids = [10, 11, 12, 99, 98, 10, 11, 12, 77, 66, 10, 11, 12]
    out = ngram_lookup_fill(ids, K, ngram=3)
    assert out == [77, 66, 10, 11]  # continuation of the SECOND (most recent) match
    # repeat-pad when the match sits near the end
    ids2 = [1, 2, 3, 4, 1, 2, 3]
    out2 = ngram_lookup_fill(ids2, K, ngram=3)
    assert out2 == [4, 1, 2, 3]
    # no match -> None
    assert ngram_lookup_fill([1, 2, 3, 4, 5, 6], K, ngram=3) is None
    # window respected: the only match lies outside the window
    ids3 = [5, 6, 7, 42] + [0] * 50 + [5, 6, 7]
    assert ngram_lookup_fill(ids3, K, ngram=3, window=10) is None
    assert ngram_lookup_fill(ids3, K, ngram=3, window=100) == [42, 0, 0, 0]


def _ref_sequential_bg(delta_log_raw, bypass, B_draft, policy, beta=0.0, alpha=0.0):
    """Pure-Python reference for _allocate_bg_sequential."""
    B, b_cap = delta_log_raw.shape
    n = [0] * B
    for _ in range(B_draft):
        eligible = [i for i in range(B) if n[i] < b_cap]
        if policy == "median" and beta != 0.0:
            vals = sorted(n[i] for i in eligible)
            m = len(vals)
            med = 0.5 * (vals[(m - 1) // 2] + vals[m // 2])
        elif policy == "ratio" and alpha != 0.0:
            n_max = max(n[i] for i in eligible)
        best_i = None
        best_s = float("-inf")
        for i in eligible:
            d = float(delta_log_raw[i, n[i]].item())
            if policy == "median" and beta != 0.0:
                if n[i] < med:
                    d *= (1.0 + beta)
            elif policy == "ratio" and alpha != 0.0:
                d *= 1.0 + ((n_max + 1.0) / (n[i] + 1.0)) * alpha
            if bool(bypass[i].item()):
                d = -1e30
            if d > best_s:
                best_s = d
                best_i = i
        n[best_i] += 1
    return torch.tensor(n, dtype=torch.int64)


def test_bg_experimental_policies_match_reference_and_invariants(monkeypatch):
    """Verify unfloored, median, and ratio policies match the Python reference,
    respect alpha=0/beta=0 equivalence, B=1, bypass, and deterministic ties."""
    torch.manual_seed(7)
    B, K, MQ, V = 4, 3, 8, 32
    alloc = SpecSchedAllocator(max_seqs=16, K=K, mq_len=MQ, device="cpu",
                               mode="batch_global", bypass_threshold=0.0)
    # 1. Match reference across policies (with and without bypass)
    delta = torch.sort(torch.rand(B, B * MQ), dim=1, descending=True).values
    for bypass in (
        torch.tensor([False, False, False, False]),
        torch.tensor([False, True, False, True]),
        torch.tensor([True, True, True, True]),
    ):
        for policy, beta, alpha in (
            ("unfloored", 0.0, 0.0),
            ("median", 0.0, 0.0),
            ("median", 0.10, 0.0),
            ("median", 0.20, 0.0),
            ("ratio", 0.0, 0.0),
            ("ratio", 0.0, 0.05),
            ("ratio", 0.0, 0.20),
            ("ratio", 0.0, 0.50),
        ):
            got = alloc._allocate_bg_sequential(
                delta, bypass, B * MQ, policy, beta=beta, alpha=alpha
            )
            ref = _ref_sequential_bg(
                delta, bypass, B * MQ, policy, beta=beta, alpha=alpha
            )
            assert torch.equal(got, ref), (policy, beta, alpha, bypass, got, ref)
            assert int(got.sum()) == B * MQ

    # 2. alpha=0 and beta=0 reproduce unfloored unweighted
    u_ref = alloc._allocate_bg_sequential(
        delta, torch.zeros(B, dtype=torch.bool), B * MQ, "unfloored"
    )
    assert torch.equal(
        u_ref,
        alloc._allocate_bg_sequential(
            delta, torch.zeros(B, dtype=torch.bool), B * MQ, "median", beta=0.0
        ),
    )
    assert torch.equal(
        u_ref,
        alloc._allocate_bg_sequential(
            delta, torch.zeros(B, dtype=torch.bool), B * MQ, "ratio", alpha=0.0
        ),
    )

    # 3. Exact tie-breaking by request index on equal/zero gains
    zero_delta = torch.zeros(B, B * MQ)
    got_tie = alloc._allocate_bg_sequential(
        zero_delta, torch.zeros(B, dtype=torch.bool), B * MQ, "unfloored"
    )
    assert int(got_tie.sum()) == B * MQ
    assert got_tie[0] == B * MQ  # request 0 wins all ties when delta is flat 0

    # 4. End-to-end allocate() with env vars: B=1 no-effect and dominant request
    alloc1 = SpecSchedAllocator(max_seqs=16, K=4, mq_len=6, device="cpu",
                                mode="batch_global", bypass_threshold=0.0)
    logits1 = torch.randn(1, 5, V)
    toks1 = torch.randint(0, V, (1, 5))
    for env_obj, env_b, env_a in (
        ("unfloored", "0", "0"),
        ("median", "0.20", "0"),
        ("ratio", "0", "0.50"),
    ):
        monkeypatch.setenv("SSD_BG_OBJ", env_obj)
        monkeypatch.setenv("SSD_BG_BETA", env_b)
        monkeypatch.setenv("SSD_BG_ALPHA", env_a)
        c1, _, _ = alloc1.allocate(logits1, toks1, None, torch.tensor([0]))
        assert int(c1.sum()) == 6

    # Dominant/skewed batch: unfloored can give an eligible low-gain request 0 branches
    skew_delta = torch.tensor([
        [5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01],
        [5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01],
        [5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.01],
        [0.05, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    c_skew = alloc._allocate_bg_sequential(
        skew_delta, torch.zeros(B, dtype=torch.bool), 8, "unfloored"
    )
    assert int(c_skew.sum()) == 8
    assert int(c_skew[3]) == 0
