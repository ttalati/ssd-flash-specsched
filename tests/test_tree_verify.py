"""Mode B core math: multi-candidate rejection must be exactly lossless.

Run: pytest tests/test_tree_verify.py -q   (CPU)
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssd.utils.tree_verify import multi_candidate_accept  # noqa: E402


def test_greedy_rows_exact_argmax():
    p = torch.tensor([[0.1, 0.7, 0.2], [0.5, 0.3, 0.2]])
    temps = torch.zeros(2)
    # row 0: argmax=1 is candidate 0 -> chosen 0; row 1: argmax=0 absent -> -1
    cands = torch.tensor([[1, 2], [1, 2]])
    chosen, rec = multi_candidate_accept(p, cands, temps)
    assert chosen.tolist() == [0, -1]
    assert rec[1].item() == 0  # recovery = argmax(p)


def test_single_candidate_matches_chain_rule():
    """W=1 with one-hot proposal: accept prob must be exactly p(x)."""
    torch.manual_seed(0)
    B, V, n = 1, 5, 20000
    p = torch.softmax(torch.randn(V), dim=0).unsqueeze(0)
    x = 3
    cands = torch.tensor([[x]])
    temps = torch.ones(1)
    hits = 0
    rand = torch.rand(n, 1)
    for i in range(n):
        chosen, _ = multi_candidate_accept(p, cands, temps, rand=rand[i:i + 1])
        hits += int(chosen.item() == 0)
    emp = hits / n
    assert abs(emp - p[0, x].item()) < 0.02, (emp, p[0, x].item())


def test_monte_carlo_losslessness():
    """Emitted token (accepted candidate or recovery) must be ~ p exactly."""
    torch.manual_seed(1)
    V, W, n = 8, 3, 60000
    p = torch.softmax(torch.randn(V) * 1.5, dim=0)
    q = torch.softmax(torch.randn(V) * 1.5, dim=0)
    cands_row = q.topk(W).indices  # deterministic top-W, as the beam does
    temps = torch.ones(n)
    P = p.unsqueeze(0).expand(n, V)
    C = cands_row.unsqueeze(0).expand(n, W)
    chosen, rec = multi_candidate_accept(P, C, temps)
    emitted = torch.where(chosen >= 0,
                          C.gather(1, chosen.clamp(min=0).unsqueeze(1)).squeeze(1),
                          rec)
    counts = torch.bincount(emitted, minlength=V).float() / n
    # total variation distance between empirical and p
    tv = 0.5 * (counts - p).abs().sum().item()
    assert tv < 0.015, (tv, counts.tolist(), p.tolist())


def test_composed_fork_losslessness():
    """The WIRED composition (AUDIT D11): spine ratio-accept at the fork
    position -> on rejection, one-hot rounds over the beam candidates against
    verify()'s returned residual -> recovery from the masked residual. The
    emitted token at the fork position must be distributed exactly as p."""
    from ssd.utils.verify import verify

    torch.manual_seed(3)
    V, W, n = 8, 3, 60000
    K = 2  # spine length; fork is at spine position 0
    logits_p_row = torch.randn(V) * 1.5
    logits_q_row = torch.randn(V) * 1.5
    p = torch.softmax(logits_p_row, dim=0)
    q = torch.softmax(logits_q_row, dim=0)
    # Beam candidates = draft top-(W-1) EXCLUDING rank 0 (ranks 1..W-1 mirror
    # the engine, where rank-0 is the spine and rank-1 stays a sibling; any
    # deterministic choice is lossless, so testing ranks 1,2 is fine).
    beam = q.topk(W).indices[1:]

    B = 500
    emitted = []
    for _ in range(n // B):
        # Spine token sampled from q (as the tree decode does at T>0).
        x1 = torch.multinomial(q.expand(B, V), 1)  # [B, 1]
        spec = torch.cat([torch.zeros(B, 1, dtype=torch.int64), x1,
                          torch.zeros(B, 1, dtype=torch.int64)], dim=1)  # [r, x1, x2]
        logits_p_b = logits_p_row.expand(B, 1, V)
        logits_p_full = torch.cat(
            [logits_p_b, torch.randn(B, K, V)], dim=1)  # positions 1.. junk
        logits_q_full = torch.cat(
            [logits_q_row.expand(B, 1, V), torch.randn(B, K - 1, V)], dim=1)
        temps = torch.ones(B)
        sufs, recs, accept_until, resid = verify(
            logits_p=logits_p_full, logits_q=logits_q_full,
            speculations=spec, temperatures_target=temps,
            temperatures_draft=temps,
            cache_hits=torch.ones(B, dtype=torch.int64),
            return_residual=True)
        au = accept_until
        # Fork: rows rejected at position 0 run the one-hot rounds.
        rej = (au == 0)
        out = x1.squeeze(1).clone()
        if rej.any():
            rows = rej.nonzero(as_tuple=True)[0]
            C = beam.unsqueeze(0).expand(rows.numel(), W - 1)
            chosen, rec_m = multi_candidate_accept(resid[rows], C, temps[rows])
            fork_emit = torch.where(
                chosen >= 0,
                C.gather(1, chosen.clamp(min=0).unsqueeze(1)).squeeze(1),
                rec_m)
            out[rows] = fork_emit
        emitted.append(out)
    emitted = torch.cat(emitted)
    counts = torch.bincount(emitted, minlength=V).float() / emitted.numel()
    tv = 0.5 * (counts - p).abs().sum().item()
    assert tv < 0.015, (tv, counts.tolist(), p.tolist())


def test_composed_fork_greedy_exactness():
    """At T=0 the composition must emit argmax(p) with certainty: spine match
    accepts, else a beam candidate equal to argmax(p) is chosen, else recovery
    = argmax(p)."""
    from ssd.utils.verify import verify

    torch.manual_seed(4)
    V, K = 8, 2
    for _ in range(50):
        logits_p_row = torch.randn(1, K + 1, V)
        amax0 = int(logits_p_row[0, 0].argmax())
        for x1 in range(3):
            spec = torch.tensor([[0, x1, 0]])
            temps = torch.zeros(1)
            sufs, recs, au, resid = verify(
                logits_p=logits_p_row, logits_q=torch.randn(1, K, V),
                speculations=spec, temperatures_target=temps,
                temperatures_draft=temps,
                cache_hits=torch.ones(1, dtype=torch.int64),
                return_residual=True)
            if int(au[0]) == 0:
                cands = torch.tensor([[amax0, (amax0 + 1) % V]])
                chosen, rec_m = multi_candidate_accept(resid, cands, temps)
                emit = (int(cands[0, chosen[0]]) if int(chosen[0]) >= 0
                        else int(rec_m[0]))
            else:
                emit = x1
            assert emit == amax0 or (int(au[0]) > 0 and x1 == amax0)


def test_all_candidates_rejected_recovery_excludes_them_only_by_chance():
    """Recovery samples from p with rejected candidates zeroed (residual)."""
    torch.manual_seed(2)
    V, W, n = 6, 2, 40000
    p = torch.softmax(torch.randn(V), dim=0)
    cands_row = torch.tensor([0, 1])
    temps = torch.ones(n)
    P = p.unsqueeze(0).expand(n, V)
    C = cands_row.unsqueeze(0).expand(n, W)
    chosen, rec = multi_candidate_accept(P, C, temps)
    rej = chosen < 0
    if rej.any():
        rec_r = rec[rej]
        assert not ((rec_r == 0) | (rec_r == 1)).any(), \
            "recovery must never emit a rejected candidate"
    # and overall emission still ~ p (same check as above, tighter not needed)
    emitted = torch.where(chosen >= 0,
                          C.gather(1, chosen.clamp(min=0).unsqueeze(1)).squeeze(1),
                          rec)
    counts = torch.bincount(emitted, minlength=V).float() / n
    tv = 0.5 * (counts - p).abs().sum().item()
    assert tv < 0.015, tv
