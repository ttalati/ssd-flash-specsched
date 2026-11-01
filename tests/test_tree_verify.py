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
