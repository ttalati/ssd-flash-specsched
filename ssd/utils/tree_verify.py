"""Pillar 3 Mode B core: lossless multi-candidate rejection at a tree fork.

Mode A commits one beam path draft-side (greedy-gated, AUDIT D3). Mode B
ships all W candidate paths to the verifier; at the fork node the verifier
runs multi-round rejection over the W candidate tokens, lossless at ALL
temperatures: the emitted token is distributed exactly as p.

Our fork candidates are the draft's top-W tokens chosen DETERMINISTICALLY
(argsort of q), so the correct lossless proposal for round w is the one-hot
at x_w (the AUDIT D4 one-hot-q rule, generalized to W rounds) — NOT q itself
(the q-proposal variant is lossless only when candidates are sampled from q
without replacement, which ours are not):

    r <- p
    for w in 1..W:  accept x_w with prob r(x_w)
                    on reject: r(x_w) <- 0; r <- r / sum(r)
    all rejected -> sample recovery ~ r

Single-round identity: P(emit y) = r(x)[y=x] + (1 - r(x)) * r(y)/(1 - r(x))
for y != x  =  r(y). Induction over rounds gives emit ~ p exactly. At T=0,
p is one-hot so this degenerates to: accept the candidate equal to argmax(p),
else recovery = argmax(p) — exact greedy. Monte Carlo check in
tests/test_tree_verify.py.
"""

import torch


@torch.inference_mode()
def multi_candidate_accept(
    probs_p: torch.Tensor,     # [B, V] target distribution at the fork
    cands: torch.Tensor,       # [B, W] distinct candidate tokens (draft top-W)
    temps: torch.Tensor,       # [B] target temperatures (0 => greedy)
    rand: torch.Tensor | None = None,  # [B, W] uniforms (tests pass fixed)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (chosen [B] int64 in [0, W) or -1 if all rejected,
                recovery [B] int64 — valid only where chosen == -1)."""
    B, V = probs_p.shape
    W = cands.shape[1]
    device = probs_p.device
    if rand is None:
        rand = torch.rand(B, W, device=device)

    # ---- greedy rows: exact argmax compare
    greedy = temps == 0
    argmax_p = probs_p.argmax(dim=-1)                       # [B]
    greedy_match = cands == argmax_p.unsqueeze(1)           # [B, W]
    greedy_any = greedy_match.any(dim=1)
    first_match = greedy_match.float().argmax(dim=1).long()
    neg1 = torch.full((B,), -1, dtype=torch.int64, device=device)
    greedy_choice = torch.where(greedy_any, first_match, neg1)

    # ---- sampled rows: W rounds, one-hot proposals, residual masking
    r = probs_p.clone().float()
    r = r / r.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    chosen = neg1.clone()
    for w in range(W):
        x = cands[:, w].unsqueeze(1)                        # [B, 1]
        r_x = r.gather(1, x).squeeze(1)                     # accept prob
        take = (chosen < 0) & (rand[:, w] <= r_x)
        chosen = torch.where(take, torch.full_like(chosen, w), chosen)
        open_ = (chosen < 0).unsqueeze(1)
        r_masked = r.scatter(1, x, 0.0)
        r_masked = r_masked / r_masked.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        r = torch.where(open_, r_masked, r)
    rec_sampled = torch.multinomial(r + 1e-20, 1).squeeze(1)

    chosen_out = torch.where(greedy, greedy_choice, chosen)
    recovery = torch.where(greedy, argmax_p, rec_sampled)
    return chosen_out, recovery
