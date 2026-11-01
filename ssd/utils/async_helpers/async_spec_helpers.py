import torch
from ssd.config import Config
from transformers import AutoTokenizer

@torch.inference_mode()
def compute_megaspec_lookahead(MQ_LEN: int, K: int) -> int:
    return K + 1 + K * MQ_LEN 

@torch.inference_mode()
def make_glue_decode_input_ids(
    draft_tokens: torch.Tensor,  # [B, K]
    rec_tokens: torch.Tensor,   # [B]
) -> torch.Tensor:
    """
    Creates glue_token_input_ids of shape [B, K+1] with recovery token first.
    """
    assert draft_tokens.shape[0] == rec_tokens.shape[0], f"Expected draft_tokens and rec_tokens to have the same number of rows, got {draft_tokens.shape[0]} and {rec_tokens.shape[0]}"
    
    # we need flat [num_ttl_q_tokens, num_q_heads, head_dim] for multi-query decode inputs 
    # all info about batch size etc goes through wrapper.plan()
    
    out = torch.cat([rec_tokens.unsqueeze(1), draft_tokens], dim=1).view(-1) # [B, K+1] -> B(K+1)
    
    return out 

def ngram_lookup_fill(token_ids: list[int], K: int, ngram: int = 3,
                      window: int = 2048) -> list[int] | None:
    """Prompt-lookup speculation for cache misses (ledger #10; the paper's own
    suggested non-neural backup). Finds the most recent earlier occurrence of
    the sequence's final `ngram` tokens within the trailing `window` and
    returns the K tokens that followed it (repeat-padded near the end).
    Deterministic proposal => the caller ships one-hot q (AUDIT D4) so the
    ratio rule stays exactly lossless. Returns None when no match."""
    n = len(token_ids)
    if n < ngram + 1:
        return None
    tail = token_ids[-ngram:]
    lo = max(0, n - window)
    for i in range(n - ngram - 1, lo - 1, -1):
        if token_ids[i:i + ngram] == tail:
            cont = list(token_ids[i + ngram: i + ngram + K])
            if not cont:
                return None
            while len(cont) < K:
                cont.append(cont[-1])
            return cont
    return None


def get_forked_recovery_tokens_from_logits(config: Config, logits: torch.Tensor, cache_hits: torch.Tensor, returned_tokens: torch.Tensor, tokenizer: AutoTokenizer, counts_b: torch.Tensor | None = None, fork_topk_idx: torch.Tensor | None = None, ragged: bool = False):
    """
    logits: Float[Tensor] of shape [B, K+1, V]
    fan_out_list: list[int] of length K+1 with per-position topk, or int to use for all positions
    counts_b: optional [B, K+1] int64 per-round dynamic fan-out (SpecSched++),
        each row summing to config.MQ_LEN; overrides the static hit/miss lists.
    fork_topk_idx: optional [B, K+1, f_max] candidate ids desc by logit with
        returned_tokens already masked out (the allocator's candidate_gains
        sort). When given with counts_b, the full-vocab clone+scatter+topk and
        the counts_b.max().item() sync below are all skipped.

    Returns:
        idxs: [B, sum(fan_out_list)]
    """
    B, _, V_actual = logits.shape
    K = config.speculate_k
    fan_out_list = config.fan_out_list
    fan_out_list_miss = config.fan_out_list_miss
    # lets scatter then repeat the temp matched expt -- we should do better
    assert cache_hits.shape == (B,), f"cache_hits must have shape (B,), got {cache_hits.shape}"
    assert logits.shape[0] == B and logits.shape[1] == K+1, f"logits must have shape (B, K+1, V), got {logits.shape}"
    assert len(fan_out_list) == K + 1, f"fan_out_list must have length K+1={K+1}, got {len(fan_out_list)}"
    assert returned_tokens.shape == (B, K+1), f"returned_tokens must have shape (B, K+1), got {returned_tokens.shape}"

    if counts_b is not None and fork_topk_idx is not None:
        # SpecSched++ fast path: reuse the allocator's sorted candidates.
        # counts_b[b, k] <= f_max by construction (each k-block holds f_max
        # candidates), so the mask never requests more than is available.
        # masked_select is row-major, so the flat order is (b, k, rank) —
        # exactly tree-row order, for uniform AND ragged (batch_global) rows.
        k_lim = fork_topk_idx.shape[-1]
        ar = torch.arange(k_lim, device=logits.device)
        mask = ar.view(1, 1, -1) < counts_b.view(B, K + 1, 1)
        idxs_sel = fork_topk_idx.masked_select(mask)
        if ragged:
            # batch_global: per-row totals vary (batch total fixed) — return flat.
            return idxs_sel
        idxs_flat = idxs_sel.view(B, -1)
        assert idxs_flat.shape == (B, sum(fan_out_list)), f"idxs_flat should be (B, MQ_LEN), got {idxs_flat.shape}"
        return idxs_flat

    # Use scatter_ to set returned tokens to -inf so we don't include those in forked tokens
    # Don't touch the last sequence position, only scatter the first K positions
    logits = logits.clone()
    logits[:, :-1, :] = logits[:, :-1, :].scatter(
        dim=2,
        index=returned_tokens[:, 1:].unsqueeze(2),
        value=float('-inf'),
    )

    # Compute top-k once at max fanout, then mask per row/position
    if counts_b is not None:
        assert counts_b.shape == (B, K + 1), f"counts_b must be [B, K+1], got {counts_b.shape}"
        k_max = int(counts_b.max().item())
        _, topk_idx = torch.topk(logits, k_max, dim=-1)  # [B, K+1, k_max]
    else:
        k_max = max(max(fan_out_list), max(fan_out_list_miss))
        _, topk_idx = torch.topk(logits, k_max, dim=-1)  # [B, K+1, k_max]

        # Build per-b, per-(K+1) counts depending on cache_hits
        hit_counts = torch.as_tensor(
            fan_out_list, device=logits.device, dtype=torch.int64)           # [K+1]
        miss_counts = torch.as_tensor(
            fan_out_list_miss, device=logits.device, dtype=torch.int64)     # [K+1]
        ch_bool = cache_hits.to(torch.bool).view(
            B, 1)                                                # [B,1]
        counts_b = torch.where(ch_bool, hit_counts.view(1, -1).expand(B, -1),
                               miss_counts.view(1, -1).expand(B, -1))                                  # [B, K+1]

    # [k_max]
    ar = torch.arange(k_max, device=logits.device)
    # [B, K+1, k_max]
    mask = ar.view(1, 1, -1) < counts_b.view(B, K + 1, 1)

    idxs_flat = topk_idx.masked_select(mask).view(
        B, -1)                                          # [B, MQ_LEN]
    assert idxs_flat.shape == (B, sum(fan_out_list)), f"idxs_flat should be (B, MQ_LEN), got {idxs_flat.shape}"

    
    # return idxs_flat, topk_idx
    return idxs_flat

 
def apply_sampler_x_rescaling(probs: torch.Tensor, sampler_x: float, F: int) -> torch.Tensor:
    """Apply sampler_x rescaling to probabilities.
    
    Args:
        probs: Probability tensor of shape [B, S, V] where S can be =1
        sampler_x: Rescaling factor for top-F probabilities
        F: Number of top probabilities to rescale
        
    Returns:
        Rescaled and renormalized probabilities
    """
    # Find topF indices with highest probs
    _, topk_indices = torch.topk(probs, F+1, dim=-1)  # [B, S, F]

    # Create a mask for topF positions
    topf_mask = torch.zeros_like(probs, dtype=torch.bool)
    topf_mask.scatter_(dim=-1, index=topk_indices, value=True)

    # Rescale topF probs by sampler_x factor
    probs = torch.where(topf_mask, probs * sampler_x, probs)

    # Renormalize to get valid distribution
    probs = probs / probs.sum(dim=-1, keepdim=True)

    return probs
