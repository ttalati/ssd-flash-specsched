"""Experimental tiled top-k and log-sum-exp for SpecSched candidate logits."""

import torch
import triton
import triton.language as tl


@triton.jit
def _score_tile(Logits, Keys, Norms, V: tl.constexpr, TILES: tl.constexpr,
                KEEP: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    index = tile * BLOCK + lane
    value = tl.load(Logits + row * V + index, index < V, other=-float("inf")).to(tl.float32)
    maximum = tl.max(value, 0)
    normalizer = tl.where(
        maximum == -float("inf"), maximum, maximum + tl.log(tl.sum(tl.exp(value - maximum), 0))
    )
    tl.store(Norms + row * TILES + tile, normalizer)

    # Monotonic FP32 encoding, with ascending token ID for equal scores.
    bits = value.to(tl.uint32, bitcast=True)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
    key = (ordered.to(tl.uint64) << 32) | (0xffffffff - index.to(tl.uint32)).to(tl.uint64)
    key = tl.sort(tl.where(index < V, key, 0), descending=True)
    tl.store(Keys + (row * TILES + tile) * KEEP + lane, key.to(tl.int64) ^ (-9223372036854775808), lane < KEEP)


def candidate_scores(logits, width, block=256):
    dimensions = logits.shape[:-1]
    vocab = logits.shape[-1]
    if not logits.is_cuda or width > block or width > vocab:
        values, ids = torch.topk(logits, width, dim=-1)
        return values.float(), ids, torch.logsumexp(logits.float(), dim=-1)
    logits = logits.reshape(-1, vocab).contiguous()
    rows = logits.shape[0]
    tiles = triton.cdiv(vocab, block)
    keys = torch.empty((rows, tiles * width), dtype=torch.int64, device=logits.device)
    norms = torch.empty((rows, tiles), dtype=torch.float32, device=logits.device)
    _score_tile[(rows, tiles)](logits, keys, norms, vocab, tiles, width, block)
    packed = torch.topk(keys, width, dim=-1).values ^ (-9223372036854775808)
    ids = (0xffffffff - (packed & 0xffffffff)).long()
    values = logits.gather(-1, ids).float().reshape(*dimensions, width)
    return values, ids.reshape(*dimensions, width), torch.logsumexp(norms, dim=-1).reshape(dimensions)
