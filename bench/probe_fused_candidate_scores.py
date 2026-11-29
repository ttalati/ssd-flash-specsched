"""Probe tiled candidate ranking and normalization on vocabulary logits."""
import argparse
from pathlib import Path
import sys

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ssd.engine.fused_candidate_scores import candidate_scores


def baseline(logits, width):
    values, ids = logits.topk(width, dim=-1)
    return values.float(), ids, torch.logsumexp(logits.float(), dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logits", help="Optional captured CPU tensor with vocabulary in the last dimension")
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--width", type=int, default=9)
    args = parser.parse_args()
    torch.manual_seed(17)
    if args.logits:
        captured = torch.load(args.logits, map_location="cpu", weights_only=True)
        logits = captured.cuda().flatten(0, -2).contiguous()
    else:
        logits = torch.randn(args.rows, args.vocab, device="cuda", dtype=torch.bfloat16)
    values, ids, norms = candidate_scores(logits, args.width)
    expected, expected_ids, expected_norms = baseline(logits, args.width)
    torch.testing.assert_close(values, expected, rtol=0, atol=0)
    torch.testing.assert_close(norms, expected_norms, rtol=0, atol=5e-6)
    assert torch.equal(values, logits.gather(-1, ids).float())
    print({"shape": list(logits.shape), "width": args.width, "captured": bool(args.logits),
           "rows_with_different_topk_ids": int((ids != expected_ids).any(dim=-1).sum()),
           "baseline_ms": triton.testing.do_bench_cudagraph(lambda: baseline(logits, args.width)),
           "tiled_ms": triton.testing.do_bench_cudagraph(lambda: candidate_scores(logits, args.width))},
          flush=True)


if __name__ == "__main__":
    main()
