"""Flash-SSD split-attention correctness tests.

CPU tests prove the LSE-merge math exactly (split == monolithic attention).
GPU tests (skipped off-box) check the Triton Stage 2+3 kernel against the torch
reference and the merged pipeline against full attention — run these on the
A100 box BEFORE benchmarking (AUDIT_AND_DEVIATIONS.md D8).

Run: pytest tests/test_flash_ssd_attn.py -q
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ssd.engine.flash_ssd_attn import (  # noqa: E402
    FlashSSDScratchpad,
    RaggedTritonStage1,
    TritonStage1,
    merge_lse,
    ref_full_attention,
    ref_stage1,
    ref_stage23,
)

CUDA = torch.cuda.is_available()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
@pytest.mark.parametrize("splits", [1, 2])
def test_stage1_specializations_replay_variable_branch_counts(splits):
    torch.manual_seed(7)
    bs, mq, hq, hkv, dim, page = 4, 9, 4, 2, 32, 128
    device, dtype = torch.device("cuda"), torch.bfloat16
    prefix = torch.tensor([193, 485, 161, 1], dtype=torch.int32)
    pages_per_seq = 4
    dbt = torch.arange(bs * pages_per_seq, dtype=torch.int32).view(bs, pages_per_seq)
    q = torch.randn(bs * mq, hq, dim, device=device, dtype=dtype)
    cache_shape = (bs * pages_per_seq, page, hkv, dim)
    keys = torch.randn(cache_shape, device=device, dtype=dtype)
    values = torch.randn_like(keys)
    args = (bs, mq, hq, hkv, dim, page, pages_per_seq, device, dtype)
    fixed = TritonStage1(*args, splits=splits)
    ragged = RaggedTritonStage1(*args, max_rows=bs * mq, splits=splits)
    fixed.plan_round(prefix, dbt)
    ragged.plan_round(prefix, dbt)
    fixed_expected = tuple(output.clone() for output in fixed.run(q, (keys, values)))
    ragged.run(q, (keys, values))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = ragged.run(q, (keys, values))

    graph.replay()
    for actual, expected in zip(output, fixed_expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Three live requests in a four-request graph. One receives zero branches.
    counts = torch.tensor([0, 23, 4], dtype=torch.int32)
    ragged.plan_round(prefix, dbt, counts)
    graph.replay()
    slots = torch.arange(bs).repeat_interleave(torch.tensor([0, 23, 4, mq]))
    prefix_shape = (bs, pages_per_seq * page, hkv, dim)
    expected_o, expected_lse = ref_stage1(
        q.float().cpu(), keys.view(prefix_shape).float().cpu(), values.view(prefix_shape).float().cpu(),
        slots, prefix, dim ** -0.5)
    torch.testing.assert_close(output[0].float().cpu(), expected_o, rtol=0.025, atol=0.02)
    torch.testing.assert_close(output[1].cpu(), expected_lse, rtol=0.005, atol=0.02)


def make_case(seed=0, B=3, M=8, Hq=4, Hkv=2, D=16, K=3, Lmax=24, dtype=torch.float32):
    torch.manual_seed(seed)
    t_cur = K - 1
    q = torch.randn(M, Hq, D, dtype=dtype)
    k_pre = torch.randn(B, Lmax, Hkv, D, dtype=dtype)
    v_pre = torch.randn(B, Lmax, Hkv, D, dtype=dtype)
    k_glue = torch.randn(B, K + 1, Hkv, D, dtype=dtype)
    v_glue = torch.randn(B, K + 1, Hkv, D, dtype=dtype)
    k_scr = torch.randn(M, K, Hkv, D, dtype=dtype)
    v_scr = torch.randn(M, K, Hkv, D, dtype=dtype)
    parent_k = torch.randint(0, K + 1, (M,), dtype=torch.int32)
    seq_slot = torch.randint(0, B, (M,), dtype=torch.int32)
    prefix_lens = torch.randint(1, Lmax + 1, (B,))
    sm_scale = D ** -0.5
    return dict(q=q, k_pre=k_pre, v_pre=v_pre, k_glue=k_glue, v_glue=v_glue,
                k_scr=k_scr, v_scr=v_scr, parent_k=parent_k, seq_slot=seq_slot,
                prefix_lens=prefix_lens, t_cur=t_cur, sm_scale=sm_scale)


def test_merge_equals_full_attention_cpu():
    for seed in range(5):
        c = make_case(seed)
        o1, lse1 = ref_stage1(c["q"], c["k_pre"], c["v_pre"], c["seq_slot"],
                              c["prefix_lens"], c["sm_scale"])
        o23, lse23 = ref_stage23(c["q"], c["k_glue"], c["v_glue"], c["k_scr"],
                                 c["v_scr"], c["parent_k"], c["seq_slot"],
                                 c["t_cur"], c["sm_scale"])
        merged = merge_lse(o1, lse1, o23, lse23)
        full = ref_full_attention(c["q"], c["k_pre"], c["v_pre"], c["k_glue"],
                                  c["v_glue"], c["k_scr"], c["v_scr"],
                                  c["parent_k"], c["seq_slot"], c["prefix_lens"],
                                  c["t_cur"], c["sm_scale"])
        assert torch.allclose(merged, full, atol=1e-5), (
            f"seed {seed}: max err {(merged - full).abs().max()}"
        )


def test_merge_with_empty_prefix_cpu():
    """A zero-length prefix (LSE_1 = -inf) must merge to exactly stage 2+3."""
    c = make_case(42)
    c["prefix_lens"] = torch.zeros_like(c["prefix_lens"])
    o1, lse1 = ref_stage1(c["q"], c["k_pre"], c["v_pre"], c["seq_slot"],
                          c["prefix_lens"], c["sm_scale"])
    o23, lse23 = ref_stage23(c["q"], c["k_glue"], c["v_glue"], c["k_scr"],
                             c["v_scr"], c["parent_k"], c["seq_slot"],
                             c["t_cur"], c["sm_scale"])
    merged = merge_lse(o1, lse1, o23, lse23)
    assert torch.allclose(merged, o23, atol=1e-6)


def test_merge_is_order_invariant_cpu():
    c = make_case(7)
    o1, lse1 = ref_stage1(c["q"], c["k_pre"], c["v_pre"], c["seq_slot"],
                          c["prefix_lens"], c["sm_scale"])
    o23, lse23 = ref_stage23(c["q"], c["k_glue"], c["v_glue"], c["k_scr"],
                             c["v_scr"], c["parent_k"], c["seq_slot"],
                             c["t_cur"], c["sm_scale"])
    a = merge_lse(o1, lse1, o23, lse23)
    b = merge_lse(o23, lse23, o1, lse1)
    assert torch.allclose(a, b, atol=1e-6)


def test_scratchpad_commit_hit_cpu():
    """commit_hit must append glue[0:k*+1] to the paged prefix and promote the
    winning branch's scratch strip to glue[0:K] (D2: slot K stays stale and is
    overwritten by the 1-token glue decode)."""
    L_layers, B, K, M, Hkv, D = 2, 2, 3, 4, 2, 8
    pad = FlashSSDScratchpad(L_layers, B, K, M, Hkv, D, torch.float32,
                             torch.device("cpu"))
    pad.k_glue.normal_(); pad.v_glue.normal_()
    pad.k_scratch.normal_(); pad.v_scratch.normal_()
    before_glue = pad.k_glue.clone()
    before_scr = pad.k_scratch.clone()

    copied = {}
    def paged_copy_fn(k_rows, v_rows):
        copied["k"], copied["v"] = k_rows.clone(), v_rows.clone()

    seq, win, k_star = 1, 2, 1
    pad.commit_hit(seq, win, k_star, paged_copy_fn)
    assert torch.equal(copied["k"], before_glue[:, seq, : k_star + 1])
    assert torch.equal(pad.k_glue[:, seq, :K], before_scr[:, win, :])
    # slot K untouched by the copy (filled later by the 1-token decode)
    assert torch.equal(pad.k_glue[:, seq, K], before_glue[:, seq, K])
    # other sequences untouched
    assert torch.equal(pad.k_glue[:, 0], before_glue[:, 0])


@pytest.mark.skipif(not CUDA, reason="Triton kernel needs a CUDA GPU (run on the A100 box)")
def test_triton_stage23_matches_reference_gpu():
    from ssd.engine.flash_ssd_attn import stage23_attention

    for dtype in (torch.float32, torch.bfloat16):
        for seed in range(3):
            c = make_case(seed, M=32, Hq=8, Hkv=4, D=128, K=6, dtype=dtype)
            for t_cur in (0, 2, c["k_scr"].shape[1] - 1):
                o_ref, lse_ref = ref_stage23(
                    c["q"].float(), c["k_glue"].float(), c["v_glue"].float(),
                    c["k_scr"].float(), c["v_scr"].float(),
                    c["parent_k"], c["seq_slot"], t_cur, c["sm_scale"])
                o, lse = stage23_attention(
                    c["q"].cuda(), c["k_glue"].cuda(), c["v_glue"].cuda(),
                    c["k_scr"].cuda(), c["v_scr"].cuda(),
                    c["parent_k"].cuda(), c["seq_slot"].cuda(),
                    t_cur, c["sm_scale"])
                atol = 1e-4 if dtype == torch.float32 else 2e-2
                assert torch.allclose(o.cpu(), o_ref, atol=atol), (dtype, seed, t_cur)
                assert torch.allclose(lse.cpu(), lse_ref, atol=atol), (dtype, seed, t_cur)


@pytest.mark.skipif(not CUDA, reason="Triton kernel needs a CUDA GPU (run on the A100 box)")
def test_fused_merge_matches_two_pass_gpu():
    """Ledger 15: the in-kernel merge must equal stage23 + merge_lse exactly
    (modulo one bf16 rounding of the final store)."""
    from ssd.engine.flash_ssd_attn import (
        stage23_attention, stage23_merged_attention)

    for seed in range(3):
        c = make_case(seed, M=32, Hq=8, Hkv=4, D=128, K=6, dtype=torch.bfloat16)
        t_cur = 3
        cu = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in c.items()}
        # synthetic stage-1 result (bf16 O, fp32 base-2 LSE, like FlashInfer)
        torch.manual_seed(seed + 100)
        o1 = torch.randn(32, 8, 128, device="cuda", dtype=torch.bfloat16)
        lse1 = (torch.randn(32, 8, device="cuda") * 2 + 4).float()

        o23, lse23 = stage23_attention(
            cu["q"], cu["k_glue"], cu["v_glue"], cu["k_scr"], cu["v_scr"],
            cu["parent_k"], cu["seq_slot"], t_cur, c["sm_scale"])
        two_pass = merge_lse(o1.float(), lse1, o23, lse23)

        fused = stage23_merged_attention(
            cu["q"], cu["k_glue"], cu["v_glue"], cu["k_scr"], cu["v_scr"],
            cu["parent_k"], cu["seq_slot"], t_cur, c["sm_scale"], o1, lse1)
        assert torch.allclose(fused.float(), two_pass, atol=2e-2), (
            seed, (fused.float() - two_pass).abs().max().item())


@pytest.mark.skipif(not CUDA, reason="FlashInfer + CUDA required (run on the A100 box)")
def test_flashinfer_lse_is_base2_gpu():
    """D8: assert FlashInfer's returned LSE is base-2 by merging against the
    torch reference; if this fails with a log(2) scale factor, Stage 1 is
    returning natural-log LSE and merge inputs must be scaled by log2(e)."""
    import flashinfer  # noqa: F401

    torch.manual_seed(0)
    Hq, Hkv, D, N = 8, 4, 128, 64
    q = torch.randn(1, Hq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(N, Hkv, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(N, Hkv, D, device="cuda", dtype=torch.bfloat16)
    # q: [qo_len=1, num_qo_heads, head_dim]; lse comes back as [qo_len, heads]
    o, lse = flashinfer.single_prefill_with_kv_cache(
        q, k, v, causal=False, return_lse=True)
    from ssd.engine.flash_ssd_attn import ref_attention_with_lse
    _, lse_ref = ref_attention_with_lse(q[0].float().cpu(), k.float().cpu(),
                                        v.float().cpu(), D ** -0.5)
    assert torch.allclose(lse[0].float().cpu(), lse_ref, atol=5e-2), (
        "FlashInfer LSE is not base-2 — scale by log2(e) before merge_lse")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
