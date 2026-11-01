"""Roofline microbenchmark for every Flash-SSD component at production shapes.

Isolates each piece we added, times it with CUDA events, computes the bytes it
is REQUIRED to move, and reports achieved GB/s against a measured memcpy
ceiling — so "the Triton kernel is fine" is a measurement, not an assumption.

Shapes: Qwen3-0.6B draft at B=8 — N=168 branch queries (MQ_LEN=21), H_q=16,
H_kv=8, D=128, K=6, prefix 512 tokens, page 256.

Run on the A100 box:  python bench/roofline_flash.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("SSD_HF_CACHE", "/tmp/x")
os.environ.setdefault("SSD_DATASET_DIR", "/tmp/x")

import torch

from ssd.engine.flash_ssd_attn import (  # noqa: E402
    merge_lse,
    stage23_attention,
    stage23_merged_attention,
)

DEV = torch.device("cuda")
DT = torch.bfloat16

B, MQ, K = 8, 21, 6
N = B * MQ
HQ, HKV, D = 16, 8, 128
PREFIX, PAGE = 512, 256
ITERS, WARMUP = 300, 50


def time_op(fn, iters=ITERS, warmup=WARMUP):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1e3 / iters  # microseconds


def time_op_graphed(fn, inner=20, iters=50, warmup=3):
    """True GPU time per call: capture `inner` calls in ONE CUDA graph and time
    replays — no Python/launcher cost, exactly how production executes."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            fn()
    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1e3 / (iters * inner)  # us per call, GPU-true


def report(name, us, bytes_moved, flops=0, ceiling_gbs=None):
    gbs = bytes_moved / (us * 1e-6) / 1e9 if us > 0 else 0
    pct = f"{100 * gbs / ceiling_gbs:5.1f}%" if ceiling_gbs else "  n/a"
    tflops = flops / (us * 1e-6) / 1e12 if flops else 0
    # classification: <~8us is launch/latency-bound territory for tiny tensors
    if us < 8:
        cls = "latency-bound (launch dominates)"
    elif ceiling_gbs and gbs > 0.5 * ceiling_gbs:
        cls = "bandwidth-bound (healthy)"
    elif tflops > 50:
        cls = "compute-bound"
    else:
        cls = "UNDER-UTILIZED — room to improve"
    print(f"{name:34s} {us:9.2f} us  {bytes_moved/1e6:8.2f} MB  "
          f"{gbs:7.1f} GB/s ({pct} of ceiling)  {cls}")


def main():
    torch.manual_seed(0)
    print(f"device: {torch.cuda.get_device_name(0)}")

    # --- measured bandwidth ceiling (what 'peak' means on THIS box) ---------
    big = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    dst = torch.empty_like(big)
    us = time_op(lambda: dst.copy_(big), iters=50, warmup=10)
    ceiling = 2 * big.numel() / (us * 1e-6) / 1e9
    print(f"memcpy ceiling: {ceiling:.0f} GB/s "
          f"(theoretical HBM2e ~1555; use measured as 100%)\n")

    # --- inputs at production shapes ----------------------------------------
    q = torch.randn(N, HQ, D, dtype=DT, device=DEV)
    kg = torch.randn(B, K + 1, HKV, D, dtype=DT, device=DEV)
    vg = torch.randn_like(kg)
    ks = torch.randn(N, K, HKV, D, dtype=DT, device=DEV)
    vs = torch.randn_like(ks)
    parent_k = torch.randint(0, K + 1, (N,), dtype=torch.int32, device=DEV)
    seq_slot = (torch.arange(B, dtype=torch.int32, device=DEV)
                .repeat_interleave(MQ).contiguous())
    t_cur = K - 1
    sm = D ** -0.5
    o1 = torch.randn(N, HQ, D, dtype=DT, device=DEV)
    lse1 = (torch.randn(N, HQ, device=DEV) * 2 + 4).float()

    # required bytes for stage 2+3: Q + glue KV (<=KP1 rows/branch via seq) +
    # own scratch rows + O out. Count unique data once (glue shared per seq).
    bq = N * HQ * D * 2
    bglue = B * (K + 1) * HKV * D * 2 * 2
    bscr = N * (t_cur + 1) * HKV * D * 2 * 2
    bo_f32 = N * HQ * D * 4 + N * HQ * 4           # unfused: fp32 O + LSE out
    bo_bf16 = N * HQ * D * 2                        # fused: bf16 O out
    b_o1read = N * HQ * D * 2 + N * HQ * 4          # fused reads O1/LSE1

    us = time_op(lambda: stage23_attention(q, kg, vg, ks, vs, parent_k,
                                           seq_slot, t_cur, sm))
    report("stage23 (unfused, EAGER)", us, bq + bglue + bscr + bo_f32, ceiling_gbs=ceiling)

    us = time_op(lambda: stage23_merged_attention(q, kg, vg, ks, vs, parent_k,
                                                  seq_slot, t_cur, sm, o1, lse1))
    report("stage23 (FUSED, EAGER)", us,
           bq + bglue + bscr + bo_bf16 + b_o1read, ceiling_gbs=ceiling)

    # GPU-true (graph-replayed) timings — the production numbers
    us = time_op_graphed(lambda: stage23_merged_attention(
        q, kg, vg, ks, vs, parent_k, seq_slot, t_cur, sm, o1, lse1))
    report("stage23 FUSED (GRAPH, gpu-true)", us,
           bq + bglue + bscr + bo_bf16 + b_o1read, ceiling_gbs=ceiling)

    o23, lse23 = stage23_attention(q, kg, vg, ks, vs, parent_k, seq_slot, t_cur, sm)
    us = time_op(lambda: merge_lse(o1.float(), lse1, o23, lse23))
    report("merge_lse (two-pass, replaced)", us,
           2 * (N * HQ * D * 4) * 2 + N * HQ * D * 4, ceiling_gbs=ceiling)

    us = time_op(lambda: ks.__setitem__((slice(None), t_cur), vs[:, 0]))
    report("scratch row write", us, 2 * N * HKV * D * 2, ceiling_gbs=ceiling)

    # --- Stage 1: FlashInfer ragged prefill vs paged prefix -----------------
    import flashinfer
    npages = (PREFIX + PAGE - 1) // PAGE
    kcache = torch.randn(B * npages, PAGE, HKV, D, dtype=DT, device=DEV)
    vcache = torch.randn_like(kcache)
    wrk = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    wrp = flashinfer.BatchPrefillWithPagedKVCacheWrapper(wrk, "NHD")
    qo = torch.arange(B + 1, dtype=torch.int32, device=DEV) * MQ
    kvi = torch.arange(B + 1, dtype=torch.int32, device=DEV) * npages
    kvidx = torch.arange(B * npages, dtype=torch.int32, device=DEV)
    lpl = torch.full((B,), PREFIX % PAGE or PAGE, dtype=torch.int32, device=DEV)
    wrp.plan(qo, kvi, kvidx, lpl, HQ, HKV, D, PAGE, causal=False,
             q_data_type=DT, kv_data_type=DT)
    b_prefix = B * PREFIX * HKV * D * 2 * 2 + bq + N * HQ * D * 2 + N * HQ * 4
    us = time_op(lambda: wrp.run(q, (kcache, vcache), return_lse=True))
    report(f"stage1 FlashInfer (prefix {PREFIX}, EAGER)", us, b_prefix, ceiling_gbs=ceiling)
    us = time_op_graphed(lambda: wrp.run(q, (kcache, vcache), return_lse=True))
    report("stage1 FlashInfer (GRAPH, gpu-true)", us, b_prefix, ceiling_gbs=ceiling)

    us_plan = time_op(lambda: wrp.plan(qo, kvi, kvidx, lpl, HQ, HKV, D, PAGE,
                                       causal=False, q_data_type=DT,
                                       kv_data_type=DT), iters=50, warmup=5)
    print(f"{'stage1 plan() (1x per ROUND)':34s} {us_plan:9.2f} us")

    # --- composed: what one layer-step of OUR attention costs ---------------
    def composed():
        oo1, ll1 = wrp.run(q, (kcache, vcache), return_lse=True)
        stage23_merged_attention(q, kg, vg, ks, vs, parent_k, seq_slot,
                                 t_cur, sm, oo1, ll1)
    us = time_op(composed)
    us_g = time_op_graphed(composed)
    print(f"\ncomposed attention per layer: EAGER {us:.2f} us | "
          f"GRAPH gpu-true {us_g:.2f} us -> x28 layers = "
          f"{us_g * 28 / 1000:.3f} ms/step of attention (gpu-true)")
    print("(synchronized full flash step: 4.83 ms; vanilla: 4.02 ms — the "
          "gpu-true attention cost above is OUR share of that step)")


if __name__ == "__main__":
    main()
