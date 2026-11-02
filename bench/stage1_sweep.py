"""Stage-1 crossover sweep: Triton v1 vs split-KV v2 vs FlashInfer.

The acceptance instrument for the split-KV Stage-1 item (ledger): v1's serial
chunk loop loses to FlashInfer past L~1.2-1.5k and strands 78% of SMs at B=1;
v2 must move that crossover substantially or the dispatch table keeps fi at
the losing shapes (win-or-dispatch).

Per (B, L): GPU-true (graph-replayed) microseconds for v1, v2 at S in
{2,4,8}, FlashInfer — plus a numeric gate of every Triton variant against
FlashInfer (|o| max-err and |lse| max-err; base-2 LSE both sides).

Run on the A100 box:  python bench/stage1_sweep.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("SSD_HF_CACHE", "/tmp/x")
os.environ.setdefault("SSD_DATASET_DIR", "/tmp/x")

import torch

from ssd.engine.flash_ssd_attn import TritonStage1  # noqa: E402

DEV = torch.device("cuda")
DT = torch.bfloat16

MQ = 21
HQ, HKV, D = 16, 8, 128
PAGE = 256
MAX_BLOCKS = 64
BATCHES = (1, 8)
LENGTHS = (320, 512, 704, 1024, 1536, 2048, 3072, 4096)
SPLIT_SET = (2, 4, 8)


def time_op_graphed(fn, inner=20, iters=50, warmup=3):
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
    return s.elapsed_time(e) * 1e3 / (iters * inner)  # us per call


def main():
    import flashinfer

    torch.manual_seed(0)
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"MQ={MQ} HQ={HQ} HKV={HKV} D={D} PAGE={PAGE}; "
          f"S sweep={SPLIT_SET}, DIRECT_NC={TritonStage1.DIRECT_NC} "
          f"(BLOCK_N={TritonStage1.BLOCK_N})\n")

    wrk = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=DEV)

    for B in BATCHES:
        N = B * MQ
        q = torch.randn(N, HQ, D, dtype=DT, device=DEV)
        npages_max = (max(LENGTHS) + PAGE - 1) // PAGE
        kcache = torch.randn(B * npages_max, PAGE, HKV, D, dtype=DT, device=DEV)
        vcache = torch.randn_like(kcache)

        # one engine per variant (buffers sized once, planned per L)
        engines = {"v1": TritonStage1(B, MQ, HQ, HKV, D, PAGE, MAX_BLOCKS,
                                      DEV, DT)}
        for s in SPLIT_SET:
            engines[f"v2/S{s}"] = TritonStage1(B, MQ, HQ, HKV, D, PAGE,
                                               MAX_BLOCKS, DEV, DT, splits=s)

        hdr = f"{'B=%d  L' % B:>8s} | " + " | ".join(
            f"{k:>8s}" for k in [*engines, "fi"]) + " |  best  | max|dO| vs fi"
        print(hdr)
        print("-" * len(hdr))

        for L in LENGTHS:
            npages = (L + PAGE - 1) // PAGE
            prefix_cpu = torch.full((B,), L, dtype=torch.int32)
            dbt_cpu = (torch.arange(B * npages, dtype=torch.int32)
                       .view(B, npages))

            # FlashInfer reference + timing
            wrp = flashinfer.BatchPrefillWithPagedKVCacheWrapper(wrk, "NHD")
            qo = torch.arange(B + 1, dtype=torch.int32, device=DEV) * MQ
            kvi = torch.arange(B + 1, dtype=torch.int32, device=DEV) * npages
            kvidx = dbt_cpu.reshape(-1).to(DEV)
            lpl = torch.full((B,), L % PAGE or PAGE, dtype=torch.int32,
                             device=DEV)
            wrp.plan(qo, kvi, kvidx, lpl, HQ, HKV, D, PAGE, causal=False,
                     q_data_type=DT, kv_data_type=DT)
            o_ref, lse_ref = wrp.run(q, (kcache, vcache), return_lse=True)
            torch.cuda.synchronize()

            row, errs = {}, {}
            for name, eng in engines.items():
                eng.plan_round(prefix_cpu, dbt_cpu)
                torch.cuda.synchronize()
                o, lse = eng.run(q, (kcache, vcache))
                torch.cuda.synchronize()
                errs[name] = (
                    (o.float() - o_ref.float()).abs().max().item(),
                    (lse - lse_ref).abs().max().item(),
                )
                row[name] = time_op_graphed(
                    lambda e=eng: e.run(q, (kcache, vcache)))
            row["fi"] = time_op_graphed(
                lambda: wrp.run(q, (kcache, vcache), return_lse=True))

            best = min(row, key=row.get)
            err_str = " ".join(
                f"{k}:{errs[k][0]:.1e}/{errs[k][1]:.1e}" for k in errs)
            print(f"{L:8d} | " + " | ".join(
                f"{row[k]:8.1f}" for k in row) + f" | {best:>6s} | {err_str}")
        print()

    print("err format: variant:max|dO|/max|dLSE| vs FlashInfer "
          "(bf16 kernel-order tolerance ~2e-3 on O)")


if __name__ == "__main__":
    main()
