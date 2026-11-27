"""Custom 1-barrier multi-CTA ping-pong P2P NVLink all-reduce for TP=4 BF16 decode."""
import os
import torch
import torch.distributed as dist

_P2P_EXT = None
_P2P_READY = False

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <vector>

struct P2PState {
    int rank;
    int world_size;
    void* peer_ptrs[8];
    uint32_t* flag_ptrs[8];
    void* local_buf;
    uint32_t* local_flags;
    size_t slot_elems;
};

static P2PState g_state;

std::vector<int64_t> init_p2p_buf(int rank, int world_size, int64_t slot_elems) {
    g_state.rank = rank;
    g_state.world_size = world_size;
    g_state.slot_elems = slot_elems;
    cudaMalloc(&g_state.local_buf, 2 * slot_elems * sizeof(__nv_bfloat16));
    cudaMalloc(&g_state.local_flags, 256 * sizeof(uint32_t));
    cudaMemset(g_state.local_buf, 0, 2 * slot_elems * sizeof(__nv_bfloat16));
    cudaMemset(g_state.local_flags, 0, 256 * sizeof(uint32_t));
    cudaDeviceSynchronize();

    cudaIpcMemHandle_t bh, fh;
    cudaIpcGetMemHandle(&bh, g_state.local_buf);
    cudaIpcGetMemHandle(&fh, g_state.local_flags);
    std::vector<int64_t> out;
    const uint8_t* p1 = (const uint8_t*)&bh;
    const uint8_t* p2 = (const uint8_t*)&fh;
    for (size_t i = 0; i < sizeof(cudaIpcMemHandle_t); ++i) out.push_back(p1[i]);
    for (size_t i = 0; i < sizeof(cudaIpcMemHandle_t); ++i) out.push_back(p2[i]);
    return out;
}

void register_p2p_peers(std::vector<std::vector<int64_t>> handles) {
    for (int r = 0; r < g_state.world_size; ++r) {
        if (r == g_state.rank) {
            g_state.peer_ptrs[r] = g_state.local_buf;
            g_state.flag_ptrs[r] = g_state.local_flags;
        } else {
            cudaError_t err = cudaDeviceEnablePeerAccess(r, 0);
            if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            cudaIpcMemHandle_t bh, fh;
            uint8_t* p1 = (uint8_t*)&bh;
            uint8_t* p2 = (uint8_t*)&fh;
            size_t hsz = sizeof(cudaIpcMemHandle_t);
            for (size_t i = 0; i < hsz; ++i) p1[i] = (uint8_t)handles[r][i];
            for (size_t i = 0; i < hsz; ++i) p2[i] = (uint8_t)handles[r][hsz + i];
            cudaIpcOpenMemHandle(&g_state.peer_ptrs[r], bh, cudaIpcMemLazyEnablePeerAccess);
            cudaIpcOpenMemHandle((void**)&g_state.flag_ptrs[r], fh, cudaIpcMemLazyEnablePeerAccess);
        }
    }
}

__global__ void p2p_ar4_mcta_bf16_kernel(
    __nv_bfloat16* __restrict__ inout,
    int numel,
    int slot_elems,
    int rank,
    __nv_bfloat16* __restrict__ p0,
    __nv_bfloat16* __restrict__ p1,
    __nv_bfloat16* __restrict__ p2,
    __nv_bfloat16* __restrict__ p3,
    volatile uint32_t* __restrict__ f0,
    volatile uint32_t* __restrict__ f1,
    volatile uint32_t* __restrict__ f2,
    volatile uint32_t* __restrict__ f3
) {
    __nv_bfloat16* peers[4] = {p0, p1, p2, p3};
    volatile uint32_t* flags[4] = {f0, f1, f2, f3};

    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int flag_base = bid * 4;
    int seq_idx = 128 + bid;

    __shared__ uint32_t s_target;
    if (tid == 0) {
        s_target = flags[rank][seq_idx] + 1;
        flags[rank][seq_idx] = s_target;
    }
    __syncthreads();

    int slot_off = (s_target & 1) * slot_elems;
    __nv_bfloat16* my_buf = peers[rank] + slot_off;

    int vec_n = numel >> 3;  // 8 bf16 per uint4
    int start = (vec_n * bid) / gridDim.x;
    int end = (vec_n * (bid + 1)) / gridDim.x;

    uint4* dst4 = (uint4*)my_buf;
    const uint4* src4 = (const uint4*)inout;
    for (int i = start + tid; i < end; i += blockDim.x) {
        dst4[i] = src4[i];
    }
    __syncthreads();
    __threadfence_system();

    if (tid < 4) {
        flags[tid][flag_base + rank] = s_target;
        while (flags[rank][flag_base + tid] < s_target) {}
    }
    __syncthreads();

    const uint4* b0 = (const uint4*)(p0 + slot_off);
    const uint4* b1 = (const uint4*)(p1 + slot_off);
    const uint4* b2 = (const uint4*)(p2 + slot_off);
    const uint4* b3 = (const uint4*)(p3 + slot_off);
    uint4* out4 = (uint4*)inout;

    for (int i = start + tid; i < end; i += blockDim.x) {
        uint4 v0 = b0[i];
        uint4 v1 = b1[i];
        uint4 v2 = b2[i];
        uint4 v3 = b3[i];
        __nv_bfloat162* a0 = (__nv_bfloat162*)&v0;
        __nv_bfloat162* a1 = (__nv_bfloat162*)&v1;
        __nv_bfloat162* a2 = (__nv_bfloat162*)&v2;
        __nv_bfloat162* a3 = (__nv_bfloat162*)&v3;
        uint4 res;
        __nv_bfloat162* r = (__nv_bfloat162*)&res;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 s0 = __bfloat1622float2(a0[k]);
            float2 s1 = __bfloat1622float2(a1[k]);
            float2 s2 = __bfloat1622float2(a2[k]);
            float2 s3 = __bfloat1622float2(a3[k]);
            float2 sum;
            sum.x = s0.x + s1.x + s2.x + s3.x;
            sum.y = s0.y + s1.y + s2.y + s3.y;
            r[k] = __float22bfloat162_rn(sum);
        }
        out4[i] = res;
    }
}

void p2p_allreduce_bf16(torch::Tensor x) {
    int numel = x.numel();
    int ctas = (numel >= 20480) ? 16 : 4;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    p2p_ar4_mcta_bf16_kernel<<<ctas, 256, 0, stream>>>(
        (__nv_bfloat16*)x.data_ptr(),
        numel,
        (int)g_state.slot_elems,
        g_state.rank,
        (__nv_bfloat16*)g_state.peer_ptrs[0],
        (__nv_bfloat16*)g_state.peer_ptrs[1],
        (__nv_bfloat16*)g_state.peer_ptrs[2],
        (__nv_bfloat16*)g_state.peer_ptrs[3],
        g_state.flag_ptrs[0],
        g_state.flag_ptrs[1],
        g_state.flag_ptrs[2],
        g_state.flag_ptrs[3]
    );
}
"""

_CPP_DECL = """
#include <vector>
#include <torch/extension.h>
std::vector<int64_t> init_p2p_buf(int rank, int world_size, int64_t slot_elems);
void register_p2p_peers(std::vector<std::vector<int64_t>> handles);
void p2p_allreduce_bf16(torch::Tensor x);
"""


def _load_ext():
    global _P2P_EXT
    if _P2P_EXT is not None:
        return _P2P_EXT
    from torch.utils.cpp_extension import load_inline

    base_dir = os.environ.get("FLASHINFER_WORKSPACE_BASE", "/tmp/specsched-compile")
    build_dir = os.path.join(base_dir, "ssd_p2p_allreduce_mcta")
    os.makedirs(build_dir, exist_ok=True)
    _P2P_EXT = load_inline(
        name="ssd_p2p_ar4_mcta",
        cpp_sources=_CPP_DECL,
        cuda_sources=_CUDA_SRC,
        functions=["init_p2p_buf", "register_p2p_peers", "p2p_allreduce_bf16"],
        extra_cuda_cflags=["-O3"],
        build_directory=build_dir,
    )
    return _P2P_EXT


def init_p2p_allreduce(tp_pg, rank: int, world_size: int = 4, slot_elems: int = 524288) -> bool:
    """Initialize 1-barrier multi-CTA P2P NVLink all-reduce for TP=4."""
    global _P2P_READY
    if world_size != 4 or os.environ.get("SSD_P2P_AR", "1") != "1":
        return False
    try:
        if rank == 0:
            ext = _load_ext()
        dist.barrier(group=tp_pg)
        if rank != 0:
            ext = _load_ext()
        handle = ext.init_p2p_buf(rank, world_size, slot_elems)
        all_handles = [None] * world_size
        dist.all_gather_object(all_handles, handle, group=tp_pg)
        ext.register_p2p_peers(all_handles)
        dist.barrier(group=tp_pg)
        _P2P_READY = True
        if rank == 0:
            print("[p2p_allreduce] Enabled 4-CTA 1-barrier P2P NVLink all-reduce (TP=4)", flush=True)
        return True
    except Exception as e:
        if rank == 0:
            print(f"[p2p_allreduce] Disabled (fallback to NCCL): {e}", flush=True)
        _P2P_READY = False
        return False


def is_p2p_ar_ready() -> bool:
    return _P2P_READY


def p2p_allreduce_bf16(x: torch.Tensor) -> None:
    _P2P_EXT.p2p_allreduce_bf16(x)
