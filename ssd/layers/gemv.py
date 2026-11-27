"""Warp-level BF16 GEMV kernel for small-batch (M=1, 2) decode."""
import os
import torch
import torch.nn.functional as F

_GEMV_EXT = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

template <int M_MAX>
__global__ void bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int n = warp_id;
    if (n >= N) return;

    const uint4* W_row = (const uint4*)(W + (size_t)n * K);
    int vec_k = K >> 3;

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    for (int i = lane; i < vec_k; i += 32) {
        uint4 wv = W_row[i];
        const __nv_bfloat162* w2 = (const __nv_bfloat162*)&wv;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                uint4 xv = ((const uint4*)(X + (size_t)m * K))[i];
                const __nv_bfloat162* x2 = (const __nv_bfloat162*)&xv;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    float2 wf = __bfloat1622float2(w2[j]);
                    acc[m] += xf.x * wf.x + xf.y * wf.y;
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, off);
            }
            if (lane == 0) {
                Y[(size_t)m * N + n] = __float2bfloat16(v);
            }
        }
    }
}

torch::Tensor bf16_gemv(torch::Tensor X, torch::Tensor W) {
    int M = X.size(0);
    int K = X.size(1);
    int N = W.size(0);
    auto Y = torch::empty({M, N}, X.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    constexpr int warps_per_block = 4;
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    if (M == 1) {
        bf16_gemv_kernel<1><<<blocks, warps_per_block * 32, 0, stream>>>(
            (__nv_bfloat16*)X.data_ptr(), (__nv_bfloat16*)W.data_ptr(), (__nv_bfloat16*)Y.data_ptr(), M, N, K);
    } else if (M == 2) {
        bf16_gemv_kernel<2><<<blocks, warps_per_block * 32, 0, stream>>>(
            (__nv_bfloat16*)X.data_ptr(), (__nv_bfloat16*)W.data_ptr(), (__nv_bfloat16*)Y.data_ptr(), M, N, K);
    } else {
        bf16_gemv_kernel<4><<<blocks, warps_per_block * 32, 0, stream>>>(
            (__nv_bfloat16*)X.data_ptr(), (__nv_bfloat16*)W.data_ptr(), (__nv_bfloat16*)Y.data_ptr(), M, N, K);
    }
    return Y;
}

__global__ void advance_decode_state_kernel(
    int64_t* __restrict__ input_ids,
    int64_t* __restrict__ positions,
    int32_t* __restrict__ context_lens,
    int32_t* __restrict__ slot_mapping,
    const int32_t* __restrict__ block_tables,
    const int64_t* __restrict__ next_tok,
    int B,
    int bt_stride,
    int block_size
) {
    int b = threadIdx.x;
    if (b >= B) return;
    input_ids[b] = next_tok[b];
    positions[b] += 1;
    int cl = context_lens[b] + 1;
    context_lens[b] = cl;
    int pos = cl - 1;
    int blk_id = block_tables[b * bt_stride + (pos / block_size)];
    slot_mapping[b] = blk_id * block_size + (pos % block_size);
}

void advance_decode_state(
    torch::Tensor input_ids,
    torch::Tensor positions,
    torch::Tensor context_lens,
    torch::Tensor slot_mapping,
    torch::Tensor block_tables,
    torch::Tensor next_tok,
    int block_size
) {
    int B = next_tok.size(0);
    int bt_stride = block_tables.size(1);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int threads = 32;
    advance_decode_state_kernel<<<1, threads, 0, stream>>>(
        (int64_t*)input_ids.data_ptr(),
        (int64_t*)positions.data_ptr(),
        (int32_t*)context_lens.data_ptr(),
        (int32_t*)slot_mapping.data_ptr(),
        (const int32_t*)block_tables.data_ptr(),
        (const int64_t*)next_tok.data_ptr(),
        B,
        bt_stride,
        block_size
    );
}
"""

_CPP_DECL = """
#include <torch/extension.h>
torch::Tensor bf16_gemv(torch::Tensor X, torch::Tensor W);
void advance_decode_state(
    torch::Tensor input_ids,
    torch::Tensor positions,
    torch::Tensor context_lens,
    torch::Tensor slot_mapping,
    torch::Tensor block_tables,
    torch::Tensor next_tok,
    int block_size
);
"""


def init_gemv() -> bool:
    """Compile/load the BF16 GEMV extension if enabled."""
    global _GEMV_EXT
    if _GEMV_EXT is not None:
        return True
    if os.environ.get("SSD_FAST_GEMV", "1") != "1":
        return False
    try:
        from torch.utils.cpp_extension import load_inline

        base_dir = os.environ.get("FLASHINFER_WORKSPACE_BASE", "/tmp/specsched-compile")
        build_dir = os.path.join(base_dir, "ssd_bf16_gemv")
        os.makedirs(build_dir, exist_ok=True)
        _GEMV_EXT = load_inline(
            name="ssd_bf16_gemv",
            cpp_sources=_CPP_DECL,
            cuda_sources=_CUDA_SRC,
            functions=["bf16_gemv", "advance_decode_state"],
            extra_cuda_cflags=["-O3"],
            build_directory=build_dir,
        )
        return True
    except Exception as e:
        print(f"[gemv] Disabled (fallback to F.linear): {e}", flush=True)
        return False


def fast_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Use custom BF16 GEMV for M in {1, 2} when eligible, else F.linear."""
    if (
        _GEMV_EXT is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.dim() == 2
        and x.size(0) in (1, 2)
        and (x.size(1) & 7) == 0
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        y = _GEMV_EXT.bf16_gemv(x, weight)
        if bias is not None:
            y.add_(bias)
        return y
    return F.linear(x, weight, bias)


def fast_advance_decode_state(input_ids, positions, context_lens, slot_mapping, block_tables, next_tok, block_size: int) -> bool:
    if _GEMV_EXT is not None:
        _GEMV_EXT.advance_decode_state(input_ids, positions, context_lens, slot_mapping, block_tables, next_tok, block_size)
        return True
    return False
