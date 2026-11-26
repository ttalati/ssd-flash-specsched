import torch
from torch import nn
import triton
import triton.language as tl

from sgl_kernel.flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from ssd.utils.context import get_context
from ssd.engine.helpers.tree_verify_helpers import tree_window_attention, merge_attn


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1:
        return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot.to(tl.int64) * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)

class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
        draft: bool = False,
        speculate: bool = False,
        draft_async: bool = False,
        use_eagle: bool = False,
        F: int = 1,
        K: int = 1,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])
        self.draft = draft
        self.speculate = speculate
        self.draft_async = draft_async
        self.use_eagle = use_eagle
        self.prefill_wrappers = {}
        self.F = F # async_fan_out
        self.K = K # speculate_k
        self.only_prefill_wrapper = None
        self.layer_idx = None  # assigned by DraftRunner when flash_ssd is on

    @torch.inference_mode()
    def _flash_ssd_tree_step(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, fssd):
        """Mask-free draft tree-decode step (AUDIT/DESIGN Pillar 2).

        q/k/v: [N, H, d], N = B * MQ_LEN branches, already rotated. Writes the
        step's K/V into scratch slot `fssd.step`, then merges Stage 1 (paged
        prefix, planned once per round) with the fused Stage 2+3 kernel.
        """
        from ssd.engine.flash_ssd_attn import stage23_merged_attention

        sp = fssd.scratchpad
        li = self.layer_idx
        sp.write_scratch_rows(li, fssd.step, k, v)

        o1, lse1 = fssd.stage1_wrapper.run(
            q, (self.k_cache, self.v_cache), return_lse=True)
        # merge fused into the kernel epilogue (ledger 15): no O23/LSE23 HBM
        # round-trip, no fp32 copy of o1, output directly in q.dtype
        o = stage23_merged_attention(
            q,
            sp.k_glue[li], sp.v_glue[li],
            sp.k_scratch[li], sp.v_scratch[li],
            fssd.parent_k, fssd.seq_slot,
            fssd.step, self.scale,
            o1, lse1,
        )
        return o.view(-1, self.num_heads * self.head_dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        o: torch.Tensor
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)

        k_cache, v_cache = self.k_cache, self.v_cache

        context = get_context()
        fssd = context.flash_ssd
        if fssd is not None and fssd.mode == "tree":
            # Flash-SSD tree step: KV lives in the branch-major scratchpad, not
            # the paged cache (no slot_mapping, no mask, no replan).
            return self._flash_ssd_tree_step(q, k, v, fssd)

        if self.k_cache.numel() and self.v_cache.numel() and context.slot_mapping is not None:
            store_kvcache(k, v, self.k_cache, self.v_cache, context.slot_mapping)

        if fssd is not None and fssd.mode == "glue_capture":
            # Glue decode proceeds on the normal paged path below; additionally
            # capture each token's rotated K/V into the glue buffer.
            fssd.scratchpad.write_glue(self.layer_idx, fssd.seq_slot, fssd.glue_col, k, v)

        if context.is_prefill:
            if context.block_tables is not None:
                k, v = k_cache, v_cache

            k, v = k.view(-1, self.num_kv_heads, self.head_dim), v.view(-1, self.num_kv_heads, self.head_dim)
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True)
        else:
            # verify/glue decode: multi-query with cu_seqlens_q (K+1 or variable per seq)
            verify_or_glue = (
                self.speculate and context.cu_seqlens_q is not None
            )
            decode = not verify_or_glue
            tree_decode = (
                decode and self.speculate and self.draft and self.draft_async
                and not context.is_jit
            )

            if verify_or_glue and context.tree_mask is not None:
                # Mode B tree verify (AUDIT D11): two-pass LSE merge.
                # Pass A: window queries vs the committed paged trunk only
                # (context_lens = trunk length here), causal=False.
                # Pass B: in-window attention over the fresh K/V under the
                # static tree mask. Natural-log LSE conventions verified
                # against a dense reference (lse layout [Hq, total_q]).
                Lw = context.tree_mask.shape[0]
                B = q.shape[0] // Lw
                o_a, lse_a, _, _ = flash_attn_with_kvcache(
                    q, k_cache, v_cache,
                    cache_seqlens=context.context_lens,
                    page_table=context.block_tables,
                    softmax_scale=self.scale, causal=False,
                    cu_seqlens_q=context.cu_seqlens_q,
                    max_seqlen_q=context.max_seqlen_q,
                    return_softmax_lse=True,
                )
                o_b, lse_b = tree_window_attention(
                    q.view(B, Lw, self.num_heads, self.head_dim),
                    k.view(B, Lw, self.num_kv_heads, self.head_dim),
                    v.view(B, Lw, self.num_kv_heads, self.head_dim),
                    context.tree_mask, self.scale)
                lse_a_blh = lse_a.view(self.num_heads, B, Lw).permute(1, 2, 0)
                o = merge_attn(
                    o_a.view(B, Lw, self.num_heads, self.head_dim),
                    lse_a_blh, o_b, lse_b,
                ).to(q.dtype).view(-1, self.num_heads, self.head_dim)
            elif verify_or_glue:
                assert context.context_lens is not None
                o = flash_attn_with_kvcache(q, k_cache, v_cache,
                                        cache_seqlens=context.context_lens, page_table=context.block_tables,
                                        softmax_scale=self.scale, causal=True,
                                        cu_seqlens_q=context.cu_seqlens_q, max_seqlen_q=context.max_seqlen_q,
                                        )

            elif tree_decode:
                if self.only_prefill_wrapper is not None:
                    prefill_wrapper = self.only_prefill_wrapper
                else:
                    # The captured context includes one entry per request.
                    # Integer row budgets need not equal F * (K+1).
                    bs = context.context_lens.shape[0]
                    wrapper_bs = None
                    for available_bs in sorted(self.prefill_wrappers.keys()):
                        if available_bs >= bs:
                            wrapper_bs = available_bs
                            break
                    prefill_wrapper = self.prefill_wrappers[wrapper_bs]
                o = prefill_wrapper.run(q, (self.k_cache, self.v_cache))
            else: # single query decode
                q = q.unsqueeze(1)
                o = flash_attn_with_kvcache(q, k_cache, v_cache,
                                            cache_seqlens=context.context_lens, page_table=context.block_tables,
                                            softmax_scale=self.scale, causal=True,
                                            )

        o = o.view(-1, self.num_heads * self.head_dim)
        return o
