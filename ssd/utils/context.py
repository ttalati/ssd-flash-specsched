from dataclasses import dataclass
import torch


@dataclass
class Context:
    is_prefill: bool = False
    is_jit: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    # Flash-SSD payload (ssd/engine/flash_ssd_attn.py). None = legacy paths.
    # mode "glue_capture": run the normal glue decode but also copy its rotated
    #   K/V into the glue buffer. mode "tree": mask-free 3-stage split attention
    #   (scratchpad write + Stage1 prefix + fused Stage2+3 + exact LSE merge).
    flash_ssd: object | None = None
    # Mode B tree verify (AUDIT D11): [Lw, Lw] bool visibility mask over the
    # per-seq window. When set, the target verify path runs the two-pass
    # (paged trunk causal=False + in-window tree mask) LSE-merged attention,
    # and context_lens holds the TRUNK length (committed prefix, excluding
    # the window) instead of the full sequence length.
    tree_mask: torch.Tensor | None = None

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None, is_jit=False, flash_ssd=None, tree_mask=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, is_jit, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables, flash_ssd, tree_mask)

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
