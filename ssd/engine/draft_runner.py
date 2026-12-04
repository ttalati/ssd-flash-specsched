import gc
import os
import time
import torch
import torch.distributed as dist
import dataclasses
from statistics import median

from ssd.engine.helpers.cudagraph_helpers import (
    capture_cudagraph,
    capture_fi_tree_decode_cudagraph,
    capture_glue_decode_cudagraph,
    capture_verify_cudagraph,
    flush_draft_profile,
)

from ssd.engine.helpers.speculate_types import (
    COLLECT_METRICS_DRAFT_REQUEST,
    RECONFIGURE_DRAFT_REQUEST,
    TOKEN_ONLY_SPEC_REQUEST,
)
from ssd.engine.model_runner import ModelRunner
from ssd.config import Config
from ssd.utils.context import set_context, reset_context
from ssd.utils.async_helpers.async_spec_helpers import get_forked_recovery_tokens_from_logits, make_glue_decode_input_ids
from ssd.utils.async_helpers.nccl_pack import recv_int64
from ssd.engine.spec_sched import (
    SpecSchedAllocator, _row_repeat_index, beam_ranks, beam_winner_keep,
)
from ssd.engine.flash_ssd_attn import FlashSSDPayload, FlashSSDScratchpad
from ssd.layers.attention import Attention

PROFILE_DRAFT = os.environ.get("SSD_PROFILE_DRAFT", "0") == "1"
_FORCE_UNIFORM_COUNTS = os.environ.get("SSD_ALLOC_FORCE_UNIFORM", "0") == "1"

ttl = 0
ttl_hit = 0

class DraftRunner(ModelRunner):
    
    @classmethod
    def create_draft_config(cls, cfg: Config) -> Config:
        """Create a draft config from the main config without instantiating DraftRunner."""
        draft_cfg = dataclasses.replace(
            cfg,
            model=cfg.draft,
            gpu_memory_utilization = (0.75 if not cfg.draft_async else 0.8), # REMAINING SPACE if not draft_async
            tokenizer_path=cfg.model if cfg.use_eagle else None,
            d_model_target=cfg.hf_config.hidden_size if cfg.use_eagle and cfg.hf_config else None,
            # Flash-SSD v1 runs the draft eager (tree decode is mask-free and
            # plan-once already; CUDA-graph capture of the new path comes later).
            enforce_eager=cfg.enforce_eager or getattr(cfg, 'flash_ssd', False),
        )
        return draft_cfg

    def __init__(self, cfg: Config, rank: int = 0, init_q = None):
        self.draft_cfg = self.create_draft_config(cfg)
        self.is_draft = True # this is is_draft, use self.config.draft for the draft model path
        self.prev_num_tokens = None
        # flash_ssd forces the draft's legacy machinery to eager; remember
        # whether the USER asked for eager — if not, we capture our own graphs.
        self._orig_enforce_eager = cfg.enforce_eager
        super().__init__(self.draft_cfg, rank=rank, event=None, is_draft=True, num_tp_gpus=1, init_q=init_q)
        run_seed = os.environ.get("SSD_DRAFT_RUN_SEED")
        if run_seed is not None:
            torch.cuda.manual_seed(int(run_seed))
        
        if self.config.use_eagle:
            assert self.config.jit_speculate, \
                "EAGLE requires jit_speculate=True (cache misses need draft activations)"

        if self.is_draft and self.draft_async:
            self._draft_step_times = []
            self.flash_graphs = None
            self.flash_ssd_pad = None
            self.spec_sched = None
            self._jit_graph = None
            self._fx_graph = None
            self._setup_draft_spec_state()
            print(f'DraftRunner set up, starting draft_loop', flush=True)
            self.draft_loop()

    def _setup_draft_spec_state(self):
        """Initialize (or re-initialize after reconfigure) draft speculator state, scratchpads, and graphs."""
        self._reset_tree_cache_tensors()
        self._init_prealloc_buffers()
        self.flash_graphs = None
        # SpecSched++: per-round dynamic fan-out allocator (runs on this GPU)
        self.spec_sched = None
        _dyn = getattr(self.config, 'dynamic_mode', 'none')
        if _dyn == 'batch_global':
            # Ledger #10: ragged rows ride the flash path only; the stage-1
            # plan needs host-side row totals, staged via pinned D2H.
            assert getattr(self.config, 'flash_ssd', False), \
                "batch_global requires --flash-ssd (ragged tree rows)"
            if not hasattr(self, '_bg_row_totals_pin'):
                self._bg_row_totals_pin = torch.empty(
                    self.config.max_num_seqs, dtype=torch.int64, pin_memory=True)
                self._bg_row_totals_ev = torch.cuda.Event()
        if _dyn in ('intra_seq', 'tree_beam', 'tree_reject', 'batch_global'):
            self.spec_sched = SpecSchedAllocator(
                max_seqs=4096,
                K=self.config.speculate_k,
                mq_len=self.config.MQ_LEN,
                device=self.device,
                mode=_dyn,
                f_max=self.config.f_max,
                beam_tau=getattr(self.config, 'beam_tau', 0.5),
                max_batch_size=self.config.max_num_seqs,
                vocab_size=self.hf_config.vocab_size,
            )
            print(f'[SpecSched++] {_dyn} allocator on, MQ_LEN={self.config.MQ_LEN}, '
                  f'f_max={self.spec_sched.f_max}', flush=True)
            if self.spec_sched.cdf_table is not None:
                print(f'[SpecSched++] rank-CDF blend={self.spec_sched.cdf_blend}', flush=True)

        # Mode B v2 (#24): second tree rooted on the top beam path, decoded
        # in the draft's idle window; fork-win requests (k = 1000 + m) hit
        # its entries instead of forcing a miss. Needs glue REGION 2
        # (seq slot + max_num_seqs) and the flash graphs path.
        self._t2_flag = (getattr(self.config, 'tree2_k', 0) > 0
                         and self.config.dynamic_mode == "tree_reject"
                         and not self.config.use_eagle)
        if self._t2_flag:
            assert self.config.tree2_k <= self.config.speculate_k
            assert (self.config.speculate_k * self.config.tree2_f
                    <= self.config.MQ_LEN), \
                "tree2 rows (K*tree2_f) must fit the per-seq MQ budget"
        self._t2_ctx = None

        # Flash-SSD: branch-major scratchpad + mask-free 3-stage tree decode
        self.flash_ssd_pad = None
        if getattr(self.config, 'flash_ssd', False):
            assert not self.config.use_eagle, "flash_ssd v1 is non-EAGLE only (AUDIT D2)"
            assert self.enforce_eager, "flash_ssd v1 requires the draft in eager mode"
            attn_layers = [m for m in self.model.modules() if isinstance(m, Attention)]
            for i, a in enumerate(attn_layers):
                a.layer_idx = i
            self.flash_ssd_pad = FlashSSDScratchpad(
                num_layers=len(attn_layers),
                max_seqs=self.config.max_num_seqs * (2 if self._t2_flag else 1),
                K=self.config.speculate_k,
                m_total=self.config.max_num_seqs * self.config.MQ_LEN,
                num_kv_heads=self.hf_config.num_key_value_heads,
                head_dim=self.hf_config.head_dim,
                dtype=self.hf_config.torch_dtype,
                device=self.device,
            )
            print(f'[Flash-SSD] scratchpad on: {len(attn_layers)} layers, '
                  f'm_total={self.config.max_num_seqs * self.config.MQ_LEN}, '
                  f'K={self.config.speculate_k}', flush=True)
            if not self._orig_enforce_eager:
                from ssd.engine.flash_ssd_graphs import FlashSSDGraphs
                self.flash_graphs = FlashSSDGraphs(self)
        # Mode B v2 arms only with the graphs path (glue2 is graphed)
        self._tree2_on = self._t2_flag and self.flash_graphs is not None
        if self._tree2_on:
            print(f'[Mode B v2] second tree ON: K2={self.config.tree2_k}, '
                  f'F2={self.config.tree2_f}', flush=True)

        # D2 (#8) glue shrink: on all-hit rounds the winning tree row's
        # scratch strip replaces K of the K+1 glue-forward rows.
        self._d2_mode = os.environ.get("SSD_D2", "auto")
        if self._d2_mode != "0" and self.flash_graphs is not None:
            print(f'[Flash-SSD] D2 glue shrink ON (mode={self._d2_mode}; '
                  f'SSD_D2=0 to disable)', flush=True)
        if (getattr(self.config, 'flash_ssd', False)
                and not self._orig_enforce_eager
                and self.config.jit_speculate
                and self._jit_graph is None):
            self._capture_jit_decode_graph()
            print(f'[draft] jit decode graph captured '
                  f'(bs={self.config.max_num_seqs}, flash mode)', flush=True)
        if self.config.dynamic_mode == "tree_reject":
            if not self._orig_enforce_eager:
                if self._fx_graph is None:
                    self._capture_fixup_graph()
                    print(f'[Mode B] fixup graph captured '
                          f'(shape [{self.config.max_num_seqs}, {self.config.speculate_k}])', flush=True)
            else:
                K = self.config.speculate_k
                Bm = self.config.max_num_seqs
                self._fixup_trunk_kv(
                    torch.zeros(Bm, dtype=torch.int64, device=self.device),
                    torch.zeros(Bm, K, dtype=torch.int64, device=self.device),
                    torch.full((Bm,), K + 2, dtype=torch.int64, device=self.device),
                    torch.zeros(Bm, self.config.max_blocks, dtype=torch.int32, device=self.device),
                )
                torch.cuda.synchronize()
                print(f'[Mode B] fixup forward warmed (eager)', flush=True)

    def reconfigure(
        self,
        speculate_k: int,
        async_fan_out: int,
        fan_out_list: list[int],
        fan_out_list_miss: list[int],
        f_max: int | None,
        dynamic_mode: str,
        jit_speculate: bool,
    ):
        """Hot-reconfigure draft K, MQ_LEN, fan_out_list, scratchpads, and CUDA graphs."""
        if not self.draft_async:
            super().reconfigure(
                speculate_k, async_fan_out, fan_out_list, fan_out_list_miss,
                f_max, dynamic_mode, jit_speculate,
            )
            return

        old_k = self.config.speculate_k
        self._update_spec_config(
            speculate_k, async_fan_out, fan_out_list, fan_out_list_miss,
            f_max, dynamic_mode, jit_speculate,
        )
        self.prev_fork_keys = None
        self.prev_fork_block_tables = None
        self.prev_num_tokens = None

        self.flash_graphs = None
        self.flash_ssd_pad = None
        self.spec_sched = None
        if dynamic_mode != "tree_reject" or old_k != speculate_k:
            self._fx_graph = None

        if not getattr(self.config, 'flash_ssd', False) and not self.enforce_eager:
            for family in ("decode", "verify", "fi_tree_decode", "glue_decode"):
                self._drop_graph_family(family)
            self.prefill_wrappers = {}

        gc.collect()
        torch.cuda.empty_cache()

        if not getattr(self.config, 'flash_ssd', False) and not self.enforce_eager:
            default_dtype = torch.get_default_dtype()
            torch.set_default_dtype(self.hf_config.torch_dtype)
            torch.set_default_device("cuda")
            try:
                self._init_flashinfer_wrappers()
                # _init_flashinfer_wrappers binds a NEW dict of new wrappers,
                # but each Attention module still holds the dict it was given
                # in allocate_kv_cache(). Without re-pointing them, the graphs
                # captured below run the OLD wrappers, whose plan buffers are
                # never re-planned again: tree decode attends over stale
                # pages/masks and every draft token is rejected (lossless, but
                # ~0 accepted tokens/round for every arm after a hot swap).
                for module in self.model.modules():
                    if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                        module.prefill_wrappers = self.prefill_wrappers
                self._set_graph_family("decode", capture_cudagraph(self))
                if not self.config.use_eagle:
                    self._set_graph_family("verify", capture_verify_cudagraph(self))
                self._set_graph_family("fi_tree_decode", capture_fi_tree_decode_cudagraph(self))
                if self.config.use_eagle:
                    self._set_graph_family("glue_decode", capture_glue_decode_cudagraph(self))
            finally:
                torch.set_default_device("cpu")
                torch.set_default_dtype(default_dtype)

        self._setup_draft_spec_state()
        torch.cuda.synchronize(self.device)

    def draft_async_prefill(self):
        assert self.draft_async and self.is_draft

        # 1) Receive metadata then individual tensors
        # First recv metadata to learn sizes
        metadata = torch.zeros(5, dtype=torch.int64, device=self.device)
        dist.recv(metadata, src=0, group=self.async_pg)
        total_new_tokens, batch_size, max_blocks, use_eagle, eagle_act_dim = metadata.tolist()
        if use_eagle:
            assert eagle_act_dim == 3 * self.config.d_model_target, (
                f"EAGLE activation dimension {eagle_act_dim} does not match expected dimension 3 * {self.config.d_model_target}"
            )

        # 2) receive fused int64 payload (input_ids + num_tokens + draft_block_table)
        fused_total = total_new_tokens + batch_size + batch_size * max_blocks
        fused = recv_int64(self.async_pg, src=0, total_length=fused_total, device=self.device)
        off = 0
        input_ids = fused[off:off + total_new_tokens]; off += total_new_tokens
        num_tokens = fused[off:off + batch_size]; off += batch_size
        draft_block_table = fused[off:off + batch_size * max_blocks].view(batch_size, max_blocks).to(torch.int32); off += batch_size * max_blocks
        assert off == fused_total

        eagle_acts = None
        if use_eagle:
            eagle_acts = torch.zeros(
                total_new_tokens, eagle_act_dim, dtype=self.hf_config.torch_dtype, device=self.device,
            )
            dist.recv(eagle_acts, src=0, group=self.async_pg)

        prefill_ctxt = self.prepare_prefill_ctxt(num_tokens, draft_block_table)

        # 5) set up context exactly like prepare_prefill() does:
        set_context(
            is_prefill=True,
            cu_seqlens_q=prefill_ctxt["cu_seqlens_q"],
            cu_seqlens_k=prefill_ctxt["cu_seqlens_k"],
            max_seqlen_q=prefill_ctxt["max_seqlen_q"],
            max_seqlen_k=prefill_ctxt["max_seqlen_k"],
            slot_mapping=prefill_ctxt["slot_map"],
            context_lens=None,
        ) # , block_tables=block_tables, commenting this out essentially removes prefix caching

        # 6) run the draft model in prefill mode
        positions = prefill_ctxt["positions"]
        if self.config.use_eagle:
            self.run_model(input_ids, positions, is_prefill=True, last_only=True, hidden_states=eagle_acts)
        else:
            self.run_model(input_ids, positions, is_prefill=True, last_only=True, hidden_states=eagle_acts)

        # 7) clean up
        reset_context()
        return batch_size

    def _reset_tree_cache_tensors(self):
        """Reset tensor-backed tree cache to empty."""
        # initialize as empty keys on correct device; tokens/logits set to None until first populate
        self.tree_cache_keys = torch.zeros(
            (0, 3), dtype=torch.int64, device=self.device)
        self.tree_cache_tokens = None
        self.tree_cache_logits = None
        self.tree_cache_activations = None
        # Mode B (AUDIT D11): per-row path rank. Beam members share their
        # rank-0 sibling's key; the rank orders the W paths of a lookup.
        self.tree_cache_rank = None
        # Comb trees (#25): per-row mid-chain fork depth (0 for legacy
        # position-0 beams; -1 never shipped — children always fork).
        self.tree_cache_fdepth = None

    def _init_prealloc_buffers(self):
        # PERFORMANCE: pre-allocate constant tensors used every draft step to avoid repeated CUDA mallocs
        K, MQ_LEN = self.config.speculate_k, self.config.MQ_LEN
        d = self.device
        self._step_pos_offsets = torch.arange(K, device=d, dtype=torch.int64)[:, None] * MQ_LEN
        self._step_rope_offsets = torch.arange(K, device=d, dtype=torch.int64)[:, None]
        self._fan_idx_hit = torch.arange(K + 1, device=d, dtype=torch.int64).repeat_interleave(self.config.fan_out_t)
        self._fan_idx_miss = torch.arange(K + 1, device=d, dtype=torch.int64).repeat_interleave(self.config.fan_out_t_miss)
        self._arange_mq = torch.arange(MQ_LEN, device=d, dtype=torch.int64)
        self._arange_kp1 = torch.arange(K + 1, device=d, dtype=torch.int64)
        self._arange_2kp1 = torch.arange(2 * K + 1, device=d, dtype=torch.int64)

    def jit_speculate(self, 
                      request_keys: torch.Tensor, 
                      num_tokens: torch.Tensor, 
                      out_logits: torch.Tensor, 
                      out_tokens: torch.Tensor, 
                      temperatures: torch.Tensor, 
                      draft_block_tables: torch.Tensor,
                      target_recovery_activations: torch.Tensor = None):
        
        timing = self._sec_begin('jit_backup') if getattr(self, '_bench_measuring', False) else None
        input_ids = request_keys[:, -1]
        pos_offset = -1 if self.config.use_eagle else 0
        positions = num_tokens - 1 + pos_offset # want to write rec token at post N-1 since [0, ..., N-2] filled by prefill 
        context_lens = num_tokens + pos_offset # N+1
        # Calculate slot mapping vectorized
        block_idx = positions // self.block_size
        pos_in_block = positions % self.block_size
        batch_indices = torch.arange(input_ids.shape[0], device=self.device)
        slot_map = draft_block_tables[batch_indices, block_idx] * self.block_size + pos_in_block

        hidden_states = None
        spec_activations = None
        
        if self.config.use_eagle:
            assert target_recovery_activations is not None
            hidden_states = self.model.fc(target_recovery_activations.to(self.model.fc.weight.dtype))
            spec_activations = torch.empty(
                input_ids.shape[0], self.config.speculate_k,
                self.hf_config.hidden_size,
                dtype=self.hf_config.torch_dtype, device=self.device)

        for i in range(self.config.speculate_k): # we're going to glue after this anyways, and by sending the spec request target has verified we have K more slots left in our last page 
            set_context(
                is_prefill=False,
                slot_mapping=slot_map,
                context_lens=context_lens.to(torch.int32),
                block_tables=draft_block_tables,
                is_jit=True,
            )
            
            if self.config.use_eagle:
                logits, prenorm = self.run_model(input_ids, positions, is_prefill=False, last_only=True, hidden_states=hidden_states)
                spec_activations[:, i] = prenorm
                hidden_states = prenorm
            elif getattr(self, '_jit_graph', None) is not None:
                # Graphed single-token decode even when the runner is in
                # enforce_eager (flash) mode — run_model would route eager.
                logits = self._run_jit_decode_graph(
                    input_ids, positions, slot_map, context_lens, draft_block_tables)
            else:
                logits = self.run_model(input_ids, positions, is_prefill=False, last_only=True)
            
            out_logits[:, i, :] = logits
            reset_context()
            next_tokens = self.sampler(logits, temperatures, is_tree=True)
            out_tokens[:, i] = next_tokens
            
            # Update for next iteration
            input_ids = next_tokens
            positions = positions + 1
            context_lens = context_lens + 1
            # Update slot mapping for next position
            block_idx = positions // self.block_size
            pos_in_block = positions % self.block_size
            slot_map = draft_block_tables[batch_indices, block_idx] * self.block_size + pos_in_block

        if timing is not None:
            self._sec_end(timing)
        return spec_activations

    def hit_cache_and_respond(self, request_keys, B, K, num_tokens, temperatures, draft_block_tables, target_recovery_activations=None, fixup_mask=None):
        """Hits the cache (tensor-backed) and returns tensors to respond to the spec request."""
        global ttl
        # Draft model now returns full target vocab size logits (after d2t expansion)
        V = self.hf_config.vocab_size

        # Init miss slots with valid random logits so token IDs are in-vocab (fixes B>1 crash)
        timing = None
        if getattr(self, '_bench_measuring', False) and not self.config.jit_speculate:
            timing = self._sec_begin('fast_placeholder')
        out_logits = torch.empty((B, K, V), dtype=self.hf_config.torch_dtype, device=self.device).uniform_()
        out_tokens = out_logits.argmax(dim=-1)
        if timing is not None:
            self._sec_end(timing)
        cache_hits = torch.zeros(B, dtype=torch.int64, device=self.device)

        assert request_keys.shape == (B, 3), f"ERROR in hit_cache_and_respond: request_keys should be (B, 3), got {request_keys.shape}"
        
        hidden_size = self.hf_config.hidden_size
        out_activations = torch.zeros(
            B, K, hidden_size,
            dtype=self.hf_config.torch_dtype, device=self.device
        ) if self.config.use_eagle else None

        # Mode B (AUDIT D11): up to W-1 beam paths per request (rows sharing
        # the spine's cache key, ordered by rank). Defaults: no branches.
        _tree_b = self.config.dynamic_mode == "tree_reject"
        branch_counts = torch.zeros(B, dtype=torch.int64, device=self.device) if _tree_b else None
        _branch_idx = None
        _branch_valid = None
        hit_row_idx = None  # D2 (#8): winning tree row per request (hits only)

        # Statistics
        ttl += int(B)
        
        if self.config.verbose:
            print(f"[hit_cache_and_respond] Request keys: {request_keys}", flush=True)
            for i in range(B):
                rec_token = request_keys[i, 2].item()
                rec_text = self.tokenizer.decode([rec_token])
                print(f"  Req {i}: token={rec_token} ('{rec_text}')", flush=True)
        
        if self.tree_cache_keys.numel() > 0:
            # Vectorized membership against tensor cache
            eq = (request_keys.unsqueeze(1) == self.tree_cache_keys.unsqueeze(0))  # [B,T,3]
            match = torch.all(eq, dim=2)  # [B,T]
            cache_hits = match.any(dim=1)  # [B]
            # (No global hit counter here: `int(cache_hits.sum().item())` was
            # an unread statistic that forced a device sync on the critical
            # request->response path every round.)
            if getattr(self, '_tree2_on', False):
                # Mode B v2 conversion telemetry: fork-win keys seen vs hit
                _fk = request_keys[:, 1] >= 1000
                if not hasattr(self, '_t2_seen'):
                    self._t2_seen, self._t2_hit = 0, 0
                self._t2_seen += int(_fk.sum().item())
                self._t2_hit += int((_fk & cache_hits.bool()).sum().item())

            if _tree_b and self.tree_cache_rank is not None:
                # Rank-ordered multi-row gather: scores = -rank on matches,
                # -inf elsewhere; topk(W) descending => paths rank-ascending
                # (slot 0 = spine, slots 1.. = beam paths).
                W = self.config.tree_w
                T = match.shape[1]
                scores = torch.where(
                    match, -self.tree_cache_rank.float().unsqueeze(0).expand_as(match),
                    torch.full_like(match, float("-inf"), dtype=torch.float32))
                Wt = min(W, T)
                top_scores, top_idx = scores.topk(Wt, dim=1)       # [B, Wt]
                if Wt < W:
                    top_scores = torch.nn.functional.pad(top_scores, (0, W - Wt), value=float("-inf"))
                    top_idx = torch.nn.functional.pad(top_idx, (0, W - Wt))
                _branch_valid = top_scores[:, 1:] > float("-inf")  # [B, W-1]
                _branch_idx = top_idx[:, 1:]                       # [B, W-1]
                branch_counts = _branch_valid.sum(dim=1).to(torch.int64)
            
            if self.config.verbose:
                print(f"[hit_cache_and_respond] Cache hits: {cache_hits.sum().item()}/{B}", flush=True)
                print(f"[hit_cache_and_respond] Cache: {self.tree_cache_keys.shape[0]} entries", flush=True)
                
                # Build set of hit cache indices for marking
                hit_indices = set()
                if cache_hits.any():
                    idx = match.float().argmax(dim=1).to(torch.int64)
                    for i in range(B):
                        if cache_hits[i]:
                            hit_indices.add(idx[i].item())
                
                # Print cache entries with hit markers
                for i, key in enumerate(self.tree_cache_keys):
                    seq_id, k_idx, rec_token = key.tolist()
                    rec_text = self.tokenizer.decode([rec_token])
                    hit_marker = "[HIT]" if i in hit_indices else ""
                    print(f"    [{i}]: key=({seq_id}, {k_idx}, {rec_token}) -> value=('{rec_text}') {hit_marker}", flush=True)
            
            # Fill hits
            if not self.config.jit_speculate:
                # Sync-free: gather every row's best match and keep it only on
                # hit rows (torch.where), instead of `cache_hits.any()` plus
                # boolean-index assignment, which cost two device syncs on the
                # critical path. Same values: miss rows keep the placeholder.
                idx = match.float().argmax(dim=1).to(torch.int64)
                hit_row_idx = idx  # D2 (#8): the winning tree row = scratch strip
                sel = cache_hits.view(B, 1)
                out_tokens = torch.where(sel, self.tree_cache_tokens[idx], out_tokens)
                out_logits = torch.where(sel.unsqueeze(-1), self.tree_cache_logits[idx], out_logits)
                if self.config.use_eagle:
                    out_activations = torch.where(
                        sel.unsqueeze(-1), self.tree_cache_activations[idx], out_activations)
            elif cache_hits.all():
                # jit mode, all hits: serve every row from the cache.
                idx = match.float().argmax(dim=1).to(torch.int64)
                hit_row_idx = idx  # D2 (#8): the winning tree row = scratch strip
                out_tokens = self.tree_cache_tokens[idx].clone()
                out_logits = self.tree_cache_logits[idx].clone()
                if self.config.use_eagle:
                    out_activations = self.tree_cache_activations[idx].clone()
            elif self.config.jit_speculate: 
                # print(f'[hit_cache_and_respond] found a cache miss, running jit speculate', flush=True)
                if self.config.verbose:
                    print(f"[hit_cache_and_respond] Running JIT speculate for cache misses", flush=True)
                jit_acts = self.jit_speculate(
                    request_keys, 
                    num_tokens, 
                    out_logits, 
                    out_tokens,
                    temperatures,
                    draft_block_tables,
                    target_recovery_activations
                    ) # write into out_logits, out_tokens
                if self.config.use_eagle:
                    out_activations = jit_acts
        elif self.config.jit_speculate:
            # Cache is empty (first iteration), must JIT all
            if self.config.verbose:
                print(f"[hit_cache_and_respond] Cache empty, running JIT speculate for all", flush=True)
            jit_acts = self.jit_speculate(
                request_keys, 
                num_tokens, 
                out_logits, 
                out_tokens,
                temperatures,
                draft_block_tables,
                target_recovery_activations
                )
            if self.config.use_eagle:
                out_activations = jit_acts
            
        if fixup_mask is not None and not self.config.jit_speculate:
            # Mode B fork-win rows (AUDIT D11): their key is a forced miss
            # (k=-9), but the trunk KV was just fixed up, so a REAL jit chain
            # conditioned on the committed prefix replaces the garbage backup
            # — the chain is q-sampled, so it rides the ratio path as a hit.
            # (jit mode already jits all misses; this is the fast-backup case.)
            tmp_logits = torch.empty_like(out_logits)
            tmp_tokens = torch.empty_like(out_tokens)
            self.jit_speculate(request_keys, num_tokens, tmp_logits, tmp_tokens,
                               temperatures, draft_block_tables, None)
            fm = fixup_mask.unsqueeze(1)
            out_tokens = torch.where(fm, tmp_tokens, out_tokens)
            out_logits = torch.where(fm.unsqueeze(2), tmp_logits, out_logits)
            cache_hits = (cache_hits.to(torch.bool) | fixup_mask).to(torch.int64)

        rec_toks = request_keys[:, 2]

        branch_tokens = None
        out_logits_w = None
        branch_fdepth = None
        if _tree_b:
            W = self.config.tree_w
            # Pad invalid path slots with spine copies: in-vocab for the target
            # forward; the verifier gates on branch_counts (and the one-hot
            # rounds make a duplicate candidate unpickable anyway).
            branch_tokens = out_tokens.unsqueeze(1).expand(B, W - 1, K).contiguous()
            out_logits_w = torch.empty((B, W, K, V), dtype=out_logits.dtype, device=self.device)
            out_logits_w[:, 0] = out_logits
            out_logits_w[:, 1:] = out_logits.unsqueeze(1)
            # Comb trees (#25): each path's mid-chain fork depth (0 = legacy
            # position-0 beam), shipped so the verifier knows where to test it.
            branch_fdepth = torch.zeros(B, W - 1, dtype=torch.int64, device=self.device)
            if _branch_idx is not None:
                gath_tok = self.tree_cache_tokens[_branch_idx.reshape(-1)].view(B, W - 1, K)
                gath_log = self.tree_cache_logits[_branch_idx.reshape(-1)].view(B, W - 1, K, V)
                vmask = _branch_valid.view(B, W - 1, 1)
                branch_tokens = torch.where(vmask, gath_tok, branch_tokens)
                out_logits_w[:, 1:] = torch.where(vmask.unsqueeze(-1), gath_log, out_logits_w[:, 1:])
                if self.tree_cache_fdepth is not None:
                    gath_fd = self.tree_cache_fdepth[_branch_idx.reshape(-1)].view(B, W - 1)
                    branch_fdepth = torch.where(_branch_valid, gath_fd, branch_fdepth)

        return (out_tokens, out_logits, make_glue_decode_input_ids(out_tokens, rec_toks),
                cache_hits, out_activations, branch_counts, branch_tokens, out_logits_w,
                hit_row_idx, branch_fdepth)

    @torch.inference_mode()
    def _capture_jit_decode_graph(self):
        """One fixed-shape single-token decode graph at bs = max_num_seqs for
        the jit path (flash mode; vanilla mode has the full bucket family).
        Same buffer discipline as the fixup graph: everything the captured
        kernels read lives on self."""
        cfg = self.config
        Bm = cfg.max_num_seqs
        d = self.device
        self._jd_ids = torch.zeros(Bm, dtype=torch.int64, device=d)
        self._jd_pos = torch.zeros(Bm, dtype=torch.int64, device=d)
        self._jd_slots = torch.full((Bm,), -1, dtype=torch.int32, device=d)
        self._jd_ctx = torch.ones(Bm, dtype=torch.int32, device=d)
        self._jd_bt = torch.zeros(Bm, cfg.max_blocks, dtype=torch.int32, device=d)
        self._jd_out = torch.zeros(Bm, self.hf_config.hidden_size,
                                   dtype=self.hf_config.torch_dtype, device=d)
        set_context(is_prefill=False, slot_mapping=self._jd_slots,
                    context_lens=self._jd_ctx, block_tables=self._jd_bt,
                    is_jit=True)
        self._jd_out[:] = self.model(self._jd_ids, self._jd_pos)  # warmup
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._jd_out[:] = self.model(self._jd_ids, self._jd_pos)
        torch.cuda.synchronize()
        reset_context()
        self._jit_graph = g

    @torch.inference_mode()
    def _run_jit_decode_graph(self, input_ids, positions, slot_map, context_lens, dbt):
        """Replay the jit decode graph for B <= max_num_seqs rows (pads are
        slot -1 / page 0, outputs sliced away). Returns logits [B, V]."""
        Bm = self.config.max_num_seqs
        B = input_ids.shape[0]
        self._jd_ids.zero_(); self._jd_pos.zero_()
        self._jd_slots.fill_(-1); self._jd_ctx.fill_(1); self._jd_bt.zero_()
        self._jd_ids[:B] = input_ids
        self._jd_pos[:B] = positions
        self._jd_slots[:B] = slot_map.to(torch.int32)
        self._jd_ctx[:B] = context_lens.to(torch.int32)
        self._jd_bt[:B, :dbt.shape[1]] = dbt
        self._jit_graph.replay()
        return self.model.compute_logits(self._jd_out[:B], True)

    @torch.inference_mode()
    def _capture_fixup_graph(self):
        """Mode B (AUDIT D11): capture the fixed-shape [Bm, K] fixup forward.
        Buffers are replay inputs; capture runs with all slots -1 (stores
        skipped) and block tables at page 0 (reads zeros, output discarded)."""
        cfg = self.config
        Bm, K = cfg.max_num_seqs, cfg.speculate_k
        d = self.device
        self._fx_ids = torch.zeros(Bm * K, dtype=torch.int64, device=d)
        self._fx_pos = torch.zeros(Bm * K, dtype=torch.int64, device=d)
        self._fx_slots = torch.full((Bm * K,), -1, dtype=torch.int32, device=d)
        self._fx_ctx = torch.full((Bm,), K, dtype=torch.int32, device=d)
        self._fx_dbt = torch.zeros(Bm, cfg.max_blocks, dtype=torch.int32, device=d)
        # Held on self: the captured kernels keep only RAW pointers, so every
        # tensor they read must outlive the graph (a local here was freed and
        # reused after capture -> garbage cu_seqlens_q -> IMA at replay).
        self._fx_cu = torch.arange(Bm + 1, device=d, dtype=torch.int32) * K
        set_context(is_prefill=False, cu_seqlens_q=self._fx_cu, max_seqlen_q=K,
                    slot_mapping=self._fx_slots, context_lens=self._fx_ctx,
                    block_tables=self._fx_dbt)
        self.model(self._fx_ids, self._fx_pos)  # warmup
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.model(self._fx_ids, self._fx_pos)
        torch.cuda.synchronize()
        reset_context()
        self._fx_graph = g

    @torch.inference_mode()
    def _fixup_trunk_kv(self, fixup_len, fixup_tokens, num_tokens, dbt):
        """Mode B (AUDIT D11): after a fork win the committed tokens came from
        a beam path that was never glued, so the draft's paged trunk KV at
        those positions holds the rejected spine's KV. Re-run the committed
        tokens through one eager forward (static [B, K] window; pad slots are
        -1 so store_kvcache skips them, and pad queries' outputs are discarded)
        purely for the KV side effect.

        Row layout: real tokens first at positions nt-1-m .. nt-2, pads after.
        cache_seqlens = nt-1-m+K aligns the flash diag so real query j sees
        exactly positions <= its own; pads read stale KV but write nothing.

        The batch dim is padded to max_num_seqs so this forward has ONE shape
        for the process lifetime: the compiled layernorm dynamo-compiles per
        shape (~1.4 s stall measured mid-run before this), so a single shape +
        the startup warmup keeps compiles out of the serving path.
        """
        B_max = self.config.max_num_seqs
        B = fixup_tokens.shape[0]
        if B < B_max:
            pad = B_max - B
            fixup_len = torch.cat([fixup_len, torch.zeros(pad, dtype=fixup_len.dtype, device=self.device)])
            fixup_tokens = torch.cat([fixup_tokens, torch.zeros(pad, fixup_tokens.shape[1], dtype=fixup_tokens.dtype, device=self.device)])
            num_tokens = torch.cat([num_tokens, torch.full((pad,), self.config.speculate_k + 2, dtype=num_tokens.dtype, device=self.device)])
            dbt = torch.cat([dbt, torch.zeros(pad, dbt.shape[1], dtype=dbt.dtype, device=self.device)])
        B, K = fixup_tokens.shape
        j = torch.arange(K, device=self.device).unsqueeze(0)       # [1, K]
        m = fixup_len.unsqueeze(1)                                 # [B, 1]
        real = j < m
        pos = (num_tokens.unsqueeze(1) - 1 - m + j).clamp(min=0)   # [B, K]
        blk = dbt.gather(1, (pos // self.block_size).to(torch.int64)).to(torch.int64)
        slots = blk * self.block_size + (pos % self.block_size)
        slots = torch.where(real, slots, torch.full_like(slots, -1)).to(torch.int32)
        ctx = (num_tokens - 1 + K - fixup_len).to(torch.int32)
        if self._fx_graph is not None:
            self._fx_ids.copy_(fixup_tokens.reshape(-1))
            self._fx_pos.copy_(pos.reshape(-1))
            self._fx_slots.copy_(slots.reshape(-1))
            self._fx_ctx.copy_(ctx)
            self._fx_dbt.copy_(dbt)
            self._fx_graph.replay()
            return
        cu = torch.arange(B + 1, device=self.device, dtype=torch.int32) * K
        set_context(
            is_prefill=False, cu_seqlens_q=cu, max_seqlen_q=K,
            slot_mapping=slots.reshape(-1), context_lens=ctx,
            block_tables=dbt)
        # Direct module call: eager, no logits head, output discarded.
        self.model(fixup_tokens.reshape(-1), pos.reshape(-1))
        reset_context()

    def _service_spec_request(self, measure_overlap=False, token_only=False):
        """Receives a speculation request, serves it from cache, and sends results back in a single response."""
        _tree_b = self.config.dynamic_mode == "tree_reject"
        if _tree_b:
            meta = self.recv_tensor((4,), torch.int64)
            B, K, F, fixup_any = meta.tolist()
        else:
            meta = self.recv_tensor((3,), torch.int64)
            B, K, F = meta.tolist()
            fixup_any = 0

        # Receive all request payload in one fused int64 burst (includes temperatures encoded as int64)
        max_blocks = self.config.max_blocks
        fused_total = (3 * B) + B + (B * max_blocks) + B  # +B for temps_as_int64
        if _tree_b:
            fused_total += B + B * K  # fixup_len + fixup_tokens (AUDIT D11)
        _tk_recv = self._sec_begin('svc_recv')
        fused_req = recv_int64(self.async_pg, src=0,
                               total_length=fused_total, device=self.device)
        self._sec_end(_tk_recv)
        off = 0
        cache_keys = fused_req[off:off + (3 * B)].view(B, 3)
        off += 3 * B
        seq_ids = cache_keys[:, 0]
        num_tokens = fused_req[off:off + B].to(torch.int64)
        off += B
        draft_block_tables = fused_req[off:off + B *
                                       max_blocks].view(B, max_blocks).to(torch.int32)
        off += B * max_blocks
        temps_as_int64 = fused_req[off:off + B]
        off += B
        fixup_len = fixup_tokens = None
        if _tree_b:
            fixup_len = fused_req[off:off + B]
            off += B
            fixup_tokens = fused_req[off:off + B * K].view(B, K)
            off += B * K
        assert off == fused_total
        temperatures = temps_as_int64.to(torch.int32).view(torch.float32)

        target_recovery_activations = torch.zeros(
            B, 3 * self.config.d_model_target, dtype=self.hf_config.torch_dtype, device=self.device
        ) if self.config.use_eagle else None

        extend_counts = None
        extend_eagle_acts = None
        extend_token_ids = None

        if self.config.use_eagle:
            dist.recv(target_recovery_activations, src=0, group=self.async_pg)

            # Receive extend data for fused glue decode
            act_dim = 3 * self.config.d_model_target
            extend_counts = torch.zeros(B, dtype=torch.int64, device=self.device)
            extend_eagle_acts = torch.zeros(B, K, act_dim, dtype=self.hf_config.torch_dtype, device=self.device)
            extend_token_ids = torch.zeros(B, K, dtype=torch.int64, device=self.device)
            dist.recv(extend_counts, src=0, group=self.async_pg)
            dist.recv(extend_eagle_acts, src=0, group=self.async_pg)
            dist.recv(extend_token_ids, src=0, group=self.async_pg)

            if self.config.verbose:
                recovery_tokens_target = cache_keys[:, 2].clone()
                print(f"\n{'='*80}", flush=True)
                print(f"[CACHE REQUEST] Batch size: {B}, Spec depth: {K}", flush=True)
                for i in range(B):
                    seq_id = cache_keys[i, 0].item()
                    keep_idx = cache_keys[i, 1].item()
                    rec_token_target = recovery_tokens_target[i].item()
                    rec_token_text = self.tokenizer.decode([rec_token_target])
                    n_ext = extend_counts[i].item()
                    print(f"  Seq {seq_id}: keep_idx={keep_idx}, recovery_token={rec_token_target} ('{rec_token_text}'), n_ext={n_ext}", flush=True)
                print(f"{'='*80}\n", flush=True)

        _tk_hit = self._sec_begin('svc_hit')
        (out_tokens, out_logits, glue_decode_input_ids, cache_hits, out_activations,
         branch_counts, branch_tokens, out_logits_w, hit_row_idx,
         branch_fdepth) = self.hit_cache_and_respond(
            cache_keys, B, K, num_tokens, temperatures, draft_block_tables, target_recovery_activations)
        self._sec_end(_tk_hit)

        if self.config.verbose:
            print(f"[CACHE RESPONSE]", flush=True)
            for i in range(B):
                hit_status = "HIT" if cache_hits[i].item() == 1 else "MISS"
                print(f"  Seq {cache_keys[i, 0].item()}: {hit_status}", flush=True)
                if cache_hits[i].item() == 1 or self.config.jit_speculate:
                    tokens_list = out_tokens[i, :K].tolist()
                    tokens_text = [self.tokenizer.decode([t]) for t in tokens_list]
                    print(f"    Tokens: {tokens_list}", flush=True)
                    print(f"    Detokenized: {tokens_text}", flush=True)
            print(f"", flush=True)

        if _tree_b:
            _tk_send = self._sec_begin('svc_send')
            fused_response = torch.cat([
                cache_hits.reshape(-1), branch_counts.reshape(-1),
                out_tokens.reshape(-1).to(torch.int64),
                branch_tokens.reshape(-1).to(torch.int64),
                branch_fdepth.reshape(-1)])
            dist.send(fused_response, dst=0, group=self.async_pg)
            dist.send(out_logits_w[:, :, :K, :].contiguous(), dst=0, group=self.async_pg)
            self._sec_end(_tk_send)
            # Fork-win trunk fixup (AUDIT D11): re-ingest the committed beam
            # tokens into the paged trunk KV — a CORRECTNESS requirement (the
            # draft's trunk holds the rejected spine's KV at those positions).
            # Post-send so the target's verify overlaps the replay; the trunk
            # isn't read again until the glue decode. (The jit-chain fill for
            # these rows was tried and measured NEGATIVE — ledger entry — so
            # fork-win rows go back to the plain forced-miss backup.)
            if fixup_any:
                _tk_fx = self._sec_begin('svc_fixup')
                self._fixup_trunk_kv(fixup_len, fixup_tokens, num_tokens, draft_block_tables)
                self._sec_end(_tk_fx)
            if getattr(self, '_tree2_on', False):
                # Mode B v2 (#24): stash this round's top beam path; the
                # second tree decodes in the idle window after populate.
                # Clones: nt/dbt/temps/seq_ids are views into the fused recv
                # buffer, which the NEXT round's recv overwrites.
                self._t2_ctx = dict(
                    B=B, path=branch_tokens[:, 0].contiguous(),
                    nt=num_tokens.clone(), dbt=draft_block_tables.clone(),
                    temps=temperatures.clone(), seq_ids=seq_ids.clone())
        else:
            fused_response = torch.cat([cache_hits.reshape(-1), out_tokens.reshape(-1).to(torch.int64)])
            dist.send(fused_response, dst=0, group=self.async_pg)
            if not token_only:
                dist.send(out_logits[:, :K, :].contiguous(), dst=0, group=self.async_pg)

        overlap = (self._sec_begin('overlap')
                   if measure_overlap and B == self.config.max_num_seqs else None)
        # SpecSched++: cache_keys[:, 1] is this round's verified outcome index
        # k_accepted (number of accepted draft tokens; negative on first round).
        # Runs AFTER the response send: the EMAs only feed allocate() for the
        # tree built below, and the cache lookup does not read them. Before
        # the send, these ~20 eager ops (~0.8 ms) sat on the target's
        # critical path every round (the target blocks on this response).
        if getattr(self, 'spec_sched', None) is not None:
            # No .any()/boolean-index here: both force a D2H sync on the
            # just-received feedback; update_acceptance masks invalid rows
            # (k_acc < 0) internally instead.
            _tk_upd = self._sec_begin('alloc_update')
            self.spec_sched.update_acceptance(cache_keys[:, 0], cache_keys[:, 1])
            self._sec_end(_tk_upd)
            if getattr(self.spec_sched, "_log_rankcdf", None) and (
                self._bench_measuring or "SSD_BENCH_WARMUP_REQUESTS" not in os.environ
            ):
                # Rank-CDF fit pass (#26): keys are (seq, k*, t*) triples.
                self.spec_sched.log_rank_outcome(
                    cache_keys[:, 0], cache_keys[:, 1], cache_keys[:, 2]
                )

        partial_tree_decode_args = {
            "num_tokens": num_tokens,
            "seq_ids": seq_ids,
            "temperatures": temperatures,
            "dbt": draft_block_tables,
            "cache_hits": cache_hits,
            "returned_tokens": out_tokens,
            "target_recovery_activations": target_recovery_activations,
            "previous_activations": out_activations,
            "extend_counts": extend_counts,
            "extend_eagle_acts": extend_eagle_acts,
            "extend_token_ids": extend_token_ids,
            # D2 (#8): winning tree row per request (valid on hit rows only)
            # + the gathered fork logits — the tree cache itself is reset
            # before _build_tree_batch runs, so these refs carry the round.
            "hit_row_idx": hit_row_idx,
            "returned_logits": out_logits,
        }

        return glue_decode_input_ids, partial_tree_decode_args, overlap

    def prepare_prefill_ctxt(
        self,
        num_tokens: torch.Tensor,  # [B]
        draft_block_table: torch.Tensor,  # [B, max_blocks]
    ) -> dict:
        """
        Prepare context for prefill forward pass.
        """
        B = num_tokens.shape[0]
        total = num_tokens.sum().item()
        cu_seqlens_q = torch.zeros(B + 1, dtype=torch.int32, device=self.device)
        cu_seqlens_q[1:] = torch.cumsum(num_tokens, dim=0)
        batch_indices = torch.arange(B, device=self.device, dtype=torch.int64).repeat_interleave(num_tokens)
        positions = torch.arange(total, device=self.device, dtype=torch.int64) - cu_seqlens_q[:-1].to(torch.int64).repeat_interleave(num_tokens)
        max_seqlen_q = num_tokens.max().item()

        # Calculate block indices and offsets for ALL positions
        block_indices = (positions // self.block_size).to(torch.int64)
        offsets = (positions % self.block_size).to(torch.int32)

        # Get block IDs for each position from dbt
        block_ids = draft_block_table[batch_indices, block_indices]

        # Calculate slot_map for each position
        slot_map = (block_ids * self.block_size + offsets).to(torch.int32)

        return {
            "positions": positions,
            "slot_map": slot_map,
            "cu_seqlens_q": cu_seqlens_q,
            "cu_seqlens_k": cu_seqlens_q.clone(),
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_k": max_seqlen_q,
        }

    
    def prepare_glue_decode_ctxt(self, num_tokens, input_ids, dbt, B):
        K = self.config.speculate_k
        pos_offset = -1 if self.config.use_eagle else 0
        positions_start = (num_tokens - 1 + pos_offset).unsqueeze(-1)
        positions_grid = positions_start + self._arange_kp1

        # Calculate block indices and offsets for ALL positions
        block_indices = (positions_grid // self.block_size).to(torch.int64)
        offsets = (positions_grid % self.block_size).to(torch.int32)

        # Get block IDs for each position from dbt
        B_expanded = torch.arange(B, device=self.device).unsqueeze(-1).expand(-1, K + 1)
        blk_ids = dbt[B_expanded, block_indices]

        # Calculate slot_map for each position
        slot_map_grid = blk_ids * self.block_size + offsets

        # Flattened tensors for varlen decode
        positions_flat = positions_grid.reshape(-1).to(torch.int64)
        slot_map_flat = slot_map_grid.reshape(-1).to(torch.int32)

        context_lens = (num_tokens + pos_offset + K).to(torch.int32)
        seqlen_q = torch.full((B,), K + 1, dtype=torch.int32, device=self.device)
        cu_seqlens_q = torch.zeros(B + 1, dtype=torch.int32, device=self.device)
        cu_seqlens_q[1:] = torch.cumsum(seqlen_q, dim=0)

        return {
            "input_ids": input_ids,
            "positions": positions_flat,
            "slot_map": slot_map_flat,
            "cu_seqlens_q": cu_seqlens_q,
            "max_seqlen_q": K + 1,
            "context_lens": context_lens,
            "block_tables": dbt,
        }

    def prepare_glue_decode_ctxt_eagle(self, num_tokens, fused_ids, fused_hs, extend_counts, seqlens_q, cu_seqlens_q, dbt, B):
        """Prepare context for EAGLE glue decode with FA varlen causal.

        Tokens packed contiguously: [ext_0..ext_{n0-1}, rec_0, spec_0..spec_{K-1}, ext_1..., ...]
        No padding within sequences. cu_seqlens_q has variable per-seq lengths.
        """
        K = self.config.speculate_k
        total_real = int(cu_seqlens_q[-1].item())

        # Per-token batch index and local offset within each seq
        batch_idx = torch.repeat_interleave(torch.arange(B, device=self.device), seqlens_q)  # [total_real]
        local_off = torch.arange(total_real, device=self.device) - cu_seqlens_q[:-1].long().repeat_interleave(seqlens_q)

        # Positions: extend starts at num_tokens-2-n_ext, then rec, then spec
        # base_pos[b] = num_tokens[b] - 2 - extend_counts[b] (position of first extend token)
        base_pos = (num_tokens - 2 - extend_counts).long()  # [B]
        positions = (base_pos[batch_idx] + local_off).to(torch.int64)

        # Context lens: last token (spec K-1) at pos num_tokens-2+K, cache has 0..num_tokens-2+K
        context_lens = (num_tokens - 1 + K).to(torch.int32)

        # Slot mapping
        block_idx = (positions // self.block_size).clamp(0, dbt.shape[1] - 1).to(torch.int64)
        block_off = (positions % self.block_size).to(torch.int32)
        blk_ids = dbt[batch_idx, block_idx]
        slot_map = (blk_ids * self.block_size + block_off).to(torch.int32)

        return {
            "input_ids": fused_ids,
            "positions": positions,
            "slot_map": slot_map,
            "hidden_states": fused_hs,
            "cu_seqlens_q": cu_seqlens_q,
            "max_seqlen_q": 2 * K + 1,
            "context_lens": context_lens,
            "block_tables": dbt,
        }

    def _construct_tree_decode_args(self, partial_tree_decode_args, rec_flat, dbt):
        # tree decode needs (input_ids, positions) that are [N], wrapper plan handles batch size of attn computation 
        # rec_flat is [N]
        
        B = dbt.shape[0]
        K = self.config.speculate_k
        F = self.config.async_fan_out
        N = rec_flat.shape[0]
        cache_hits = partial_tree_decode_args["cache_hits"]

        if __debug__:
            assert N == B*self.config.MQ_LEN, f"ERROR in _construct_tree_decode_args: N should be B*self.config.MQ_LEN={B*self.config.MQ_LEN}, got {N}"

        b_flat = torch.arange(B, device=self.device, dtype=torch.int64)[:, None].expand(B, self.config.MQ_LEN).flatten()
        fkp1_flat = self._arange_mq.repeat(B)
        j_idx_flat = torch.cat([self._fan_idx_hit if hit else self._fan_idx_miss for hit in cache_hits])
        metadata = torch.tensor([B, K, F, N], dtype=torch.int64, device=self.device)

        seq_ids = partial_tree_decode_args["seq_ids"]
        seq_ids_expanded = seq_ids[b_flat]
        pos_offset = -1 if self.config.use_eagle else 0
        positions = (partial_tree_decode_args["num_tokens"][b_flat] - 1 + pos_offset) + (K + 1) + fkp1_flat
        rope_positions = (partial_tree_decode_args["num_tokens"][b_flat] - 1 + pos_offset) + j_idx_flat + 1
        temperatures = partial_tree_decode_args["temperatures"][b_flat]

        tree_decode_args = {
            "metadata": metadata,
            "input_ids": rec_flat,  # [N]
            "positions": positions,  # [N]
            "rope_positions": rope_positions, # [N], these are to be passed into model fwd 
            # the dbt is now [B, M] in the seq fan out codebase
            "block_tables": dbt,
            "temps": temperatures,  # [N]
            "rec_flat": rec_flat,  # [N]
            "seq_ids_expanded": seq_ids_expanded,  # [N]
            "cache_hits": cache_hits,  # [B] # we also want returned_tokens which is [B, K]
        }

        return tree_decode_args

    def _build_tree_batch(self, partial_tree_decode_args, glue_decode_input_ids):
        if self.config.verbose:
            print(f'about to build tree batch')
        K = self.config.speculate_k
        dbt = partial_tree_decode_args["dbt"]
        cache_hits = partial_tree_decode_args["cache_hits"]
        cache_hits_list = cache_hits.tolist()
        pos_offset = -1 if self.config.use_eagle else 0

        if self.config.use_eagle:
            B = partial_tree_decode_args["num_tokens"].shape[0]
            extend_counts = partial_tree_decode_args.get("extend_counts")
            if extend_counts is None:
                extend_counts = torch.zeros(B, dtype=torch.int64, device=self.device)
            extend_eagle_acts_batch = partial_tree_decode_args.get("extend_eagle_acts")
            extend_token_ids_batch = partial_tree_decode_args.get("extend_token_ids")
            target_acts = partial_tree_decode_args["target_recovery_activations"]
            prev_acts = partial_tree_decode_args["previous_activations"]
            hidden_size = self.hf_config.hidden_size
            fc_dtype = self.model.fc.weight.dtype

            gd_view = glue_decode_input_ids.view(B, K + 1)
            rec_tok_ids = gd_view[:, 0]
            spec_tok_ids = gd_view[:, 1:]

            # Variable per-seq lengths: n_ext[b] + K + 1
            seqlens_q = (extend_counts + K + 1).to(torch.int32)
            cu_seqlens_q = torch.zeros(B + 1, dtype=torch.int32, device=self.device)
            cu_seqlens_q[1:] = torch.cumsum(seqlens_q, 0)
            total_real = int(cu_seqlens_q[-1].item())

            # Build packed fused_ids and fused_hs (no padding, no for loops)
            fused_ids = torch.zeros(total_real, dtype=torch.int64, device=self.device)
            fused_hs = torch.zeros(total_real, hidden_size, dtype=self.hf_config.torch_dtype, device=self.device)

            # Per-token batch index and local offset
            batch_idx = torch.repeat_interleave(torch.arange(B, device=self.device), seqlens_q)
            local_off = torch.arange(total_real, device=self.device) - cu_seqlens_q[:-1].long().repeat_interleave(seqlens_q)
            n_ext = extend_counts.long()  # [B]
            n_ext_per_tok = n_ext[batch_idx]  # [total_real]

            # Classify each token: extend (local < n_ext), rec (local == n_ext), spec (local > n_ext)
            is_extend = local_off < n_ext_per_tok
            is_rec = local_off == n_ext_per_tok
            is_spec = local_off > n_ext_per_tok

            # Extend + rec tokens: batch fc into single call
            is_target_conditioned = is_extend | is_rec
            tc_b = batch_idx[is_target_conditioned]
            tc_local = local_off[is_target_conditioned]
            tc_n_ext = n_ext_per_tok[is_target_conditioned]

            # Gather target acts: extend uses extend_eagle_acts_batch[b,j], rec uses target_acts[b]
            tc_is_ext = tc_local < tc_n_ext
            tc_acts = torch.empty(tc_b.size(0), target_acts.size(1), dtype=fc_dtype, device=self.device)
            if tc_is_ext.any() and extend_eagle_acts_batch is not None:
                ext_b = tc_b[tc_is_ext]
                ext_j = tc_local[tc_is_ext]
                tc_acts[tc_is_ext] = extend_eagle_acts_batch[ext_b, ext_j].to(fc_dtype)
                fused_ids[is_extend] = extend_token_ids_batch[ext_b, ext_j]
            tc_acts[~tc_is_ext] = target_acts[tc_b[~tc_is_ext]].to(fc_dtype)
            fused_ids[is_rec] = rec_tok_ids[batch_idx[is_rec]]

            # Single batched fc call
            fused_hs[is_target_conditioned] = self.model.fc(tc_acts)

            # Spec tokens: ids from spec_tok_ids, hs from prev_acts (self-conditioned, no fc)
            spec_j = local_off[is_spec] - n_ext_per_tok[is_spec] - 1  # 0..K-1
            fused_ids[is_spec] = spec_tok_ids[batch_idx[is_spec], spec_j]
            fused_hs[is_spec] = prev_acts[batch_idx[is_spec], spec_j]

            glue_decode_ctxt = self.prepare_glue_decode_ctxt_eagle(
                num_tokens=partial_tree_decode_args["num_tokens"],
                fused_ids=fused_ids, fused_hs=fused_hs,
                extend_counts=extend_counts, seqlens_q=seqlens_q,
                cu_seqlens_q=cu_seqlens_q, dbt=dbt, B=B,
            )
        else:
            # Non-EAGLE: K+1 per seq, uses verify CG path
            B = glue_decode_input_ids.shape[0] // (K + 1)
            assert B == partial_tree_decode_args["num_tokens"].shape[0]
            glue_decode_ctxt = self.prepare_glue_decode_ctxt(
                num_tokens=partial_tree_decode_args["num_tokens"],
                input_ids=glue_decode_input_ids,
                dbt=dbt, B=B,
            )

        # Pre-compute tree decode args (overlap CPU with GPU)
        _pre_b_flat = torch.arange(B, device=self.device, dtype=torch.int64)[:, None].expand(B, self.config.MQ_LEN).flatten()
        _pre_fkp1_flat = self._arange_mq.repeat(B)
        _pre_j_idx_flat = torch.cat([self._fan_idx_hit if int(h) else self._fan_idx_miss for h in cache_hits_list])
        N_pre = _pre_b_flat.shape[0]
        _pre_metadata_ints = (B, K, self.config.async_fan_out, N_pre)
        _pre_seq_ids_expanded = partial_tree_decode_args["seq_ids"][_pre_b_flat]
        _pre_positions = (partial_tree_decode_args["num_tokens"][_pre_b_flat] - 1 + pos_offset) + (K + 1) + _pre_fkp1_flat
        _pre_rope_positions = (partial_tree_decode_args["num_tokens"][_pre_b_flat] - 1 + pos_offset) + _pre_j_idx_flat + 1
        _pre_temperatures = partial_tree_decode_args["temperatures"][_pre_b_flat]

        # --- Run glue decode forward ---
        # D2 (#8) glue shrink: on an all-hit round the winning tree row m's
        # scratch strip already holds the RoPE-correct K/V of this round's
        # glue tokens 0..K-1 ([rec, x'_1..x'_{K-1}]) at exactly their
        # materialization positions (same tokens, same true-prefix context),
        # and the fork logits for rows 0..K-1 are the cached tree logits.
        # So the K+1-token glue forward reduces to two strip copies plus a
        # 1-token graphed decode of x'_K. Gates: flash graphs + non-EAGLE
        # (strip layout), not Mode B (fixup rows fake hits with no strip),
        # every row a true cache hit, SSD_D2=0 kill-switch.
        _d2_rows = partial_tree_decode_args.get("hit_row_idx")
        _d2_mode = getattr(self, '_d2_mode', "0")
        _d2 = ((_d2_mode == "1" or (_d2_mode == "auto" and B == 1))
               and self.flash_graphs is not None
               and not self.config.use_eagle
               and self.config.dynamic_mode != "tree_reject"
               and _d2_rows is not None
               and all(cache_hits_list))
        glue_prenorm = None
        if _d2:
            _tk_glue = self._sec_begin('glue_d2')
            m = _d2_rows
            pad_ = self.flash_ssd_pad
            ks = pad_.k_scratch[:, m]              # [L, B, K, Hkv, D] gather
            vs = pad_.v_scratch[:, m]
            # (a) strip -> glue buffer cols 0..K-1 (all layers at once)
            pad_.k_glue[:, :B, :K] = ks
            pad_.v_glue[:, :B, :K] = vs
            # (b) strip -> paged slots of glue positions 0..K-1. A paged slot
            # IS the flat row index of [blocks*block_size, Hkv, D] (the
            # store_kvcache contract), so this is one indexed copy per cache.
            slot_grid = glue_decode_ctxt["slot_map"].view(B, K + 1)
            flat_slots = slot_grid[:, :K].reshape(-1).to(torch.int64)
            L_, _, _, Hkv_, D_ = ks.shape
            self.kv_cache[0].flatten(1, 2)[:, flat_slots] = ks.reshape(L_, B * K, Hkv_, D_)
            self.kv_cache[1].flatten(1, 2)[:, flat_slots] = vs.reshape(L_, B * K, Hkv_, D_)
            # (c) 1-token graphed decode of x'_K: paged write at n'-1+K, glue
            # capture into col K, logits = fork row K.
            gd_grid = glue_decode_input_ids.view(B, K + 1)
            pos_grid = glue_decode_ctxt["positions"].view(B, K + 1)
            last_logits = self.flash_graphs.run_glue1(
                B, gd_grid[:, K].contiguous(), pos_grid[:, K].contiguous(),
                slot_grid[:, K].contiguous(), glue_decode_ctxt["context_lens"],
                glue_decode_ctxt["block_tables"])
            # (d) fork rows 0..K-1 replayed from the cached tree logits (the
            # hit gather that already rode the response), row K fresh.
            glue_decode_logits = torch.cat(
                [partial_tree_decode_args["returned_logits"],
                 last_logits.unsqueeze(1)], dim=1)
            self._sec_end(_tk_glue)
        elif self.flash_graphs is not None and not self.config.use_eagle:
            # CUDA-graph replay (glue K/V capture into the buffer is baked in)
            _tk_glue = self._sec_begin('glue_full')
            glue_decode_logits_flat = self.flash_graphs.run_glue(
                B,
                glue_decode_ctxt["input_ids"], glue_decode_ctxt["positions"],
                glue_decode_ctxt["slot_map"], glue_decode_ctxt["context_lens"],
                glue_decode_ctxt["block_tables"],
            )
            self._sec_end(_tk_glue)
        else:
            glue_fssd = None
            if self.flash_ssd_pad is not None:
                glue_fssd = FlashSSDPayload(
                    mode="glue_capture",
                    scratchpad=self.flash_ssd_pad,
                    seq_slot=torch.arange(B, device=self.device).repeat_interleave(K + 1),
                    glue_col=self._arange_kp1.repeat(B),
                )
            set_context(
                is_prefill=False,
                cu_seqlens_q=glue_decode_ctxt["cu_seqlens_q"],
                max_seqlen_q=glue_decode_ctxt["max_seqlen_q"],
                slot_mapping=glue_decode_ctxt["slot_map"],
                context_lens=glue_decode_ctxt["context_lens"],
                block_tables=glue_decode_ctxt["block_tables"],
                flash_ssd=glue_fssd,
            )

            if self.config.use_eagle:
                fused_hs_flat = glue_decode_ctxt["hidden_states"]
                glue_decode_logits_flat, glue_prenorm = self.run_model(
                    glue_decode_ctxt["input_ids"], glue_decode_ctxt["positions"],
                    is_prefill=False, last_only=False, hidden_states=fused_hs_flat)
            else:
                glue_decode_logits_flat = self.run_model(
                    glue_decode_ctxt["input_ids"], glue_decode_ctxt["positions"],
                    is_prefill=False, last_only=False)

            reset_context()

        # --- Extract K+1 logits/prenorms at rec+spec positions ---
        if _d2:
            pass  # glue_decode_logits composed above (cache rows + fresh row K)
        elif self.config.use_eagle:
            # Packed layout: rec at cu_seqlens_q[b] + n_ext[b], spec follows
            cu_q = glue_decode_ctxt["cu_seqlens_q"]
            rec_offsets = cu_q[:-1].long() + extend_counts.long()  # [B]
            extract_idx = rec_offsets.unsqueeze(1) + self._arange_kp1.unsqueeze(0)  # [B, K+1]
            flat_idx = extract_idx.flatten()
            glue_decode_logits = glue_decode_logits_flat[flat_idx].view(B, K + 1, -1)
            if glue_prenorm is not None:
                glue_prenorm_kp1 = glue_prenorm[flat_idx].view(B, K + 1, -1)
        else:
            # run_model may return [B*(K+1), V] (eager/flash-replay, row-flat)
            # or [B, K+1, V] (vanilla graphed path) — compare total rows, not
            # dim 0 (an earlier dim-0 check aborted valid vanilla runs).
            _v = glue_decode_logits_flat.shape[-1]
            if glue_decode_logits_flat.numel() // _v != B * (K + 1):
                raise RuntimeError(
                    f"glue logits shape mismatch: B={B}, K+1={K + 1}, ids="
                    f"{tuple(glue_decode_input_ids.shape)}, flat="
                    f"{tuple(glue_decode_logits_flat.shape)}, num_tokens="
                    f"{tuple(partial_tree_decode_args['num_tokens'].shape)}, "
                    f"graphs={self.flash_graphs is not None}")
            glue_decode_logits = glue_decode_logits_flat.reshape(B, K + 1, -1)
            if glue_prenorm is not None:
                glue_prenorm_kp1 = glue_prenorm.view(B, K + 1, -1)

        # --- Fork input ids (rec + spec tokens), needed by the allocator too ---
        if self.config.use_eagle:
            gd_for_fork = gd_view  # [B, K+1] already computed above
        else:
            gd_for_fork = glue_decode_input_ids.reshape(B, K + 1)

        # --- SpecSched++: this round's dynamic fan-out from live glue logits ---
        counts_b = None
        _fork_idx = None
        self._beam_rank_flat = None
        if getattr(self, 'spec_sched', None) is not None:
            _tk = self._sec_begin('alloc')
            # Token confidences c_{i,j} = p_draft(s_j) are computed inside
            # allocate from the same full-V lse as the gains (one pass), and
            # fork_idx is the fork helper's topk — both were separate full-V
            # passes before. Sync-free: no .item()/.max() on this path.
            counts_b, _bypass, _fork_idx = self.spec_sched.allocate(
                glue_decode_logits, gd_for_fork, None,
                partial_tree_decode_args["seq_ids"])
            if _FORCE_UNIFORM_COUNTS and self.spec_sched.mode == "intra_seq":
                # Overhead ablation: keep all allocator work but build the
                # same tree as static SSD, so acceptance/cache behaviour match
                # the uniform arm and only the extra computation differs.
                _key = tuple(self.config.fan_out_list)
                if getattr(self, '_forced_uniform_key', None) != _key:
                    self._forced_uniform_key = _key
                    self._forced_uniform_counts = torch.tensor(
                        _key, device=self.device, dtype=torch.int64
                    ).unsqueeze(0).expand(self.config.max_num_seqs, -1).contiguous()
                counts_b = self._forced_uniform_counts[:B]
            if (self.spec_sched.mode in ("intra_seq", "batch_global")
                    and os.environ.get("SSD_RECORD_BRANCH_VECTORS") == "1"):
                if getattr(self, "_bench_measuring", False):
                    # Retain per-request outcome-bin allocations on device;
                    # serialize them only after the measured interval.
                    self._batch_global_alloc_counts.append(counts_b.detach())
            if self.spec_sched.mode == "batch_global":
                # Ledger #10: ragged rows. Row b holds counts_b[b].sum() tree
                # rows (bypassed rows hold 0); the BATCH total is exactly
                # B*MQ_LEN, so N, graph shapes and the scratchpad layout are
                # unchanged. output_size keeps repeat_interleave sync-free.
                MQ = self.config.MQ_LEN
                row_totals = counts_b.sum(dim=1)                       # [B]
                _pre_b_flat = torch.repeat_interleave(
                    torch.arange(B, device=self.device, dtype=torch.int64),
                    row_totals, output_size=B * MQ)
                _pre_j_idx_flat = torch.repeat_interleave(
                    self._arange_kp1.repeat(B), counts_b.reshape(-1),
                    output_size=B * MQ)
                # Within-row slot index (vanilla paged slots only; the flash
                # path ignores it but the compiled step prep still wants it).
                row_offsets = row_totals.cumsum(0) - row_totals
                _pre_fkp1_flat = (torch.arange(B * MQ, device=self.device, dtype=torch.int64)
                                  - torch.repeat_interleave(row_offsets, row_totals,
                                                            output_size=B * MQ))
                _pre_positions = (partial_tree_decode_args["num_tokens"][_pre_b_flat]
                                  - 1 + pos_offset) + (K + 1) + _pre_fkp1_flat
                _pre_seq_ids_expanded = partial_tree_decode_args["seq_ids"][_pre_b_flat]
                _pre_temperatures = partial_tree_decode_args["temperatures"][_pre_b_flat]
                # Stage-1 ragged plan needs per-row totals host-side; start the
                # D2H early and consume it at plan time (see _plan_flash_ssd_stage1).
                # [:B]: the batch SHRINKS when a sequence hits EOS early — the
                # full-buffer copy_ was the root of every bg integration crash
                # (shape error at the copy under launch blocking; async device
                # asserts surfacing at later syncs without it).
                self._bg_row_totals_pin[:B].copy_(row_totals, non_blocking=True)
                self._bg_row_totals_ev.record()
            else:
                # Recompute outcome indices / rope positions from this allocation.
                _pre_j_idx_flat = _row_repeat_index(counts_b, self.config.MQ_LEN).flatten()
            _pre_rope_positions = (partial_tree_decode_args["num_tokens"][_pre_b_flat] - 1 + pos_offset) + _pre_j_idx_flat + 1
            if self.spec_sched.mode in ("tree_beam", "tree_reject"):
                # Pillar 3: converted outcomes spend ranks >=2 as a beam under
                # candidate 0. Mode A commits draft-side and is greedy-gated
                # (AUDIT D3); Mode B ships every path to the verifier's
                # lossless multi-round rejection, so no gate (AUDIT D11).
                MQ = self.config.MQ_LEN
                bc = self.spec_sched._beam_convert  # [B, K+1]
                if self.spec_sched.mode == "tree_beam":
                    greedy = (partial_tree_decode_args["temperatures"] == 0).unsqueeze(1)
                    bc = bc & greedy
                k2 = _pre_j_idx_flat.view(B, MQ)
                rank2 = beam_ranks(counts_b, k2, MQ)
                in_blk = bc.gather(1, k2)                   # whole converted blocks
                beam_row2 = in_blk & (rank2 >= 2)           # ranks >=2 become beam
                # _beam_rank_flat stores the step-0 SELECTION index directly:
                # beam member at sibling-rank w takes the (w)-th ranked token
                # under the shared root, i.e. topk index w-1 (>=1 <=> beam).
                self._beam_rank_flat = torch.where(
                    beam_row2, rank2 - 1, torch.zeros_like(rank2)).flatten()
                # Winner groups: the greedy path (rank 0) + its beam members.
                # Rank-1 stays an independent sibling guess with its own key.
                self._beam_in_flat = (in_blk & (rank2 != 1)).flatten()
                # GPU-side counter (one sync at exit): did Mode A fire at all?
                _brs = beam_row2.sum()
                self._beam_rows_total = (
                    _brs if not hasattr(self, '_beam_rows_total')
                    else self._beam_rows_total + _brs)
                self._beam_k2 = k2  # [B, MQ] outcome index per row
                self._beam_group_flat = (
                    torch.arange(B, device=k2.device).unsqueeze(1) * (K + 1) + k2
                ).flatten()
                self._beam_num_groups = B * (K + 1)
                # Comb trees (#25): converted rows become MID-CHAIN fork
                # children of their block's rank-0 row instead of position-0
                # beams. Rows of an outcome block are contiguous in the flat
                # layout, so parent = row - within-block rank.
                self._comb_fork = None
                if getattr(self.config, 'chain_fork', False) \
                        and self.spec_sched.mode == "tree_reject":
                    _flat_idx = torch.arange(B * MQ, device=k2.device)
                    self._comb_fork = {
                        "parent": _flat_idx - rank2.flatten(),
                        "child": beam_row2.flatten(),
                        "fork_depth": torch.full((B * MQ,), -1,
                                                 dtype=torch.int64,
                                                 device=k2.device),
                        "tau": float(self.config.fork_tau),
                    }
            self._sec_end(_tk)
        elif (os.environ.get("SSD_RECORD_BRANCH_VECTORS") == "1"
              and getattr(self, "_bench_measuring", False)):
            # Preserve the actual active-request count on static fan-out arms
            # too, so their observed allocation profiles use the same schema.
            static_vector = torch.tensor(self.config.fan_out_list, device=self.device,
                                         dtype=torch.int64)
            self._batch_global_alloc_counts.append(static_vector.unsqueeze(0).expand(B, -1).clone())
        # Mask builders (eager + cudagraph paths) read this attribute per round.
        self.config._current_counts_b = counts_b

        # --- Build tree hidden states from K+1 prenorms ---
        tree_hidden_states = None
        if glue_prenorm is not None:
            # Vectorized: for each (b, depth), repeat prenorm by fan_out[depth]
            # fan_out_t[depth] for hits, fan_out_t_miss[depth] for misses
            if counts_b is not None:
                per_batch_fan = counts_b  # [B, K+1] dynamic allocation
            else:
                fan_hit = self.config.fan_out_t  # [K+1]
                fan_miss = self.config.fan_out_t_miss  # [K+1]
                # Per-batch fan_out: [B, K+1]
                per_batch_fan = torch.where(
                    cache_hits.bool().unsqueeze(1).expand(B, K + 1),
                    fan_hit.unsqueeze(0).expand(B, K + 1),
                    fan_miss.unsqueeze(0).expand(B, K + 1),
                )  # [B, K+1]
            reps_flat = per_batch_fan.reshape(-1)  # [B*(K+1)]
            prenorms_flat = glue_prenorm_kp1.reshape(B * (K + 1), -1)  # [B*(K+1), d]
            tree_hidden_states = torch.repeat_interleave(prenorms_flat, reps_flat, dim=0)

        _tk_fork = self._sec_begin('fork')
        forked_rec_tokens = get_forked_recovery_tokens_from_logits(
            self.config,
            glue_decode_logits,
            cache_hits,
            gd_for_fork,
            tokenizer=self.tokenizer,
            counts_b=counts_b,
            fork_topk_idx=_fork_idx,
            ragged=(getattr(self, 'spec_sched', None) is not None
                    and self.spec_sched.mode == "batch_global"),
        ).view(-1)
        self._sec_end(_tk_fork)
        if self._beam_rank_flat is not None:
            # Beam members share candidate 0's root token (and thus its cache
            # key); their diversity comes from ranked step-0 tokens instead.
            cand0 = _fork_idx[:, :, 0].gather(1, self._beam_k2).flatten()
            forked_rec_tokens = torch.where(
                self._beam_rank_flat > 0, cand0, forked_rec_tokens)

        tree_decode_args = {
            "metadata_ints": _pre_metadata_ints,
            "input_ids": forked_rec_tokens,
            "positions": _pre_positions,
            "rope_positions": _pre_rope_positions,
            "block_tables": dbt,
            "temps": _pre_temperatures,
            "rec_flat": forked_rec_tokens,
            "seq_ids_expanded": _pre_seq_ids_expanded,
            "beam_rank": self._beam_rank_flat,  # [N] or None (Mode A)
            "chain_fork": getattr(self, '_comb_fork', None),  # #25 comb trees
            "cache_hits": cache_hits,
            "cache_hits_list": cache_hits_list,
            "counts_b": counts_b,
        }
        tree_decode_args["hidden_states"] = tree_hidden_states

        # Flash-SSD: plan Stage 1 ONCE for the whole K-step rollout (the paged
        # prefix is frozen within a round) and hand the tree payload to the
        # per-step context. No masks, no per-step replan, no paged tree writes.
        tree_decode_args["flash_fssd"] = None
        if self.flash_ssd_pad is not None:
            _bg_totals = None
            if (getattr(self, 'spec_sched', None) is not None
                    and self.spec_sched.mode == "batch_global"):
                # Consume the early D2H of this round's row totals (ledger
                # #10): the stage-1 plan is host-side and needs the ragged
                # per-request query counts.
                self._bg_row_totals_ev.synchronize()
                _bg_totals = self._bg_row_totals_pin[:B]
            self._plan_flash_ssd_stage1(
                partial_tree_decode_args["num_tokens"], dbt, B, row_totals_cpu=_bg_totals)
            tree_decode_args["flash_fssd"] = FlashSSDPayload(
                mode="tree",
                scratchpad=self.flash_ssd_pad,
                seq_slot=_pre_b_flat.to(torch.int32).contiguous(),
                parent_k=_pre_j_idx_flat.to(torch.int32).contiguous(),
                stage1_wrapper=self.only_prefill_wrapper,
            )
        return tree_decode_args

    def _plan_flash_ssd_stage1(self, num_tokens, dbt, B, row_totals_cpu=None):
        """Plan the ragged prefix attention for all of this round's draft steps.

        Queries: MQ_LEN branches per sequence (or ragged per-request counts in
        batch_global, via row_totals_cpu). KV: the verified prefix only
        ([0 .. num_tokens-2]); glue and branch history are served by the fused
        Stage 2+3 kernel, so causal=False and no custom mask.
        """
        if self.flash_graphs is not None:
            # graph-mode wrapper with fixed buffers; replayed by the step graphs
            self.flash_graphs.plan_stage1_round(B, num_tokens, dbt,
                                                row_totals_cpu=row_totals_cpu)
            return
        pos_offset = -1 if self.config.use_eagle else 0
        prefix_lens = (num_tokens + pos_offset - 1).to(torch.int32)
        counts = ((prefix_lens + self.block_size - 1) // self.block_size)
        kv_indptr = torch.zeros(B + 1, dtype=torch.int32, device=self.device)
        kv_indptr[1:] = counts.cumsum(0)
        page_mask = torch.arange(dbt.size(1), device=dbt.device)[None, :] < counts[:, None]
        kv_indices = dbt[page_mask]
        kv_lpl = prefix_lens % self.block_size
        kv_lpl = torch.where(kv_lpl == 0,
                             torch.full_like(kv_lpl, self.block_size), kv_lpl)
        if row_totals_cpu is not None:
            cu_q = torch.zeros(B + 1, dtype=torch.int32)
            cu_q[1:] = row_totals_cpu.to(torch.int32).cumsum(0)
            cu_q = cu_q.to(self.device)
        else:
            cu_q = torch.arange(B + 1, device=self.device, dtype=torch.int32) * self.config.MQ_LEN
        self.only_prefill_wrapper.plan(
            cu_q,
            kv_indptr,
            kv_indices,
            kv_lpl.to(torch.int32),
            self.hf_config.num_attention_heads,
            self.hf_config.num_key_value_heads,
            self.hf_config.head_dim,
            self.block_size,
            causal=False,
            q_data_type=self.hf_config.torch_dtype,
            kv_data_type=self.hf_config.torch_dtype,
        )

    @torch.inference_mode()
    def _compute_step_positions_and_slot_maps(self, initial_positions, initial_rope_positions, dbt, B, K, F, N, MQ_LEN):
        # PERFORMANCE: pre-allocated _step_pos_offsets/_step_rope_offsets avoid
        # per-step torch.arange calls. [:K]: honor the caller's step count —
        # Mode B v2's second tree runs K2 < speculate_k steps (full-size
        # callers slice the whole tensor, a no-op).
        step_positions = initial_positions[None, :] + self._step_pos_offsets[:K]
        step_rope_positions = initial_rope_positions[None, :] + self._step_rope_offsets[:K]
        step_context_lens = step_positions.view(K, B, MQ_LEN)[:, :, -1] + 1

        # Precompute slot_maps for all steps: [K, N]
        b_flat = torch.arange(B, device=self.device, dtype=torch.int64)[
            :, None].expand(B, self.config.MQ_LEN).flatten()
        batch_indices = torch.arange(N, device=self.device)
        dbt_expanded = dbt[b_flat]  # [N, M] - constant across steps

        step_offsets = (step_positions % self.block_size).to(torch.int32)  # [K, N]
        step_last_blks = (step_positions // self.block_size).to(torch.int64)  # [K, N]
        step_blk_ids = dbt_expanded[batch_indices[None, :], step_last_blks]  # [K, N]
        step_slot_maps = step_blk_ids * self.block_size + step_offsets  # [K, N]

        return step_positions, step_rope_positions, step_context_lens, step_slot_maps

    def _decode_tree_step(self, depth, current_input_ids, step_rope_positions, step_slot_maps, step_context_lens, dbt, payload, spec_tokens, spec_logits, spec_activations):
        """Execute a single tree decode step."""
        fssd = payload.get("flash_fssd")
        if fssd is not None and self.flash_graphs is not None:
            # CUDA-graph replay of the mask-free step (step index baked per graph)
            B = payload["metadata_ints"][0]
            logits = self.flash_graphs.run_tree_step(
                B, depth, current_input_ids, step_rope_positions[depth],
                fssd.parent_k, seq_slot=fssd.seq_slot)
        else:
            if fssd is not None:
                # Flash-SSD eager: KV goes to the scratchpad (no slot mapping),
                # attention is the 3-stage split — no mask, no paged metadata.
                fssd.step = depth
                set_context(is_prefill=False, flash_ssd=fssd)
            else:
                # Use precomputed values for this step
                set_context(
                    is_prefill=False,
                    slot_mapping=step_slot_maps[depth],
                    context_lens=step_context_lens[depth].to(torch.int32),
                    block_tables=dbt,
                )

            hidden_states = payload.get("hidden_states")
            if self.config.use_eagle:
                logits, prenorm = self.run_model(current_input_ids, step_rope_positions[depth], is_prefill=False, last_only=False, tree_decode_step=depth, cache_hits=payload["cache_hits"], hidden_states=hidden_states)
                assert spec_activations is not None
                spec_activations[:, depth] = prenorm
                payload["hidden_states"] = prenorm
            else:
                logits = self.run_model(current_input_ids, step_rope_positions[depth], is_prefill=False, last_only=False, tree_decode_step=depth, cache_hits=payload["cache_hits"])

            reset_context()
        
        V = self.hf_config.vocab_size  # Draft returns full target vocab size after d2t expansion
        logits_flat = logits.view(-1, V)  # [N, V]
        spec_logits[:, depth, :] = logits_flat
        # Inline greedy: payload["_all_greedy"] checked once in _decode_tree
        next_tokens = logits_flat.argmax(dim=-1) if payload["_all_greedy"] else self.sampler(logits_flat, payload["temps"], is_tree=True)
        _br = payload.get("beam_rank")
        _cf = payload.get("chain_fork")
        if _br is not None and depth == 0 and _cf is None:
            # Mode A: at the first tree step, beam member w takes the (w+1)-th
            # ranked token under the shared root; rank-0 rows keep next_tokens.
            # Eager (post-replay), static shapes; rows with rank 0 unchanged.
            _fm = self.spec_sched.f_max
            _, _topi = logits_flat.topk(_fm, dim=-1)
            _ranked = _topi.gather(1, _br.clamp(max=_fm - 1).unsqueeze(1)).squeeze(1)
            next_tokens = torch.where(_br > 0, _ranked, next_tokens)
        if _cf is not None:
            # Comb trees (#25): a fork child MIRRORS its parent's sampled
            # token (identical inputs + context => identical KV strips, so
            # the child row is self-contained with no copies) until the
            # parent's top-token confidence first drops below fork_tau —
            # forced at the last step — then takes the parent's 2nd-best
            # token and continues on its own. Parents are never modified, so
            # gathering parent values pre-modification is safe.
            par, ch_m, fd = _cf["parent"], _cf["child"], _cf["fork_depth"]
            # bf16 reductions, no full-vocab fp32 copy: conf is a trigger
            # heuristic, not correctness math (the fp32 materialization cost
            # +1.4 ms GPU per step, measured).
            _lse = logits_flat.logsumexp(dim=-1).float()
            conf = torch.exp(
                logits_flat.gather(1, next_tokens.unsqueeze(1))
                .squeeze(1).float() - _lse)
            alt2 = logits_flat.topk(2, dim=-1).indices[:, 1]
            not_forked = ch_m & (fd < 0)
            K_steps = payload["metadata_ints"][1]
            if depth == K_steps - 1:
                trig = not_forked
            else:
                trig = not_forked & (conf[par] < _cf["tau"])
            mirror = not_forked & ~trig
            next_tokens = torch.where(
                trig, alt2[par],
                torch.where(mirror, next_tokens[par], next_tokens))
            fd.copy_(torch.where(trig, torch.full_like(fd, depth), fd))
        spec_tokens[:, depth] = next_tokens

        return next_tokens

    def _decode_tree(self, payload):
        """Decodes the speculation tree, checking for interrupts at each step."""

        # setup
        B, K, F, N = payload["metadata_ints"]

        V = self.hf_config.vocab_size  # Draft returns full target vocab size after d2t expansion
        spec_tokens = torch.zeros(
            (N, K), dtype=torch.int64, device=self.device)
        spec_logits = torch.zeros(
            (N, K, V), dtype=self.hf_config.torch_dtype, device=self.device)
        spec_activations = torch.zeros(
            (N, K, self.hf_config.hidden_size),
            dtype=self.hf_config.torch_dtype, device=self.device
        ) if self.config.use_eagle else None

        # Precompute all positions, context_lens, and slot_maps for all K steps
        # PERFORMANCE: no .clone() needed — these are not modified in-place
        initial_positions = payload["positions"]  # [N]
        initial_rope_positions = payload["rope_positions"]  # [N]
        current_input_ids = payload["input_ids"]  # [N], the forked tokens
        dbt = payload["block_tables"]  # [B, M] - constant across steps
        
        # Use compiled function for batch-size independent computations
        if self.config.dynamic_mode == "batch_global":
            # Ragged Flash-SSD uses scratchpad rows and explicit sequence indices.
            step_rope_positions = initial_rope_positions[None, :] + self._step_rope_offsets[:K]
            step_context_lens = step_slot_maps = None
        else:
            _, step_rope_positions, step_context_lens, step_slot_maps = self._compute_step_positions_and_slot_maps(
                initial_positions, initial_rope_positions, dbt, B, K, F, N, self.config.MQ_LEN
            )

        _prof = os.environ.get("SSD_PROFILE", "0") == "1"
        if "_all_greedy" not in payload:
            payload["_all_greedy"] = bool((payload["temps"] == 0).all())
        # Mode B v2 reuses this for the second tree (same batch, same temps):
        # recomputing it there would be a mid-loop device sync that drains the
        # whole enqueued round (measured 35.8 ms/round tree2 CPU).
        self._spine_all_greedy = payload["_all_greedy"]
        _step_times = []
        for depth in range(K):
            if _prof or PROFILE_DRAFT:
                torch.cuda.synchronize()
                _st = time.perf_counter()
            _tk = self._sec_begin(f'dstep{depth}')
            current_input_ids = self._decode_tree_step(
                depth, current_input_ids, step_rope_positions, step_slot_maps,
                step_context_lens, dbt, payload, spec_tokens, spec_logits, spec_activations
            )
            self._sec_end(_tk)
            if _prof or PROFILE_DRAFT:
                torch.cuda.synchronize()
                _et = time.perf_counter()
                _step_times.append((_et - _st) * 1000)
                if _prof:
                    print(f"[PROFILE draft] tree_step[{depth}]={_step_times[-1]:.2f}ms", flush=True)
        if PROFILE_DRAFT and _step_times:
            avg = sum(_step_times) / len(_step_times)
            print(f"[PROFILE draft] tree_decode: K={K} steps={' '.join(f'{t:.2f}' for t in _step_times)} avg={avg:.2f}ms total={sum(_step_times):.2f}ms", flush=True)

        return spec_tokens, spec_logits, spec_activations

    @torch.inference_mode()
    def _tree2_round(self):
        """Mode B v2 (#24): decode a second tree rooted on the TOP BEAM PATH
        in the draft's idle window and append its entries to the tree cache
        under fork-win keys (seq, 1000 + m, rec'). v1 forced a miss on every
        fork win (12.5% of steps at W=2 T=0.7 — a wasted backup round each).

        Row layout: per-seq MQ blocks, K*F2 real rows first then pads — the
        Stage-1 positional row->request mapping stays valid, the per-round
        stage-1 plan is reused (same trunk), and seq_slot points stage-2's
        glue reads at REGION 2 (slot = max_num_seqs + b), which run_glue2
        filled with the path tokens' K/V. The rec KV in region-2 col 0 is
        copied from region 1: same token, same position, same trunk, so it
        is hypothesis-independent. Scratch strips are reused (the spine tree
        was already populated; D2 never runs in Mode B)."""
        ctx, self._t2_ctx = self._t2_ctx, None
        B = ctx["B"]
        K = self.config.speculate_k
        K2, F2 = self.config.tree2_k, self.config.tree2_f
        MQ = self.config.MQ_LEN
        V = self.hf_config.vocab_size
        ms = self.config.max_num_seqs
        pad_ = self.flash_ssd_pad
        nt = ctx["nt"]
        path = ctx["path"]                             # [B, K]
        d = self.device

        # (a) rec KV: region-1 col 0 -> region-2 col 0
        pad_.k_glue[:, ms:ms + B, 0] = pad_.k_glue[:, :B, 0]
        pad_.v_glue[:, ms:ms + B, 0] = pad_.v_glue[:, :B, 0]

        # (b) glue2: K path tokens at positions n'-1+(1..K); pass A sees the
        # trunk 0..n'-1 only (the paged rows beyond hold the SPINE hypothesis)
        pos = (nt - 1).unsqueeze(1) + self._arange_kp1[1:].unsqueeze(0)
        g2_logits = self.flash_graphs.run_glue2(
            B, path.reshape(-1), pos.reshape(-1),
            nt.to(torch.int32), ctx["dbt"]).view(B, K, V)

        # (c) fork candidates per outcome m=1..K: deterministic top-F2 of the
        # logits after p_m, excluding the sent next token p_{m+1} (paper
        # semantics, same as the spine fork)
        masked = g2_logits.float()
        masked[:, :-1].scatter_(2, path[:, 1:].unsqueeze(2), float("-inf"))
        cand = masked.topk(F2, dim=2).indices          # [B, K, F2]

        # (d) tree-2 rows (padded to B*MQ for the captured step graphs)
        n_real = K * F2
        N = B * MQ
        in_seq = torch.arange(MQ, device=d)
        real_flat = (in_seq < n_real).repeat(B)
        m_of = (in_seq // F2 + 1).clamp(max=K)
        m_flat = torch.where(real_flat, m_of.repeat(B),
                             torch.zeros_like(m_of).repeat(B))
        b_flat = torch.arange(B, device=d).repeat_interleave(MQ)
        ids = torch.zeros(B, MQ, dtype=torch.int64, device=d)
        ids[:, :n_real] = cand.view(B, n_real)
        payload2 = {
            "_all_greedy": getattr(self, '_spine_all_greedy', False),
            "metadata_ints": (B, K2, self.config.async_fan_out, N),
            "input_ids": ids.reshape(-1),
            "positions": (nt[b_flat] - 1) + (K + 1) + in_seq.repeat(B),
            "rope_positions": (nt[b_flat] - 1) + m_flat + 1,
            "block_tables": ctx["dbt"],
            "temps": ctx["temps"][b_flat],
            "rec_flat": ids.reshape(-1),
            "seq_ids_expanded": ctx["seq_ids"][b_flat],
            "beam_rank": None,
            "cache_hits": torch.ones(B, dtype=torch.int64, device=d),
            "cache_hits_list": [1] * B,
            "counts_b": None,
            "hidden_states": None,
            "flash_fssd": FlashSSDPayload(
                mode="tree", scratchpad=pad_,
                seq_slot=(b_flat + ms).to(torch.int32).contiguous(),
                parent_k=m_flat.to(torch.int32).contiguous(),
                stage1_wrapper=self.only_prefill_wrapper),
        }
        tok2, log2, _ = self._decode_tree(payload2)    # [N, K2], [N, K2, V]

        # (e) append REAL rows only (memory: [B*K*F2, K, V], not [N, K, V]).
        # Chains shorter than K pad with random in-vocab tokens/logits —
        # lossless via the ratio path, the fast-backup precedent.
        ri = (torch.arange(B, device=d).unsqueeze(1) * MQ
              + torch.arange(n_real, device=d).unsqueeze(0)).reshape(-1)
        tok2, log2 = tok2[ri], log2[ri]
        if K2 < K:
            tok2 = torch.cat([tok2, torch.randint(0, V, (ri.numel(), K - K2),
                                                  device=d)], dim=1)
            pad_l = torch.empty(ri.numel(), K - K2, V, dtype=log2.dtype,
                                device=d).uniform_()
            log2 = torch.cat([log2, pad_l], dim=1)
        keys2 = torch.stack([
            ctx["seq_ids"].repeat_interleave(n_real).to(torch.int64),
            1000 + m_of[:n_real].repeat(B).to(torch.int64),
            ids[:, :n_real].reshape(-1)], dim=1)
        self.tree_cache_keys = torch.cat([self.tree_cache_keys, keys2])
        self.tree_cache_tokens = torch.cat([self.tree_cache_tokens, tok2])
        self.tree_cache_logits = torch.cat([self.tree_cache_logits, log2])
        if self.tree_cache_rank is not None:
            self.tree_cache_rank = torch.cat([
                self.tree_cache_rank,
                torch.zeros(ri.numel(), dtype=self.tree_cache_rank.dtype,
                            device=d)])
        if self.tree_cache_fdepth is not None:
            self.tree_cache_fdepth = torch.cat([
                self.tree_cache_fdepth,
                torch.zeros(ri.numel(), dtype=torch.int64, device=d)])

    def _populate_tree_cache(self, payload, tokens, logits, cache_hits, activations=None):
        """Populates the tensor-backed tree_cache with the results of the decoding.
        """
        seq_ids_expanded = payload["seq_ids_expanded"].to(torch.int64)
        rec_flat = payload["rec_flat"].to(torch.int64)

        counts_b = payload.get("counts_b")
        if counts_b is not None and self.config.dynamic_mode == "batch_global":
            # Ledger #10 ragged rows: outcome index per flat row, sync-free.
            B_pop = counts_b.shape[0]
            k_flat = torch.repeat_interleave(
                self._arange_kp1.repeat(B_pop), counts_b.reshape(-1),
                output_size=B_pop * self.config.MQ_LEN)
        elif counts_b is not None:
            k_flat = _row_repeat_index(counts_b, self.config.MQ_LEN).flatten()
        else:
            k_flat = torch.cat([self._fan_idx_hit if hit else self._fan_idx_miss for hit in payload["cache_hits_list"]])

        assert k_flat.shape[0] == payload["block_tables"].shape[0] * self.config.MQ_LEN, f"ERROR in _populate_tree_cache: k_flat should be {payload['block_tables'].shape[0] * self.config.MQ_LEN}, got {k_flat.shape[0]}"
        
        keys = torch.stack([seq_ids_expanded, k_flat, rec_flat], dim=1).contiguous()  # [N,3]

        beam_rank_flat = payload.get("beam_rank")
        if beam_rank_flat is not None and self.config.dynamic_mode == "tree_beam":
            # Mode A commit rule: beam members share a cache key with their
            # rank-0 sibling; keep only the root-to-leaf path with the highest
            # cumulative draft log-prob per group (ties -> the greedy path).
            # bf16 logsumexp: ranking-grade precision, no [N,K,V] fp32 copy.
            lse = torch.logsumexp(logits, dim=-1).float()          # [N, K]
            chosen = logits.gather(2, tokens.unsqueeze(2)).squeeze(2).float()
            cum = (chosen - lse).sum(dim=1)                        # [N]
            keep = beam_winner_keep(self._beam_group_flat, self._beam_in_flat,
                                    cum, beam_rank_flat, self._beam_num_groups)
            # Sentinel-out losers instead of filtering rows: static shapes,
            # NO boolean-index sync (v1's keys[keep] drained the decode queue
            # for ~22 ms/round and made the draft CPU the pipeline bottleneck).
            keys = torch.where(keep.unsqueeze(1), keys,
                               torch.full_like(keys, -1))

        assert self.tree_cache_keys.numel() == 0
        self.tree_cache_keys = keys
        self.tree_cache_tokens = tokens
        self.tree_cache_logits = logits
        self.tree_cache_activations = activations
        if self.config.dynamic_mode == "tree_reject":
            # Mode B keeps every beam path; the rank orders the W rows a
            # lookup returns (0 = spine).
            self.tree_cache_rank = (
                beam_rank_flat if beam_rank_flat is not None
                else torch.zeros(keys.shape[0], dtype=torch.int64, device=self.device))
            # Comb trees (#25): mid-chain fork depth per row (legacy beams
            # fork at 0; the verifier reads a path's depth to know where to
            # test its candidate).
            _cfm = payload.get("chain_fork")
            self.tree_cache_fdepth = (
                _cfm["fork_depth"].clamp(min=0) if _cfm is not None
                else torch.zeros(keys.shape[0], dtype=torch.int64, device=self.device))
        
        # Print cache population details
        if self.config.verbose:
            N = keys.shape[0]
            print(f"\n{'='*80}", flush=True)
            print(f"[CACHE POPULATED] {N} entries", flush=True)
            
            # Show sample entries per sequence
            for seq_id in keys[:, 0].unique()[:1]:  # Just show first sequence
                seq_mask = keys[:, 0] == seq_id
                seq_entries = keys[seq_mask]
                seq_tokens = tokens[seq_mask]
                
                print(f"  Seq {seq_id.item()}: {seq_mask.sum().item()} entries", flush=True)
                
                # Show first 2 unique recovery tokens
                for rec_token in seq_entries[:, 2].unique()[:2]:
                    rec_mask = seq_entries[:, 2] == rec_token
                    if rec_mask.any():
                        idx = rec_mask.nonzero(as_tuple=True)[0][0]
                        k_idx = seq_entries[idx, 1].item()
                        
                        rec_text = self.tokenizer.decode([rec_token.item()])
                        spec_tokens = seq_tokens[idx].tolist()
                        spec_text = [self.tokenizer.decode([t]) for t in spec_tokens]
                        print(f"    k={k_idx}, rec={rec_token.item()} ('{rec_text}') -> {spec_text}", flush=True)
            print(f"{'='*80}\n", flush=True)
    # new one, with true asynchrony
    def _sec_begin(self, name):
        # Per-section timing: CPU wall (perf_counter) + GPU-true (CUDA events).
        # Events are summed at exit after one sync, so rounds stay sync-free.
        if not hasattr(self, '_sec'):
            self._sec, self._sec_ev = {}, {}
        e0 = torch.cuda.Event(enable_timing=True)
        e0.record()
        return (name, time.perf_counter(), e0)

    def _sec_end(self, tok):
        name, t0, e0 = tok
        e1 = torch.cuda.Event(enable_timing=True)
        e1.record()
        s = self._sec.setdefault(name, [0.0, 0])
        s[0] += time.perf_counter() - t0
        s[1] += 1
        self._sec_ev.setdefault(name, []).append((e0, e1))

    def _sec_summary(self):
        """Per-section per-round stats (ms) for the measured window."""
        if not getattr(self, '_sec', None):
            return {}
        torch.cuda.synchronize(self.device)
        out = {}
        for name, (cpu_s, n) in self._sec.items():
            evs = self._sec_ev.get(name, [])
            gpu = sorted(a.elapsed_time(b) for a, b in evs)
            row = {"n": n, "cpu_ms_mean": cpu_s * 1000 / max(n, 1)}
            if gpu:
                row.update({
                    "gpu_ms_mean": sum(gpu) / len(gpu),
                    "gpu_ms_median": gpu[len(gpu) // 2],
                    "gpu_ms_p90": gpu[min(len(gpu) - 1, int(0.9 * len(gpu)))],
                    "gpu_ms_total": sum(gpu),
                })
            out[name] = row
        return out

    def _sec_report(self):
        if not getattr(self, '_sec', None):
            return
        torch.cuda.synchronize()
        parts = []
        for name, (cpu_s, n) in self._sec.items():
            evs = self._sec_ev.get(name, [])
            gpu_ms = sum(a.elapsed_time(b) for a, b in evs) / max(len(evs), 1)
            parts.append(f"{name} cpu={cpu_s * 1000 / max(n, 1):.2f} gpu={gpu_ms:.2f}")
        print(f"[metrics] Draft sections avg ms (n={n}): " + " | ".join(parts), flush=True)
        if getattr(self, '_t2_seen', 0) > 0:
            print(f"[metrics] Mode B v2: fork-win keys seen {self._t2_seen}, "
                  f"hit {self._t2_hit} ({100.0 * self._t2_hit / self._t2_seen:.1f}%)",
                  flush=True)
        if hasattr(self, '_beam_rows_total'):
            print(f"[metrics] Mode A beam rows total: {int(self._beam_rows_total.item())}",
                  flush=True)

    def _report_and_collect_bench_metrics(self, observed_rounds: int, invalid_counts) -> dict:
        """Report draft timing metrics to stdout and return them as a dict."""
        if getattr(self.spec_sched, "_log_rankcdf", None):
            self.spec_sched._dump_rankcdf(final=True)
        overlap_ms = None
        full_batch_rounds = 0
        peak_bytes = torch.cuda.max_memory_allocated(self.device)
        if self._bench_measuring:
            if invalid_counts is not None and invalid_counts.item():
                raise RuntimeError("Observed dynamic fan-out outside the configured row budget or cap")
            overlap_events = self._sec_ev.get('overlap', [])
            if overlap_events:
                torch.cuda.synchronize(self.device)
                overlap_ms = median(start.elapsed_time(end) for start, end in overlap_events)
                full_batch_rounds = len(overlap_events)
                print(f"[metrics] Full-batch draft overlap median_ms={overlap_ms:.9f} "
                      f"rounds={full_batch_rounds}", flush=True)
            print(f"[metrics] Measured branch rows/request={self.config.MQ_LEN} rounds={observed_rounds} "
                  f"draft_peak_allocated_bytes={peak_bytes}", flush=True)
        # The active request batch can shrink between rounds, so these tensors
        # do not necessarily have a common length. Transfer them after the
        # measured interval while preserving each round's request vector.
        allocation_vectors_by_round = [
            [[int(x) for x in request] for request in row.detach().cpu().tolist()]
            for row in self._batch_global_alloc_counts
        ] if self._batch_global_alloc_counts else []
        allocation_rounds = [
            [sum(vector) for vector in round_vectors]
            for round_vectors in allocation_vectors_by_round
        ]
        profiles = {}
        for allocation in allocation_rounds:
            profile = tuple(sorted(allocation, reverse=True))
            key = ",".join(map(str, profile))
            profiles[key] = profiles.get(key, 0) + 1
        if allocation_rounds:
            request_rounds = sum(len(row) for row in allocation_rounds)
            requests_per_round = {}
            for row in allocation_rounds:
                n = len(row)
                requests_per_round[n] = requests_per_round.get(n, 0) + 1
            allocation_summary = {
                "rounds": len(allocation_rounds),
                "requests_per_round_min": min(map(len, allocation_rounds)),
                "requests_per_round_max": max(map(len, allocation_rounds)),
                "requests_per_round_counts": requests_per_round,
                "request_rounds": request_rounds,
                "mean_rows_per_request": sum(map(sum, allocation_rounds))
                    / request_rounds,
                "zero_allocation_request_rounds": sum(
                    value == 0 for row in allocation_rounds for value in row
                ),
                "allocation_profile_counts": profiles,
                "allocations_per_round": allocation_rounds,
                "allocation_vectors_by_outcome_per_round": allocation_vectors_by_round,
                "per_outcome_branch_totals": [
                    sum(vector[depth] for round_vectors in allocation_vectors_by_round
                        for vector in round_vectors)
                    for depth in range(len(allocation_vectors_by_round[0][0]))
                ],
            }
        else:
            allocation_summary = {
                "rounds": 0, "requests_per_round_min": 0,
                "requests_per_round_max": 0, "requests_per_round_counts": {},
                "request_rounds": 0,
                "mean_rows_per_request": None,
                "zero_allocation_request_rounds": 0,
                "allocation_profile_counts": {},
                "allocations_per_round": [],
                "allocation_vectors_by_outcome_per_round": [],
                "per_outcome_branch_totals": [],
            }
        if self._draft_step_times:
            avg_ms = sum(self._draft_step_times) * 1000 / len(self._draft_step_times)
            print(f"[metrics] Avg draft step time (ms): {avg_ms:.2f}", flush=True)
        self._sec_report()
        if getattr(self, '_prefill_times', None):
            pf = self._prefill_times
            print(f"[metrics] Draft prefill: n={len(pf)} total={sum(pf)*1000:.1f}ms avg={sum(pf)*1000/len(pf):.1f}ms", flush=True)
        return {
            "draft_sections_ms": self._sec_summary(),
            "draft_branch_rows": self.config.MQ_LEN,
            "draft_rounds": observed_rounds,
            "draft_peak_allocated_bytes": int(peak_bytes),
            "draft_overlap_median_ms": overlap_ms,
            "draft_full_batch_rounds": full_batch_rounds,
            "branch_allocation_distribution": allocation_summary,
        }

    def draft_loop(self):
        """
        Runs the asynchronous draft model loop.
        Handles five commands:
          1 = prefill, 0 = spec request, 2 = exit, 3 = reconfigure, 4 = collect_metrics.
        """
        assert self.draft_async, "draft_loop only runs in async-draft mode"
        warmup_setting = os.environ.get("SSD_BENCH_WARMUP_REQUESTS")
        warmup_remaining = int(warmup_setting) if warmup_setting is not None else None
        observed_rounds = 0
        self._bench_measuring = False
        self._batch_global_alloc_counts = []
        invalid_counts = torch.zeros((), dtype=torch.bool, device=self.device) if warmup_setting is not None else None

        while True:
            # 1) Wait for the next command (may be PREFILL, SPEC_REQUEST, or EXIT)
            _tw = time.perf_counter()
            cmd = self.recv_cmd()
            _idle_dt = time.perf_counter() - _tw

            # PREFILL: run the draft prefill and then loop back
            if cmd == 1:
                if warmup_remaining == 0 and not self._bench_measuring:
                    self._sec, self._sec_ev = {}, {}
                    self._draft_step_times.clear()
                    self._prefill_times = []
                    self._batch_global_alloc_counts = []
                    torch.cuda.reset_peak_memory_stats(self.device)
                    run_seed = os.environ.get("SSD_DRAFT_RUN_SEED")
                    if run_seed is not None:
                        torch.cuda.manual_seed(int(run_seed))
                    self._bench_measuring = True
                _pf0 = time.perf_counter()
                prefills = self.draft_async_prefill()
                if warmup_remaining is not None and not self._bench_measuring:
                    warmup_remaining -= prefills
                torch.cuda.synchronize()
                if not hasattr(self, '_prefill_times'):
                    self._prefill_times = []
                self._prefill_times.append(time.perf_counter() - _pf0)
                continue

            # SPECULATE request: serve out-of-cache or random speculations
            elif cmd in (0, TOKEN_ONLY_SPEC_REQUEST):
                if not hasattr(self, '_sec'):
                    self._sec, self._sec_ev = {}, {}
                _s = self._sec.setdefault('idle', [0.0, 0])
                _s[0] += _idle_dt
                _s[1] += 1
                # SSD_KPROF=1: one-round kernel census at round 51 (post-warmup,
                # graphs captured) — prints a CUDA-kernel table so eager strays,
                # dtype-cast copies, and per-kernel costs inside graph replays
                # are visible. Measurement-only; no effect on other rounds.
                _kp = None
                if os.environ.get("SSD_KPROF", "0") == "1" and len(self._draft_step_times) == 50:
                    from torch.profiler import profile as _tprofile, ProfilerActivity as _PA
                    torch.cuda.synchronize()
                    _kp = _tprofile(activities=[_PA.CPU, _PA.CUDA])
                    _kp.__enter__()
                _ds0 = time.perf_counter()
                _prof = os.environ.get("SSD_PROFILE", "0") == "1"
                if _prof or PROFILE_DRAFT:
                    torch.cuda.synchronize()
                    _d0 = time.perf_counter()

                _tk = self._sec_begin('service')
                glue_decode_input_ids, partial_tree_decode_args, overlap = self._service_spec_request(
                    measure_overlap=self._bench_measuring, token_only=cmd == TOKEN_ONLY_SPEC_REQUEST)
                self._sec_end(_tk)

                if _prof or PROFILE_DRAFT:
                    torch.cuda.synchronize()
                    _d1 = time.perf_counter()

                self._reset_tree_cache_tensors()

                _tk = self._sec_begin('build')
                tree_decode_args = self._build_tree_batch(partial_tree_decode_args, glue_decode_input_ids)
                self._sec_end(_tk)
                if self._bench_measuring:
                    requests = tree_decode_args["cache_hits"].numel()
                    rows = tree_decode_args["input_ids"].numel()
                    if rows != requests * self.config.MQ_LEN:
                        raise RuntimeError(f"Expected {self.config.MQ_LEN} branch rows per request; got {rows} for {requests}")
                    observed_rounds += 1

                if _prof or PROFILE_DRAFT:
                    torch.cuda.synchronize()
                    _d2 = time.perf_counter()

                # Decode the branch tree
                _tk = self._sec_begin('decode')
                tokens, logits, activations = self._decode_tree(tree_decode_args)
                self._sec_end(_tk)

                if _prof or PROFILE_DRAFT:
                    torch.cuda.synchronize()
                    _d3 = time.perf_counter()

                # Populate the local cache so future spec-requests can hit
                _tk = self._sec_begin('populate')
                self._populate_tree_cache(tree_decode_args, tokens, logits, tree_decode_args["cache_hits"], activations)
                if overlap is not None:
                    self._sec_end(overlap)
                self._sec_end(_tk)
                if self._bench_measuring and self.config._current_counts_b is not None:
                    counts = self.config._current_counts_b
                    if self.spec_sched.mode == "batch_global":
                        invalid_counts.logical_or_(counts.sum() != counts.shape[0] * self.config.MQ_LEN)
                    else:
                        invalid_counts.logical_or_((counts.sum(dim=1) != self.config.MQ_LEN).any())
                    invalid_counts.logical_or_(((counts < 0) | (counts > self.spec_sched.f_max)).any())

                # Mode B v2 (#24): second tree in the idle window — fork-win
                # requests hit its (seq, 1000+m, rec') entries next round.
                if getattr(self, '_tree2_on', False) and self._t2_ctx is not None:
                    _tk = self._sec_begin('tree2')
                    self._tree2_round()
                    self._sec_end(_tk)
                self._draft_step_times.append(time.perf_counter() - _ds0)

                if _kp is not None:
                    torch.cuda.synchronize()
                    _kp.__exit__(None, None, None)
                    print("[KPROF] one-round kernel census (round 51):", flush=True)
                    print(_kp.key_averages().table(
                        sort_by="self_cuda_time_total", row_limit=45), flush=True)

                if _prof or PROFILE_DRAFT:
                    torch.cuda.synchronize()
                    _d4 = time.perf_counter()
                    print(f"[PROFILE draft] service={(_d1-_d0)*1000:.2f}ms build_tree={(_d2-_d1)*1000:.2f}ms decode_tree={(_d3-_d2)*1000:.2f}ms populate={(_d4-_d3)*1000:.2f}ms total={(_d4-_d0)*1000:.2f}ms", flush=True)

                if PROFILE_DRAFT:
                    flush_draft_profile()

                continue

            # RECONFIGURE: hot-swap speculation budget/mode without reloading weights
            elif cmd == RECONFIGURE_DRAFT_REQUEST:
                payload = self.recv_async_json(src=0)
                self.reconfigure(
                    speculate_k=payload["speculate_k"],
                    async_fan_out=payload["async_fan_out"],
                    fan_out_list=payload["fan_out_list"],
                    fan_out_list_miss=payload["fan_out_list_miss"],
                    f_max=payload["f_max"],
                    dynamic_mode=payload["dynamic_mode"],
                    jit_speculate=payload["jit_speculate"],
                )
                self._bench_measuring = False
                observed_rounds = 0
                self._sec, self._sec_ev = {}, {}
                self._draft_step_times.clear()
                self._prefill_times = []
                if payload.get("warmup_requests") is not None:
                    warmup_remaining = int(payload["warmup_requests"])
                    if invalid_counts is None:
                        invalid_counts = torch.zeros((), dtype=torch.bool, device=self.device)
                    else:
                        invalid_counts.zero_()
                else:
                    warmup_remaining = int(warmup_setting) if warmup_setting is not None else None
                    if invalid_counts is not None:
                        invalid_counts.zero_()
                if payload.get("seed") is not None:
                    os.environ["SSD_DRAFT_RUN_SEED"] = str(payload["seed"])
                    torch.cuda.manual_seed(int(payload["seed"]))
                ack = torch.tensor([1], dtype=torch.int64, device=self.device)
                dist.send(ack, dst=0, group=self.async_pg)
                continue

            # COLLECT_METRICS: report draft metrics for the completed probe and reset window
            elif cmd == COLLECT_METRICS_DRAFT_REQUEST:
                payload = self.recv_async_json(src=0)
                metrics = self._report_and_collect_bench_metrics(observed_rounds, invalid_counts)
                self._bench_measuring = False
                observed_rounds = 0
                self._sec, self._sec_ev = {}, {}
                self._draft_step_times.clear()
                self._prefill_times = []
                self._batch_global_alloc_counts = []
                if payload.get("warmup_requests") is not None:
                    warmup_remaining = int(payload["warmup_requests"])
                    if invalid_counts is None:
                        invalid_counts = torch.zeros((), dtype=torch.bool, device=self.device)
                    else:
                        invalid_counts.zero_()
                else:
                    warmup_remaining = int(warmup_setting) if warmup_setting is not None else None
                    if invalid_counts is not None:
                        invalid_counts.zero_()
                if payload.get("seed") is not None:
                    os.environ["SSD_DRAFT_RUN_SEED"] = str(payload["seed"])
                    torch.cuda.manual_seed(int(payload["seed"]))
                self.send_async_json(0, metrics)
                continue

            # EXIT: clean up and break out of the loop
            elif cmd == 2:
                self._report_and_collect_bench_metrics(observed_rounds, invalid_counts)
                self.exit()
                break

            else:
                raise RuntimeError(f"draft_loop: unknown command {cmd}")
