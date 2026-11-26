"""CUDA-graph capture/replay for the Flash-SSD draft path.

Eager profiling (bench/RESULTS_QUICK.md) showed the v1 cost is launch
dispatch, not GPU work: ~46 ms/step of shared eager tax plus ~24 ms/step from
the extra per-layer op chain. This module captures the two per-round forward
families into CUDA graphs so replay collapses all of it:

  - glue decode:   one graph per batch size (the K+1-token multi-query decode
                   on the paged path, with glue K/V capture into the buffer)
  - tree steps:    one graph per (batch size, step); the step index and its
                   Triton SCR_P2 constexpr are baked into each graph

Per-round work that stays OUTSIDE the graphs, by design:
  - Stage-1 plan on a graph-mode FlashInfer wrapper with fixed buffers (the
    prefix is frozen within a round, so this runs once per round)
  - input buffer updates (token ids, rope positions, parent_k, glue slot maps)

Batches smaller than a captured size are padded: pad rows read page 0 / glue
row 0 and their outputs are discarded. Graphs share one memory pool; each
replay's logits are consumed before the next replay (the tree loop copies them
into spec_logits immediately), which is the standard aliasing-safe pattern.

Cache misses (JIT backup) remain eager in this version — benchmark the flash
path with --backup fast (also the SpecSched++ regime; AUDIT/RESULTS notes).
"""

from __future__ import annotations

import os

import torch

from ssd.engine.flash_ssd_attn import FlashSSDPayload, RaggedTritonStage1, TritonStage1
from ssd.utils.context import reset_context, set_context


class FlashSSDGraphs:
    def __init__(self, runner):
        import flashinfer

        self.r = runner
        cfg = runner.config
        self.K = cfg.speculate_k
        self.MQ = cfg.MQ_LEN
        self.device = runner.device
        self.block_size = runner.block_size
        self.max_blocks = cfg.max_blocks
        self.vocab = runner.hf_config.vocab_size

        max_bs = cfg.max_num_seqs
        self.bs_list = sorted({b for b in (1, 2, 4, 8, 16, max_bs) if b <= max_bs})
        self.max_graph_bs = self.bs_list[-1]

        hf = runner.hf_config
        self._plan_cfg = (hf.num_attention_heads, hf.num_key_value_heads,
                          hf.head_dim, self.block_size, hf.torch_dtype)

        d = self.device
        self.pool = None
        self.tree_graphs = {}   # (bs, step) -> (graph, out_logits)
        self.glue_graphs = {}   # bs -> (graph, out_logits)
        self.glue1_graphs = {}  # bs -> (graph, out_logits), D2 1-token glue
        self.glue2_graphs = {}  # bs -> (graph, out_logits), Mode B v2 (#24)
        self._tree2 = cfg.tree2_k > 0 and cfg.dynamic_mode == "tree_reject"
        self.batch_global = cfg.dynamic_mode == "batch_global"
        self.g2_mask = torch.tril(torch.ones(self.K, self.K, dtype=torch.bool,
                                             device=d))
        self.stage1 = {}        # bs -> graph-mode FlashInfer wrapper
        self.bufs = {}          # bs -> dict of static input buffers

        for bs in self.bs_list:
            N, G = bs * self.MQ, bs * (self.K + 1)
            self.bufs[bs] = dict(
                tree_ids=torch.zeros(N, dtype=torch.int64, device=d),
                tree_pos=torch.zeros(N, dtype=torch.int64, device=d),
                parent_k=torch.zeros(N, dtype=torch.int32, device=d),
                seq_slot=torch.arange(bs, device=d, dtype=torch.int32)
                              .repeat_interleave(self.MQ).contiguous(),
                glue_ids=torch.zeros(G, dtype=torch.int64, device=d),
                glue_pos=torch.zeros(G, dtype=torch.int64, device=d),
                # -1 = store_kvcache skips the write; capture/warmup passes and
                # pad rows must never touch a real page slot.
                glue_slot=torch.full((G,), -1, dtype=torch.int32, device=d),
                glue_cl=torch.ones(bs, dtype=torch.int32, device=d),
                glue_cu=(torch.arange(bs + 1, device=d, dtype=torch.int32)
                         * (self.K + 1)),
                glue_seq=torch.arange(bs, device=d, dtype=torch.int64)
                              .repeat_interleave(self.K + 1).contiguous(),
                glue_col=torch.arange(self.K + 1, device=d,
                                      dtype=torch.int64).repeat(bs),
                # D2 (#8) 1-token glue: on all-hit rounds the strip copy
                # supplies glue cols 0..K-1 and only x'_K needs a forward.
                g1_ids=torch.zeros(bs, dtype=torch.int64, device=d),
                g1_pos=torch.zeros(bs, dtype=torch.int64, device=d),
                g1_slot=torch.full((bs,), -1, dtype=torch.int32, device=d),
                g1_cl=torch.ones(bs, dtype=torch.int32, device=d),
                g1_cu=torch.arange(bs + 1, device=d, dtype=torch.int32),
                g1_seq=torch.arange(bs, device=d, dtype=torch.int64),
                g1_col=torch.full((bs,), self.K, dtype=torch.int64, device=d),
                # Mode B v2 (#24) glue2: K path tokens per seq, two-pass
                # attention (trunk pass A via context_lens=n', in-window
                # causal pass B via tree_mask), NO paged writes (slot -1),
                # K/V captured into glue-buffer REGION 2 (seq + max_num_seqs).
                g2_ids=torch.zeros(bs * self.K, dtype=torch.int64, device=d),
                g2_pos=torch.zeros(bs * self.K, dtype=torch.int64, device=d),
                g2_slot=torch.full((bs * self.K,), -1, dtype=torch.int32, device=d),
                g2_cl=torch.full((bs,), 2, dtype=torch.int32, device=d),
                g2_cu=torch.arange(bs + 1, device=d, dtype=torch.int32) * self.K,
                g2_seq=(torch.arange(bs, device=d, dtype=torch.int64)
                        + runner.config.max_num_seqs).repeat_interleave(self.K),
                g2_col=torch.arange(1, self.K + 1, device=d,
                                    dtype=torch.int64).repeat(bs),
                block_tables=torch.zeros(bs, self.max_blocks,
                                         dtype=torch.int32, device=d),
                # host-side staging for the per-round stage-1 plan
                plan_qo=torch.arange(bs + 1, dtype=torch.int32) * self.MQ,
            )
            # Stage-1 dispatch per batch bucket (shape is baked per graph, so
            # this decides at capture time). Measured crossovers (graph-timed,
            # A100, MQ=21 — stage1_sweep.py, 2026-11-02, split-KV v2):
            #   B=1: Triton S=8 wins to L~1024 (16-20us vs fi ~19.5 flat;
            #        e2e +6.4% byte-identical), loses mildly beyond;
            #   B 2-16 short-L: v1 (S=1) wins (S2's ~4us direct-path merge
            #        launch costs -1.5% e2e on the 32-prompt workload);
            #        S2 wins L 512-2048 (set SSD_S1_SPLITS=2 for long-L),
            #        fi wins >~3k;
            #   B*MQ >~ 600 (serving tiles): FlashInfer.
            # "auto" applies that table; SSD_STAGE1=triton|fi forces a side,
            # SSD_S1_SPLITS=N forces the split count (1 = v1 single-pass).
            _s1 = os.environ.get("SSD_STAGE1", "auto")
            if _s1 == "auto":
                _s1 = "fi" if bs * self.MQ > 600 else "triton"
            _sp_env = os.environ.get("SSD_S1_SPLITS")
            _s1_splits = int(_sp_env) if _sp_env else (8 if bs == 1 else 1)
            if _s1 == "fi":
                self.stage1[bs] = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                    runner.workspace_buffer, "NHD",
                    use_cuda_graph=True,
                    qo_indptr_buf=torch.zeros(bs + 1, dtype=torch.int32, device=d),
                    paged_kv_indptr_buf=torch.zeros(bs + 1, dtype=torch.int32, device=d),
                    paged_kv_indices_buf=torch.zeros(bs * self.max_blocks,
                                                     dtype=torch.int32, device=d),
                    paged_kv_last_page_len_buf=torch.zeros(bs, dtype=torch.int32, device=d),
                )
            else:
                # Choose a kernel specialization before CUDA graph capture.
                nqo, nkv, hd, ps, dt = self._plan_cfg
                args = (bs, self.MQ, nqo, nkv, hd, ps, self.max_blocks, d, dt)
                if self.batch_global:
                    self.stage1[bs] = RaggedTritonStage1(
                        *args, max_rows=runner.spec_sched.f_max * (self.K + 1),
                        splits=_s1_splits)
                else:
                    self.stage1[bs] = TritonStage1(*args, splits=_s1_splits)

        self._capture_all()

    # ------------------------------------------------------------------ plan

    def pick_bs(self, B: int) -> int:
        for bs in self.bs_list:
            if bs >= B:
                return bs
        raise ValueError(f"batch {B} exceeds captured max {self.max_graph_bs}")

    @torch.inference_mode()
    def plan_stage1_round(self, B: int, num_tokens: torch.Tensor, dbt: torch.Tensor,
                          row_totals_cpu: torch.Tensor | None = None):
        """Per-round Stage-1 plan (verified prefix only), on CPU tensors to
        avoid device syncs inside plan. Pads dead rows with page 0 / length 1.
        row_totals_cpu (ledger #10, batch_global): ragged per-request query
        counts summing to B*MQ_LEN; pad requests get MQ_LEN dummy queries."""
        bs = self.pick_bs(B)
        pos_offset = -1 if self.r.config.use_eagle else 0
        prefix = (num_tokens + pos_offset - 1).to(torch.int32).cpu()
        dbt_cpu = dbt[:, : self.max_blocks].cpu()
        if B < bs:
            prefix = torch.cat([prefix, torch.ones(bs - B, dtype=torch.int32)])
            pad_rows = torch.zeros(bs - B, dbt_cpu.shape[1], dtype=dbt_cpu.dtype)
            dbt_cpu = torch.cat([dbt_cpu, pad_rows], dim=0)
        stage1 = self.stage1[bs]
        if isinstance(stage1, RaggedTritonStage1):
            stage1.plan_round(prefix, dbt_cpu.to(torch.int32), row_totals_cpu)
            return bs
        if isinstance(stage1, TritonStage1):
            stage1.plan_round(prefix, dbt_cpu.to(torch.int32))
            return bs
        counts = (prefix + self.block_size - 1) // self.block_size
        kv_indptr = torch.zeros(bs + 1, dtype=torch.int32)
        kv_indptr[1:] = counts.cumsum(0)
        mask = torch.arange(dbt_cpu.shape[1])[None, :] < counts[:, None]
        kv_indices = dbt_cpu[mask].to(torch.int32)
        lpl = prefix % self.block_size
        lpl = torch.where(lpl == 0, torch.full_like(lpl, self.block_size), lpl)
        nqo, nkv, hd, ps, dt = self._plan_cfg
        if row_totals_cpu is not None:
            # The captured q tensor always has bs*MQ rows, so the plan total
            # must match: real requests get their ragged counts (sum B*MQ),
            # pad requests absorb MQ each against the page-0 dummy KV.
            qo = torch.zeros(bs + 1, dtype=torch.int32)
            qo[1:B + 1] = row_totals_cpu.to(torch.int32).cumsum(0)
            if bs > B:
                qo[B + 1:] = qo[B] + torch.arange(
                    1, bs - B + 1, dtype=torch.int32) * self.MQ
        else:
            qo = self.bufs[bs]["plan_qo"]
        stage1.plan(
            qo, kv_indptr, kv_indices, lpl.to(torch.int32),
            nqo, nkv, hd, ps, causal=False, q_data_type=dt, kv_data_type=dt,
        )
        return bs

    # --------------------------------------------------------------- capture

    def _tree_payload(self, bs: int, step: int) -> FlashSSDPayload:
        b = self.bufs[bs]
        return FlashSSDPayload(
            mode="tree", scratchpad=self.r.flash_ssd_pad, step=step,
            seq_slot=b["seq_slot"], parent_k=b["parent_k"],
            stage1_wrapper=self.stage1[bs],
        )

    def _glue_payload(self, bs: int) -> FlashSSDPayload:
        b = self.bufs[bs]
        return FlashSSDPayload(
            mode="glue_capture", scratchpad=self.r.flash_ssd_pad,
            seq_slot=b["glue_seq"], glue_col=b["glue_col"],
        )

    def _set_glue_ctx(self, bs: int):
        b = self.bufs[bs]
        set_context(
            is_prefill=False, cu_seqlens_q=b["glue_cu"],
            max_seqlen_q=self.K + 1, slot_mapping=b["glue_slot"],
            context_lens=b["glue_cl"], block_tables=b["block_tables"],
            flash_ssd=self._glue_payload(bs),
        )

    def _set_glue2_ctx(self, bs: int):
        # Mode B v2: trunk pass A (context_lens = n', EXCLUDES the spine glue
        # positions) + in-window causal pass B via tree_mask; glue capture
        # into region-2 columns 1..K; slot -1 = no paged writes (the paged
        # slots at these positions hold the SPINE hypothesis).
        b = self.bufs[bs]
        set_context(
            is_prefill=False, cu_seqlens_q=b["g2_cu"],
            max_seqlen_q=self.K, slot_mapping=b["g2_slot"],
            context_lens=b["g2_cl"], block_tables=b["block_tables"],
            tree_mask=self.g2_mask,
            flash_ssd=FlashSSDPayload(
                mode="glue_capture", scratchpad=self.r.flash_ssd_pad,
                seq_slot=b["g2_seq"], glue_col=b["g2_col"],
            ),
        )

    def _set_glue1_ctx(self, bs: int):
        # D2: same varlen paged path as the K+1 glue, 1 query per seq, K/V
        # captured into glue column K only.
        b = self.bufs[bs]
        set_context(
            is_prefill=False, cu_seqlens_q=b["g1_cu"],
            max_seqlen_q=1, slot_mapping=b["g1_slot"],
            context_lens=b["g1_cl"], block_tables=b["block_tables"],
            flash_ssd=FlashSSDPayload(
                mode="glue_capture", scratchpad=self.r.flash_ssd_pad,
                seq_slot=b["g1_seq"], glue_col=b["g1_col"],
            ),
        )

    @torch.inference_mode()
    def _capture_all(self):
        r = self.r
        torch.cuda.synchronize()
        for bs in self.bs_list:
            b = self.bufs[bs]
            # Safe dummy metadata: every row points at page 0, prefix length 1,
            # glue writes land in page 0 slot 0 (overwritten by real rounds).
            nt_dummy = torch.full((bs,), 2, dtype=torch.int64, device=self.device)
            self.plan_stage1_round(bs, nt_dummy, b["block_tables"][:, :1] * 0)
            b["glue_cl"].fill_(self.K + 2)

            # ---- glue graph ----
            self._set_glue_ctx(bs)
            r.run_model(b["glue_ids"], b["glue_pos"], is_prefill=False,
                        last_only=False)  # warmup (allocs, triton variants)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            self._set_glue_ctx(bs)
            with torch.cuda.graph(g, pool=self.pool):
                out = r.run_model(b["glue_ids"], b["glue_pos"],
                                  is_prefill=False, last_only=False)
            if self.pool is None:
                self.pool = g.pool()
            self.glue_graphs[bs] = (g, out)
            reset_context()

            # ---- 1-token glue graph (D2 #8) ----
            b["g1_cl"].fill_(self.K + 2)
            self._set_glue1_ctx(bs)
            r.run_model(b["g1_ids"], b["g1_pos"], is_prefill=False,
                        last_only=False)  # warmup
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            self._set_glue1_ctx(bs)
            with torch.cuda.graph(g, pool=self.pool):
                out = r.run_model(b["g1_ids"], b["g1_pos"],
                                  is_prefill=False, last_only=False)
            self.glue1_graphs[bs] = (g, out)
            reset_context()

            # ---- glue2 graph (Mode B v2 #24) ----
            if self._tree2:
                self._set_glue2_ctx(bs)
                r.run_model(b["g2_ids"], b["g2_pos"], is_prefill=False,
                            last_only=False)  # warmup
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                self._set_glue2_ctx(bs)
                with torch.cuda.graph(g, pool=self.pool):
                    out = r.run_model(b["g2_ids"], b["g2_pos"],
                                      is_prefill=False, last_only=False)
                self.glue2_graphs[bs] = (g, out)
                reset_context()

            # ---- tree step graphs ----
            for step in range(self.K):
                set_context(is_prefill=False,
                            flash_ssd=self._tree_payload(bs, step))
                r.run_model(b["tree_ids"], b["tree_pos"], is_prefill=False,
                            last_only=False, tree_decode_step=step)  # warmup
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                set_context(is_prefill=False,
                            flash_ssd=self._tree_payload(bs, step))
                with torch.cuda.graph(g, pool=self.pool):
                    out = r.run_model(b["tree_ids"], b["tree_pos"],
                                      is_prefill=False, last_only=False,
                                      tree_decode_step=step)
                self.tree_graphs[(bs, step)] = (g, out)
                reset_context()
        torch.cuda.synchronize()
        layout = "batch-global" if self.batch_global else "fixed per-request"
        stage1_backends = ", ".join(f"{bs}:{type(stage).__name__}" for bs, stage in self.stage1.items())
        print(f"[Flash-SSD] captured {len(self.glue_graphs)} glue + "
              f"{len(self.glue1_graphs)} glue1 (D2) + "
              f"{len(self.tree_graphs)} tree-step CUDA graphs "
              f"(bs={self.bs_list}, {layout} branch budget)", flush=True)
        print(f"[Flash-SSD] prefix kernels by batch size: {stage1_backends}", flush=True)

    # ---------------------------------------------------------------- replay

    @torch.inference_mode()
    def run_glue(self, B, input_ids, positions, slot_map, context_lens,
                 block_tables):
        bs = self.pick_bs(B)
        b, G = self.bufs[bs], B * (self.K + 1)
        if input_ids.shape[0] != G:
            raise RuntimeError(
                f"run_glue shape mismatch: B={B}, K={self.K}, expected ids "
                f"{G}, got {tuple(input_ids.shape)}; bs={bs}")
        b["glue_ids"][:G].copy_(input_ids)
        b["glue_ids"][G:].zero_()
        b["glue_pos"][:G].copy_(positions)
        b["glue_pos"][G:].zero_()
        # pad rows write to slot 0 of page 0 repeatedly: harmless scratch area?
        # No — pad slots must not clobber live data: park them at slot -1,
        # which store_kvcache skips explicitly.
        b["glue_slot"][:G].copy_(slot_map)
        b["glue_slot"][G:].fill_(-1)
        b["glue_cl"][:B].copy_(context_lens)
        b["glue_cl"][B:].fill_(self.K + 2)
        b["block_tables"][:B, : block_tables.shape[1]].copy_(block_tables)
        b["block_tables"][B:].zero_()
        g, out = self.glue_graphs[bs]
        g.replay()
        # run_model may return [bs*(K+1), V] or [bs, K+1, V]; slice ROWS, not
        # whatever dim 0 happens to be (dim 0 = batch leaked pad rows through).
        return out.reshape(-1, out.shape[-1])[:G]

    @torch.inference_mode()
    def run_glue1(self, B, input_ids, positions, slot_map, context_lens,
                  block_tables):
        """D2 (#8): single-token glue decode of x'_K — logits row K, paged
        slot write at position n'-1+K, glue-buffer capture into column K.
        Caller must have already filled glue cols 0..K-1 (strip copy)."""
        bs = self.pick_bs(B)
        b = self.bufs[bs]
        if input_ids.shape[0] != B:
            raise RuntimeError(
                f"run_glue1 shape mismatch: B={B}, got ids "
                f"{tuple(input_ids.shape)}; bs={bs}")
        b["g1_ids"][:B].copy_(input_ids)
        b["g1_ids"][B:].zero_()
        b["g1_pos"][:B].copy_(positions)
        b["g1_pos"][B:].zero_()
        # pad rows park at slot -1 (store_kvcache skips) like run_glue
        b["g1_slot"][:B].copy_(slot_map)
        b["g1_slot"][B:].fill_(-1)
        b["g1_cl"][:B].copy_(context_lens)
        b["g1_cl"][B:].fill_(self.K + 2)
        b["block_tables"][:B, : block_tables.shape[1]].copy_(block_tables)
        b["block_tables"][B:].zero_()
        g, out = self.glue1_graphs[bs]
        g.replay()
        # rows, not dim 0 (same trap as run_glue)
        return out.reshape(-1, out.shape[-1])[:B]

    @torch.inference_mode()
    def run_glue2(self, B, input_ids, positions, context_lens, block_tables):
        """Mode B v2 (#24): K-token glue over the top beam path's tokens.
        Two-pass attention (trunk + causal window), K/V into glue region 2,
        no paged writes. Returns row-flat logits [B*K, V]."""
        bs = self.pick_bs(B)
        b, G = self.bufs[bs], B * self.K
        b["g2_ids"][:G].copy_(input_ids)
        b["g2_ids"][G:].zero_()
        b["g2_pos"][:G].copy_(positions)
        b["g2_pos"][G:].zero_()
        b["g2_cl"][:B].copy_(context_lens)
        b["g2_cl"][B:].fill_(2)
        b["block_tables"][:B, : block_tables.shape[1]].copy_(block_tables)
        b["block_tables"][B:].zero_()
        g, out = self.glue2_graphs[bs]
        g.replay()
        return out.reshape(-1, out.shape[-1])[:G]

    @torch.inference_mode()
    def run_tree_step(self, B, step, input_ids, positions, parent_k, seq_slot=None):
        bs = self.pick_bs(B)
        b, N = self.bufs[bs], B * self.MQ
        b["tree_ids"][:N].copy_(input_ids)
        b["tree_ids"][N:].zero_()
        b["tree_pos"][:N].copy_(positions)
        b["tree_pos"][N:].zero_()
        b["parent_k"][:N].copy_(parent_k)
        b["parent_k"][N:].zero_()
        if seq_slot is not None:
            # Ledger #10 (batch_global): ragged row->seq map changes per round;
            # the captured kernels read this buffer per element. Pad rows point
            # at seq 0 — their outputs are discarded and their scratch rows
            # (m >= N) are never committed.
            b["seq_slot"][:N].copy_(seq_slot)
            b["seq_slot"][N:].zero_()
        g, out = self.tree_graphs[(bs, step)]
        g.replay()
        # same row-vs-batch-dim trap as run_glue: flatten to rows, then slice
        return out.reshape(-1, out.shape[-1])[:N]
