import os

import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from ssd.engine.helpers.speculate_types import (
    TOKEN_ONLY_SPEC_REQUEST, SpeculateResult, VerifyResult, SpeculatorBase,
)
from ssd.engine.helpers.runner_helpers import prepare_prefill_payload
from ssd.engine.sequence import Sequence
from ssd.utils.misc import decode_tokens
from ssd.utils.async_helpers.nccl_pack import send_int64
from ssd.utils.async_helpers.async_spec_helpers import ngram_lookup_fill


class SpeculatorAsync(SpeculatorBase):

    def __init__(
        self,
        lookahead: int,
        device: torch.device,
        async_fan_out: int,
        max_blocks: int,
        vocab_size: int,
        draft_dtype: torch.dtype,
        kvcache_block_size: int,
        max_model_len: int,
        async_pg: dist.ProcessGroup,
        draft_runner_rank: int,
        tokenizer: AutoTokenizer,
        verbose: bool,
        metrics: dict | None = None,
        tree_w: int | None = None,
        ngram_fallback: bool = False,
        tree2: bool = False,
        allow_token_only: bool = True,
    ):
        super().__init__(lookahead, device)
        self.async_fan_out = async_fan_out
        # Mode B (AUDIT D11): None = off; else W paths per request on the wire.
        self.tree_w = tree_w
        # Mode B v2 (#24): fork-win request keys address the draft's second
        # tree (k = 1000 + committed path length) instead of forcing a miss.
        self.tree2 = tree2
        # Ledger #10: replace miss rows' random chains with prompt-lookup
        # proposals + one-hot q (AUDIT D4), target-side (the draft has no
        # token history). Off under jit (misses already get real chains).
        self.ngram_fallback = ngram_fallback
        self.max_blocks = max_blocks
        self.vocab_size = vocab_size
        self.draft_dtype = draft_dtype
        self.kvcache_block_size = kvcache_block_size
        self.max_model_len = max_model_len
        self.async_pg = async_pg
        self.draft_runner_rank = draft_runner_rank
        self.tokenizer = tokenizer
        self.verbose = verbose
        self.metrics = metrics
        self.K = lookahead
        self._token_only_response = (
            allow_token_only and os.environ.get("SSD_GREEDY_TOKEN_ONLY", "1") == "1"
        )

        # Pre-allocate handshake send/recv buffers (reused every step)
        self._alloc_handshake_bufs(1)

        # Pre-allocate speculate() output buffers (avoid torch.tensor(device=cuda) sync)
        self._recovery_buf = torch.empty(1, dtype=torch.int64, device=device)
        self._speculations_buf = torch.empty(1, lookahead + 1, dtype=torch.int64, device=device)

    def _alloc_handshake_bufs(self, B):
        self._hs_B = B
        d = self.device
        self._cmd = torch.zeros(1, dtype=torch.int64, device=d)
        self._cache_keys = torch.empty(B, 3, dtype=torch.int64, device=d)
        self._num_tokens_buf = torch.empty(B, dtype=torch.int64, device=d)
        self._temps_buf = torch.empty(B, dtype=torch.float32, device=d)
        self._block_tables_buf = torch.full((B, self.max_blocks), -1, dtype=torch.int32, device=d)
        self._extend_counts = torch.zeros(B, dtype=torch.int64, device=d)
        if self.tree_w is None:
            # Host-packed request (default path): the fused int64 payload
            # [cache_keys (3B) | num_tokens (B) | block_tables (B*max_blocks)
            # | temps-as-int64 (B)] is filled with numpy in a pinned buffer
            # and shipped with ONE H2D copy per round. The per-seq loop of
            # scalar CUDA writes + a synchronous pageable torch.tensor(bt,
            # device=cuda) per sequence cost ~0.1-0.15 ms/seq on the
            # critical path before the request could even be sent.
            n_req = 3 * B + B + B * self.max_blocks + B
            self._req_host = torch.empty(n_req, dtype=torch.int64, pin_memory=True)
            self._req_np = self._req_host.numpy()
            self._req_dev = torch.empty(n_req, dtype=torch.int64, device=d)
            self._meta = torch.tensor([B, self.K, self.async_fan_out], dtype=torch.int64, device=d)
            self._fused_response = torch.empty(B + B * self.K, dtype=torch.int64, device=d)
            self._logits_q = torch.empty(B, self.K, self.vocab_size, dtype=self.draft_dtype, device=d)
        else:
            # Mode B wire format (AUDIT D11): meta gains fixup_any; the request
            # gains [fixup_len (B), fixup_tokens (B*K)]; the response gains
            # [branch_counts (B), branch_tokens (B*(W-1)*K)] and logits for all
            # W paths.
            W = self.tree_w
            self._meta = torch.tensor([B, self.K, self.async_fan_out, 0], dtype=torch.int64, device=d)
            self._fixup_len_buf = torch.zeros(B, dtype=torch.int64, device=d)
            self._fixup_tok_buf = torch.zeros(B, self.K, dtype=torch.int64, device=d)
            # + branch_fdepth (B*(W-1)): comb trees (#25) — per-path mid-chain
            # fork depth (0 = legacy position-0 beam).
            self._fused_response = torch.empty(
                B + B + B * self.K + B * (W - 1) * self.K + B * (W - 1),
                dtype=torch.int64, device=d)
            self._logits_q = torch.empty(B, W, self.K, self.vocab_size, dtype=self.draft_dtype, device=d)

    def prefill(self, seqs: list[Sequence], verify_result: VerifyResult) -> SpeculateResult:
        eagle_acts = verify_result.eagle_acts
        input_id_list = [seq.token_ids for seq in seqs]

        # EAGLE token-conditioning shift: token at position j gets conditioning
        # from target act at position j-1. Skip first token per seq and drop
        # last eagle_act per seq so they align correctly.
        if eagle_acts is not None:
            sliced = []
            offset = 0
            for ids in input_id_list:
                seq_len = len(ids)
                sliced.append(eagle_acts[offset:offset + seq_len - 1])
                offset += seq_len
            eagle_acts = torch.cat(sliced, dim=0)
            input_id_list = [ids[1:] for ids in input_id_list]

        max_blocks = (self.max_model_len + self.kvcache_block_size - 1) // self.kvcache_block_size
        cmd, metadata, input_ids, num_tokens, draft_block_table, eagle_acts = prepare_prefill_payload(
            input_id_list, eagle_acts, self.device, max_blocks,
            [seq.draft_block_table for seq in seqs],
        )
        dist.send(cmd, dst=self.draft_runner_rank, group=self.async_pg)
        dist.send(metadata, dst=self.draft_runner_rank, group=self.async_pg)
        send_int64(self.async_pg, self.draft_runner_rank,
                   input_ids, num_tokens, draft_block_table.to(torch.int64))
        if eagle_acts is not None:
            dist.send(eagle_acts, dst=self.draft_runner_rank, group=self.async_pg)
        return SpeculateResult([], [])

    def speculate(self, seqs: list[Sequence], verify_result: VerifyResult) -> SpeculateResult:
        for seq in seqs:
            assert seq.recovery_token_id is not None
            seq.append_token(seq.recovery_token_id)

        if self.verbose:
            sep = '=' * 80
            print(f"\n{sep}", flush=True)
            print(f"[TARGET SEQUENCE TRUNK] Batch size: {len(seqs)}", flush=True)
            for i, seq in enumerate(seqs):
                trunk = seq.token_ids[-20:] if len(seq.token_ids) > 20 else seq.token_ids
                print(f"  Seq {seq.seq_id} (len={len(seq.token_ids)}):", flush=True)
                print(f"    Trunk: ...{decode_tokens(trunk, self.tokenizer)}", flush=True)
                print(f"    Recovery: {seq.recovery_token_id} ({decode_tokens([seq.recovery_token_id], self.tokenizer)})", flush=True)
            print(f"{sep}\n", flush=True)

        eagle = verify_result.eagle_acts is not None
        (speculations_tokens, logits_q, cache_hits, branch_counts, branch_tokens,
         branch_fdepth) = self._speculation_request(seqs, eagle)

        if self.ngram_fallback:
            # Prompt-lookup fill for miss rows (ledger #10, D4 one-hot q).
            # The small hits D2H rides just ahead of the batch spec sync below.
            ch_cpu = cache_hits.cpu()
            rows, fills = [], []
            for i, seq in enumerate(seqs):
                if int(ch_cpu[i]) == 0:
                    f = ngram_lookup_fill(seq.token_ids, self.K)
                    if f is not None:
                        rows.append(i)
                        fills.append(f)
            if rows:
                rows_t = torch.tensor(rows, dtype=torch.int64, device=self.device)
                fill_t = torch.tensor(fills, dtype=torch.int64, device=self.device)
                speculations_tokens[rows_t] = fill_t
                V = self._logits_q.shape[-1]
                onehot = torch.full((len(rows), self.K, V), -1e4,
                                    dtype=self._logits_q.dtype, device=self.device)
                onehot.scatter_(2, fill_t.unsqueeze(-1), 1e4)
                if self.tree_w is None:
                    self._logits_q[rows_t] = onehot
                else:
                    self._logits_q[rows_t, 0] = onehot
                # One-hot q rides the ratio path exactly (D4) — mark as hits;
                # true hit rate is kept honest via the ngram_fills metric.
                cache_hits[rows_t] = 1
            if self.metrics is not None:
                self.metrics.setdefault('ngram_fills', []).append(len(rows))

        # Build speculations using pre-allocated buffers (avoids torch.tensor(device=cuda) sync)
        B = len(seqs)
        if B != self._recovery_buf.shape[0]:
            self._recovery_buf = torch.empty(B, dtype=torch.int64, device=self.device)
            self._speculations_buf = torch.empty(B, self.K + 1, dtype=torch.int64, device=self.device)
        _rec_cpu = torch.tensor([seq.recovery_token_id for seq in seqs], dtype=torch.int64)
        self._recovery_buf.copy_(_rec_cpu, non_blocking=True)
        self._speculations_buf[:, 0] = self._recovery_buf
        self._speculations_buf[:, 1:] = speculations_tokens
        speculations = self._speculations_buf

        import time as _time
        _e0 = _time.perf_counter()
        # One D2H sync for the whole batch instead of B per-sequence .tolist()
        # calls (attribution: this section was 13-16ms/step; the first sync of
        # the step also absorbs in-flight transfer work, which is where the
        # draft's compute time surfaced on the target). Mode B rides the beam
        # paths on the same transfer (they go to every TP rank via the shm
        # call, so they must be CPU lists).
        branch_rows_cpu = None
        if branch_tokens is not None:
            fused_cpu = torch.cat(
                [speculations_tokens, branch_tokens.reshape(B, -1)], dim=1
            ).cpu().tolist()
            spec_cpu = [row[:self.K] for row in fused_cpu]
            branch_rows_cpu = [row[self.K:] for row in fused_cpu]
        else:
            spec_cpu = speculations_tokens.cpu().tolist()
        for i, seq in enumerate(seqs):
            seq.token_ids.extend(spec_cpu[i])
            seq.num_tokens = len(seq.token_ids)
            seq.last_token = seq.token_ids[-1]
            seq.num_draft_cached_tokens += len(spec_cpu[i]) + 1
        if self.metrics is not None:
            self.metrics.setdefault('spec_extend_times', []).append(
                _time.perf_counter() - _e0)

        return SpeculateResult(speculations, logits_q, cache_hits,
                               branch_tokens=branch_tokens,
                               branch_counts=branch_counts,
                               branch_rows_cpu=branch_rows_cpu,
                               branch_fdepth=branch_fdepth)

    def _speculation_request(self, seqs: list[Sequence], eagle: bool):
        B = len(seqs)
        if B != self._hs_B:
            self._alloc_handshake_bufs(B)
        # Mixed-temperature batches use one full response for all requests.
        token_only = (
            self._token_only_response and self.tree_w is None
            and not eagle and not self.ngram_fallback
            and all(seq.temperature == 0 and seq.draft_temperature in (None, 0)
                    for seq in seqs)
        )
        if self._token_only_response:
            self._cmd.fill_(TOKEN_ONLY_SPEC_REQUEST if token_only else 0)

        if self.tree_w is None:
            return self._speculation_request_packed(seqs, eagle, token_only)

        # Fill send buffers in-place (avoids torch.tensor from Python lists)
        fixup_any = 0
        for i, seq in enumerate(seqs):
            self._cache_keys[i, 0] = seq.seq_id
            if self.tree_w is not None and seq.fork_fixup_tokens:
                # Mode B fork win: the committed path isn't in the draft's new
                # SPINE tree. v1 forces a miss (-9); v2 (#24) addresses the
                # second tree, keyed by the committed path length m — the
                # draft populated (seq, 1000+m, rec') entries from the top
                # beam path's glue in its idle window. A miss (no second tree
                # that round, rank>=2 path won) degrades to the v1 backup.
                m = len(seq.fork_fixup_tokens)
                # Comb trees (#25): committed path length counts from the
                # path start (mirror prefix r + fixup tokens m).
                m_key = m + getattr(seq, 'fork_depth_committed', 0)
                self._cache_keys[i, 1] = (1000 + m_key) if self.tree2 else -9
                self._fixup_len_buf[i] = m
                self._fixup_tok_buf[i, :m] = torch.tensor(
                    seq.fork_fixup_tokens, dtype=torch.int64, device=self.device)
                seq.fork_fixup_tokens = []
                fixup_any = 1
            else:
                self._cache_keys[i, 1] = seq.last_spec_step_accepted_len - 1
                if self.tree_w is not None:
                    self._fixup_len_buf[i] = 0
            self._cache_keys[i, 2] = seq.recovery_token_id
            self._num_tokens_buf[i] = seq.num_tokens
            self._temps_buf[i] = seq.draft_temperature if seq.draft_temperature is not None else seq.temperature
            bt = seq.draft_block_table
            bt_len = len(bt)
            if bt_len > 0:
                self._block_tables_buf[i, :bt_len] = torch.tensor(bt, dtype=torch.int32, device=self.device)
            self._block_tables_buf[i, bt_len:] = -1
        if self.tree_w is not None:
            self._meta[3] = fixup_any

        # Send cmd + meta + fused payload (temps fused into int64 burst).
        # Timed: an NCCL send completes only once the draft posts its matching
        # recv, so draft-loop CPU latency surfaces HERE, not in the recv wait.
        import time as _time
        _s0 = _time.perf_counter()
        dist.send(self._cmd, dst=self.draft_runner_rank, group=self.async_pg)
        dist.send(self._meta, dst=self.draft_runner_rank, group=self.async_pg)
        temps_as_int64 = self._temps_buf.view(torch.int32).to(torch.int64)
        if self.tree_w is None:
            send_int64(
                self.async_pg, self.draft_runner_rank,
                self._cache_keys, self._num_tokens_buf,
                self._block_tables_buf.to(torch.int64), temps_as_int64,
            )
        else:
            send_int64(
                self.async_pg, self.draft_runner_rank,
                self._cache_keys, self._num_tokens_buf,
                self._block_tables_buf.to(torch.int64), temps_as_int64,
                self._fixup_len_buf, self._fixup_tok_buf,
            )
        if self.metrics is not None:
            self.metrics.setdefault('spec_send_times', []).append(
                _time.perf_counter() - _s0)

        return self._finish_speculation_request(seqs, eagle, token_only)

    def _speculation_request_packed(self, seqs: list[Sequence], eagle: bool, token_only: bool):
        """Default (non-Mode-B) request: pack on host, one H2D, one payload send."""
        B = len(seqs)
        mb = self.max_blocks
        buf = self._req_np
        keys = buf[:3 * B].reshape(B, 3)
        nt = buf[3 * B:4 * B]
        bt = buf[4 * B:4 * B + B * mb].reshape(B, mb)
        tp = buf[4 * B + B * mb:]
        bt.fill(-1)
        temps = np.empty(B, dtype=np.float32)
        for i, seq in enumerate(seqs):
            keys[i, 0] = seq.seq_id
            keys[i, 1] = seq.last_spec_step_accepted_len - 1
            keys[i, 2] = seq.recovery_token_id
            nt[i] = seq.num_tokens
            temps[i] = seq.draft_temperature if seq.draft_temperature is not None else seq.temperature
            row = seq.draft_block_table
            if row:
                bt[i, :len(row)] = row
        # Same encoding as the device path: float32 bits -> int32 -> int64
        # (sign-extended); the draft truncates back to int32 and reinterprets.
        tp[:] = temps.view(np.int32).astype(np.int64)
        self._req_dev.copy_(self._req_host, non_blocking=True)

        import time as _time
        _s0 = _time.perf_counter()
        dist.send(self._cmd, dst=self.draft_runner_rank, group=self.async_pg)
        dist.send(self._meta, dst=self.draft_runner_rank, group=self.async_pg)
        dist.send(self._req_dev, dst=self.draft_runner_rank, group=self.async_pg)
        if self.metrics is not None:
            self.metrics.setdefault('spec_send_times', []).append(
                _time.perf_counter() - _s0)
        return self._finish_speculation_request(seqs, eagle, token_only)

    def _finish_speculation_request(self, seqs: list[Sequence], eagle: bool, token_only: bool):
        B = len(seqs)
        if eagle:
            recovery_activations = torch.stack(
                [seq.last_target_hidden_state for seq in seqs], dim=0,
            ).to(self.device)
            dist.send(recovery_activations.to(self.draft_dtype),
                      dst=self.draft_runner_rank, group=self.async_pg)

            # Send extend data for glue decode with fused extend
            K = self.K
            act_dim = recovery_activations.shape[-1]
            for i, seq in enumerate(seqs):
                self._extend_counts[i] = seq.extend_count
            extend_eagle_acts = torch.zeros(B, K, act_dim, dtype=self.draft_dtype, device=self.device)
            extend_token_ids = torch.zeros(B, K, dtype=torch.int64, device=self.device)
            for i, seq in enumerate(seqs):
                n = seq.extend_count
                if n > 0 and seq.extend_eagle_acts is not None:
                    extend_eagle_acts[i, :n] = seq.extend_eagle_acts[:n].to(self.draft_dtype)
                    extend_token_ids[i, :n] = seq.extend_token_ids[:n]
            dist.send(self._extend_counts, dst=self.draft_runner_rank, group=self.async_pg)
            dist.send(extend_eagle_acts, dst=self.draft_runner_rank, group=self.async_pg)
            dist.send(extend_token_ids, dst=self.draft_runner_rank, group=self.async_pg)

        # Recv into pre-allocated buffers. The wall time spent here is the
        # target blocked on the draft (stream-ordered behind the draft GPU's
        # queued round) — THE number that links draft round time to tok/s.
        import time as _time
        _w0 = _time.perf_counter()
        dist.recv(self._fused_response, src=self.draft_runner_rank, group=self.async_pg)
        branch_counts = None
        branch_tokens = None
        branch_fdepth = None
        if self.tree_w is None:
            cache_hits = self._fused_response[:B]
            speculations = self._fused_response[B:].view(B, self.K)
        else:
            W, K = self.tree_w, self.K
            cache_hits = self._fused_response[:B]
            branch_counts = self._fused_response[B:2 * B]
            speculations = self._fused_response[2 * B:2 * B + B * K].view(B, K)
            _bt_end = 2 * B + B * K + B * (W - 1) * K
            branch_tokens = self._fused_response[2 * B + B * K:_bt_end].view(B, W - 1, K)
            branch_fdepth = self._fused_response[_bt_end:].view(B, W - 1)
        logits_q = None
        if not token_only:
            dist.recv(self._logits_q, src=self.draft_runner_rank, group=self.async_pg)
            logits_q = self._logits_q
        if self.metrics is not None:
            self.metrics.setdefault('spec_recv_wait_times', []).append(
                _time.perf_counter() - _w0)

        return speculations, logits_q, cache_hits, branch_counts, branch_tokens, branch_fdepth
