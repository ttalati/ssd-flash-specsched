import os
import torch
from time import perf_counter
from transformers import AutoTokenizer

from ssd.engine.sequence import Sequence
from ssd.engine.model_runner import ModelRunner
from ssd.utils.verify import verify
from ssd.utils.tree_verify import multi_candidate_accept
from ssd.engine.helpers.speculate_types import SpeculateResult, VerifyResult, VerifierBase


class Verifier(VerifierBase):
    def __init__(
        self,
        lookahead: int,
        device: torch.device,
        target_model_runner: ModelRunner,
        sampler_x: float | None = None,
        async_fan_out: int | None = None,
        jit_speculate: bool = False,
        tokenizer: AutoTokenizer = None,
        metrics: dict = None,
    ):
        super().__init__(lookahead, device)
        self.target_model_runner = target_model_runner
        self.sampler_x = sampler_x
        self.async_fan_out = async_fan_out
        self.jit_speculate = jit_speculate
        self.tokenizer = tokenizer
        self.metrics = metrics
        self.record_cache_transitions = os.environ.get("SSD_RECORD_CACHE_TRANSITIONS") == "1"
        self.record_cuda_timing = "SSD_BENCH_WARMUP_REQUESTS" in os.environ
        self.greedy_trace = None

    def prefill(self, seqs: list[Sequence], eagle: bool = False) -> VerifyResult:
        prefill_trace = (getattr(self.greedy_trace, "prefill", None)
                         if self.greedy_trace is not None else None)
        if prefill_trace is not None:
            # The first generated token is sampled from the final prompt
            # position, before any verifier decode window exists. Return the
            # logits already used to sample it, without running a second prefill.
            token_ids, prefill_logits = self.target_model_runner.call(
                "run", seqs, True, True, True)
        else:
            result = self.target_model_runner.call("run", seqs, True)
        if prefill_trace is not None:
            prefill_trace(seqs, list(prefill_logits.unbind(0)), token_ids)
        elif eagle:
            token_ids, eagle_acts = result
        else:
            token_ids = result

        offset = 0
        for seq, token_id in zip(seqs, token_ids):
            seq.recovery_token_id = token_id
            if eagle:
                seq_len = seq.num_prompt_tokens
                # this doesn't move acts onto cpu does it? 
                seq.last_target_hidden_state = eagle_acts[offset + seq_len - 1].clone()
                offset += seq_len

        return VerifyResult(
            [], # no accepted tokens for prefill, just recovery tokens (first sampled token).
            [seq.recovery_token_id for seq in seqs],
            eagle_acts if eagle else None,
        )

    def verify_tree(self, seqs: list[Sequence], speculate_result: SpeculateResult) -> VerifyResult:
        """Mode B (AUDIT D11): tree verification over [r | spine | W-1 beam paths].

        Spine verification is the stock verify() (ratio on q-sampled tokens /
        greedy argmax). When the spine dies AT THE FORK (accept_until == 0),
        the beam paths' fork tokens go through lossless one-hot multi-round
        rejection against the exact recovery residual; an accepted path's
        continuation is then verified by the stock rule on its own q, all from
        this round's single forward. Fork wins trigger target KV compaction
        (beam slots -> spine slots) and queue a draft trunk-KV fixup.
        """
        cfg = self.target_model_runner.config
        B = len(seqs)
        K, W = self.lookahead, cfg.tree_w
        assert K >= 2, "tree_reject needs K >= 2 (fork + at least one continuation)"
        Lw = 1 + W * K
        _tv0 = perf_counter()

        logits_flat = self.target_model_runner.call(
            "run_tree_verify", seqs, speculate_result.branch_rows_cpu)
        self.metrics.setdefault("verify_fwd_times", []).append(perf_counter() - _tv0)
        _tvp = perf_counter()
        for s in seqs:
            s.num_cached_tokens += self.lookahead + 1

        V = logits_flat.shape[-1]
        logits_w = logits_flat.view(B, Lw, V)
        spine_logits = logits_w[:, :K + 1]

        temps_target = torch.tensor([s.temperature for s in seqs],
                                    dtype=torch.float32, device=self.device)
        temps_draft = torch.tensor(
            [s.draft_temperature if s.draft_temperature is not None else s.temperature
             for s in seqs], dtype=torch.float32, device=self.device)

        logits_q_w = speculate_result.logits_q  # [B, W, K, V]
        new_suffixes, recovery_tokens, accept_until, resid = verify(
            logits_p=spine_logits,
            logits_q=logits_q_w[:, 0],
            speculations=speculate_result.speculations,
            temperatures_target=temps_target,
            temperatures_draft=temps_draft,
            cache_hits=speculate_result.cache_hits,
            sampler_x=self.sampler_x,
            async_fan_out=self.async_fan_out,
            jit_speculate=self.jit_speculate,
            return_residual=True,
        )

        br = speculate_result.branch_tokens    # [B, W-1, K]
        bc = speculate_result.branch_counts    # [B]
        # Comb trees (#25): each path carries a mid-chain fork depth d_w
        # (0 = legacy position-0 beam). A path's candidate is testable only
        # when the spine's first rejection lands exactly at its fork point:
        # accept_until == d_w. Legacy wires (fdepth all zero) reduce to the
        # original accept_until == 0 gate.
        fdepth = speculate_result.branch_fdepth  # [B, W-1] or None
        if fdepth is None:
            fdepth = torch.zeros_like(br[:, :, 0])
        _w_valid = (torch.arange(W - 1, device=self.device).unsqueeze(0)
                    < bc.unsqueeze(1))                       # [B, W-1]
        _at_depth = fdepth == accept_until.unsqueeze(1)      # [B, W-1]
        fork_mask = (accept_until < K) & (_w_valid & _at_depth).any(dim=1)
        rows = fork_mask.nonzero(as_tuple=True)[0]
        R = rows.numel()
        self.metrics.setdefault("fork_rounds", []).append(int(R))

        compact_src: list[int] = []
        compact_dst: list[int] = []
        fork_wins = 0
        fork_extra = 0
        for s in seqs:
            s.fork_fixup_tokens = []
            s.fork_depth_committed = 0

        if R > 0:
            # Fork candidates at each row's rejection depth r: path w's token
            # AT POSITION r. Invalid slots (no path, or fork depth != r) pad
            # with the SPINE's rejected token at r — its residual mass is 0
            # after the spine rejection, so a pad can never be chosen.
            r_at = accept_until[rows]                            # [R]
            cands = br[rows].gather(
                2, r_at.view(R, 1, 1).expand(R, W - 1, 1)).squeeze(2)  # [R, W-1]
            valid = _w_valid[rows] & _at_depth[rows]
            spine_rej = speculate_result.speculations[rows].gather(
                1, r_at.unsqueeze(1)).squeeze(1)                 # [R]
            cands = torch.where(valid, cands, spine_rej.unsqueeze(1))
            chosen, rec_masked = multi_candidate_accept(
                resid[rows], cands, temps_target[rows])

            won = chosen >= 0
            ch = chosen.clamp(min=0)
            rows_l = rows.tolist()
            won_l = won.tolist()
            ch_l = ch.tolist()
            r_l = r_at.tolist()
            rec_masked_l = rec_masked.tolist()
            for i, b in enumerate(rows_l):
                seq = seqs[b]
                r = r_l[i]
                # spine suffix so far = [committed col-0 token, s_1..s_r, rec];
                # keep everything before the recovery.
                kept = new_suffixes[b][:1 + r]
                if not won_l[i]:
                    # All fork candidates rejected: the masked residual's
                    # sample replaces the spine recovery (same composed law).
                    new_suffixes[b] = kept
                    recovery_tokens[b] = rec_masked_l[i]
                    continue
                chp = ch_l[i]
                base = 1 + K + chp * K
                fork_tok = int(br[b, chp, r].item())
                if r < K - 1:
                    # Continuation = stock verify on the path's suffix window:
                    # "recovery" slot holds the fork token, logits_p[t]
                    # verifies token t+1. Per-row widths (K-r) vary, hence
                    # the loop; fork rows are few per round.
                    suf2_i, rec2_i = verify(
                        logits_p=logits_w[b:b + 1, base + r: base + K],
                        logits_q=logits_q_w[b:b + 1, chp + 1, r + 1: K],
                        speculations=br[b:b + 1, chp, r: K],
                        temperatures_target=temps_target[b:b + 1],
                        temperatures_draft=temps_draft[b:b + 1],
                        cache_hits=torch.ones(1, dtype=torch.int64, device=self.device),
                        sampler_x=self.sampler_x,
                        async_fan_out=self.async_fan_out,
                        jit_speculate=self.jit_speculate,
                    )
                    branch_committed = suf2_i[0]        # [fork] + accepted
                    rec2_b = rec2_i[0]
                else:
                    # Fork at the last position: nothing left to verify — the
                    # recovery is a plain next-token sample from the target
                    # logits after the fork token.
                    branch_committed = [fork_tok]
                    p_last = logits_w[b, base + r].float()
                    t_b = float(temps_target[b].item())
                    if t_b == 0:
                        rec2_b = int(p_last.argmax().item())
                    else:
                        rec2_b = int(torch.multinomial(
                            torch.softmax(p_last / t_b, dim=-1), 1).item())
                recovery_tokens[b] = rec2_b
                new_suffixes[b] = kept + branch_committed
                seq.fork_fixup_tokens = branch_committed
                # Comb trees (#25): the committed prefix equals the path's
                # first r+m tokens (the mirror makes prefix tokens identical),
                # so the tree2 fork-win key must count from the path start.
                seq.fork_depth_committed = r
                fork_wins += 1
                fork_extra += len(branch_committed)
                # KV compaction: committed path cols -> spine window cols,
                # starting at the fork position r.
                n = seq.num_cached_tokens - (K + 1)  # position of r
                for t in range(len(branch_committed)):
                    src_pos = n + base + r + t
                    dst_pos = n + 1 + r + t
                    bt = seq.block_table
                    bs = self.target_model_runner.block_size
                    compact_src.append(bt[src_pos // bs] * bs + src_pos % bs)
                    compact_dst.append(bt[dst_pos // bs] * bs + dst_pos % bs)

            if compact_src:
                self.target_model_runner.call("compact_kv", compact_src, compact_dst)

        self.metrics.setdefault("fork_wins", []).append(fork_wins)
        self.metrics.setdefault("fork_extra_tokens", []).append(fork_extra)
        self.metrics["target_verify_times"].append(perf_counter() - _tv0)
        self.metrics.setdefault("verify_post_times", []).append(perf_counter() - _tvp)

        self.metrics["accepted_suffix_lens_with_recovery"].extend(
            [len(s) for s in new_suffixes])
        self._record_draft_step_acceptance(new_suffixes)
        if speculate_result.cache_hits is not None:
            _ch_cpu = speculate_result.cache_hits.cpu()
            self.metrics["cache_hits"].append(_ch_cpu.float().mean().item())
            for i, suffix_len in enumerate([len(s) for s in new_suffixes]):
                if _ch_cpu[i] == 1:
                    self.metrics["accepted_suffix_lens_on_hit"].append(suffix_len)
                else:
                    self.metrics["accepted_suffix_lens_on_miss"].append(suffix_len)

        return VerifyResult(
            new_suffixes=new_suffixes,
            recovery_tokens=recovery_tokens,
            eagle_acts=None,
        )

    def verify(self, seqs: list[Sequence], speculate_result: SpeculateResult, eagle: bool = False) -> VerifyResult:
        """Verify speculative tokens using the target model."""
        if speculate_result.branch_rows_cpu is not None:
            assert not eagle, "tree_reject v1 is non-EAGLE only"
            return self.verify_tree(seqs, speculate_result)
        _prof = os.environ.get("SSD_PROFILE", "0") == "1"
        batch_size = len(seqs)

        if _prof:
            torch.cuda.synchronize()
            _vt0 = perf_counter()

        _pt = os.environ.get("SSD_PROFILE_TARGET", "0") == "1"
        if self.record_cuda_timing:
            verify_start = torch.cuda.Event(enable_timing=True)
            verify_end = torch.cuda.Event(enable_timing=True)
            verify_start.record()
        _tv0 = perf_counter()
        result = self.target_model_runner.call("run", seqs, False, False, True)
        # Target-side section split (mirrors the draft's _sec discipline):
        # forward-call wall vs the verify python after it. The fwd time is the
        # CPU wall of the call (enqueue + any syncs inside), which is what
        # sits on the step's critical path.
        self.metrics.setdefault("verify_fwd_times", []).append(perf_counter() - _tv0)
        _tvp = perf_counter()

        if _prof:
            torch.cuda.synchronize()
            _vt1 = perf_counter()

        if _pt:
            torch.cuda.synchronize()
            _vt_call = perf_counter()
            print(f"[PROFILE verifier] target_call={(_vt_call-_tv0)*1000:.2f}ms eagle={eagle} bs={batch_size}", flush=True)

        if eagle:
            logits_p_flat, eagle_acts_flat = result
        else:
            logits_p_flat = result

        for s in seqs:
            s.num_cached_tokens += self.lookahead + 1

        logits_p = logits_p_flat.view(
            batch_size, self.lookahead + 1, -1)  # [b, k+1, v]

        # Build per-seq temps for target verify and draft q respectively.
        temps_target = [seq.temperature for seq in seqs]
        temps_draft = [
            seq.draft_temperature if seq.draft_temperature is not None else seq.temperature
            for seq in seqs
        ]
        if all(t == 0 for t in temps_target) and all(t == 0 for t in temps_draft):
            temperatures_target = None
            temperatures_draft = None
        else:
            temperatures_target = torch.tensor(temps_target, dtype=torch.float32, device=self.device)
            temperatures_draft = torch.tensor(temps_draft, dtype=torch.float32, device=self.device)

        new_suffixes, recovery_tokens = verify(
            logits_p=logits_p,
            logits_q=speculate_result.logits_q,
            speculations=speculate_result.speculations,
            temperatures_target=temperatures_target,
            temperatures_draft=temperatures_draft,
            cache_hits=speculate_result.cache_hits,
            sampler_x=self.sampler_x,
            async_fan_out=self.async_fan_out,
            jit_speculate=self.jit_speculate,
            timings=self.metrics,
        )

        self.metrics["target_verify_times"].append(perf_counter() - _tv0)
        self.metrics.setdefault("verify_post_times", []).append(perf_counter() - _tvp)
        if self.record_cuda_timing:
            verify_end.record()
            self.metrics.setdefault("target_verify_cuda_events", []).append((batch_size, verify_start, verify_end))
        if self.greedy_trace is not None:
            self.greedy_trace(seqs, logits_p, new_suffixes, recovery_tokens)

        if _prof:
            torch.cuda.synchronize()
            _vt2 = perf_counter()
            print(f"[PROFILE verify] target_fwd={(_vt1-_vt0)*1000:.2f}ms verify_compute={(_vt2-_vt1)*1000:.2f}ms", flush=True)


        # # Debug: print recovery tokens detokenized
        if __debug__ and recovery_tokens is not None and len(recovery_tokens) > 0:
            recovery_texts = []
            for token in recovery_tokens:
                try:
                    text = self.tokenizer.decode([token], skip_special_tokens=False)
                    recovery_texts.append(text)
                except Exception:
                    recovery_texts.append(f"<token_id:{token}>")
            print(f"[verify] recovery tokens: {recovery_texts}", flush=True)

        self.metrics["accepted_suffix_lens_with_recovery"].extend(
            [len(s) for s in new_suffixes])
        self._record_draft_step_acceptance(new_suffixes)

        # For async mode, also track accepted suffix lengths only for cache hits
        if speculate_result.cache_hits is not None:
            _ch_cpu = speculate_result.cache_hits.cpu()
            self.metrics["cache_hits"].append(_ch_cpu.float().mean().item())
            for i, suffix_len in enumerate([len(s) for s in new_suffixes]):
                if _ch_cpu[i] == 1:
                    self.metrics["accepted_suffix_lens_on_hit"].append(suffix_len)
                else:
                    self.metrics["accepted_suffix_lens_on_miss"].append(suffix_len)
            if self.record_cache_transitions:
                observations = self.metrics.setdefault("cache_transitions", [])
                per_seq_events = self.metrics.setdefault("per_seq_cache_events", [])
                for seq, hit, suffix in zip(seqs, _ch_cpu.tolist(), new_suffixes):
                    previous_hit = getattr(seq, "_previous_cache_hit", None)
                    observations.append((previous_hit, bool(hit), len(suffix) - 1))
                    seq._previous_cache_hit = bool(hit)
                    per_seq_events.append((seq.seq_id, bool(hit)))

        # Print mean length of new suffixes for monitoring
        if __debug__ and new_suffixes:
            mean_suffix_len = sum([len(suffix) for suffix in new_suffixes]) / len(new_suffixes)
            print(f"[verify] mean new suffix length: {mean_suffix_len:.2f}", flush=True)

        eagle_acts = None
        if eagle:
            eagle_acts = eagle_acts_flat.view(batch_size, self.lookahead + 1, -1)
        
        return VerifyResult(
            new_suffixes=new_suffixes,
            recovery_tokens=recovery_tokens,
            eagle_acts=eagle_acts,
        )

    def _record_draft_step_acceptance(self, new_suffixes):
        """Record accepted draft positions, excluding each recovery token.

        A verifier suffix contains its accepted draft prefix followed by one
        target recovery token. Thus ``len(suffix) - 1`` is the accepted draft
        prefix length, and a position is counted accepted iff the prefix
        reaches that one-based position.
        """
        rows = self.metrics.setdefault("accepted_draft_tokens_by_step", [])
        for suffix in new_suffixes:
            accepted = max(0, len(suffix) - 1)
            rows.append([int(accepted >= step) for step in range(1, self.lookahead + 1)])
