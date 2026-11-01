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

    def prefill(self, seqs: list[Sequence], eagle: bool = False) -> VerifyResult:
        result = self.target_model_runner.call("run", seqs, True)
        if eagle:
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
        fork_mask = (accept_until == 0) & (bc > 0)
        rows = fork_mask.nonzero(as_tuple=True)[0]
        R = rows.numel()
        self.metrics.setdefault("fork_rounds", []).append(int(R))

        compact_src: list[int] = []
        compact_dst: list[int] = []
        fork_wins = 0
        fork_extra = 0
        for s in seqs:
            s.fork_fixup_tokens = []

        if R > 0:
            # Fork candidates: pad invalid path slots with a copy of path 0's
            # fork token — after path 0's rejection its residual mass is 0, so
            # a pad can never be chosen (and a chosen pad would equal path 0).
            cands = br[rows, :, 0]                               # [R, W-1]
            valid = (torch.arange(W - 1, device=self.device).unsqueeze(0)
                     < bc[rows].unsqueeze(1))
            cands = torch.where(valid, cands, cands[:, :1])
            chosen, rec_masked = multi_candidate_accept(
                resid[rows], cands, temps_target[rows])

            won = chosen >= 0
            ch = chosen.clamp(min=0)
            # Chosen path's target logits: window cols 1+K+ch*K .. +K-1
            base = 1 + K + ch * K                                # [R]
            gidx = base.unsqueeze(1) + torch.arange(K, device=self.device)
            p_branch = logits_w[rows].gather(
                1, gidx.unsqueeze(-1).expand(R, K, V))           # [R, K, V]
            q_branch = logits_q_w[rows, ch + 1]                  # [R, K, V]
            tok_branch = br[rows, ch]                            # [R, K]
            # Continuation = stock verify on the shifted window: "recovery"
            # slot holds the fork token, logits_p[t] verifies token t+1.
            suf2, rec2 = verify(
                logits_p=p_branch,
                logits_q=q_branch[:, 1:],
                speculations=tok_branch,
                temperatures_target=temps_target[rows],
                temperatures_draft=temps_draft[rows],
                cache_hits=torch.ones(R, dtype=torch.int64, device=self.device),
                sampler_x=self.sampler_x,
                async_fan_out=self.async_fan_out,
                jit_speculate=self.jit_speculate,
            )

            rows_l = rows.tolist()
            won_l = won.tolist()
            ch_l = ch.tolist()
            rec_masked_l = rec_masked.tolist()
            for i, b in enumerate(rows_l):
                seq = seqs[b]
                r_tok = new_suffixes[b][0]
                if not won_l[i]:
                    # All fork candidates rejected: the masked residual's
                    # sample replaces the spine recovery (same composed law).
                    new_suffixes[b] = [r_tok]
                    recovery_tokens[b] = rec_masked_l[i]
                    continue
                branch_committed = suf2[i]              # [fork] + accepted
                recovery_tokens[b] = rec2[i]
                new_suffixes[b] = [r_tok] + branch_committed
                seq.fork_fixup_tokens = branch_committed
                fork_wins += 1
                fork_extra += len(branch_committed)
                # KV compaction: beam window cols -> spine window cols.
                n = seq.num_cached_tokens - (K + 1)  # position of r
                w_src0 = 1 + K + ch_l[i] * K
                for t in range(len(branch_committed)):
                    src_pos = n + w_src0 + t
                    dst_pos = n + 1 + t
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

        # For async mode, also track accepted suffix lengths only for cache hits
        if speculate_result.cache_hits is not None:
            _ch_cpu = speculate_result.cache_hits.cpu()
            self.metrics["cache_hits"].append(_ch_cpu.float().mean().item())
            for i, suffix_len in enumerate([len(s) for s in new_suffixes]):
                if _ch_cpu[i] == 1:
                    self.metrics["accepted_suffix_lens_on_hit"].append(suffix_len)
                else:
                    self.metrics["accepted_suffix_lens_on_miss"].append(suffix_len)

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
