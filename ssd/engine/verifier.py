import torch
from time import perf_counter
from transformers import AutoTokenizer

from ssd.engine.sequence import Sequence
from ssd.engine.model_runner import ModelRunner
from ssd.utils.verify import verify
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

    def verify(self, seqs: list[Sequence], speculate_result: SpeculateResult, eagle: bool = False) -> VerifyResult:
        """Verify speculative tokens using the target model."""
        batch_size = len(seqs)

        _tv0 = perf_counter()
        result = self.target_model_runner.call("run", seqs, False, False, True)
        self.metrics.setdefault("verify_fwd_times", []).append(perf_counter() - _tv0)
        _tvp = perf_counter()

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
        if self.greedy_trace is not None:
            self.greedy_trace(seqs, logits_p, new_suffixes, recovery_tokens)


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
