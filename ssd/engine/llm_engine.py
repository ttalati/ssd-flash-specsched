import os
import ssd.paths  # noqa: F401 — sets TORCH_CUDA_ARCH_LIST before flashinfer import

from ssd.config import Config
from ssd.sampling_params import SamplingParams
from ssd.utils.misc import infer_model_family
from ssd.engine.sequence import Sequence
from ssd.engine.scheduler import Scheduler
from ssd.engine.model_runner import ModelRunner
from ssd.engine.draft_runner import DraftRunner
from ssd.engine.speculator_async import SpeculatorAsync
from ssd.engine.speculator_sync import SpeculatorSync
from ssd.engine.step import InferenceStep, AutoRegressiveStep, SpecDecodeStep
from ssd.engine.verifier import Verifier

import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch
import torch.multiprocessing as mp


_UNSET = object()



METRICS = {
    "cache_hits": [],
    "accepted_suffix_lens_with_recovery": [],
    "accepted_suffix_lens_on_hit": [],  # Only for cache hits in async mode
    "accepted_suffix_lens_on_miss": [],  # Only for cache misses in async mode
    # Per verifier request-round, whether each drafted token position was
    # accepted. Recovery tokens are excluded by the verifier when recording.
    "accepted_draft_tokens_by_step": [],
    "prefill_total_time": 0,
    "decode_total_time": 0,
    "prefill_total_tokens": 0,
    "decode_total_tokens": 0,
    "target_step_times": [],
    "target_verify_times": [],
}


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.config = config
        Sequence.block_size = config.kvcache_block_size 

        assert config.kvcache_block_size >= (
            2 * config.speculate_k + 2), "ERROR: support for block size < 2*k+2 is not implemented"
        assert config.num_gpus > 1 or not config.draft_async, "ERROR: draft_async requires at least 2 gpus"
            
        # Check that target and draft are from the same family
        if config.speculate:
            target_family = infer_model_family(config.model)
            draft_family = infer_model_family(config.draft)
            assert target_family == draft_family, f"ERROR: target model family and draft model family must match"

        self.ps = []
        self.events = []

        ctx = mp.get_context("spawn")
        self.num_tp_gpus = config.num_gpus if not self.config.draft_async else config.num_gpus - 1

        if config.speculate and config.draft_async:
            self.draft_ps = None

        for i in range(1, self.num_tp_gpus):
            if self.config.verbose:
                print(f'creating ModelRunner process {i}', flush=True)
            event = ctx.Event()
            # can't pass kwargs through ctx.Process args
            process = ctx.Process(target=ModelRunner, args=(
                config, i, event, False, self.num_tp_gpus))
            process.start()
            self.ps.append(process)
            self.events.append(event)

        if self.config.verbose:
            print(
                f'config.speculate = {config.speculate} and config.draft_async = {config.draft_async} about to create draft runner', flush=True)

        if config.speculate and config.draft_async:
            init_q = ctx.Queue()
            draft_rank = config.num_gpus - 1
            self.draft_ps = ctx.Process(
                target=DraftRunner, args=(config, draft_rank, init_q))
            self.draft_ps.start()
            print(
                f'Draft runner created on rank {draft_rank} (async)!', flush=True)

        # modelRunner(0) will wait on all 5 processes, so other 4 need to have launched by now
        self.model_runner = ModelRunner(
            config, 0, self.events, is_draft=False, num_tp_gpus=self.num_tp_gpus)

        # do this after so we can launch model runner above so that the q is actually populated
        if config.speculate and config.draft_async:
            try:
                num_blocks = init_q.get(timeout=180)  # seconds
            except Exception as e:
                raise RuntimeError(
                    "ERROR: Timed out waiting for draft kv cache size") from e

            init_q.close()
            self.draft_cfg = DraftRunner.create_draft_config(config)
            self.draft_cfg.num_kvcache_blocks = num_blocks  # set for block manager to knwo

            self.prev_allocated_blocks = None
            self.prev_blocks_per_fork = None

        if config.speculate and not config.draft_async:
            # keep it colocated on rank 0, process/dist agnostic in this case
            self.draft_runner = DraftRunner(config)
            self.draft_cfg = self.draft_runner.draft_cfg
            print(f'Draft runner created on rank 0 (no async)', flush=True)

        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config, draft_cfg=self.draft_cfg if config.speculate else None)
        assert config.max_model_len == self.scheduler.max_model_len

        print(f"[LLMEngine] finished llm_engine init", flush=True)

        self._exiting = False
        atexit.register(lambda: self.exit(hard=True))

    def exit(self, hard: bool = True):
        print(f"[LLMEngine] Exiting (hard={hard})", flush=True)
        if getattr(self, "_exiting", False):
            return
        self._exiting = True
        # 1) If async, tell draft to quit before tearing down anything
        try:
            if self.config.speculate and self.config.draft_async:
                # Use local method (no SHM) to send cmd=2
                self.model_runner.send_draft_exit_signal()
        except Exception:
            pass
        # 2) Tell all target ranks (including rank 0 self) to exit (non-blocking cleanup, no os._exit inside)
        try:
            self.model_runner.call("exit",
                                   True if not self.config.draft_async else True)
        except Exception:
            pass
        # 3) Wait briefly for TP workers; terminate if still around
        try:
            if self.model_runner.world_size > 1:
                for p in self.ps:
                    p.join(timeout=3)
                    if p.is_alive():
                        p.terminate()
                        p.join(timeout=2)
        except Exception:
            pass
        # 4) Draft process: after sending cmd=2, give it a moment, then terminate if needed
        try:
            if self.config.speculate and self.config.draft_async and self.draft_ps is not None:
                self.draft_ps.join(timeout=3)
                if self.draft_ps.is_alive():
                    self.draft_ps.terminate()
                    self.draft_ps.join(timeout=2)
        except Exception:
            pass
        # Isolated benchmark workers return normally and let their tracker
        # clean up only the resources it owns.
        if not os.environ.get("SSD_SHM_NAME"):
            try:
                import signal
                from multiprocessing.resource_tracker import _resource_tracker
                if _resource_tracker._pid is not None:
                    os.kill(_resource_tracker._pid, signal.SIGKILL)
                    os.waitpid(_resource_tracker._pid, 0)
            except Exception:
                pass
            try:
                from pathlib import Path
                for sem in Path("/dev/shm").glob("sem.*"):
                    try:
                        sem.unlink()
                    except OSError:
                        pass
            except Exception:
                pass
        # 6) Force-exit current process if requested
        if hard:
            os._exit(0)

    def reconfigure(
        self,
        *,
        speculate_k: int | None = None,
        async_fan_out: int | None = None,
        fan_out_list: list[int] | None = None,
        fan_out_list_miss: list[int] | None = None,
        f_max=_UNSET,
        dynamic_mode: str | None = None,
        jit_speculate: bool | None = None,
        warmup_requests: int | None = None,
        seed: int | None = None,
    ):
        """Hot-reconfigure speculation budget/mode without reloading model weights."""
        assert self.is_finished(), "Cannot reconfigure LLMEngine while requests are active"
        config = self.config
        assert config.speculate, "reconfigure() is only supported in speculate=True mode"

        new_k = speculate_k if speculate_k is not None else config.speculate_k
        assert config.kvcache_block_size >= (2 * new_k + 2), (
            "ERROR: support for block size < 2*k+2 is not implemented"
        )
        new_async_fan_out = async_fan_out if async_fan_out is not None else config.async_fan_out
        if fan_out_list is not None:
            new_fan_out_list = list(fan_out_list)
        elif speculate_k is not None or async_fan_out is not None:
            new_fan_out_list = [new_async_fan_out] * (new_k + 1)
        else:
            new_fan_out_list = list(config.fan_out_list)
        new_fan_out_list_miss = (
            list(fan_out_list_miss) if fan_out_list_miss is not None else list(new_fan_out_list)
        )

        assert len(new_fan_out_list) == new_k + 1, "fan_out_list must have length speculate_k + 1"
        assert any(f > 0 for f in new_fan_out_list), "fan_out_list must have > 0"
        assert len(new_fan_out_list_miss) == new_k + 1, "fan_out_list_miss must have length speculate_k + 1"
        assert sum(new_fan_out_list_miss) == sum(new_fan_out_list), (
            "fan_out_list_miss must have the same sum as fan_out_list"
        )

        new_mq_len = sum(new_fan_out_list)
        new_f_max = config.f_max if f_max is _UNSET else f_max
        if new_f_max is not None and new_f_max < 1:
            raise ValueError("f_max must be positive when supplied")

        new_dyn = dynamic_mode if dynamic_mode is not None else config.dynamic_mode
        assert new_dyn in ("none", "intra_seq", "batch_global", "tree_beam", "tree_reject"), (
            f"ERROR in Config: unknown dynamic_mode {new_dyn}"
        )
        if new_dyn == "batch_global":
            assert config.flash_ssd and not config.use_eagle, (
                "dynamic_mode=batch_global requires flash_ssd and non-EAGLE"
            )
        if new_dyn == "tree_reject":
            assert not config.use_eagle and config.tree_w >= 2

        new_jit = jit_speculate if jit_speculate is not None else config.jit_speculate
        if config.sampler_x is not None:
            assert new_mq_len == new_async_fan_out * (new_k + 1), (
                "sampler_x only supported for constant fan out"
            )

        config.speculate_k = new_k
        config.async_fan_out = new_async_fan_out
        config.fan_out_list = new_fan_out_list
        config.fan_out_list_miss = new_fan_out_list_miss
        config.MQ_LEN = new_mq_len
        config.f_max = new_f_max
        config.dynamic_mode = new_dyn
        config.jit_speculate = new_jit
        if config.draft_async:
            config.fan_out_t = torch.tensor(new_fan_out_list, device=config.device)
            config.fan_out_t_miss = torch.tensor(new_fan_out_list_miss, device=config.device)

        self.scheduler.reconfigure(config)

        # Target rank 0 + TP followers
        self.model_runner.call(
            "reconfigure",
            new_k,
            new_async_fan_out,
            new_fan_out_list,
            new_fan_out_list_miss,
            new_f_max,
            new_dyn,
            new_jit,
        )

        # Draft runner
        if config.draft_async:
            self.model_runner.send_draft_reconfigure({
                "speculate_k": new_k,
                "async_fan_out": new_async_fan_out,
                "fan_out_list": new_fan_out_list,
                "fan_out_list_miss": new_fan_out_list_miss,
                "f_max": new_f_max,
                "dynamic_mode": new_dyn,
                "jit_speculate": new_jit,
                "warmup_requests": warmup_requests,
                "seed": seed,
            })
            self.draft_cfg.speculate_k = new_k
            self.draft_cfg.async_fan_out = new_async_fan_out
            self.draft_cfg.fan_out_list = list(new_fan_out_list)
            self.draft_cfg.fan_out_list_miss = list(new_fan_out_list_miss)
            self.draft_cfg.MQ_LEN = new_mq_len
            self.draft_cfg.f_max = new_f_max
            self.draft_cfg.dynamic_mode = new_dyn
            self.draft_cfg.jit_speculate = new_jit
            self.prev_allocated_blocks = None
            self.prev_blocks_per_fork = None
        else:
            self.draft_runner.reconfigure(
                new_k,
                new_async_fan_out,
                new_fan_out_list,
                new_fan_out_list_miss,
                new_f_max,
                new_dyn,
                new_jit,
            )
            self.draft_cfg = self.draft_runner.draft_cfg

    def collect_draft_metrics(self, warmup_requests: int | None = None, seed: int | None = None) -> dict:
        """Collect draft timing/row-budget metrics from the async draft runner and reset its window."""
        assert self.config.speculate and self.config.draft_async, (
            "collect_draft_metrics() requires speculate=True and draft_async=True"
        )
        return self.model_runner.send_draft_collect_metrics({
            "warmup_requests": warmup_requests,
            "seed": seed,
        })

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)


    def step(self, step: InferenceStep):
        t = perf_counter()
        seqs, is_prefill = self.scheduler.schedule()
        t_sched = perf_counter()
        METRICS.setdefault("schedule_times", []).append(t_sched - t)
        ttl_tokens = step.prefill(seqs) if is_prefill else step.decode(seqs)

        time_taken = perf_counter() - t

        if is_prefill:
            METRICS["prefill_total_time"] += time_taken
            METRICS["prefill_total_tokens"] += ttl_tokens
        else:
            METRICS["decode_total_time"] += time_taken
            METRICS["decode_total_tokens"] += ttl_tokens
            METRICS.setdefault("decode_steps", []).append(perf_counter() - t_sched)

        outputs = [(seq.seq_id, seq.completion_token_ids)
                   for seq in seqs if seq.is_finished]

        return outputs

    def is_finished(self):
        return self.scheduler.is_finished()

    def log_metrics(self):
        avg_prefill_throughput = METRICS["prefill_total_tokens"] / \
            METRICS["prefill_total_time"]
        avg_decode_throughput = METRICS["decode_total_tokens"] / \
            METRICS["decode_total_time"]
        print(
            f"Final Prefill Throughput: {int(avg_prefill_throughput)}tok/s", flush=True)
        print(
            f"Final Decode Throughput: {int(avg_decode_throughput)}tok/s", flush=True)

        if self.config.speculate:
            ttl_accepted_with_recovery = sum(METRICS['accepted_suffix_lens_with_recovery'])
            ttl_num_spec_steps = len(METRICS['accepted_suffix_lens_with_recovery'])
            avg_tokens_per_step = ttl_accepted_with_recovery / ttl_num_spec_steps
            print(
                f"[metrics] Avg Tokens per step (incl recovery): {avg_tokens_per_step:.2f}", flush=True)

            total_accepted = ttl_accepted_with_recovery - ttl_num_spec_steps
            avg_acceptance_rate = (total_accepted / ttl_num_spec_steps) / self.config.speculate_k
            print(
                f"[metrics] Avg Fraction of Speculated Tokens Accepted: {avg_acceptance_rate:.2f}", flush=True)
            print(
                f"[metrics] Avg target time per full step (ms): {sum(METRICS['target_step_times']) * 1000 / len(METRICS['target_step_times']):.2f}", flush=True)
            if METRICS.get('spec_recv_wait_times'):
                print(
                    f"[metrics] Avg target wait on draft response (ms): {sum(METRICS['spec_recv_wait_times']) * 1000 / len(METRICS['spec_recv_wait_times']):.2f}", flush=True)
            if METRICS.get('decode_steps'):
                print(
                    f"[metrics] Avg decode-only step (ms): {sum(METRICS['decode_steps']) * 1000 / len(METRICS['decode_steps']):.2f} over {len(METRICS['decode_steps'])} steps", flush=True)
            if METRICS.get('schedule_times'):
                print(
                    f"[metrics] Avg schedule time (ms): {sum(METRICS['schedule_times']) * 1000 / len(METRICS['schedule_times']):.2f}", flush=True)
            for _k, _lbl in (('spec_send_times', 'Avg spec request send (ms)'),
                             ('spec_extend_times', 'Avg spec token extend (ms)')):
                if METRICS.get(_k):
                    print(f"[metrics] {_lbl}: {sum(METRICS[_k]) * 1000 / len(METRICS[_k]):.2f}", flush=True)
            if METRICS['target_verify_times']:
                print(
                    f"[metrics] Avg target verify time (ms): {sum(METRICS['target_verify_times']) * 1000 / len(METRICS['target_verify_times']):.2f}", flush=True)
            for _k, _lbl in (('verify_fwd_times', 'Avg verify forward (ms)'),
                             ('verify_post_times', 'Avg verify python (ms)'),
                             ('v_enqueue', 'Avg verify enqueue (ms)'),
                             ('v_lists', 'Avg verify D2H+lists (ms)')):
                if METRICS.get(_k):
                    print(f"[metrics] {_lbl}: {sum(METRICS[_k]) * 1000 / len(METRICS[_k]):.2f}", flush=True)
            if self.config.draft_async:
                print(
                    f"[metrics] Avg Cache Hits: {sum(METRICS['cache_hits']) / len(METRICS['cache_hits']):.4f}", flush=True)
                if METRICS.get('ngram_fills'):
                    _nf = sum(METRICS['ngram_fills'])
                    _nn = len(METRICS['ngram_fills'])
                    print(f"[metrics] n-gram fills: {_nf} ({_nf/max(_nn,1):.2f}/step) — "
                          f"counted as hits in the rate above", flush=True)
                if METRICS.get('fork_rounds'):
                    _fr = sum(METRICS['fork_rounds'])
                    _fw = sum(METRICS.get('fork_wins', [0]))
                    _fx = sum(METRICS.get('fork_extra_tokens', [0]))
                    _n = len(METRICS['fork_rounds'])
                    print(f"[metrics] Mode B forks: {_fr} reached ({_fr/max(_n,1):.2f}/step), "
                          f"{_fw} won ({_fw/max(_fr,1)*100:.1f}%), "
                          f"{_fx} tokens from beam paths ({_fx/max(_n,1):.2f}/step)", flush=True)
                # Log separate metrics for cache hits
                if METRICS['accepted_suffix_lens_on_hit']:
                    avg_suffix_len_on_hit = sum(
                        METRICS['accepted_suffix_lens_on_hit']) / len(METRICS['accepted_suffix_lens_on_hit'])
                    print(
                        f"[metrics] Avg Tokens per step on Cache Hit: {avg_suffix_len_on_hit:.2f}", flush=True)
                    
                    # Calculate empirical frequencies of accepted_suffix_lens_on_hit - 1
                    adjusted_lens = [length - 1 for length in METRICS['accepted_suffix_lens_on_hit']]
                    total_count = len(adjusted_lens)
                    freq_counts = {}
                    for length in adjusted_lens:
                        freq_counts[length] = freq_counts.get(length, 0) + 1
                    
                    # Print normalized empirical probabilities for range [0, K]
                    print(f"[metrics] Empirical frequencies of accepted_suffix_lens_on_hit - 1:", flush=True)
                    for k in range(self.config.speculate_k + 1):
                        prob = freq_counts.get(k, 0) / total_count
                        print(f"  {k}: {prob:.3f}", flush=True)
                if METRICS['accepted_suffix_lens_on_miss']:
                    avg_suffix_len_on_miss = sum(
                        METRICS['accepted_suffix_lens_on_miss']) / len(METRICS['accepted_suffix_lens_on_miss'])
                    print(
                        f"[metrics] Avg Tokens per step on Cache Miss: {avg_suffix_len_on_miss:.2f}", flush=True)
                else:
                    print(
                        f"[metrics] Avg Tokens per step on Cache Hit: N/A (no cache hits)", flush=True)

    def create_inference_step(self, config: Config) -> InferenceStep:
        if config.speculate:
            if config.draft_async:
                speculator = SpeculatorAsync(
                    lookahead=config.speculate_k,
                    device=config.device,
                    async_fan_out=config.async_fan_out,
                    max_blocks=config.max_blocks,
                    vocab_size=config.draft_hf_config.vocab_size,
                    draft_dtype=config.draft_hf_config.torch_dtype,
                    kvcache_block_size=config.kvcache_block_size,
                    max_model_len=config.max_model_len,
                    async_pg=self.model_runner.async_pg,
                    draft_runner_rank=self.num_tp_gpus,
                    tokenizer=self.tokenizer,
                    verbose=config.verbose,
                    metrics=METRICS,
                    tree_w=(config.tree_w if config.dynamic_mode == "tree_reject" else None),
                    ngram_fallback=(config.ngram_fallback and not config.jit_speculate),
                    tree2=(config.tree2_k > 0 and config.dynamic_mode == "tree_reject"),
                    allow_token_only=(not config.use_eagle and config.sampler_x is None
                                      and not config.ngram_fallback),
                )
            else:
                speculator = SpeculatorSync(
                    lookahead=config.speculate_k,
                    device=config.device,
                    draft_model_runner=self.draft_runner,
                )

            verifier = Verifier(
                lookahead=config.speculate_k,
                device=config.device,
                target_model_runner=self.model_runner,
                sampler_x=config.sampler_x,
                async_fan_out=config.async_fan_out,
                jit_speculate=config.jit_speculate,
                tokenizer=self.tokenizer,
                metrics=METRICS,
            )
            return SpecDecodeStep(
                scheduler=self.scheduler,
                speculator=speculator,
                verifier=verifier,
                eagle=config.use_eagle,
                tokenizer=self.tokenizer,
                async_spec=config.draft_async,
            )
        else:
            return AutoRegressiveStep(
                scheduler=self.scheduler,
                model_runner=self.model_runner,
                tokenizer=self.tokenizer,
            )

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
        stream_callback=None,
    ) -> list[str]:
        for k in METRICS:
            METRICS[k] = [] if isinstance(METRICS[k], list) else 0

        if use_tqdm:
            pbar = tqdm(total=len(prompts),
                        desc="Generating", dynamic_ncols=True)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        outputs = {}
        inference_step = self.create_inference_step(self.config)
        i = 0
        max_steps = self.config.max_steps if self.config.max_steps is not None else float('inf')
        _stream_lens = {}
        while not self.is_finished() and i < max_steps:
            if self.config.verbose:
                print(f"[generate] step {i+1}" +
                    f" of {max_steps}" if max_steps != float('inf') else "",
                    flush=True,
                )
            i += 1
            t = perf_counter()
            output = self.step(inference_step)
            time_taken = perf_counter() - t
            METRICS["target_step_times"].append(time_taken)

            if stream_callback:
                for seq in self.scheduler.running:
                    cur = seq.num_completion_tokens
                    prev = _stream_lens.get(seq.seq_id, 0)
                    if cur > prev:
                        stream_callback(seq.seq_id, seq.completion_token_ids[prev:cur])
                        _stream_lens[seq.seq_id] = cur

            for seq_id, token_ids in output:
                if stream_callback:
                    prev = _stream_lens.get(seq_id, 0)
                    if len(token_ids) > prev:
                        stream_callback(seq_id, token_ids[prev:])
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        outputs = [outputs[seq_id] for seq_id in sorted(outputs)]
        outputs = [{"text": self.tokenizer.decode(
            token_ids), "token_ids": token_ids} for token_ids in outputs]
        if use_tqdm:
            pbar.close()

        if not stream_callback:
            self.log_metrics()

        return outputs, METRICS
