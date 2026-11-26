import os
from dataclasses import dataclass
from transformers import AutoConfig
import torch
from ssd.paths import DEFAULT_TARGET, DEFAULT_DRAFT

@dataclass
class Config:
    model: str = DEFAULT_TARGET
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 1 
    max_model_len: int = 4096 
    gpu_memory_utilization: float = 0.7
    num_gpus: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    device: torch.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # spec config args
    draft_hf_config: AutoConfig | None = None
    speculate: bool = False 
    draft: str = DEFAULT_DRAFT
    speculate_k: int = 1
    draft_async: bool = False
    
    # async spec only
    async_fan_out: int = 3
    fan_out_list: list[int] | None = None
    fan_out_list_miss: list[int] | None = None
    sampler_x: float | None = None
    jit_speculate: bool = False

    # SpecSched++ / Flash-SSD (see AUDIT_AND_DEVIATIONS.md)
    dynamic_mode: str = "none"  # none | intra_seq | batch_global | tree_beam | tree_reject
    f_max: int | None = None   # optional max branches per (request, outcome position)
    ngram_fallback: bool = False
    flash_ssd: bool = False
    # tree_beam (Pillar 3 Mode A): when an outcome holds W>=3 slots and its
    # top candidate dominates (2nd gain < beam_tau * 1st), slots 3..W (ranks
    # >=2) become a beam under the top candidate (shared root, ranked 2nd
    # tokens); the first two sibling guesses are always kept (v1 measured:
    # converting rank 1 cost hit rate 0.90->0.77, net loss). Winner by
    # cumulative draft log-prob at populate time. Greedy-gated per AUDIT D3.
    beam_tau: float = 0.25
    # tree_reject (Pillar 3 Mode B): same beam tree as Mode A, but ALL paths
    # under the shared root ship to the verifier, which resolves the fork with
    # multi-round one-hot rejection (ssd/utils/tree_verify.py) — lossless at
    # every temperature (AUDIT D11). tree_w = max paths per request incl. the
    # spine; the target verify window becomes 1 + tree_w*K tokens.
    tree_w: int = 3
    # Mode B v2 (#24): second tree rooted on the top beam path, decoded in the
    # draft's idle window. On a fork win the request key becomes
    # (seq, 1000 + m, rec2) — m = committed path tokens — and hits the second
    # tree's entries instead of forcing a miss (the measured wasted-round
    # penalty: 12.5% of steps at W=2 T=0.7). tree2_k = chain depth of the
    # second tree (0 = off; shallower than K so it fits the idle window);
    # tree2_f = candidates per fork outcome.
    tree2_k: int = 0
    tree2_f: int = 2
    # Comb tree continuations (#25, user-directed): in tree_reject mode,
    # converted beam rows become MID-CHAIN fork children instead of
    # position-0 beams — each mirrors its parent's sampled tokens until the
    # parent's top-token confidence first drops below fork_tau (forced at the
    # last step), then takes the parent's 2nd-best token and continues on its
    # own. Mirroring makes the child row self-contained (identical prefix
    # tokens => identical KV), so the target's window masks are unchanged;
    # the verifier resolves the fork at the first rejection position r
    # against children whose fork depth == r.
    chain_fork: bool = False
    fork_tau: float = 0.5

    # eagle3
    use_eagle: bool = False
    eagle_layers: list[int] | None = None   
    d_model_target: int | None = None
    tokenizer_path: str | None = None

    # Debugging
    verbose: bool = False 
    debug_mode: bool = False 
    max_steps: int | None = None

    @property
    def max_blocks(self): 
        return (self.max_model_len + self.kvcache_block_size - 1) // self.kvcache_block_size

    def __post_init__(self):
        if self.f_max is not None and self.f_max < 1:
            raise ValueError("f_max must be positive when supplied")
        model = self.model 
        assert os.path.isdir(model)

        assert 1 <= self.num_gpus <= 8 # this codebase only works on one node 
        self.hf_config = AutoConfig.from_pretrained(model)
        self.max_model_len = min(
            self.max_model_len, self.hf_config.max_position_embeddings) 
        if self.speculate: 
            draft = self.draft
            self.draft_hf_config = AutoConfig.from_pretrained(draft)
            self.max_model_len = min(
                self.max_model_len, self.draft_hf_config.max_position_embeddings)
            if self.draft_async:
                if self.fan_out_list is None: 
                    self.fan_out_list = [self.async_fan_out] * (self.speculate_k + 1)
                    self.MQ_LEN = sum(self.fan_out_list)
                if self.fan_out_list_miss is None:
                    self.fan_out_list_miss = self.fan_out_list
                assert sum(self.fan_out_list_miss) == sum(self.fan_out_list), "ERROR in Config: fan_out_list_miss must be the same as fan_out_list"
                assert self.dynamic_mode in ("none", "intra_seq", "batch_global", "tree_beam", "tree_reject"), \
                    f"ERROR in Config: unknown dynamic_mode {self.dynamic_mode}"
                if self.dynamic_mode == "tree_reject":
                    assert not self.use_eagle, \
                        "tree_reject v1 supports non-EAGLE drafts only"
                    assert self.tree_w >= 2, \
                        "tree_reject needs tree_w >= 2 (1 spine + >=1 beam path)"
                if self.dynamic_mode == "batch_global":
                    # Ledger #10: ragged tree rows ride the Flash-SSD path
                    # (flat row/seq_slot addressing; stage-1 forced to the
                    # FlashInfer wrapper with a ragged qo_indptr).
                    assert self.flash_ssd, \
                        "dynamic_mode=batch_global requires --flash-ssd (ragged tree rows)"
                    assert not self.use_eagle, \
                        "batch_global v1 is non-EAGLE only (rides the flash path)"
                if self.flash_ssd:
                    assert not self.use_eagle, \
                        "flash_ssd v1 supports non-EAGLE drafts only (AUDIT D2: EAGLE " \
                        "needs prenorm replay in the commit path)"
                
        if self.use_eagle:
            if self.eagle_layers is None:
                L = self.hf_config.num_hidden_layers
                # self.eagle_layers = [3, L//2, L-3]
                self.eagle_layers = [2, L//2, L-3] # [2, 16, 29] outputs, ie. [3, L//2+1, L-2] inputs
                print(f'[Config] just set eagle_layers={self.eagle_layers}', flush=True)
            # Eagle draft must use target's rope_theta (draft config may default to wrong value)
            if self.speculate and self.draft_hf_config is not None:
                target_rope_theta = getattr(self.hf_config, 'rope_theta', 500000.0)
                draft_rope_theta = getattr(self.draft_hf_config, 'rope_theta', 10000.0)
                if target_rope_theta != draft_rope_theta:
                    print(f'[Config] Overriding eagle draft rope_theta: {draft_rope_theta} -> {target_rope_theta}', flush=True)
                    self.draft_hf_config.rope_theta = target_rope_theta
                # Also override max_position_embeddings for correct RoPE cache size
                # NOTE: Do NOT change max_model_len here - it was already correctly capped.
                # Only change draft_hf_config.max_position_embeddings for RoPE.
                target_max_pos = getattr(self.hf_config, 'max_position_embeddings', 8192)
                draft_max_pos = getattr(self.draft_hf_config, 'max_position_embeddings', 2048)
                if target_max_pos != draft_max_pos:
                    print(f'[Config] Overriding eagle draft max_position_embeddings: {draft_max_pos} -> {target_max_pos}', flush=True)
                    self.draft_hf_config.max_position_embeddings = target_max_pos
        
        assert self.max_num_batched_tokens >= self.max_model_len
