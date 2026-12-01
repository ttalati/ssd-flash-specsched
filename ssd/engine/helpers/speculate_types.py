from dataclasses import dataclass
import torch
from ssd.engine.sequence import Sequence
from abc import ABC, abstractmethod


# Async draft request with the standard token reply and no logits payload.
TOKEN_ONLY_SPEC_REQUEST = 3
COLLECT_METRICS_DRAFT_REQUEST = 4
RECONFIGURE_DRAFT_REQUEST = 5


@dataclass
class SpeculateResult:
    speculations: torch.Tensor
    logits_q: torch.Tensor | None
    cache_hits: torch.Tensor | None = None
    # Mode B (AUDIT D11): W-1 beam paths per request. branch_tokens
    # [B, W-1, K] device; branch_counts [B] device (valid paths, 0 on miss /
    # unconverted); branch_rows_cpu: per-seq flat (W-1)*K token lists shipped
    # through the shm call so every TP rank builds the same window. In
    # tree_reject mode logits_q is [B, W, K, V] (path 0 = spine).
    branch_tokens: torch.Tensor | None = None
    branch_counts: torch.Tensor | None = None
    branch_rows_cpu: list[list[int]] | None = None
    # Comb trees (#25): per-path mid-chain fork depth [B, W-1] (0 = legacy
    # position-0 beam). The verifier tests path w's candidate token at
    # position fdepth_w when the spine's first rejection lands exactly there.
    branch_fdepth: torch.Tensor | None = None


@dataclass
class VerifyResult:
    new_suffixes: list[list[int]]
    recovery_tokens: list[int]
    eagle_acts: torch.Tensor | None = None  # Is this a tensor?


class SpeculatorBase(ABC):
    def __init__(self, lookahead: int, device: torch.device):
        self.lookahead = lookahead
        self.device = device

    @abstractmethod
    def prefill(self, seqs: list[Sequence], verify_result: VerifyResult) -> SpeculateResult:
        pass

    @abstractmethod
    def speculate(self, seqs: list[Sequence], verify_result: VerifyResult) -> SpeculateResult:
        pass


class VerifierBase(ABC):
    def __init__(self, lookahead: int, device: torch.device):
        self.lookahead = lookahead
        self.device = device

    @abstractmethod
    def prefill(self, seqs: list[Sequence], eagle: bool = False) -> VerifyResult:
        pass

    @abstractmethod
    def verify(self, seqs: list[Sequence], speculate_result: SpeculateResult, eagle: bool = False) -> VerifyResult:
        pass
