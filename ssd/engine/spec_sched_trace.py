"""Bounded draft traces for offline architecture experiments."""
from pathlib import Path

import torch


class SpecSchedTrace:
    def __init__(self, path: str, max_rounds: int = 64, logits_rounds: int = 4):
        self.path = Path(path)
        self.max_rounds = max_rounds
        self.logits_rounds = logits_rounds
        self.enabled = False
        self.rounds = []
        self.transport = []
        self.pending = {}

    def record(self, ids, logits, tokens, candidate_ids, gains, stop_probs, counts):
        if not self.enabled or len(self.rounds) >= self.max_rounds:
            return
        row = {
            "candidate_ids": candidate_ids.cpu(),
            "gains": gains.cpu(),
            "stop_probs": stop_probs.cpu(),
            "counts": counts.cpu(),
            "verified": [None] * len(ids),
        }
        if len(self.rounds) < self.logits_rounds:
            row["logits"] = logits.cpu()
            row["tokens"] = tokens.cpu()
        self.rounds.append(row)
        for index, seq_id in enumerate(ids.tolist()):
            self.pending[seq_id] = (row, index)

    def record_transport(self, request_keys, proposals, hits):
        if self.enabled and len(self.transport) < self.max_rounds:
            self.transport.append({
                "keys": request_keys.cpu(),
                "proposals": proposals.cpu(),
                "hits": hits.cpu(),
            })

    def feedback(self, keys):
        if not self.pending:
            return
        for seq_id, stop, recovery in keys.tolist():
            pending = self.pending.pop(seq_id, None)
            if pending is not None and stop >= 0:
                row, index = pending
                if stop < row["stop_probs"].shape[1]:
                    row["verified"][index] = (stop, recovery)

    def save(self):
        torch.save(self.rounds, self.path)
        torch.save(self.transport, self.path.with_name(f"transport-{self.path.name}"))
