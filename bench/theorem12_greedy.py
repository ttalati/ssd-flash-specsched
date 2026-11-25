"""D10 greedy correctness checks for the paired Theorem 12 experiment."""

import math


def first_divergences(left, right):
    if len(left) != len(right) or any(len(a) != len(b) for a, b in zip(left, right)):
        raise ValueError("Cannot compare incomplete greedy outputs")
    witnesses = {}
    for index, (a, b) in enumerate(zip(left, right)):
        for position, (x, y) in enumerate(zip(a, b)):
            if x != y:
                witnesses[str(index)] = {"position": position, "tokens": [x, y]}
                break
    return witnesses


def attach_trace(engine, witnesses):
    """Capture targeted verifier logits only during an untimed replay."""
    by_sequence = {}
    records = {}
    prompt_index = 0
    add = engine.scheduler.add
    build_step = engine.create_inference_step

    def add_sequence(seq):
        nonlocal prompt_index
        key = str(prompt_index)
        if key in witnesses:
            by_sequence[seq.seq_id] = key
        prompt_index += 1
        add(seq)

    def trace(seqs, logits, suffixes, recovery):
        for row, (seq, suffix, bonus) in enumerate(zip(seqs, suffixes, recovery)):
            key = by_sequence.get(seq.seq_id)
            if key is None:
                continue
            witness = witnesses[key]
            # Logit row zero predicts the token immediately after the recovery
            # token already included at the start of this verification window.
            first_position = seq.num_completion_tokens - logits.shape[1] + 1
            offset = witness["position"] - first_position
            if 0 <= offset < len(suffix):
                token = suffix[offset + 1] if offset < len(suffix) - 1 else bonus
                scores = logits[row, offset]
                records[key] = {"chosen": token, "scores": scores[witness["tokens"]].tolist(),
                                "top_two": scores.topk(2).values.tolist(),
                                "live_batch": len(seqs), "verification_row": offset}

    def create_step(config):
        step = build_step(config)
        step.verifier.greedy_trace = trace
        return step

    engine.scheduler.add = add_sequence
    engine.create_inference_step = create_step
    return records


def verified_tie(witness, left, right):
    """Both engines chose a highest-scoring token; at least one tied exactly."""
    for arm, record in enumerate((left, right)):
        scores = record["scores"]
        top, second = record["top_two"]
        if (record["chosen"] != witness["tokens"][arm]
                or not all(map(math.isfinite, (*scores, top, second)))
                or scores[arm] != top or min(scores) < second):
            return False
    return any(record["scores"][0] == record["scores"][1] for record in (left, right))
