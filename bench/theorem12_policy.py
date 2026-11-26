"""Calibration and bounded integer fan-out for Theorem 12."""

import math


def fit(calibration: list[dict], k: int) -> dict:
    """Fit stationary acceptance and the paper's unit-intercept miss curve.

    Each uniform-fan-out probe contributes request-level observations from
    primary speculations and the following cache lookups for those requests.
    """
    accepted = sum(probe["primary_accepted"] for probe in calibration)
    trials = sum(probe["primary_trials"] for probe in calibration)
    if not 0 < accepted < trials:
        raise ValueError("Calibration needs both accepted and rejected primary draft tokens")

    xy = xx = 0.0
    widths = set()
    for probe in calibration:
        width = probe["width"]
        hits, lookups = probe["next_hits"], probe["next_lookups"]
        if width < 2 or not 0 <= hits <= lookups or lookups == 0:
            raise ValueError(f"Invalid calibration probe: {probe}")
        if width in widths:
            raise ValueError(f"Duplicate calibration width {width}")
        widths.add(width)
        # Jeffreys smoothing keeps zero-observation tails finite.
        miss_rate = (lookups - hits + 0.5) / (lookups + 1)
        x = math.log(width)
        xy -= lookups * x * math.log(miss_rate)
        xx += lookups * x * x
    if len(widths) < 2:
        raise ValueError("Calibration needs at least two uniform fan-outs")
    return {"acceptance": accepted / trials, "exponent": xy / xx, "probe_k": k}


def fan_out(k: int, budget: int, cap: int | None, acceptance: float, exponent: float) -> list[int]:
    """Minimize the theorem's modeled misses at fixed integer row count."""
    cap = budget if cap is None else cap
    if k < 0 or cap < 1 or not k + 1 <= budget <= cap * (k + 1):
        raise ValueError("The budget must allow 1..cap rows at each outcome")
    if not 0 < acceptance < 1 or not math.isfinite(exponent) or exponent <= 0:
        raise ValueError("Expected an interior acceptance rate and a positive exponent")
    # The final outcome includes every verification that accepts all K tokens.
    weights = [(1 - acceptance) * acceptance**j for j in range(k)] + [acceptance**k]
    rows = [1] * (k + 1)
    # Marginal decreases in the separable miss objective diminish as rows are
    # added. Choosing the largest available decrease gives the integer optimum.
    # Iteration order breaks ties in favor of the shallower outcome.
    for _ in range(budget - len(rows)):
        j = max(
            (i for i, count in enumerate(rows) if count < cap),
            key=lambda i: weights[i] * rows[i] ** -exponent
            * -math.expm1(-exponent * math.log1p(1 / rows[i])),
        )
        rows[j] += 1
    return rows
