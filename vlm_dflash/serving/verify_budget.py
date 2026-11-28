"""CPU allocation of prefix-constrained draft slots in one fixed verifier batch.

The caller supplies conditional slot success probabilities and verifier times in
seconds measured at the same batch size and context bucket. Each request makes
one mandatory token of progress in the call. A proposed width w adds expected
progress sum_{j=1..w} prod_{k=1..j} p[k]. The budget counts only drafted slots.
The returned rate is a model-based estimate using the supplied profile.
"""
from __future__ import annotations

import math
import operator
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction


def _count(value, name):
    try:
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a nonnegative integer") from exc
    if isinstance(value, bool) or number < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return number


def _finite(value, name):
    if isinstance(value, (str, bytes, bool)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


@dataclass(frozen=True)
class PrefixCalibration:
    conditional_success: tuple[float, ...]
    survival: tuple[float, ...]
    at_risk: tuple[int, ...]
    successes: tuple[int, ...]
    max_offered_width: int


def estimate_prefix_survival(observations: Iterable[tuple[int, int]]) -> PrefixCalibration:
    """Fit one caller-defined calibration stratum from (offered width, accepted prefix) rounds.

    A slot enters the risk set only if offered and all earlier slots succeeded.
    An entirely accepted, shorter offer is right-censored for deeper slots.
    Return probabilities only through the last observed risk set. Pass actual
    eligible widths when an output cap or EOS truncates a verification record.
    Independently fit externally labeled visual-risk strata with this same function.
    """
    risk_ends, success_ends = Counter(), Counter()
    max_offered = 0
    for offered, accepted in observations:
        offered = _count(offered, "offered width")
        accepted = _count(accepted, "accepted prefix")
        if accepted > offered:
            raise ValueError("accepted prefix exceeds offered width")
        max_offered = max(max_offered, offered)
        risk_ends[min(offered, accepted + 1)] += 1
        success_ends[accepted] += 1
    risk = sum(risk_ends.values()) - risk_ends[0]
    success = sum(success_ends.values()) - success_ends[0]
    counts, accepted_counts, probabilities, survival = [], [], [], []
    prefix = 1.
    for slot in range(1, max(risk_ends, default=0) + 1):
        conditional = success / risk
        prefix *= conditional
        counts.append(risk)
        accepted_counts.append(success)
        probabilities.append(conditional)
        survival.append(prefix)
        risk -= risk_ends[slot]
        success -= success_ends[slot]
    return PrefixCalibration(tuple(probabilities), tuple(survival), tuple(counts), tuple(accepted_counts), max_offered)


@dataclass(frozen=True)
class VerifyAllocation:
    widths: tuple[int, ...]
    drafted_slots: int
    mandatory_anchor_tokens: int
    expected_accepted_by_request: tuple[float, ...]
    expected_accepted_tokens: float
    expected_progress: float
    profiled_time_s: float
    expected_tokens_per_second: float


def allocate_verifier_budget(conditional_success: Sequence[Sequence[float]], capacity: int,
                             cost_by_total: Mapping[int, float]) -> VerifyAllocation:
    """Maximize expected batch progress / measured verifier time over feasible profiled totals.

    Request order determines the width tuple. On equal rate choose fewer drafted
    slots, then favor larger widths for earlier requests. Each per-request vector
    can come from a separate, externally calibrated stratum. The allocator reads
    only those probabilities. Missing cost entries are never interpolated.

    The DP stores maximum expected accepted tokens per exact total. Its running
    time is O(requests × attainable profiled capacity × maximum request width).
    """
    capacity = _count(capacity, "capacity")
    rows = []
    for row in conditional_success:
        probabilities = tuple(_finite(p, "conditional success probability") for p in row)
        if any(p < 0 or p > 1 for p in probabilities):
            raise ValueError("conditional success probabilities must be in [0,1]")
        rows.append(probabilities)
    times = {}
    for total, seconds in cost_by_total.items():
        total = _count(total, "profile slot count")
        seconds = _finite(seconds, "profile time")
        if seconds <= 0:
            raise ValueError("profile time must be positive")
        times[total] = seconds
    limit = min(capacity, sum(map(len, rows)))
    feasible = sorted(total for total in times if total <= limit)
    if not feasible:
        raise ValueError("no measured verifier time for an attainable slot total within capacity")
    limit = feasible[-1]

    # Float inputs are binary rationals. A common power-of-two denominator makes
    # the inner DP integer-only and preserves ties regardless of summation order.
    gains = []
    scale = 1
    for row in rows:
        prefix = Fraction(1)
        values = [Fraction(0)]
        for p in row[:limit]:
            prefix *= Fraction(p)
            values.append(values[-1] + prefix)
            scale = max(scale, values[-1].denominator)
        gains.append(values)

    best = [0]
    choices = []
    for values in reversed(gains):
        units = [v.numerator * (scale // v.denominator) for v in values]
        max_width, suffix_capacity = len(units) - 1, len(best) - 1
        scores, widths = [], []
        for total in range(min(limit, max_width + suffix_capacity) + 1):
            width = min(total, max_width)
            score = units[width] + best[total - width]
            for w in range(width - 1, max(0, total - suffix_capacity) - 1, -1):
                candidate = units[w] + best[total - w]
                if candidate > score:
                    score, width = candidate, w
            scores.append(score)
            widths.append(width)
        best = scores
        choices.append(widths)

    baseline = len(rows) * scale
    slots = max(feasible, key=lambda total: Fraction(baseline + best[total], scale) / Fraction(times[total]))
    remaining = slots
    result = []
    for choices_at_request in reversed(choices):
        width = choices_at_request[remaining]
        result.append(width)
        remaining -= width
    expected = best[slots] / scale
    progress = (baseline + best[slots]) / scale
    return VerifyAllocation(tuple(result), slots, len(rows), tuple(float(v[w]) for v, w in zip(gains, result)),
                            expected, progress, times[slots], progress / times[slots])
