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
from heapq import heapify, heappop, heappush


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
                             cost_by_total: Mapping[int, float], *,
                             minimum_widths: Sequence[int] | None = None) -> VerifyAllocation:
    """Maximize expected batch progress / measured verifier time over feasible profiled totals.

    Request order determines the width tuple. On equal rate choose fewer drafted
    slots, then favor larger widths for earlier requests. Each per-request vector
    can come from a separate, externally calibrated stratum. The allocator reads
    only those probabilities. Missing cost entries are never interpolated.
    Optional minimum widths consume the same capacity and contribute their
    expected accepted tokens before any additional slots are selected.

    Prefix survival probabilities are nonincreasing within each request. A heap
    merges the per-request marginals, finding the optimum at each profiled
    total in O(attainable profiled capacity × log(requests)) heap operations.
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
    minimums = [0] * len(rows) if minimum_widths is None else [
        _count(width, "minimum width") for width in minimum_widths
    ]
    if len(minimums) != len(rows) or any(width > len(row) for width, row in zip(minimums, rows, strict=True)):
        raise ValueError("minimum widths must fit the available prefix of every request")
    floor = sum(minimums)
    if floor > capacity:
        raise ValueError("minimum widths exceed the total slot capacity")
    limit = min(capacity, sum(map(len, rows)))
    feasible = sorted(total for total in times if floor <= total <= limit)
    if not feasible:
        raise ValueError("no measured verifier time for a slot total between the minimum and capacity")
    # The input floats have power-of-two denominators. Represent their prefix
    # products on one binary scale to compare gains and rates without rounding.
    prefixes = []
    shift = 0
    for row in rows:
        numerator, exponent = 1, 0
        values = []
        for probability in row[:feasible[-1]]:
            top, bottom = probability.as_integer_ratio()
            numerator *= top
            exponent += bottom.bit_length() - 1
            values.append((numerator, exponent))
        prefixes.append(values)
        shift = max(shift, exponent)
    scale = 1 << shift
    gains = [[numerator << (shift - exponent) for numerator, exponent in row] for row in prefixes]

    # Equal gains favor earlier requests. Advancing a slot only reveals its
    # successor, so all chosen candidates are prefixes.
    offers = [(-row[width], i, width) for i, (row, width) in enumerate(zip(gains, minimums, strict=True))
              if width < len(row)]
    heapify(offers)
    widths = list(minimums)
    by_request = [sum(row[:width]) for row, width in zip(gains, minimums, strict=True)]
    accepted = sum(by_request)
    mandatory = len(rows) * scale
    best_total, best_num, best_den, best_accepted = 0, -1, 1, 0
    taken = []
    for profiled_total in feasible:
        while floor + len(taken) < profiled_total:
            score, request, slot = heappop(offers)
            accepted -= score
            taken.append((request, -score))
            if slot + 1 < len(gains[request]):
                heappush(offers, (-gains[request][slot + 1], request, slot + 1))
        time_num, time_den = times[profiled_total].as_integer_ratio()
        rate_num = (mandatory + accepted) * time_den
        if rate_num * best_den > best_num * time_num:
            best_total, best_num, best_den, best_accepted = profiled_total, rate_num, time_num, accepted

    for request, gain in taken[:best_total - floor]:
        widths[request] += 1
        by_request[request] += gain
    progress = (mandatory + best_accepted) / scale
    return VerifyAllocation(
        tuple(widths), best_total, len(rows), tuple(gain / scale for gain in by_request), best_accepted / scale,
        progress, times[best_total], progress / times[best_total],
    )
