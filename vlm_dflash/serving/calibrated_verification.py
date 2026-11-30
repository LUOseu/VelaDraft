"""Fit visual-aware verifier progress and choose a measured verification shape."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from types import MappingProxyType

from .proposal_tree import ProposalTreeConfig
from .verify_budget import (
    PrefixCalibration,
    VerifyAllocation,
    _count,
    _finite,
    allocate_verifier_budget,
    estimate_prefix_survival,
)


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _features(mass, margin):
    if mass is not None:
        mass = _finite(mass, "prior visual mass")
        if not 0.0 <= mass <= 1.0:
            raise ValueError("prior visual mass must be in [0,1]")
    if margin is not None:
        margin = _finite(margin, "first-slot margin")
        if margin < 0.0:
            raise ValueError("first-slot margin must be nonnegative")
    return mass, margin


def _feature_median(values):
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    low, high = ordered[(len(ordered) - 1) // 2], ordered[midpoint]
    # A nonnegative feature's midpoint stays finite even near the float limit.
    return low + (high - low) / 2


@dataclass(frozen=True)
class VerificationObservation:
    """One measured calibration round using the actual offered and accepted counts.

    Visual mass comes from a prior committed query. Missing probe or margin
    observations contribute to pooled calibration.
    """

    prior_visual_mass: float | None
    first_slot_margin: float | None
    offered_width: int
    accepted_prefix: int

    def __post_init__(self):
        mass, margin = _features(self.prior_visual_mass, self.first_slot_margin)
        offered = _count(self.offered_width, "offered width")
        accepted = _count(self.accepted_prefix, "accepted prefix")
        if accepted > offered:
            raise ValueError("accepted prefix exceeds offered width")
        object.__setattr__(self, "prior_visual_mass", mass)
        object.__setattr__(self, "first_slot_margin", margin)
        object.__setattr__(self, "offered_width", offered)
        object.__setattr__(self, "accepted_prefix", accepted)


@dataclass(frozen=True)
class VerificationRequest:
    """Current features and inclusive bounds on eligible drafted slots."""

    prior_visual_mass: float | None
    first_slot_margin: float | None
    min_width: int
    max_width: int

    def __post_init__(self):
        mass, margin = _features(self.prior_visual_mass, self.first_slot_margin)
        minimum = _count(self.min_width, "minimum width")
        maximum = _count(self.max_width, "maximum width")
        if minimum > maximum:
            raise ValueError("minimum width exceeds maximum width")
        object.__setattr__(self, "prior_visual_mass", mass)
        object.__setattr__(self, "first_slot_margin", margin)
        object.__setattr__(self, "min_width", minimum)
        object.__setattr__(self, "max_width", maximum)


class UnsupportedVerifierProfileError(ValueError):
    """No measured verifier duration is available for the requested setting."""


@dataclass(frozen=True)
class VerifierCostProfile:
    """Measured seconds by total drafted slots at one hardware, batch and context setting.

    Durations include the verifier's mandatory anchor tokens. The measurement
    ID identifies the source run, including its verifier implementation.
    """

    hardware: str
    batch_size: int
    context_bucket: str
    measurement_id: str
    cost_by_total: Mapping[int, float]

    def __post_init__(self):
        _identifier(self.hardware, "hardware")
        _identifier(self.context_bucket, "context bucket")
        _identifier(self.measurement_id, "measurement ID")
        batch = _count(self.batch_size, "profile batch size")
        costs = {
            _count(total, "profile slot count"): _finite(seconds, "profile time")
            for total, seconds in self.cost_by_total.items()
        }
        if not batch or not costs or any(value <= 0.0 for value in costs.values()):
            raise ValueError("the profile requires a positive batch size and positive measured times")
        object.__setattr__(self, "batch_size", batch)
        object.__setattr__(self, "cost_by_total", MappingProxyType(costs))

    def to_payload(self) -> dict:
        return {
            "format": "verifier-cost-profile-v1",
            "hardware": self.hardware,
            "batch_size": self.batch_size,
            "context_bucket": self.context_bucket,
            "measurement_id": self.measurement_id,
            "cost_by_total": [[total, seconds] for total, seconds in sorted(self.cost_by_total.items())],
        }

    @classmethod
    def from_payload(cls, payload: Mapping) -> VerifierCostProfile:
        if payload.get("format") != "verifier-cost-profile-v1":
            raise ValueError("unrecognized verifier cost profile format")
        entries = payload["cost_by_total"]
        costs = dict(entries)
        if len(costs) != len(entries):
            raise ValueError("duplicate drafted slot total in verifier cost profile")
        return cls(payload["hardware"], payload["batch_size"], payload["context_bucket"], payload["measurement_id"], costs)


@dataclass(frozen=True)
class VerificationCalibration:
    """Calibration fitted independently of the subsequent live batch."""

    calibration_id: str
    min_at_risk: int
    visual_mass_threshold: float | None
    margin_threshold: float | None
    pooled: PrefixCalibration
    strata: Mapping[tuple[bool, bool], PrefixCalibration]
    observations: tuple[VerificationObservation, ...] = field(repr=False)

    def to_payload(self) -> dict:
        """Serialize the input measurements and fitting settings for reproducible fitting."""
        return {
            "format": "visual-verification-calibration-v1",
            "calibration_id": self.calibration_id,
            "min_at_risk": self.min_at_risk,
            "observations": [asdict(row) for row in self.observations],
        }

    @classmethod
    def from_payload(cls, payload: Mapping) -> VerificationCalibration:
        if payload.get("format") != "visual-verification-calibration-v1":
            raise ValueError("unrecognized verification calibration format")
        return fit_verification_calibration(
            (VerificationObservation(**row) for row in payload["observations"]),
            calibration_id=payload["calibration_id"], min_at_risk=payload["min_at_risk"],
        )


def fit_verification_calibration(
    observations: Iterable[VerificationObservation], *, calibration_id: str, min_at_risk: int = 8
) -> VerificationCalibration:
    """Fit high/low visual mass and margin strata at their calibration medians.

    Complete rounds that offered a slot set the cutoffs. Values equal to a
    cutoff belong to its high group. Every observed risk set contributes to
    pooled calibration.
    """
    _identifier(calibration_id, "calibration ID")
    min_at_risk = _count(min_at_risk, "minimum risk set")
    if not min_at_risk:
        raise ValueError("minimum risk set must be positive")
    rows = tuple(observations)
    pooled = estimate_prefix_survival((row.offered_width, row.accepted_prefix) for row in rows)
    if not pooled.at_risk:
        raise ValueError("calibration requires at least one offered slot")
    complete = [row for row in rows if row.offered_width and row.prior_visual_mass is not None
                and row.first_slot_margin is not None]
    visual_cut = _feature_median(row.prior_visual_mass for row in complete) if complete else None
    margin_cut = _feature_median(row.first_slot_margin for row in complete) if complete else None
    by_stratum = defaultdict(list)
    for row in complete:
        key = (row.prior_visual_mass >= visual_cut, row.first_slot_margin >= margin_cut)
        by_stratum[key].append((row.offered_width, row.accepted_prefix))
    strata = MappingProxyType({key: estimate_prefix_survival(events) for key, events in by_stratum.items()})
    return VerificationCalibration(calibration_id, min_at_risk, visual_cut, margin_cut, pooled, strata, rows)


@dataclass(frozen=True)
class VerificationPrediction:
    """Per-slot evidence, truncated at the eligible width and last observed risk set.

    The stratum contains high-visual and high-margin flags, in that order.
    """

    stratum: tuple[bool, bool] | None
    conditional_success: tuple[float, ...]
    at_risk: tuple[int, ...]
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class VerificationSelection:
    allocation: VerifyAllocation
    predictions: tuple[VerificationPrediction, ...]
    calibration_id: str
    profile: VerifierCostProfile


def _predict(calibration: VerificationCalibration, request: VerificationRequest) -> VerificationPrediction:
    stratum = None
    if (request.prior_visual_mass is not None and request.first_slot_margin is not None
            and calibration.visual_mass_threshold is not None and calibration.margin_threshold is not None):
        stratum = (request.prior_visual_mass >= calibration.visual_mass_threshold,
                   request.first_slot_margin >= calibration.margin_threshold)
    table = calibration.strata.get(stratum)
    pooled = calibration.pooled
    probabilities, risk, evidence = [], [], []
    for slot, pooled_risk in enumerate(pooled.at_risk[:request.max_width]):
        if table is not None and slot < len(table.at_risk) and table.at_risk[slot] >= calibration.min_at_risk:
            probabilities.append(table.conditional_success[slot])
            risk.append(table.at_risk[slot])
            evidence.append("stratum")
        else:
            probabilities.append(pooled.conditional_success[slot])
            risk.append(pooled_risk)
            evidence.append("pooled")
    return VerificationPrediction(stratum, tuple(probabilities), tuple(risk), tuple(evidence))


def select_verification_widths(
    calibration: VerificationCalibration, requests: Sequence[VerificationRequest], *, capacity: int,
    hardware: str, context_bucket: str, profile: VerifierCostProfile | None = None,
) -> VerificationSelection:
    """Select widths in input order from measured totals at the exact batch setting."""
    if not requests:
        raise ValueError("provide at least one live request")
    capacity = _count(capacity, "capacity")
    _identifier(hardware, "hardware")
    _identifier(context_bucket, "context bucket")
    setting = (hardware, len(requests), context_bucket)
    if profile is None or (profile.hardware, profile.batch_size, profile.context_bucket) != setting:
        raise UnsupportedVerifierProfileError(f"a measured verifier profile is required for {setting!r}")

    predictions = tuple(_predict(calibration, request) for request in requests)
    rows = tuple(prediction.conditional_success for prediction in predictions)
    minimums = tuple(request.min_width for request in requests)
    if any(minimum > len(row) for minimum, row in zip(minimums, rows, strict=True)):
        raise ValueError("a minimum width exceeds the calibrated slot support")
    lower, upper = sum(minimums), min(capacity, sum(map(len, rows)))
    if lower > capacity:
        raise ValueError("minimum widths exceed batch capacity")
    if not any(lower <= total <= upper for total in profile.cost_by_total):
        raise UnsupportedVerifierProfileError(
            f"profile {profile.measurement_id!r} has no measured verifier time for a feasible slot total in [{lower}, {upper}]"
        )
    allocation = allocate_verifier_budget(rows, capacity, profile.cost_by_total, minimum_widths=minimums)
    return VerificationSelection(allocation, predictions, calibration.calibration_id, profile)


@dataclass(frozen=True)
class TreeVerificationProfile:
    """Measured target time and separate path survival for one exact tree shape.

    Record calibration events from this same depth, branch factor and node cap.
    The context bucket and measurement ID identify the hardware workload and
    verifier settings, including dtype, backend and any sequential fallback.
    """

    hardware: str
    batch_size: int
    context_bucket: str
    measurement_id: str
    tree: ProposalTreeConfig
    depth: int
    profiled_time_s: float
    calibration: VerificationCalibration

    def __post_init__(self):
        _identifier(self.hardware, "hardware")
        _identifier(self.context_bucket, "context bucket")
        _identifier(self.measurement_id, "measurement ID")
        batch = _count(self.batch_size, "tree profile batch size")
        depth = _count(self.depth, "tree depth")
        elapsed = _finite(self.profiled_time_s, "tree verifier time")
        if not batch or not depth or elapsed <= 0:
            raise ValueError("Tree profiles require positive batch size, depth and measured time.")
        if not isinstance(self.tree, ProposalTreeConfig) or self.tree.node_count(depth) <= depth + 1:
            raise ValueError("Tree profiles require a feasible spine and at least one branch at the measured depth.")
        if self.calibration.pooled.max_offered_width > depth:
            raise ValueError("Tree calibration cannot contain offers deeper than the measured tree shape.")
        object.__setattr__(self, "batch_size", batch)
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "profiled_time_s", elapsed)

    @property
    def drafted_slots(self) -> int:
        return self.tree.node_count(self.depth) - 1

    def to_payload(self) -> dict:
        return {
            "format": "tree-verification-profile-v1",
            "hardware": self.hardware,
            "batch_size": self.batch_size,
            "context_bucket": self.context_bucket,
            "measurement_id": self.measurement_id,
            "tree": asdict(self.tree),
            "depth": self.depth,
            "profiled_time_s": self.profiled_time_s,
            "calibration": self.calibration.to_payload(),
        }

    @classmethod
    def from_payload(cls, payload: Mapping) -> TreeVerificationProfile:
        if payload.get("format") != "tree-verification-profile-v1":
            raise ValueError("Unrecognized tree verifier profile format.")
        return cls(
            payload["hardware"], payload["batch_size"], payload["context_bucket"], payload["measurement_id"],
            ProposalTreeConfig(**payload["tree"]), payload["depth"], payload["profiled_time_s"],
            VerificationCalibration.from_payload(payload["calibration"]),
        )


@dataclass(frozen=True)
class VerificationModeSelection:
    """Chosen shape, projected progress and the compatible linear allocation."""

    linear: VerificationSelection
    expected_progress: float
    profiled_time_s: float
    tree: TreeVerificationProfile | None = None
    tree_prediction: VerificationPrediction | None = None

    @classmethod
    def from_linear(cls, linear: VerificationSelection) -> VerificationModeSelection:
        return cls(linear, linear.allocation.expected_progress, linear.allocation.profiled_time_s)

    @property
    def mode(self) -> str:
        return "tree" if self.tree is not None else "linear"

    @property
    def expected_tokens_per_second(self) -> float:
        return self.expected_progress / self.profiled_time_s


def select_verification_mode(
    calibration: VerificationCalibration,
    requests: Sequence[VerificationRequest],
    *,
    capacity: int,
    hardware: str,
    context_bucket: str,
    profile: VerifierCostProfile | None = None,
    tree_profiles: Sequence[TreeVerificationProfile] = (),
) -> VerificationModeSelection:
    """Compare a measured linear allocation with measured trees at batch one.

    Capacity counts physical drafted rows. Every tree candidate has its own
    calibration and measured cost. A higher or equal linear rate keeps the
    original allocation. Tied tree rates prefer fewer physical rows.
    """
    linear = select_verification_widths(
        calibration, requests, capacity=capacity, hardware=hardware, context_bucket=context_bucket, profile=profile,
    )
    chosen = VerificationModeSelection.from_linear(linear)
    if len(requests) != 1:
        return chosen
    request = requests[0]
    supported = (
        candidate for candidate in tree_profiles
        if (candidate.hardware, candidate.batch_size, candidate.context_bucket) == (hardware, 1, context_bucket)
        and request.min_width <= candidate.depth <= request.max_width and candidate.drafted_slots <= capacity
    )
    best_rate = Fraction(chosen.expected_progress) / Fraction(chosen.profiled_time_s)
    for candidate in sorted(supported, key=lambda item: (item.drafted_slots, item.depth, item.measurement_id)):
        tree_request = VerificationRequest(request.prior_visual_mass, request.first_slot_margin, 0, candidate.depth)
        prediction = _predict(candidate.calibration, tree_request)
        if not prediction.at_risk or prediction.at_risk[0] < candidate.calibration.min_at_risk:
            continue
        survival, progress = 1., 1.
        for probability in prediction.conditional_success:
            survival *= probability
            progress += survival
        if len(prediction.conditional_success) < candidate.depth and survival > 0.:
            continue  # A deeper slot with censored survival has no measured evidence.
        rate = Fraction(progress) / Fraction(candidate.profiled_time_s)
        if rate > best_rate:
            chosen = VerificationModeSelection(linear, progress, candidate.profiled_time_s, candidate, prediction)
            best_rate = rate
    return chosen
