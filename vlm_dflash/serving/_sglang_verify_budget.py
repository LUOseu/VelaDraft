"""Compact eager FlashInfer verification for native SGLang DFlash."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from itertools import accumulate, product
import json
from math import isfinite
from operator import mul
from pathlib import Path

import torch

from ..utils import sha256_file
from ._sglang_compact_verify_graph import (
    CompactGraphConfig, CompactTargetGraphs, eager_compact_triton, validate_compact_triton,
)
from .calibrated_verification import (
    UnsupportedVerifierProfileError,
    VerificationCalibration,
    VerificationRequest,
    VerifierCostProfile,
    _predict,
    select_verification_widths,
)

VERIFY_WIDTH_ENV = "VELA_SGLANG_VERIFY_WIDTH_BY_VISUAL"
VERIFY_CALIBRATION_ENV = "VELA_SGLANG_VERIFY_CALIBRATED_POLICY"
VERIFY_ROOFLINE_ENV = "VELA_SGLANG_VERIFY_ROOFLINE_RIDGE_ROWS"
VERIFY_ROOFLINE_AR_ENV = "VELA_SGLANG_VERIFY_ROOFLINE_AR_FALLBACK"
VERIFY_ROOFLINE_ENTROPY_ENV = "VELA_SGLANG_VERIFY_ROOFLINE_VISUAL_ENTROPY"
VERIFY_ROOFLINE_MIXED_EMA_ENV = "VELA_SGLANG_VERIFY_ROOFLINE_MIXED_EMA"
VERIFY_ROOFLINE_2D_ENV = "VELA_SGLANG_VERIFY_ROOFLINE_2D"
VERIFY_ROOFLINE_2D_CONFIG_ENV = "VELA_SGLANG_VERIFY_ROOFLINE_2D_CONFIG"
REPLAY_POLICY_FORMAT = "sglang-native-width-policy-v3"
REPLAY_GRAPH_POLICY_FORMAT = "sglang-native-width-policy-v4"

_SHORT_DRAFTS = 3
_LONG_DRAFTS = 5
_PROBE_AFTER_ROUNDS = 8


def replay_context_bucket(lengths, granularity):
    bounds = sorted(((length + granularity - 1) // granularity) * granularity for length in lengths)
    return "prefix-le-" + "+".join(map(str, bounds))


def _compact_count(value, count):
    return None if value is None else value.new_full((), count)


@dataclass(frozen=True)
class VerificationWidths:
    visual_threshold: int
    shorter: int
    longer: int

    @classmethod
    def parse(cls, value):
        if value is None:
            return None
        try:
            fields = tuple(map(int, value.split(":")))
            if len(fields) != 3 or min(fields) < 0:
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{VERIFY_WIDTH_ENV} expects visual-threshold:short-drafts:long-drafts as nonnegative integers.") from error
        return cls(*fields)

    def widths(self, visual_lengths, block_size):
        if max(self.shorter, self.longer) >= block_size:
            raise ValueError("The draft width must fit in the configured block after its anchor.")
        return tuple(1 + (self.longer if n >= self.visual_threshold else self.shorter) for n in visual_lengths)


@dataclass(frozen=True)
class ContextRooflineCost:
    """Cost inputs for homogeneous verify widths measured in bytes and ms.

    The defaults are conservative A6000/Qwen3-VL-8B estimates. BF16 model
    weights imply roughly one FLOP per serialized weight byte per target row.
    The draft currently runs its complete proposal block before target packing.
    """

    hbm_bandwidth_gbps: float = 640.
    effective_tflops: float = 47.
    model_weight_bytes: float = 16_000_000_000
    kv_bytes_per_token: float = 147_456
    draft_ms: float = 3.5
    draft_ms_per_request: float = .14
    probe_interval: int = 8
    alpha: float = .25
    prior_survival: tuple[float, ...] = (.65, .45, .30, .20, .12, .08, .05)
    # Compare compact and native verification at equal expected progress.
    # Sub-microsecond modeled differences cannot resolve these graph costs.
    compact_min_saving_ms: float = .05

    def __post_init__(self):
        positive = (self.hbm_bandwidth_gbps, self.effective_tflops, self.model_weight_bytes, self.kv_bytes_per_token)
        nonnegative = (self.draft_ms, self.draft_ms_per_request, self.compact_min_saving_ms)
        numbers = (*positive, *nonnegative, self.alpha)
        if (any(type(x) not in (int, float) or not isfinite(x) for x in numbers)
                or min(positive) <= 0 or min(nonnegative) < 0 or not 0 < self.alpha <= 1
                or type(self.probe_interval) is not int or self.probe_interval < 1):
            raise ValueError("Context Roofline costs require finite rates, a valid EMA and positive probe interval.")
        prior = tuple(self.prior_survival)
        if (not prior
                or any(type(p) not in (int, float) or not 0 <= p <= 1 for p in prior)
                or any(left < right for left, right in zip(prior, prior[1:]))):
            raise ValueError("The acceptance survival prior must be a monotonic sequence of probabilities.")
        object.__setattr__(self, "prior_survival", prior)

    def prior(self, offers):
        return (self.prior_survival + (0.,) * max(0, offers - len(self.prior_survival)))[:offers]

    def step_ms(self, batch, width, total_kv_tokens):
        traffic = self.model_weight_bytes + self.kv_bytes_per_token * (total_kv_tokens + batch * width)
        bandwidth_ms = traffic / (self.hbm_bandwidth_gbps * 1e6)
        compute_ms = self.model_weight_bytes * batch * width / (self.effective_tflops * 1e9)
        draft_ms = (self.draft_ms + (batch - 1) * self.draft_ms_per_request) if width > 1 else 0.
        return max(bandwidth_ms, compute_ms) + draft_ms


@dataclass(frozen=True)
class RooflineVerification:
    ridge_rows: int | None
    visual_entropy: bool = False
    ar_fallback: bool = False
    mixed_ema: bool = False
    cost: ContextRooflineCost | None = None

    @classmethod
    def parse(cls, value, *, visual_entropy=False, ar_fallback=False, mixed_ema=False):
        try:
            ridge = int(value)
            if ridge < 1:
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{VERIFY_ROOFLINE_ENV} requires a positive measured verifier row count.") from error
        return cls(ridge, visual_entropy, ar_fallback, mixed_ema)

    def compact_widths(self, batch, block):
        if batch * block <= self.ridge_rows:
            return ()
        # Widths include the anchor. If the ridge is below both feasible
        # shapes, the smaller bucket still reduces work relative to full width.
        preferences = (4, 3) if batch * 4 <= self.ridge_rows else (3, 4)
        return tuple(width for width in preferences if width < block)


@dataclass
class OnlineAcceptance:
    ema: float | None = None
    idle_rounds: int = 0
    survival: tuple[float, ...] | None = None
    rounds_since_full: int = 0
    rounds_since_observation: tuple[int, ...] | None = None

    def observe(self, *, offered, accepted):
        if offered == 0:
            self.idle_rounds += 1
            return
        # Score the shared short prefix so cutting a wide offer to K=3
        # does not artificially improve its acceptance estimate.
        compared = min(offered, _SHORT_DRAFTS)
        sample = min(accepted, compared) / compared
        self.ema = sample if self.ema is None else 0.75 * self.ema + 0.25 * sample
        self.idle_rounds = 0

    def survival_estimate(self, prior, *, stale_after=None):
        values = prior if self.survival is None else self.survival
        if stale_after is not None and self.rounds_since_full >= stale_after:
            ages = self.rounds_since_observation or (self.rounds_since_full,) * len(prior)
            values = (max(value, initial) if age >= stale_after else value
                      for value, initial, age in zip(values, prior, ages, strict=True))
        # Narrow probes censor later slots, so their independently updated
        # estimates can cross. The survival curve used for decisions cannot.
        return tuple(accumulate(values, min))

    def observe_survival(self, *, offered, accepted, prior, alpha):
        if not 0 <= accepted <= offered <= len(prior):
            raise ValueError("Acceptance must fall within the offered draft prefix.")
        values = prior if self.survival is None else self.survival
        self.survival = tuple(
            value + alpha * (int(accepted >= slot) - value) if slot <= offered else value
            for slot, value in enumerate(values, 1)
        )
        if offered == len(prior):
            self.rounds_since_full = 0
            self.rounds_since_observation = None
        else:
            # A narrow probe refreshes precisely its offered slots. Leave
            # deeper slots stale and keep fresh slots out of immediate probes.
            if offered or self.rounds_since_observation is not None:
                ages = self.rounds_since_observation or (self.rounds_since_full,) * len(prior)
                self.rounds_since_observation = tuple(
                    0 if slot <= offered else age + 1 for slot, age in enumerate(ages, 1)
                )
            self.rounds_since_full += 1


@dataclass(frozen=True)
class NativeCalibratedWidths:
    block_size: int
    context_bucket_tokens: int
    calibration: VerificationCalibration
    profiles: dict
    runtime_identity: dict
    graph_config: CompactGraphConfig | None = None
    graph_profiles: dict | None = None
    capture_profiles: dict | None = None
    capture_horizon: int = 1

    @classmethod
    def from_payload(cls, payload):
        version = payload.get("format")
        if version not in ("sglang-native-width-policy-v1", "sglang-native-width-policy-v2",
                           REPLAY_POLICY_FORMAT, REPLAY_GRAPH_POLICY_FORMAT):
            raise ValueError("Unrecognized native width policy format.")
        block = payload["block_size"]
        bucket = payload["context_bucket_tokens"]
        if type(block) is not int or block < 2 or type(bucket) is not int or bucket < 1:
            raise ValueError("The native policy requires a block and a positive context bucket.")
        def read_profiles(field):
            result = {}
            for entry in payload[field]:
                profile = VerifierCostProfile.from_payload(entry)
                key = (profile.hardware, profile.batch_size, profile.context_bucket)
                if key in result or max(profile.cost_by_total) > profile.batch_size * (block - 1):
                    raise ValueError("Duplicate native profile or measured total larger than its draft block.")
                result[key] = profile
            return result

        profiles = read_profiles("profiles")
        if not profiles:
            raise ValueError("The native policy requires measured verifier cost profiles.")
        identity = payload["runtime_identity"]
        fields = {"target_config_sha256", "draft_config_sha256", "draft_checkpoint_sha256",
                  "dtype", "page_size", "visual_route", "visual_route_backend"}
        graph_aware = version in ("sglang-native-width-policy-v2", REPLAY_GRAPH_POLICY_FORMAT)
        replay = version in (REPLAY_POLICY_FORMAT, REPLAY_GRAPH_POLICY_FORMAT)
        if graph_aware:
            fields.update(("attention_backend", "graph_batches"))
        if replay:
            fields.update(("attention_backend", "verifier_execution"))
        if set(identity) - {"enable_deterministic_inference"} != fields:
            raise ValueError("Missing native verifier calibration runtime identity.")
        if type(identity.get("enable_deterministic_inference", False)) is not bool:
            raise ValueError("Native verifier calibration deterministic mode must be a boolean.")
        if replay:
            if (identity["verifier_execution"] != "decode_replay" or identity["attention_backend"] != "triton"
                    or not identity.get("enable_deterministic_inference", False)):
                raise ValueError("Replay policy requires deterministic Triton decode_replay execution.")
            for profile in profiles.values():
                name = profile.context_bucket
                try:
                    bounds = [int(value) for value in name.removeprefix("prefix-le-").split("+")]
                except ValueError as error:
                    raise ValueError("Invalid replay prefix bucket.") from error
                if (len(bounds) != profile.batch_size or any(x <= 0 or x % bucket for x in bounds)
                        or name != replay_context_bucket(bounds, bucket)
                        or profile.batch_size * (block - 1) not in profile.cost_by_total):
                    raise ValueError("A replay profile must cover the full width and all request prefix buckets.")
        calibration = VerificationCalibration.from_payload(payload["calibration"])
        if not graph_aware:
            return cls(block, bucket, calibration, profiles, identity)
        sizes = identity["graph_batches"]
        if (identity["attention_backend"] != "triton" or not isinstance(sizes, list) or not sizes
                or any(type(n) is not int or n < 1 for n in sizes) or sorted(set(sizes)) != sizes
                or type(identity["page_size"]) is not int or identity["page_size"] < 1):
            raise ValueError("A graph-aware native policy requires Triton and unique positive graph batch sizes.")
        graph_config = CompactGraphConfig(tuple(sizes))
        graph = read_profiles("graph_profiles")
        capture = read_profiles("capture_profiles")
        horizon = payload["capture_horizon"]
        if type(horizon) is not int or horizon < 1 or not graph:
            raise ValueError("A graph-aware policy requires steady measurements and a positive capture horizon.")
        for table in (graph, capture):
            for key, profile in table.items():
                n = profile.batch_size
                reference = profiles.get(key)
                if (reference is None or n * (block - 1) not in reference.cost_by_total
                        or not set(profile.cost_by_total) <= reference.cost_by_total.keys()
                        or any(graph_config.key_for_rows(n, n + total, block, identity["page_size"], exact_rows=replay) is None
                               for total in profile.cost_by_total)):
                    raise ValueError("A graph cost needs a matching eager profile and a compact graph shape.")
        return cls(block, bucket, calibration, profiles, identity, graph_config, graph, capture, horizon)

    @property
    def uses_decode_replay(self):
        return self.runtime_identity.get("verifier_execution") == "decode_replay"

    def validate_runtime(self, server_args, target_dtype, route, route_backend, *, decode_replay=False):
        if self.uses_decode_replay != decode_replay:
            raise ValueError("Verifier execution mode differs from the native width policy.")
        target = Path(server_args.model_path)
        draft = Path(server_args.speculative_draft_model_path)
        runtime = {
            "target_config_sha256": sha256_file(target / "config.json"),
            "draft_config_sha256": sha256_file(draft / "config.json"),
            "draft_checkpoint_sha256": sha256_file(draft / "model.safetensors"),
            "dtype": str(target_dtype).removeprefix("torch."),
            "page_size": server_args.page_size,
            "visual_route": route,
            "visual_route_backend": route_backend,
            "enable_deterministic_inference": getattr(server_args, "enable_deterministic_inference", False),
        }
        if decode_replay:
            runtime["attention_backend"] = server_args.attention_backend
            runtime["verifier_execution"] = "decode_replay"
        mismatch = [key for key in runtime if self.runtime_identity.get(key, False) != runtime[key]]
        if mismatch:
            raise ValueError("Native verification policy configuration differs at: " + ", ".join(mismatch))

    def profile_for(self, hardware, lengths):
        sizes = lengths if self.uses_decode_replay else (max(lengths),)
        return self.profiles.get((hardware, len(lengths), replay_context_bucket(sizes, self.context_bucket_tokens)))

    def dispatch_profile(self, eager, graphs=None, pool=None, *, remaining_tokens=None):
        """Use the measured costs available for the current graph cache.

        Passing no cache gives the optimistic hot profile for the full-width shortcut.
        """
        key = (eager.hardware, eager.batch_size, eager.context_bucket)
        hot = (self.graph_profiles or {}).get(key)
        if hot is None:
            return eager, set()
        n = eager.batch_size
        page_size = self.runtime_identity["page_size"]

        def shape(total):
            return self.graph_config.key_for_rows(n, n + total, self.block_size, page_size,
                                                  exact_rows=self.uses_decode_replay)

        cold = (self.capture_profiles or {}).get(key)
        measured_captures = {}
        if cold is not None:
            for total, cost in cold.cost_by_total.items():
                graph_key = shape(total)
                measured_captures[graph_key] = max(cost, measured_captures.get(graph_key, 0.))
        costs = dict(eager.cost_by_total)
        graph_totals = set()
        remaining = None
        if self.uses_decode_replay and remaining_tokens is not None:
            if len(remaining_tokens) != n:
                raise ValueError("Supply one remaining output budget per live request.")
            remaining = min((v for v in remaining_tokens if v is not None), default=None)
        for total, hot_cost in hot.cost_by_total.items():
            graph_key = shape(total)
            state = "warm" if graphs is None else graphs.availability(pool, graph_key)
            if state == "cold" and graph_key in measured_captures:
                setup = max(0., measured_captures[graph_key] - hot_cost)
                horizon = self.capture_horizon
                if remaining is not None:
                    largest_offer = min(total, self.block_size - 1)
                    progress = self._fastest_progress_by_offer[largest_offer]
                    horizon = min(horizon, max(1, int(remaining / progress)))
                cost = hot_cost + setup / horizon
            elif state == "warm":
                cost = hot_cost
            else:
                continue
            if cost < costs[total]:
                costs[total] = cost
                graph_totals.add(total)
        return (replace(eager, cost_by_total=costs), graph_totals) if graph_totals else (eager, graph_totals)

    def _feature_representatives(self):
        pooled = ((None, None),)
        if not self.calibration.strata:
            return pooled
        visual = self.calibration.visual_mass_threshold
        margin = self.calibration.margin_threshold
        return (*product((0., visual) if visual else (0.,), (0., margin) if margin else (0.,)), *pooled)

    @cached_property
    def _fastest_progress_by_offer(self):
        # Estimate reuse within the current cohort. The earliest finishing
        # request can have the largest feasible offer and fastest stratum.
        largest_offer = self.block_size - 1
        survival = [
            tuple(accumulate(_predict(self.calibration, VerificationRequest(a, b, 0, largest_offer)).conditional_success, mul))
            for a, b in self._feature_representatives()
        ]
        return tuple(1. + max(sum(row[:offer]) for row in survival) for offer in range(self.block_size))

    def widths_from_features(self, profile, features):
        requests = [VerificationRequest(mass, margin, 0, self.block_size - 1) for mass, margin in features]
        selection = select_verification_widths(
            self.calibration, requests, capacity=len(requests) * (self.block_size - 1),
            hardware=profile.hardware, context_bucket=profile.context_bucket, profile=profile,
        )
        return tuple(width + 1 for width in selection.allocation.widths)

    def full_width_dominates(self, profile):
        width = self.block_size - 1
        full = profile.batch_size * width
        costs = profile.cost_by_total
        return (len(self.calibration.pooled.at_risk) >= width and full in costs
                and all(costs[full] < seconds for slots, seconds in costs.items() if slots < full))

    def feature_invariant_widths(self, profile):
        """Return a width tuple only when every possible feature stratum selects it."""
        if self.full_width_dominates(profile):
            return (self.block_size,) * profile.batch_size
        pooled = (None, None)
        if self.calibration.strata and profile.batch_size > 2:
            return None
        try:
            widths = self.widths_from_features(profile, [pooled] * profile.batch_size)
            if not self.calibration.strata:
                return widths
            # Missing either runtime feature uses the same pooled prediction.
            if all(self.widths_from_features(profile, features) == widths
                   for features in product(self._feature_representatives(), repeat=profile.batch_size)):
                return widths
        except UnsupportedVerifierProfileError:
            pass
        return None

    def full_width_feature_invariant(self, profile):
        return self.feature_invariant_widths(profile) == (self.block_size,) * profile.batch_size


def verification_policy(widths, policy_path, roofline_ridge=None, *, visual_entropy=False,
                        ar_fallback=False, mixed_ema=False, roofline_2d=False, roofline_2d_config=None):
    if sum(value is not None for value in (widths, policy_path, roofline_ridge)) + int(roofline_2d) > 1:
        raise ValueError("Select one native verification-width policy.")
    if roofline_2d_config is not None and not roofline_2d:
        raise ValueError(f"{VERIFY_ROOFLINE_2D_CONFIG_ENV} requires {VERIFY_ROOFLINE_2D_ENV}.")
    if roofline_2d:
        if visual_entropy or mixed_ema:
            raise ValueError("2D Roofline uses a separate survival estimator and uniform verification widths.")
        if roofline_2d_config is None:
            cost = ContextRooflineCost()
        else:
            try:
                cost = ContextRooflineCost(**json.loads(Path(roofline_2d_config).read_text()))
            except (OSError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid {VERIFY_ROOFLINE_2D_CONFIG_ENV} calibration: {error}") from error
        return RooflineVerification(None, ar_fallback=True, cost=cost)
    if visual_entropy and roofline_ridge is None:
        raise ValueError("Visual entropy requires a Roofline verification row budget.")
    if ar_fallback and roofline_ridge is None:
        raise ValueError("Exact AR fallback requires a Roofline verification row budget.")
    if mixed_ema and roofline_ridge is None:
        raise ValueError("Mixed acceptance EMA requires a Roofline verification row budget.")
    if roofline_ridge is not None:
        return RooflineVerification.parse(
            roofline_ridge, visual_entropy=visual_entropy, ar_fallback=ar_fallback, mixed_ema=mixed_ema,
        )
    if policy_path is not None:
        return NativeCalibratedWidths.from_payload(json.loads(Path(policy_path).read_text()))
    return VerificationWidths.parse(widths)


@dataclass(frozen=True)
class PackedRows:
    widths: tuple[int, ...]
    block: int
    rows: torch.Tensor
    start: torch.Tensor

    @classmethod
    def make(cls, widths, block, device):
        widths = tuple(widths)
        if not widths or min(widths) < 1 or max(widths) > block:
            raise ValueError("Every verification request needs at least one anchor and at most its block.")
        rows = [row * block + col for row, width in enumerate(widths) for col in range(width)]
        width_tensor = torch.tensor(widths, dtype=torch.long, device=device)
        return cls(widths, block, torch.tensor(rows, dtype=torch.long, device=device), width_tensor.cumsum(0) - width_tensor)

    def restore(self, values):
        if values.size(0) != self.rows.numel():
            raise ValueError("Compact target output has the wrong number of verification rows.")
        target = values.new_zeros((len(self.widths) * self.block, *values.shape[1:]))
        return target.index_copy_(0, self.rows, values)

    def committed_rows(self, lengths):
        return self.start + lengths.long() - 1


def accept_verified_prefix(candidates, target_top1, layout):
    dense = layout.restore(target_top1).view_as(candidates)
    offered = torch.arange(layout.block - 1, device=candidates.device) < candidates.new_tensor(layout.widths)[:, None] - 1
    follows = (dense[:, :-1] == candidates[:, 1:]) & offered
    accepted = follows.long().cumprod(1).sum(1)
    bonus = target_top1.index_select(0, layout.committed_rows(accepted + 1))
    return accepted, bonus


def compact_forward_batch(batch, runner, layout):
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

    indices = layout.rows
    tokens, positions = batch.input_ids[indices], batch.positions[indices]
    ragged = RaggedVerifyLayout.from_verify_lens(
        verify_lens_cpu=layout.widths, device=tokens.device, grid=(tokens.numel(),),
    )
    spec = replace(batch.spec_info, draft_token=tokens, positions=positions,
                   ragged_verify_layout=ragged, kv_loc_cols=indices)
    compact = replace(
        batch, input_ids=tokens, positions=positions, spec_info=spec,
        mrope_positions=batch.mrope_positions.index_select(-1, indices),
        forward_metadata_ready=False, can_run_decode_cuda_graph=False,
        num_token_non_padded=_compact_count(batch.num_token_non_padded, tokens.numel()),
        global_num_token_non_padded=_compact_count(batch.global_num_token_non_padded, tokens.numel()),
        global_num_token_non_padded_cpu=tokens.numel(),
    )
    batch.kv_loc_plan.bind(compact, runner.kv_index_translator, cols=indices)
    return compact


class NativeVerifyBudget:
    def __init__(self, policy, graph_config=None, *, decode_replay=False):
        self.policy = policy
        self.decode_replay = decode_replay
        self.capture_features = isinstance(policy, NativeCalibratedWidths)
        self.roofline = isinstance(policy, RooflineVerification)
        self.roofline_2d = self.roofline and policy.cost is not None
        self.visual_entropy = self.roofline and policy.visual_entropy
        self.mixed_ema = self.roofline and policy.mixed_ema
        self.adaptive_acceptance = self.mixed_ema or self.roofline_2d
        self.native_ar_fallback = self.roofline and (policy.ar_fallback or policy.mixed_ema)
        if self.capture_features and policy.uses_decode_replay != decode_replay:
            raise ValueError("Compact verifier execution differs from the native width policy.")
        if self.capture_features and graph_config is not None and policy.graph_config != graph_config:
            raise ValueError("The native policy and configured compact graph batch sizes differ.")
        self.featureless_profiles = ({key: policy.feature_invariant_widths(profile) for key, profile in policy.profiles.items()}
                                     if self.capture_features and graph_config is None else {})
        self.hardware = None
        self.calibrated_batches = self.unprofiled_batches = self.featureless_full_batches = 0
        self.featureless_compact_batches = 0
        self.profile_histogram = Counter()
        self.graph_budget_modes = Counter()
        self.roofline_decisions = Counter()
        self.probe_widths_by_batch = Counter()
        self.exact_ar_execution = Counter()
        self.exact_ar_rows_by_batch = Counter()
        self.mixed_ema_stats = Counter(skipped_requests=0, forwarded_requests=0, probes=0, mixed_batches=0)
        self.mixed_ema_cohorts = Counter()
        self._graph_invariant_widths = {}
        self.clear()
        self.compacted_batches = self.mixed_batches = self.fallback_batches = 0
        self.target_rows = self.rectangular_rows = 0
        self.width_histogram = Counter()
        self.graphs = None if graph_config is None else CompactTargetGraphs(
            graph_config, exact_rows=self.roofline,
            allow_full_width=self.roofline and not self.roofline_2d,
            fixed_widths=(2, 4) if self.roofline_2d else None,
        )

    def validate_attention(self, backend):
        if self.decode_replay:
            if (type(backend).__name__ != "TritonAttnBackend" or not backend.enable_deterministic
                    or (backend.sliding_window_size or 0) > 0):
                raise ValueError("Compact decode replay requires direct deterministic Triton without windows.")
            return
        requires_triton = self.graphs is not None or getattr(self.policy, "graph_config", None) is not None
        if type(backend).__name__ == "FlashInferAttnBackend" and not requires_triton:
            return
        if isinstance(self.policy, (VerificationWidths, RooflineVerification)) or requires_triton:
            validate_compact_triton(backend)
            return
        raise ValueError("The calibrated verification policy requires direct eager FlashInfer attention.")

    def clear(self):
        self.layout = self.logits = None
        self.last_widths = None
        self.profile = None
        self.graph_totals = set()
        self.fixed_widths = None
        self.active_features = False
        self.first_slot_margins = None
        self.planned_widths = None

    def verify_block_size(self, block):
        if isinstance(self.policy, NativeCalibratedWidths):
            if self.policy.block_size != block:
                raise ValueError("The calibrated width policy has a different draft block size.")
        elif isinstance(self.policy, VerificationWidths):
            self.policy.widths((), block)

    def validate_runtime(self, server_args, target_dtype, route, route_backend):
        if isinstance(self.policy, NativeCalibratedWidths):
            self.policy.validate_runtime(server_args, target_dtype, route, route_backend, decode_replay=self.decode_replay)

    def begin_proposal(self, lengths, pool=None, *, remaining_tokens=None):
        if not self.capture_features:
            return False
        if isinstance(self.policy, NativeCalibratedWidths):
            self.profile = self.policy.profile_for(self.hardware, lengths)
            self.fixed_widths = None
            if self.profile is not None:
                key = (self.profile.hardware, self.profile.batch_size, self.profile.context_bucket)
                if self.graphs is None:
                    self.fixed_widths = self.featureless_profiles.get(key)
                else:
                    if pool is None:
                        raise ValueError("Graph-aware width selection requires the live target KV pool.")
                    self.profile, self.graph_totals = self.policy.dispatch_profile(
                        self.profile, self.graphs, pool, remaining_tokens=remaining_tokens,
                    )
                    # A width decision proved under hot pricing may change when
                    # a graph is absent, capturing, or evicted.
                    dispatch_key = (*key, tuple(sorted(self.profile.cost_by_total.items())))
                    if dispatch_key not in self._graph_invariant_widths:
                        self._graph_invariant_widths[dispatch_key] = self.policy.feature_invariant_widths(self.profile)
                    self.fixed_widths = self._graph_invariant_widths[dispatch_key]
            self.active_features = self.profile is not None and self.fixed_widths is None
        else:
            self.active_features = True
        return self.active_features

    def features(self, router):
        if self.first_slot_margins is None or router.batch_visual_mass is None:
            return None
        return torch.stack((router.batch_visual_mass, self.first_slot_margins), dim=1).tolist()

    def _roofline_graph_available(self, pool, batch, rows, block):
        if self.graphs is None:
            return True
        if pool is None:
            return False
        key = self.graphs.key_for_rows(batch, rows, block, pool.page_size)
        return self.graphs.availability(pool, key) is not None

    def use_exact_ar(self, batch, block):
        if self.adaptive_acceptance:
            return block > 1 and self.planned_widths == (1,) * batch
        # The shortest Roofline verification bucket has three rows per request
        # including the anchor, or the whole block for a smaller configured draft.
        return self.roofline and self.policy.ar_fallback and min(3, block) * batch > self.policy.ridge_rows

    def _mixed_graph_state(self, pool, batch, rows, block):
        if self.graphs is None:
            return None
        key = self.graphs.key_for_rows(batch, rows, block, pool.page_size)
        return self.graphs.availability(pool, key)

    def plan_mixed_batch(self, worker, requests, *, pool=None):
        if self.roofline_2d:
            self._plan_context_batch(worker, requests, pool)
            return
        batch, block = len(requests), worker.block_size
        ridge = self.policy.ridge_rows
        if batch * block <= ridge or block == 1:
            self.planned_widths = (block,) * batch
            return
        short, long = min(_SHORT_DRAFTS, block - 1), min(_LONG_DRAFTS, block - 1)
        spare = max(0, ridge - batch)
        if spare < short:
            self.planned_widths = (1,) * batch
            return
        guard = pool is not None
        eligible, probes = [], []
        for row, request in enumerate(requests):
            state = worker._vela_text.requests[request].acceptance
            score = 0.5 if state.ema is None else state.ema
            due = state.idle_rounds >= _PROBE_AFTER_ROUNDS
            if guard and due and score < 0.25:
                probes.append((state.idle_rounds, row))
            elif score >= 0.25 or due:
                eligible.append((due, state.idle_rounds, score, row))
        eligible.sort(key=lambda candidate: candidate[:3], reverse=True)
        widths = [1] * batch
        expected_accepted = 0.
        for _, _, score, row in eligible:
            if spare < short:
                break
            offer = long if score >= 0.75 and spare >= long else short
            widths[row] += offer
            spare -= offer
            expected_accepted += score * min(offer, _SHORT_DRAFTS)

        rows = sum(widths)
        if guard and rows > batch:
            state = self._mixed_graph_state(pool, batch, rows, block)
            if state != "warm":
                self.roofline_decisions[f"mixed_graph_{state or 'unavailable'}"] += 1
                self.planned_widths = (1,) * batch
                return
            # Reserve at most one probe, paid for by expected committed tokens
            # from steady offers. Require a warm graph for the enlarged batch too.
            if probes and spare >= short and expected_accepted >= short:
                if self._mixed_graph_state(pool, batch, rows + short, block) == "warm":
                    _, row = max(probes, key=lambda probe: probe[0])
                    widths[row] += short
        self.planned_widths = tuple(widths)

    def _plan_context_batch(self, worker, requests, pool):
        batch, block = len(requests), worker.block_size
        entries = [worker._vela_text.requests[request] for request in requests]
        cost = self.policy.cost
        prior = cost.prior(block - 1)
        total_kv_tokens = sum(entry.prefix_len for entry in entries)
        states = [entry.acceptance for entry in entries]
        widths = [1, block]
        if self.graphs is not None:
            widths.extend(
                w for w in (2, 4) if w < block and self._roofline_graph_available(pool, batch, batch * w, block)
            )
        step_cost = {width: cost.step_ms(batch, width, total_kv_tokens) for width in widths}

        def expected_progress(stale_after=None):
            curves = [state.survival_estimate(prior, stale_after=stale_after) for state in states]
            return tuple(accumulate(map(sum, zip(*curves)), initial=batch))

        progress = expected_progress()
        width = max(widths, key=lambda w: progress[w - 1] / step_cost[w])
        if 1 < width < block and cost.compact_min_saving_ms > 0:
            compact_equal_progress_ms = step_cost[width] * progress[block - 1] / progress[width - 1]
            if step_cost[block] - compact_equal_progress_ms < cost.compact_min_saving_ms:
                # The decoder already has a native full-width graph.
                # Keep it unless compaction saves a resolvable amount.
                width = block
                self.roofline_decisions["compact_gain_below_resolution"] += 1

        if width < block and any(state.rounds_since_full >= cost.probe_interval for state in states):
            optimistic = expected_progress(stale_after=cost.probe_interval)
            probe = max((w for w in widths if w > width), key=lambda w: (optimistic[w - 1] / step_cost[w], -w))
            equal_progress_ms = step_cost[probe] * progress[width - 1] / optimistic[probe - 1]
            saving_ms = step_cost[width] - equal_progress_ms
            if saving_ms > 0 and saving_ms >= cost.compact_min_saving_ms:
                width = probe
                self.roofline_decisions["probe_full" if width == block else f"probe_width_{width}"] += 1
                self.probe_widths_by_batch[f"{batch}:{width}"] += 1
            else:
                self.roofline_decisions["probe_infeasible"] += 1
        self.roofline_decisions[f"width_{width}"] += 1
        self.planned_widths = (width,) * batch

    def record_mixed_acceptance(self, worker, requests, commit_lens):
        widths = self.planned_widths
        if widths is None:
            return
        for request, width, committed in zip(requests, widths, commit_lens, strict=True):
            state = worker._vela_text.requests[request].acceptance
            self.mixed_ema_stats["skipped_requests"] += int(width == 1)
            self.mixed_ema_stats["probes"] += int(width > 1 and state.idle_rounds >= _PROBE_AFTER_ROUNDS)
            if self.roofline_2d:
                cost = self.policy.cost
                state.observe_survival(offered=width - 1, accepted=committed - 1,
                                       prior=cost.prior(worker.block_size - 1), alpha=cost.alpha)
            else:
                state.observe(offered=width - 1, accepted=committed - 1)
        distinct = sorted({width - 1 for width in widths})
        self.mixed_ema_stats["mixed_batches"] += int(len(distinct) > 1)
        cohort = f"{len(widths)}:" + ",".join(map(str, distinct))
        self.mixed_ema_cohorts[cohort] += 1

    def record_exact_ar(self, batch, block, *, can_run_graph):
        self.roofline_decisions["exact_ar"] += 1
        self.exact_ar_execution["graph" if can_run_graph else "eager"] += 1
        self.exact_ar_rows_by_batch[batch] += batch
        self._record((1,) * batch, block)

    def widths_for_batch(self, worker, requests, *, pool=None):
        block = worker.block_size
        if self.roofline:
            batch = len(requests)
            if self.adaptive_acceptance:
                return (block,) * batch if self.planned_widths is None else self.planned_widths
            widths = self.policy.compact_widths(batch, block)
            spare_rows = self.policy.ridge_rows - 3 * batch
            if (self.visual_entropy and block >= 4 and 0 < spare_rows < batch
                    and self._roofline_graph_available(pool, batch, self.policy.ridge_rows, block)):
                scores = []
                for index, req in enumerate(requests):
                    route = worker._vela_text.requests[req].page_route
                    if route is not None and route.entropy is not None and 0 < route.entropy <= 1:
                        scores.append((route.entropy, index))
                if len(scores) >= spare_rows:
                    scores.sort(key=lambda item: item[0], reverse=True)
                    selected = [3] * batch
                    for _, index in scores[:spare_rows]:
                        selected[index] = 4
                    self.roofline_decisions["entropy_mixed"] += 1
                    return tuple(selected)
            for width in widths:
                if self._roofline_graph_available(pool, batch, batch * width, block):
                    self.roofline_decisions[f"width_{width}"] += 1
                    return (width,) * batch
            if widths:
                self.roofline_decisions["full_graph_unavailable"] += 1
            elif batch * block <= self.policy.ridge_rows:
                self.roofline_decisions["full_within_ridge"] += 1
            else:
                self.roofline_decisions["full_short_block"] += 1
            return (block,) * batch
        if isinstance(self.policy, VerificationWidths):
            visual = [len(worker._vela_text.requests[req].visual_positions) for req in requests]
            return self.policy.widths(visual, block)
        if self.fixed_widths is not None:
            self.calibrated_batches += 1
            if min(self.fixed_widths) == block:
                self.featureless_full_batches += 1
            else:
                self.featureless_compact_batches += 1
            self.profile_histogram[self.profile.measurement_id] += 1
            return self.fixed_widths
        features = self.features(worker._vela_router) if self.profile is not None else None
        if features is not None:
            try:
                selected = self.policy.widths_from_features(self.profile, features)
            except UnsupportedVerifierProfileError:
                pass
            else:
                self.calibrated_batches += 1
                self.profile_histogram[self.profile.measurement_id] += 1
                return selected
        self.unprofiled_batches += 1
        return (block,) * len(requests)

    def stats(self):
        return {
            "compacted_batches": self.compacted_batches, "mixed_batches": self.mixed_batches,
            "fallback_batches": self.fallback_batches, "target_rows": self.target_rows,
            "rectangular_rows": self.rectangular_rows,
            "draft_width_histogram": dict(self.width_histogram),
            "calibrated_batches": self.calibrated_batches, "unprofiled_batches": self.unprofiled_batches,
            "featureless_full_batches": self.featureless_full_batches,
            "featureless_compact_batches": self.featureless_compact_batches,
            "profile_histogram": dict(self.profile_histogram),
            "graph_budget_modes": dict(self.graph_budget_modes),
            "compact_target_graph": None if self.graphs is None else self.graphs.stats(),
            **({"roofline": {"hardware": self.hardware, "ridge_rows": self.policy.ridge_rows,
                            "visual_entropy": self.visual_entropy,
                            "decisions": dict(self.roofline_decisions),
                            **({"context_cost": asdict(self.policy.cost),
                                "probe_widths_by_batch": dict(self.probe_widths_by_batch)}
                               if self.roofline_2d else {}),
                            **({"ar_fallback": self.policy.ar_fallback,
                                "exact_ar_execution": dict(self.exact_ar_execution),
                                "exact_ar_rows_by_batch": dict(self.exact_ar_rows_by_batch)}
                               if self.native_ar_fallback else {}),
                            **({"mixed_ema": {**self.mixed_ema_stats, "cohorts": dict(self.mixed_ema_cohorts)}}
                               if self.mixed_ema else {})}} if self.roofline else {}),
        }

    def _record(self, widths, block):
        self.last_widths = widths
        self.target_rows += sum(widths)
        self.rectangular_rows += len(widths) * block
        self.width_histogram.update(width - 1 for width in widths)

    def install(self, worker, runner):
        processor = worker._target_logits_processor
        if processor is None or not processor.defer_verify_gather:
            raise ValueError("Native compact verification requires SGLang's deferred greedy verifier interface.")
        original_forward = runner.forward
        original_is_deferred = processor.is_deferred_shard
        original_argmax = processor.deferred_argmax

        def is_deferred(logits):
            return (self.logits is not None and logits is self.logits) or original_is_deferred(logits)

        def argmax(logits):
            if self.logits is not None and logits is self.logits:
                self.logits = None
                return original_argmax(logits) if original_is_deferred(logits) else logits.argmax(-1)
            return original_argmax(logits)

        def forward(batch, *args, **kwargs):
            schedule = worker._vela_batch
            if schedule is None or not batch.forward_mode.is_target_verify():
                return original_forward(batch, *args, **kwargs)
            block, count = worker.block_size, batch.batch_size
            # Native LoRA metadata is planned against the full block before the
            # target runner is called. Keep these requests on that layout.
            if (any(adapter is not None for adapter in (batch.lora_ids or ()))
                    or schedule.return_hidden_states
                    or not worker._can_skip_verify_logits(schedule, schedule.sampling_info)):
                output = original_forward(batch, *args, **kwargs)
                self.fallback_batches += 1
                if self.roofline:
                    self.roofline_decisions["full_ineligible"] += 1
                self._record((block,) * count, block)
                return output
            pool = runner.token_to_kv_pool
            widths = self.widths_for_batch(worker, schedule.reqs, pool=pool)
            if len(widths) != count or batch.input_ids.numel() != count * block:
                raise RuntimeError("Native compact verification requires a dense request-major input block.")
            full_width = min(widths) == block
            if full_width and not (not self.roofline_2d and
                self.roofline and self.graphs is not None and self._roofline_graph_available(pool, count, count * block, block)
            ):
                output = original_forward(batch, *args, **kwargs)
                if self.graphs is not None and (self.capture_features or self.roofline):
                    self.graph_budget_modes["full"] += 1
                self._record(widths, block)
                return output

            layout = PackedRows.make(widths, block, batch.input_ids.device)
            compact = compact_forward_batch(batch, runner, layout)
            use_graph = self.graphs is not None and (
                not self.capture_features or sum(widths) - count in self.graph_totals
            )
            if use_graph:
                prefix = [worker._vela_text.requests[req].prefix_len for req in schedule.reqs]
                captures = self.graphs.captures
                output = self.graphs.run(runner, original_forward, compact, layout, prefix,
                                         worker._vela_router, *args,
                                         decode_replay=worker._vela_decode_replay if self.decode_replay else None,
                                         **kwargs)
                if self.capture_features and not output.can_run_graph:
                    raise RuntimeError("The graph budget selected an unavailable target execution.")
                if (self.capture_features or self.roofline) and output.can_run_graph:
                    mode = "capture" if self.graphs.captures > captures else "replay"
                    self.graph_budget_modes[mode] += 1
                elif self.roofline:
                    self.graph_budget_modes["eager"] += 1
            elif type(runner.attn_backend).__name__ == "TritonAttnBackend":
                output = eager_compact_triton(original_forward, runner.attn_backend, compact, layout, *args, **kwargs)
                if self.graphs is not None:
                    self.graph_budget_modes["eager"] += 1
            else:
                output = original_forward(compact, *args, **kwargs)
            fields = output.logits_output
            if (output.can_run_graph and self.graphs is None) or fields.next_token_logits.size(0) != layout.rows.numel():
                raise RuntimeError("Target returned an unexpected compact verifier output.")
            self._record(widths, block)
            if full_width:
                # The graph output is already dense. Let SGLang accept and
                # commit it with the original full-block path.
                return output
            fields.hidden_states = layout.restore(fields.hidden_states)
            self.layout, self.logits = layout, fields.next_token_logits
            self.compacted_batches += 1
            self.mixed_batches += int(min(widths) != max(widths))
            return output

        processor.is_deferred_shard = is_deferred
        processor.deferred_argmax = argmax
        runner.forward = forward
