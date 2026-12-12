import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from vlm_dflash.serving import _sglang_verify_budget as verify
from vlm_dflash.serving._sglang_compact_verify_graph import CompactGraphConfig, MAX_GRAPHS
from vlm_dflash.serving._sglang_dual_verify_graph import dual_verify_runner_class, install_dual_verify_graph
from vlm_dflash.serving._sglang_visual_route import NativeVisualRouter, VisualRoute


def workload(batch, length, *, state=None):
    requests = [object() for _ in range(batch)]
    state = state or (lambda: verify.OnlineAcceptance())
    entries = {request: NS(prefix_len=length, acceptance=state()) for request in requests}
    return NS(block_size=8, _vela_text=NS(requests=entries)), requests


def budget(config=None):
    policy = verify.verification_policy(None, None, roofline_2d=True)
    return verify.NativeVerifyBudget(policy, config)


@pytest.mark.parametrize("batch,length,width", [
    *((b, 512, 8) for b in range(1, 9)), (16, 512, 4), (48, 512, 2), (64, 512, 1),
    (4, 32768, 8), (8, 32768, 8),
])
def test_default_roofline_2d_dispatch_regimes(batch, length, width):
    policy = budget(CompactGraphConfig((*range(1, 9), 16, 48, 64)))
    pool = NS(page_size=16)
    worker, requests = workload(batch, length)
    policy.plan_mixed_batch(worker, requests, pool=pool)
    assert policy.widths_for_batch(worker, requests, pool=pool) == (width,) * batch
    assert policy.use_exact_ar(batch, 8) == (width == 1)


def test_strong_acceptance_keeps_full_verification_above_short_ridge():
    policy = budget(CompactGraphConfig((16,)))
    worker, requests = workload(16, 512, state=lambda: verify.OnlineAcceptance(survival=(.95,) * 7))
    policy.plan_mixed_batch(worker, requests, pool=NS(page_size=16))
    assert policy.planned_widths == (8,) * 16


def test_low_acceptance_runs_exact_ar_then_periodically_probes_the_full_chain():
    policy = budget(CompactGraphConfig((8,)))
    worker, requests = workload(8, 512, state=lambda: verify.OnlineAcceptance(survival=(.05, 0, 0, 0, 0, 0, 0)))
    pool = NS(page_size=16)
    for _ in range(policy.policy.cost.probe_interval):
        policy.plan_mixed_batch(worker, requests, pool=pool)
        assert policy.use_exact_ar(8, 8)
        policy.record_mixed_acceptance(worker, requests, (1,) * 8)
    policy.plan_mixed_batch(worker, requests, pool=pool)
    assert policy.planned_widths == (8,) * 8
    assert policy.stats()["roofline"]["decisions"]["probe_full"] == 1
    policy.record_mixed_acceptance(worker, requests, (1,) * 8)
    policy.plan_mixed_batch(worker, requests, pool=pool)
    assert policy.use_exact_ar(8, 8)


def test_full_probe_recovers_when_acceptance_improves():
    policy = budget(CompactGraphConfig((8,)))
    worker, requests = workload(8, 512, state=lambda: verify.OnlineAcceptance(
        survival=(.05, 0, 0, 0, 0, 0, 0), rounds_since_full=8,
    ))
    pool = NS(page_size=16)
    policy.plan_mixed_batch(worker, requests, pool=pool)
    assert policy.planned_widths == (8,) * 8
    policy.record_mixed_acceptance(worker, requests, (8,) * 8)
    policy.plan_mixed_batch(worker, requests, pool=pool)
    assert policy.planned_widths == (8,) * 8


@pytest.mark.parametrize("batch", [32, 64])
def test_due_probe_keeps_exact_ar_when_no_admitted_width_beats_it(batch):
    policy = budget(CompactGraphConfig((1, 4, 8)))
    worker, requests = workload(batch, 801, state=lambda: verify.OnlineAcceptance(
        survival=(.05, 0, 0, 0, 0, 0, 0), rounds_since_full=8,
    ))
    pool = NS(page_size=16)
    for _ in range(3):
        policy.plan_mixed_batch(worker, requests, pool=pool)
        assert policy.use_exact_ar(batch, 8)
        policy.record_exact_ar(batch, 8, can_run_graph=True)
        policy.record_mixed_acceptance(worker, requests, (1,) * batch)
        policy.clear()
    stats = policy.stats()["roofline"]
    decisions = stats["decisions"]
    assert decisions["exact_ar"] == decisions["probe_infeasible"] == 3
    assert "probe_full" not in decisions
    assert stats["probe_widths_by_batch"] == {}


@pytest.mark.parametrize("stage_cost,expected_width", [
    ({"draft_ms": 5.708250741, "draft_ms_per_request": .485169069}, 4),
    ({"effective_tflops": 39.}, 2),
])
def test_due_probe_uses_best_feasible_compact_width_at_same_batch(stage_cost, expected_width):
    model = verify.verification_policy(None, None, roofline_2d=True)
    model = replace(model, cost=replace(model.cost, **stage_cost))
    policy = verify.NativeVerifyBudget(model, CompactGraphConfig((32,)))
    worker, requests = workload(32, 801, state=lambda: verify.OnlineAcceptance(
        survival=(.05, 0, 0, 0, 0, 0, 0), rounds_since_full=8,
    ))

    policy.plan_mixed_batch(worker, requests, pool=NS(page_size=16))

    assert policy.planned_widths == (expected_width,) * 32
    stats = policy.stats()["roofline"]
    assert stats["decisions"][f"probe_width_{expected_width}"] == 1
    assert stats["probe_widths_by_batch"] == {f"32:{expected_width}": 1}


def test_due_probe_is_reconsidered_when_the_same_requests_gain_longer_context():
    policy = budget(CompactGraphConfig((1, 4, 8)))
    worker, requests = workload(32, 512, state=lambda: verify.OnlineAcceptance(
        survival=(.05, 0, 0, 0, 0, 0, 0), rounds_since_full=8,
    ))
    pool = NS(page_size=16)
    policy.plan_mixed_batch(worker, requests, pool=pool)
    assert policy.use_exact_ar(32, 8)
    policy.record_mixed_acceptance(worker, requests, (1,) * 32)
    for entry in worker._vela_text.requests.values():
        entry.prefix_len = 4096

    policy.clear()
    policy.plan_mixed_batch(worker, requests, pool=pool)
    assert policy.planned_widths == (8,) * 32
    policy.record_mixed_acceptance(worker, requests, (8,) * 32)

    policy.clear()
    policy.plan_mixed_batch(worker, requests, pool=pool)
    assert policy.planned_widths == (8,) * 32
    assert policy.stats()["roofline"]["decisions"]["probe_full"] == 1


def test_measured_large_batch_keeps_ar_with_compact_graphs_and_reprobes_after_shrinking():
    model = verify.verification_policy(None, None, roofline_2d=True)
    model = replace(model, cost=replace(model.cost, draft_ms=5.708250741, draft_ms_per_request=.485169069))
    policy = verify.NativeVerifyBudget(model, CompactGraphConfig((8, 64)))
    worker, requests = workload(64, 801, state=lambda: verify.OnlineAcceptance(
        survival=(.05, 0, 0, 0, 0, 0, 0), rounds_since_full=8,
    ))
    pool = NS(page_size=16)
    policy.graphs.pool = pool
    for width in (2, 4):
        policy.graphs.entries[(64, 64 * width)] = object()
        assert policy.graphs.availability(pool, (64, 64 * width)) == "warm"
    policy.plan_mixed_batch(worker, requests, pool=pool)
    assert policy.use_exact_ar(64, 8)
    policy.record_exact_ar(64, 8, can_run_graph=True)
    policy.record_mixed_acceptance(worker, requests, (1,) * 64)
    policy.clear()

    active = requests[:8]
    policy.plan_mixed_batch(worker, active, pool=pool)
    assert policy.planned_widths == (8,) * len(active)
    policy.record_mixed_acceptance(worker, active, (8,) * len(active))
    assert all(worker._vela_text.requests[request].acceptance.rounds_since_full == 0 for request in active)
    stats = policy.stats()["roofline"]
    decisions = stats["decisions"]
    assert decisions["probe_infeasible"] == decisions["probe_full"] == 1
    assert stats["probe_widths_by_batch"] == {"8:8": 1}


def test_narrow_probe_refreshes_observed_slots_without_refreshing_the_tail():
    model = verify.verification_policy(None, None, roofline_2d=True)
    model = replace(model, cost=replace(model.cost, effective_tflops=39.))
    policy = verify.NativeVerifyBudget(model, CompactGraphConfig((32,)))
    worker, requests = workload(32, 801, state=lambda: verify.OnlineAcceptance(
        survival=(.05, 0, 0, 0, 0, 0, 0), rounds_since_full=8,
    ))
    pool = NS(page_size=16)
    policy.plan_mixed_batch(worker, requests, pool=pool)
    assert policy.planned_widths == (2,) * 32
    policy.record_mixed_acceptance(worker, requests, (1,) * 32)
    state = worker._vela_text.requests[requests[0]].acceptance
    assert state.rounds_since_full == 9
    assert state.rounds_since_observation == (0, 9, 9, 9, 9, 9, 9)
    for _ in range(model.cost.probe_interval):
        policy.clear()
        policy.plan_mixed_batch(worker, requests, pool=pool)
        assert policy.use_exact_ar(32, 8)
        policy.record_mixed_acceptance(worker, requests, (1,) * 32)
    policy.clear()
    policy.plan_mixed_batch(worker, requests, pool=pool)
    assert policy.planned_widths == (2,) * 32
    assert policy.stats()["roofline"]["decisions"]["probe_width_2"] == 2


# Full-width decode chunks from the completed 16K and 32K FlashInfer receipts.
# The initial prefill token and last (length-capped) output chunk are excluded.
@pytest.mark.parametrize("prompt_tokens,committed,first_narrow", [
    (17662, (
        2, 1, 3, 2, 1, 2, 1, 1, 2, 1, 3, 3, 3, 1, 3, 2, 1, 1, 3, 2, 1, 2, 1, 1,
        1, 1, 2, 2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 2, 2, 2, 1, 2, 1, 1, 2, 2, 3, 1,
        2, 3, 1, 3, 1, 1, 1, 1, 3, 1, 1, 2, 3, 2, 4, 1, 1, 1, 3, 1, 1, 2, 1, 2,
    ), 33),
    (35296, (
        2, 1, 3, 2, 1, 2, 1, 1, 1, 2, 4, 1, 2, 2, 2, 2, 1, 4, 2, 4, 1, 2, 2, 1,
        3, 1, 1, 1, 5, 2, 1, 1, 2, 1, 3, 3, 3, 3, 1, 2, 1, 1, 1, 2, 2, 1, 4, 2,
        2, 2, 4, 1, 1, 2, 2, 3, 2, 1, 4, 1, 1, 1, 1, 1, 1, 3,
    ), 60),
])
def test_observed_long_context_preserves_native_width_at_sub_microsecond_gain(prompt_tokens, committed, first_narrow):
    def replay(model):
        policy = verify.NativeVerifyBudget(model, CompactGraphConfig((1,)))
        worker, requests = workload(1, prompt_tokens)
        entry = worker._vela_text.requests[requests[0]]
        pool = NS(page_size=16)
        widths = []
        for count in committed:
            policy.plan_mixed_batch(worker, requests, pool=pool)
            widths.append(policy.planned_widths[0])
            # Keep the observed full-width history fixed when comparing scoring
            # functions. This cannot simulate a backend's changed generation.
            entry.acceptance.observe_survival(offered=7, accepted=count - 1,
                                              prior=model.cost.prior(7), alpha=model.cost.alpha)
            entry.prefix_len += count
        return widths

    model = verify.verification_policy(None, None, roofline_2d=True)
    assert set(replay(model)) == {8}
    precise = replace(model, cost=replace(model.cost, compact_min_saving_ms=0))
    widths = replay(precise)
    assert widths[:first_narrow - 1] == [8] * (first_narrow - 1)
    assert widths[first_narrow - 1] == 4


def test_acceptance_survival_updates_only_observable_slots_and_is_monotonic():
    state = verify.OnlineAcceptance(survival=(.5, .4, .3, .2))
    state.observe_survival(offered=2, accepted=0, prior=(.5, .4, .3, .2), alpha=.5)
    assert state.survival == (.25, .2, .3, .2)
    assert state.survival_estimate((.5, .4, .3, .2)) == (.25, .2, .2, .2)
    state.observe_survival(offered=0, accepted=0, prior=(.5, .4, .3, .2), alpha=.5)
    assert state.rounds_since_full == 2
    state.observe_survival(offered=4, accepted=3, prior=(.5, .4, .3, .2), alpha=.5)
    assert state.survival == pytest.approx((.625, .6, .65, .1))
    assert state.rounds_since_full == 0


def test_compact_graph_slots_are_reserved_for_each_configured_2d_shape():
    sizes = (1, 2, 4, 8, 16, 32, 64)
    policy = budget(CompactGraphConfig(sizes))
    graphs = policy.graphs
    pool = NS(page_size=16)
    graphs.pool = pool
    reserved = [(batch, batch * width) for batch in sizes for width in (2, 4)]
    assert len(reserved) > MAX_GRAPHS
    for key in reserved:
        assert graphs.availability(pool, key) == "cold"
        graphs.entries[key] = object()
    assert graphs.availability(pool, (64, 192)) is None
    assert graphs.key_for_rows(16, 16 * 8, 8, 16) is None
    assert all(graphs.availability(pool, key) == "warm" for key in reserved)
    assert all(graphs.availability(NS(page_size=16), key) == "cold" for key in reserved)


def test_unconfigured_batch_can_use_ar_or_full_native_without_compact_capture():
    policy = budget(CompactGraphConfig((8,)))
    worker, requests = workload(16, 512)
    policy.plan_mixed_batch(worker, requests, pool=NS(page_size=16))
    assert set(policy.planned_widths) <= {1, 8}


def test_costs_can_be_calibrated_with_a_partial_json_profile(tmp_path):
    path = tmp_path / "phase4-calibration.json"
    path.write_text('{"hbm_bandwidth_gbps": 768, "probe_interval": 16, "compact_min_saving_ms": 0.125}')
    policy = verify.verification_policy(None, None, roofline_2d=True, roofline_2d_config=path)
    assert (policy.cost.hbm_bandwidth_gbps, policy.cost.probe_interval, policy.cost.compact_min_saving_ms) == (768, 16, .125)
    for payload in ('{"hbm_bandwidth_gbps": 0}', '{"probe_interval": 1.5}', '{"prior_survival": [0.2, 0.3]}',
                    '{"compact_min_saving_ms": -1}'):
        path.write_text(payload)
        with pytest.raises(ValueError):
            verify.verification_policy(None, None, roofline_2d=True, roofline_2d_config=path)
    with pytest.raises(ValueError):
        verify.verification_policy(None, None, "128", roofline_2d=True)


def test_dual_graph_pins_disjoint_attention_metadata_and_selects_by_mode():
    verify_backend, decode_backend = object(), object()
    events = []

    class Graph:
        def __init__(self, runner, *, attn_backend=None):
            self.attn_backend = runner.attn_backend if attn_backend is None else attn_backend
            self.captured_req_width = 8

        def can_run_graph(self, batch):
            return batch.enabled

        def execute(self, batch, *args, **kwargs):
            events.append(self.attn_backend)
            return self.attn_backend

    runner = NS(attn_backend=verify_backend, _get_attention_backend=lambda **kwargs: decode_backend)
    paired = dual_verify_runner_class(Graph, Graph)(runner)
    decode = NS(forward_mode=NS(is_decode=lambda: True, is_target_verify=lambda: False), enabled=True)
    target_verify = NS(forward_mode=NS(is_decode=lambda: False, is_target_verify=lambda: True), enabled=True,
                       batch_size=4, input_ids=torch.empty(32))
    compact = NS(forward_mode=target_verify.forward_mode, enabled=True, batch_size=4, input_ids=torch.empty(16))
    ragged = NS(**vars(target_verify), spec_info=NS(ragged_verify_layout=object()))
    prefill = NS(forward_mode=NS(is_decode=lambda: False, is_target_verify=lambda: False), enabled=True)
    assert paired.can_run_graph(decode) and paired.can_run_graph(target_verify)
    assert not paired.can_run_graph(compact)
    assert not paired.can_run_graph(ragged)
    assert not paired.can_run_graph(prefill)
    assert paired.execute(decode) is decode_backend
    assert paired.execute(target_verify) is verify_backend
    assert paired.vela_exact_ar_runner.attn_backend is decode_backend
    assert runner.attn_backend is verify_backend
    assert events == [decode_backend, verify_backend]


def test_native_dual_capture_preserves_one_row_hidden_output_and_verify_runtime(monkeypatch):
    full, spec, no_spec = object(), object(), object()
    captures = []

    for name, exports in {
        "sglang.srt.model_executor.forward_batch_info": {"CaptureHiddenMode": NS(FULL=full)},
        "sglang.srt.speculative.spec_info": {"SpeculativeAlgorithm": NS(NONE=no_spec)},
    }.items():
        module = ModuleType(name)
        vars(module).update(exports)
        monkeypatch.setitem(sys.modules, name, module)

    class NativeGraph:
        def __init__(self, runner, *, attn_backend=None):
            self.attn_backend = runner.attn_backend if attn_backend is None else attn_backend
            marker = self.get_spec_info(32)
            captures.append((runner.spec_algorithm, runner.get_aux_hidden_states_width(), marker,
                             getattr(self, "capture_hidden_mode", None)))

        def get_spec_info(self, rows):
            return rows

    class Runner:
        attn_backend = object()
        spec_algorithm = spec

        def _get_attention_backend(self, *, init_new_workspace):
            assert init_new_workspace is True
            return object()

        def _decode_cuda_graph_runner_cls(self):
            return NativeGraph

        def get_aux_hidden_states_width(self):
            return 12 if self.spec_algorithm is spec else 0

    runner = Runner()
    install_dual_verify_graph(runner)
    runner._decode_cuda_graph_runner_cls()(runner)
    assert captures == [(spec, 12, 32, None), (no_spec, 12, None, full)]
    assert runner.spec_algorithm is spec and runner.get_aux_hidden_states_width() == 12
    assert "get_aux_hidden_states_width" not in vars(runner)


def test_dual_visual_routing_republishes_which_graph_actually_ran():
    class Attention(torch.nn.Module):
        scaling = 0.5
        head_dim = 1
        tp_q_head_num = 1

        def forward(self, query, key, value, batch):
            return query

    attn = Attention()
    router = NativeVisualRouter(VisualRoute.parse("page-summary:32:0"), 0)
    decode = NS(is_decode=lambda: True, is_target_verify=lambda: False)
    verify_mode = NS(is_decode=lambda: False, is_target_verify=lambda: True)
    runner = NS(dtype=torch.float32, device="cpu", capture_head_hooks=[], capture_tail_hooks=[],
                forward=lambda batch: NS(can_run_graph=True))

    def graph(width, maximum, active):
        return NS(max_bs=maximum, bs=maximum, captured_req_width=width, ragged_verify_mode=False,
                  enable_two_batch_overlap=False, enable_pdmux=False, raw_num_token=active * width,
                  model_runner=runner)

    runner.decode_cuda_graph_runner = graph(8, 4, 2)
    runner.decode_cuda_graph_runner.vela_exact_ar_runner = graph(1, 32, 3)
    router.install(NS(attn=attn), target_runner=runner, block_size=8, exact_ar_graph=True, dual_graph=True)

    for native, mode, value in (
        (runner.decode_cuda_graph_runner, verify_mode, 10.),
        (runner.decode_cuda_graph_runner.vela_exact_ar_runner, decode, 20.),
    ):
        captured = NS(forward_mode=mode, batch_size=native.max_bs)
        rows = native.max_bs * native.captured_req_width
        runner.capture_head_hooks[0](native, captured)
        attn(torch.full((rows, 1), value), None, None, captured)
        runner.capture_tail_hooks[0](native, None, captured, rows)

    runner.forward(NS(forward_mode=verify_mode, batch_size=2))
    torch.testing.assert_close(router.pending[1], torch.full((16, 1, 1), 10.))
    runner.forward(NS(forward_mode=decode, batch_size=3))
    torch.testing.assert_close(router.pending[1], torch.full((3, 1, 1), 20.))
    assert router.graph_forwards == router.graph_padded_forwards == 2
