import pytest
import torch

from vlm_dflash.serving._sglang_verify_budget import PackedRows, VerificationWidths, accept_verified_prefix


def test_width_policy_preserves_anchor_and_rejects_out_of_range_config():
    policy = VerificationWidths.parse("128:7:0")
    assert policy.widths([0, 127, 128, 400], 8) == (8, 8, 1, 1)
    with pytest.raises(ValueError, match="block"):
        policy.widths([0, 400], 4)
    with pytest.raises(ValueError):
        VerificationWidths.parse("128:-1:2")


def test_replay_graph_buckets_use_live_rows_and_preserve_eager_fallback():
    from vlm_dflash.serving._sglang_compact_verify_graph import CompactGraphConfig

    cfg = CompactGraphConfig.parse("2")
    assert cfg.key((4, 2), 8, 16) == (2, 8)
    assert cfg.key((4, 2), 8, 16, exact_rows=True) == (2, 6)
    assert cfg.key((2, 4), 8, 16, exact_rows=True) == (2, 6)
    assert cfg.key((7, 8), 8, 16, exact_rows=True) == (2, 15)
    assert cfg.key((8, 8), 8, 16, exact_rows=True) is None
    assert cfg.key((2,), 8, 16, exact_rows=True) is None


def test_packed_greedy_stops_at_verified_cap_even_if_next_draft_matches():
    candidates = torch.tensor([[1, 2, 3, 4], [10, 11, 12, 13], [20, 21, 22, 23]])
    layout = PackedRows.make((1, 3, 4), 4, candidates.device)
    assert layout.rows.tolist() == [0, 4, 5, 6, 8, 9, 10, 11]
    target = torch.tensor([2, 11, 12, 13, 21, 99, 23, 24])
    accepted, bonus = accept_verified_prefix(candidates, target, layout)
    assert accepted.tolist() == [0, 2, 1]
    assert bonus.tolist() == [2, 13, 99]
    assert layout.committed_rows(accepted + 1).tolist() == [0, 3, 5]
    padded = layout.restore(target[:, None]).flatten()
    assert padded.tolist() == [2, 0, 0, 0, 11, 12, 13, 0, 21, 99, 23, 24]


def test_packed_rows_reject_missing_anchors_and_short_output():
    with pytest.raises(ValueError):
        PackedRows.make((2, 0), 8, "cpu")
    layout = PackedRows.make((2, 1), 8, "cpu")
    with pytest.raises(ValueError):
        layout.restore(torch.empty(2, 3))


def test_visual_router_reads_last_committed_query_in_packed_coordinates():
    from vlm_dflash.serving._sglang_visual_route import NativeVisualRouter, VisualRoute

    layout = PackedRows.make((1, 3, 4), 4, "cpu")
    router = NativeVisualRouter(VisualRoute.parse("attention:32:33"), 33)
    packed_queries = torch.arange(16.).view(8, 1, 2)
    router.pending = True, packed_queries
    got = router.take(torch.tensor([1, 3, 2]), 4, 3, packed=layout)
    assert torch.equal(got, packed_queries[[0, 3, 5]])
    assert router.pending is None


def test_calibrated_native_widths_require_exact_profile_and_use_current_features(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    from vlm_dflash.utils import sha256_file
    from vlm_dflash.serving._sglang_verify_budget import NativeCalibratedWidths, NativeVerifyBudget
    from vlm_dflash.serving.calibrated_verification import (
        VerificationObservation, VerifierCostProfile, fit_verification_calibration,
    )

    obs = [VerificationObservation(.8, 3., 3, 3)] * 8 + [VerificationObservation(.1, 0., 3, 0)] * 8
    fit = fit_verification_calibration(obs, calibration_id="test")
    profile = VerifierCostProfile("test-gpu", 2, "prefix-le-512", "test-native", {0: 1., 3: 1.1, 6: 5.})
    target, draft = tmp_path / "target", tmp_path / "draft"
    target.mkdir()
    draft.mkdir()
    (target / "config.json").write_text('{"type":"target"}')
    (draft / "config.json").write_text('{"type":"draft"}')
    (draft / "model.safetensors").write_bytes(b"test weights")
    policy = NativeCalibratedWidths.from_payload({
        "format": "sglang-native-width-policy-v1", "block_size": 4, "context_bucket_tokens": 512,
        "calibration": fit.to_payload(), "profiles": [profile.to_payload()],
        "runtime_identity": {"target_config_sha256": sha256_file(target / "config.json"),
                             "draft_config_sha256": sha256_file(draft / "config.json"),
                             "draft_checkpoint_sha256": sha256_file(draft / "model.safetensors"),
                             "dtype": "bfloat16", "page_size": 16,
                             "visual_route": "attention:32:33", "visual_route_backend": "triton"},
    })
    assert policy.profile_for("test-gpu", [60, 370]) == profile
    assert policy.profile_for("wrong-gpu", [60, 370]) is None
    assert policy.profile_for("test-gpu", [60, 513]) is None
    assert policy.widths_from_features(profile, [(0.8, 3.), (0.1, 0.)]) == (4, 1)
    assert policy.widths_from_features(profile, [(0.1, 0.), (0.8, 3.)]) == (1, 4)
    dominated = VerifierCostProfile("test-gpu", 2, "prefix-le-512", "dominated", {0: 2., 3: 1.1, 6: 1.})
    tied = VerifierCostProfile("test-gpu", 2, "prefix-le-512", "tied", {0: 2., 3: 1., 6: 1.})
    assert policy.full_width_dominates(dominated)
    assert not policy.full_width_dominates(profile)
    assert not policy.full_width_dominates(tied)
    assert not policy.full_width_feature_invariant(tied)
    always_accepts = fit_verification_calibration(
        [VerificationObservation(mass, margin, 3, 3)
         for mass in (.1, .8) for margin in (.1, 3.) for _ in range(8)],
        calibration_id="always-accepts",
    )
    constant = replace(policy, calibration=always_accepts)
    slower_full = VerifierCostProfile("test-gpu", 2, "prefix-le-512", "slower", {0: 1., 3: 1., 6: 1.05})
    assert not constant.full_width_dominates(slower_full)
    assert constant.full_width_feature_invariant(slower_full)
    pooled_differs = fit_verification_calibration(
        [VerificationObservation(0., 0., 1, 1)] + [VerificationObservation(None, None, 1, 0)] * 8,
        calibration_id="pooled-differs", min_at_risk=1,
    )
    singleton = replace(policy, block_size=2, calibration=pooled_differs)
    costly = VerifierCostProfile("test-gpu", 1, "prefix-le-512", "pooled", {0: 1., 1: 1.5})
    assert singleton.widths_from_features(costly, [(0., 0.)]) == (2,)
    assert singleton.widths_from_features(costly, [(None, None)]) == (1,)
    assert not singleton.full_width_feature_invariant(costly)
    assert singleton.feature_invariant_widths(costly) is None
    shallow = fit_verification_calibration([VerificationObservation(.5, .5, 1, 0)], calibration_id="shallow")
    assert not replace(policy, calibration=shallow).full_width_dominates(dominated)
    budget = NativeVerifyBudget(replace(policy, profiles={("test-gpu", 2, "prefix-le-512"): dominated}))
    budget.hardware = "test-gpu"
    assert not budget.begin_proposal([60, 370])
    assert budget.widths_for_batch(SimpleNamespace(block_size=4), [object(), object()]) == (4, 4)
    assert budget.stats()["featureless_full_batches"] == 1
    compact = VerifierCostProfile("test-gpu", 2, "prefix-le-512", "compact", {3: .4, 6: 2.})
    fixed = replace(policy, calibration=always_accepts, profiles={("test-gpu", 2, "prefix-le-512"): compact})
    expected = fixed.widths_from_features(compact, [(None, None)] * 2)
    assert expected != (4, 4)
    budget = NativeVerifyBudget(fixed)
    budget.hardware = "test-gpu"
    assert not budget.begin_proposal([60, 370])
    assert budget.widths_for_batch(SimpleNamespace(block_size=4), [object(), object()]) == expected
    assert budget.stats()["featureless_compact_batches"] == 1
    args = SimpleNamespace(model_path=target, speculative_draft_model_path=draft, page_size=16)
    policy.validate_runtime(args, torch.bfloat16, "attention:32:33", "triton")
    with pytest.raises(ValueError, match="visual_route"):
        policy.validate_runtime(args, torch.bfloat16, "attention:32:17", "triton")
    args.enable_deterministic_inference = True
    with pytest.raises(ValueError, match="enable_deterministic_inference"):
        policy.validate_runtime(args, torch.bfloat16, "attention:32:33", "triton")
    deterministic = replace(policy, runtime_identity={**policy.runtime_identity, "enable_deterministic_inference": True})
    deterministic.validate_runtime(args, torch.bfloat16, "attention:32:33", "triton")
    args.enable_deterministic_inference = False
    with pytest.raises(ValueError, match="enable_deterministic_inference"):
        deterministic.validate_runtime(args, torch.bfloat16, "attention:32:33", "triton")


def test_graph_budget_prices_capture_then_only_uses_measured_available_paths():
    from dataclasses import replace
    from types import SimpleNamespace

    from vlm_dflash.serving._sglang_compact_verify_graph import CompactGraphConfig, CompactTargetGraphs
    from vlm_dflash.serving._sglang_verify_budget import NativeCalibratedWidths, NativeVerifyBudget
    from vlm_dflash.serving.calibrated_verification import (
        VerificationObservation, VerifierCostProfile, fit_verification_calibration,
    )

    observation = VerificationObservation(None, None, 3, 2)
    calibration = fit_verification_calibration([observation], calibration_id="graph", min_at_risk=1)
    eager = VerifierCostProfile("gpu", 2, "prefix-le-512", "eager", {0: 3., 2: 3., 6: 4.})
    hot = VerifierCostProfile("gpu", 2, "prefix-le-512", "graph", {0: 1., 2: 1.})
    cold = VerifierCostProfile("gpu", 2, "prefix-le-512", "capture", {0: 4.})
    identity = dict(target_config_sha256="target", draft_config_sha256="draft", draft_checkpoint_sha256="weights",
                    dtype="bfloat16", page_size=16, visual_route="attention:32:33", visual_route_backend="triton",
                    attention_backend="triton", graph_batches=[2])
    payload = dict(format="sglang-native-width-policy-v2", block_size=4, context_bucket_tokens=512,
                   calibration=calibration.to_payload(), profiles=[eager.to_payload()],
                   graph_profiles=[hot.to_payload()], capture_profiles=[cold.to_payload()],
                   capture_horizon=3, runtime_identity=identity)
    policy = NativeCalibratedWidths.from_payload(payload)
    det_payload = {**payload, "runtime_identity": {**identity, "enable_deterministic_inference": True}}
    assert NativeCalibratedWidths.from_payload(det_payload).runtime_identity["enable_deterministic_inference"]
    with pytest.raises(ValueError, match="deterministic"):
        NativeCalibratedWidths.from_payload({**payload, "runtime_identity": {**identity, "enable_deterministic_inference": 1}})
    cfg = CompactGraphConfig.parse("2")
    graphs = CompactTargetGraphs(cfg)
    pool = SimpleNamespace(page_size=16)
    conservative, choices = replace(policy, capture_horizon=1).dispatch_profile(eager, graphs, pool)
    assert conservative == eager and not choices
    profile, graph_totals = policy.dispatch_profile(eager, graphs, pool)
    assert profile.cost_by_total == {0: 2., 2: 2., 6: 4.}
    assert graph_totals == {0, 2}
    graphs.pool = pool
    graphs.entries[(2, 4)] = SimpleNamespace(graph=object())
    profile, graph_totals = policy.dispatch_profile(eager, graphs, pool)
    assert profile.cost_by_total == {0: 1., 2: 1., 6: 4.}
    assert graph_totals == {0, 2}
    graphs.entries = {(8, i): object() for i in range(8)}
    profile, graph_totals = policy.dispatch_profile(eager, graphs, pool)
    assert profile == eager and not graph_totals
    unexpected = VerifierCostProfile("gpu", 2, "prefix-le-512", "dense-only", {6: 1.})
    with pytest.raises(ValueError, match="graph"):
        NativeCalibratedWidths.from_payload({**payload, "graph_profiles": [unexpected.to_payload()]})
    with pytest.raises(ValueError, match="batch sizes"):
        NativeVerifyBudget(policy, CompactGraphConfig.parse("4"))
    eager_budget = NativeVerifyBudget(policy)
    fake_flash = type("FlashInferAttnBackend", (), {})()
    with pytest.raises(ValueError, match="Triton"):
        eager_budget.validate_attention(fake_flash)

    full_eager = replace(eager, cost_by_total={0: 3., 2: 3., 6: 2.})
    new_policy = replace(policy, profiles={("gpu", 2, "prefix-le-512"): full_eager}, capture_horizon=1)
    state_budget = NativeVerifyBudget(new_policy, cfg)
    state_budget.hardware = "gpu"
    assert not state_budget.begin_proposal([50, 80], pool)
    assert state_budget.widths_for_batch(SimpleNamespace(block_size=4), [object(), object()]) == (4, 4)
    state_budget.graphs.pool = pool
    state_budget.graphs.entries[(2, 4)] = SimpleNamespace(graph=object())
    assert not state_budget.begin_proposal([50, 80], pool)
    warm_widths = state_budget.widths_for_batch(SimpleNamespace(block_size=4), [object(), object()])
    assert warm_widths != (4, 4)
    assert state_budget.stats()["featureless_compact_batches"] == 1
    state_budget.graphs.entries.clear()
    state_budget.graphs.pool = None
    assert not state_budget.begin_proposal([50, 80], pool)
    assert state_budget.widths_for_batch(SimpleNamespace(block_size=4), [object(), object()]) == (4, 4)


def test_replay_policy_binds_execution_and_the_full_prefix_bucket_multiset(tmp_path):
    from types import SimpleNamespace

    from vlm_dflash.utils import sha256_file
    from vlm_dflash.serving._sglang_verify_budget import NativeCalibratedWidths, NativeVerifyBudget
    from vlm_dflash.serving.calibrated_verification import (
        VerificationObservation, VerifierCostProfile, fit_verification_calibration,
    )

    target, draft = tmp_path / "target", tmp_path / "draft"
    target.mkdir()
    draft.mkdir()
    (target / "config.json").write_text("target")
    (draft / "config.json").write_text("draft")
    (draft / "model.safetensors").write_bytes(b"weights")
    identity = dict(target_config_sha256=sha256_file(target / "config.json"),
                    draft_config_sha256=sha256_file(draft / "config.json"),
                    draft_checkpoint_sha256=sha256_file(draft / "model.safetensors"),
                    dtype="bfloat16", page_size=16, visual_route="attention:32:33", visual_route_backend="triton",
                    enable_deterministic_inference=True, attention_backend="triton", verifier_execution="decode_replay")
    calibration = fit_verification_calibration([VerificationObservation(.4, 3., 3, 1)], calibration_id="replay")
    profile = VerifierCostProfile("gpu", 2, "prefix-le-512+1024", "measured", {2: .01, 6: .015})
    payload = dict(format="sglang-native-width-policy-v3", block_size=4, context_bucket_tokens=512,
                   calibration=calibration.to_payload(), profiles=[profile.to_payload()], runtime_identity=identity)
    policy = NativeCalibratedWidths.from_payload(payload)
    assert policy.profile_for("gpu", [100, 600]) == policy.profile_for("gpu", [600, 100]) == profile
    assert policy.profile_for("gpu", [600, 600]) is None
    assert policy.profile_for("gpu", [600]) is None
    with pytest.raises(ValueError, match="execution"):
        NativeVerifyBudget(policy)
    NativeVerifyBudget(policy, decode_replay=True)
    args = SimpleNamespace(model_path=target, speculative_draft_model_path=draft, page_size=16,
                           enable_deterministic_inference=True, attention_backend="triton")
    policy.validate_runtime(args, torch.bfloat16, "attention:32:33", "triton", decode_replay=True)
    with pytest.raises(ValueError, match="execution"):
        policy.validate_runtime(args, torch.bfloat16, "attention:32:33", "triton")

    from vlm_dflash.serving._sglang_compact_verify_graph import CompactGraphConfig, CompactTargetGraphs

    eager = dict(profile.to_payload(), cost_by_total=[[2, .01], [5, .014], [6, .015]])
    hot = dict(profile.to_payload(), cost_by_total=[[5, .008]])
    cold = dict(profile.to_payload(), cost_by_total=[[5, .072]])
    graph_policy = NativeCalibratedWidths.from_payload({
        **payload, "format": "sglang-native-width-policy-v4", "profiles": [eager],
        "runtime_identity": {**identity, "graph_batches": [2]}, "graph_profiles": [hot],
        "capture_profiles": [cold], "capture_horizon": 64,
    })
    graph = CompactTargetGraphs(CompactGraphConfig.parse("2"))
    measured = graph_policy.profile_for("gpu", [100, 600])
    pool = object()
    offered, totals = graph_policy.dispatch_profile(measured, graph, pool)
    assert offered.cost_by_total[5] == pytest.approx(.009)
    assert totals == {5}
    short, totals = graph_policy.dispatch_profile(measured, graph, pool, remaining_tokens=(4, 256))
    assert short == measured and not totals
    long, totals = graph_policy.dispatch_profile(measured, graph, pool, remaining_tokens=(256, None))
    assert long.cost_by_total[5] == pytest.approx(.009) and totals == {5}
    graph.pool = pool
    graph.entries[(2, 7)] = object()
    offered, totals = graph_policy.dispatch_profile(measured, graph, pool, remaining_tokens=(4, 256))
    assert offered.cost_by_total[5] == .008 and totals == {5}
    NativeVerifyBudget(graph_policy, graph.config, decode_replay=True)
    with pytest.raises(ValueError, match="batch sizes"):
        NativeVerifyBudget(policy, graph.config, decode_replay=True)


def test_visual_mass_uses_full_causal_normalizer_and_per_head_aggregation():
    from vlm_dflash.serving._sglang_visual_route import visual_probability_mass

    full = torch.tensor([[[0., 0., 0., 0.], [0., 0., 0., -torch.inf]]])
    subset = full[..., :2]
    torch.testing.assert_close(visual_probability_mass(full, subset), torch.tensor([(0.5 + 2/3) / 2]))
    masked = torch.full_like(full, -torch.inf)
    assert visual_probability_mass(masked, masked[..., :2]).tolist() == [0.]


def test_native_cost_fit_consumes_engine_device_name():
    import json

    from research.vela_v2_sglang_calibrated_budget_4090.fit import fit

    report = {
        "status": "complete", "device": {"name": "native-gpu"},
        "configuration": {"speculative_dflash_block_size": 8, "dtype": "bfloat16", "page_size": 16},
        "environment": {"VELA_SGLANG_VISUAL_ROUTE": "attention:32:33", "VELA_SGLANG_VISUAL_ROUTE_BACKEND": "triton"},
        "target_config_sha256": "target", "draft_config_sha256": "draft", "draft_checkpoint_sha256": "weights",
        "session_images": {"train": "image-hash"},
        "cases": [{"server_info_after": {"scheduler_states": [
            {"velaserve": {"verify_budget": {"target_rows": 8, "rectangular_rows": 8}}},
        ]}}],
    }
    obs = {"prior_visual_mass": .3, "first_slot_margin": 1., "offered_width": 7, "accepted_prefix": 2}
    rows = ["VELA_NATIVE_OBSERVATION " + json.dumps(obs)]
    for total in (1, 7):
        for elapsed in (24., 26.):
            rows.append("VELA_NATIVE_PROFILE " + json.dumps({
                "batch": 1, "context_bound": 512, "drafted_slots": total, "target_rows": total + 1,
                "milliseconds": elapsed,
            }))
    policy = fit(report, "\n".join(rows))
    profile, = policy["profiles"]
    assert profile["hardware"] == "native-gpu"
    assert profile["cost_by_total"] == [[1, .025], [7, .025]]
    with pytest.raises(ValueError, match="reported rows"):
        fit(report, "\n".join(rows), context_bucket_tokens=4096)


def test_video_answer_extractor_uses_a_leading_choice_not_explanation_capitals():
    from research.vela_v2_sglang_video_budget_4090.video_qa import extract_leading_choice

    assert extract_leading_choice("A. The car is moving.") == "A"
    assert extract_leading_choice("Answer: (D) A red object is visible.") == "D"
    assert extract_leading_choice("B") == "B"
    assert extract_leading_choice("A person walks across the screen.") == ""
    assert extract_leading_choice("Because A is likely.") == ""
