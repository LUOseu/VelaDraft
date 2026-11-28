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
    shallow = fit_verification_calibration([VerificationObservation(.5, .5, 1, 0)], calibration_id="shallow")
    assert not replace(policy, calibration=shallow).full_width_dominates(dominated)
    budget = NativeVerifyBudget(replace(policy, profiles={("test-gpu", 2, "prefix-le-512"): dominated}))
    budget.hardware = "test-gpu"
    assert not budget.begin_proposal([60, 370])
    assert budget.widths_for_batch(SimpleNamespace(block_size=4), [object(), object()]) == (4, 4)
    assert budget.stats()["featureless_full_batches"] == 1
    args = SimpleNamespace(model_path=target, speculative_draft_model_path=draft, page_size=16)
    policy.validate_runtime(args, torch.bfloat16, "attention:32:33", "triton")
    with pytest.raises(ValueError, match="visual_route"):
        policy.validate_runtime(args, torch.bfloat16, "attention:32:17", "triton")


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
