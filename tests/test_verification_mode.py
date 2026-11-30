"""Calibrated tree/linear selection and execution on the same HF round."""

import json

import pytest
import torch

from tests.test_branch_scoring import _tiny_model, _two_image_trunk
from tests.test_proposal_tree import _tiny_draft
from vlm_dflash import runtime
from vlm_dflash.serving.calibrated_verification import (
    TreeVerificationProfile,
    VerificationObservation,
    VerificationRequest,
    VerifierCostProfile,
    fit_verification_calibration,
    select_verification_mode,
    select_verification_widths,
)
from vlm_dflash.serving.proposal_tree import ProposalTreeConfig
from vlm_dflash.serving.visual_round import VisualRoundConfig


def _fit(accepted, label, width=2):
    return fit_verification_calibration(
        [VerificationObservation(.1, .1, width, accepted)] * 2,
        calibration_id=label, min_at_risk=2,
    )


def test_measured_tree_wins_on_progress_rate_with_its_own_calibration():
    standard = _fit(1, "linear")
    profile = VerifierCostProfile("device", 1, "ctx", "linear-cost", {2: 1.})
    request = [VerificationRequest(.1, .1, 0, 3)]
    fast = TreeVerificationProfile("device", 1, "ctx", "tree-cost", ProposalTreeConfig(5, 2), 2, 1.25, _fit(2, "tree"))
    assert TreeVerificationProfile.from_payload(json.loads(json.dumps(fast.to_payload()))) == fast
    chosen = select_verification_mode(standard, request, capacity=4, hardware="device", context_bucket="ctx",
                                      profile=profile, tree_profiles=(fast,))
    assert chosen.mode == "tree"
    assert chosen.tree == fast
    assert chosen.tree_prediction.conditional_success == (1., 1.)
    assert chosen.expected_progress == 3.
    assert chosen.expected_tokens_per_second == pytest.approx(2.4)
    assert chosen.linear.allocation.expected_tokens_per_second == 2.


@pytest.mark.parametrize("failure", ("hardware", "context", "batch", "higher_cost", "tie", "capacity", "censored"))
def test_linear_is_preserved_without_a_faster_eligible_tree(failure):
    standard = _fit(1, "linear")
    requests = [VerificationRequest(.1, .1, 0, 3)]
    if failure == "batch":
        requests *= 2
    profile = VerifierCostProfile("device", len(requests), "ctx", "linear-cost", {2: 1.})
    tree = TreeVerificationProfile(
        "other" if failure == "hardware" else "device",
        len(requests), "other" if failure == "context" else "ctx", "tree-cost", ProposalTreeConfig(5, 2), 2,
        {"higher_cost": 2., "tie": 1.5}.get(failure, 1.0),
        _fit(1, "censored", width=1) if failure == "censored" else _fit(2, "tree"),
    )
    options = {"capacity": 2 if failure == "capacity" else 4, "hardware": "device", "context_bucket": "ctx",
               "profile": profile}
    fallback = select_verification_widths(standard, requests, **options)
    chosen = select_verification_mode(standard, requests, tree_profiles=(tree,), **options)
    assert chosen.mode == "linear"
    assert chosen.tree is None
    assert chosen.linear == fallback


@torch.inference_mode()
def test_hf_executes_selected_tree_then_linear_when_the_measured_context_changes():
    target, draft, prompt = _tiny_model(), _tiny_draft(), _two_image_trunk()
    prompt_length = prompt["input_ids"].shape[-1]
    device = runtime.device_name(target.device) or str(target.device)
    standard = _fit(1, "linear")
    tree = TreeVerificationProfile(device, 1, "prefill-adjacent", "tree-cost", ProposalTreeConfig(5, 2), 2,
                                   .5, _fit(2, "tree"))
    expected = target.generate(**prompt, max_new_tokens=10, do_sample=False)
    target.model.rope_deltas = torch.tensor([[123]])
    decisions, calls = [], []

    def policy(request, prefix_length, hardware):
        context = "prefill-adjacent" if prefix_length == prompt_length else "later"
        profile = VerifierCostProfile(hardware, 1, context, "linear-cost", {0: 1., 1: .1 if context == "later" else 1.})
        selection = select_verification_mode(standard, [request], capacity=4, hardware=hardware, context_bucket=context,
                                             profile=profile, tree_profiles=(tree,))
        decisions.append((prefix_length, request, selection.mode))
        return selection

    hook = target.register_forward_pre_hook(
        lambda _, args, kwargs: calls.append((args[0].shape[-1], kwargs["attention_mask"].ndim)), with_kwargs=True,
    )
    try:
        actual, stats = draft.spec_generate(
            target, prompt["input_ids"], 10, None, 0., return_stats=True,
            target_kwargs={key: value for key, value in prompt.items() if key != "input_ids"},
            visual_round_config=VisualRoundConfig((0,), top_k=3), verification_mode_policy=policy,
            capture_verification_margins=True, capture_verifier_round_timing=True,
        )
    finally:
        hook.remove()
    assert torch.equal(actual, expected)
    assert target.model.rope_deltas.item() == 123
    assert calls[:2] == [(prompt_length, 2), (5, 4)]
    assert all(call == (2, 2) for call in calls[2:])
    assert stats["target_forward_calls"] == len(calls) == len(decisions) + 1
    assert [mode for _, _, mode in decisions] == ["tree"] + ["linear"] * (len(decisions) - 1)
    for (prefix, request, mode), event in zip(decisions, stats["acceptance_events"], strict=True):
        assert request.prior_visual_mass == event["prior_visual_mass"]
        assert request.first_slot_margin >= 0
        assert event["verification_mode"] == mode
        assert event["verification_prefix_length"] == prefix
        assert event["verification_target_forwards"] == 1
        assert event["verification_target_seconds"] > 0
        assert event["draft_margins"][0] == request.first_slot_margin
    assert stats["target_verify_seconds"] == pytest.approx(
        sum(event["verification_target_seconds"] for event in stats["acceptance_events"]),
    )


@torch.inference_mode()
def test_hf_keeps_the_linear_choice_when_a_tree_shape_exceeds_the_actual_candidate_set():
    target, draft, prompt = _tiny_model(), _tiny_draft(), _two_image_trunk()
    standard = _fit(1, "linear", width=1)
    device = runtime.device_name(target.device) or str(target.device)
    linear = VerifierCostProfile(device, 1, "ctx", "linear-cost", {0: 1., 1: .5})
    tree = TreeVerificationProfile(device, 1, "ctx", "tree-cost", ProposalTreeConfig(70, 69), 1,
                                   .1, _fit(1, "tree", width=1))

    def policy(request, _, hardware):
        result = select_verification_mode(standard, [request], capacity=69, hardware=hardware, context_bucket="ctx",
                                          profile=linear, tree_profiles=(tree,))
        assert result.mode == "tree"
        return result

    expected = target.generate(**prompt, max_new_tokens=3, do_sample=False)
    actual, stats = draft.spec_generate(
        target, prompt["input_ids"], 3, None, 0., return_stats=True, verification_mode_policy=policy,
        target_kwargs={key: value for key, value in prompt.items() if key != "input_ids"},
    )
    assert torch.equal(actual, expected)
    assert all(event["verification_mode"] == "linear" for event in stats["acceptance_events"])
    assert all(event["verification_measurement_id"] == "linear-cost" for event in stats["acceptance_events"])
