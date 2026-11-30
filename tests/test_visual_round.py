"""Native Qwen3-VL verifier signals used to route the next DFlash round."""

from copy import deepcopy

import pytest
import torch

from tests.test_branch_scoring import _tiny_model, _two_image_trunk


def _eager_route(output, image_rows, key_mask, query_position, query_index):
    image = (image_rows & key_mask & (torch.arange(image_rows.numel()) <= query_position)).nonzero().flatten()
    scores = torch.stack([output.attentions[i][0, :, query_index].mean(0) for i in (0, 2)]).mean(0)[image]
    # One earliest visible image sink precedes the score-ranked candidates.
    chosen = scores[1:].argsort(descending=True, stable=True)[:2] + 1
    chosen = torch.cat((torch.zeros(1, dtype=torch.long), chosen)).sort().values
    return scores.sum(), image[chosen], scores[chosen]


def _assert_eager_signal(signal, output, image_rows, key_mask, query_position, query_index):
    mass, slots, scores = _eager_route(output, image_rows, key_mask, query_position, query_index)
    assert signal.query_position == query_position
    torch.testing.assert_close(signal.visual_mass, mass, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(signal.slots, slots[None])
    torch.testing.assert_close(signal.slot_scores, scores[None], rtol=2e-5, atol=2e-6)


@torch.inference_mode()
def test_cached_visual_readout_scores_only_the_committed_query_and_visible_keys():
    from vlm_dflash.dflash.draft_model import _prepend_text_position_ids
    from vlm_dflash.serving.visual_round import VisualRoundConfig, VisualRoundObserver

    target, request = _tiny_model(), _two_image_trunk()
    reference = deepcopy(target)
    reference.set_attn_implementation("eager")
    # A padded text key must be excluded from the denominator even at prefill.
    request["attention_mask"][0, 0] = 0
    image_rows = request["input_ids"][0].eq(target.config.image_token_id)
    key_mask = request["attention_mask"][0].bool()
    prompt_length = image_rows.numel()
    observer = VisualRoundObserver(target, VisualRoundConfig((0, 2), top_k=3, sink_tokens=1, key_chunk_size=4),
                                   image_rows, key_mask)
    calls = []
    handle = target.register_forward_pre_hook(lambda _, args, kwargs: calls.append(kwargs), with_kwargs=True)
    try:
        with observer.observe(0, prompt_length, tail_only=True):
            prompt = target(**request, use_cache=True, logits_to_keep=1)
        prompt_ref = reference(**request, use_cache=True, logits_to_keep=1, output_attentions=True)
        _assert_eager_signal(observer.commit(prompt_length - 1), prompt_ref, image_rows, key_mask,
                             prompt_length - 1, -1)

        suffix = torch.tensor([[12, 13, 14, 15]])
        key_mask_full = torch.cat((request["attention_mask"], torch.ones_like(suffix)), dim=1)
        full_ids = torch.cat((request["input_ids"], suffix), dim=1)
        mm_types = torch.cat((request["mm_token_type_ids"], torch.zeros_like(suffix)), dim=1)
        positions, _ = target.model.get_rope_index(
            full_ids, mm_types, image_grid_thw=request["image_grid_thw"], attention_mask=key_mask_full,
        )
        with observer.observe(prompt_length, 4):
            candidate = target(
                input_ids=suffix, attention_mask=key_mask_full, past_key_values=prompt.past_key_values, use_cache=True,
                position_ids=_prepend_text_position_ids(positions, key_mask_full)[..., -suffix.size(1):],
            )
        oracle = reference(**{
            **request, "input_ids": full_ids, "mm_token_type_ids": mm_types, "attention_mask": key_mask_full,
        }, use_cache=False, output_attentions=True)
        accepted_query = prompt_length + 1
        # Poison the rejected cached suffix to catch a read beyond the causal cutoff.
        for layer in candidate.past_key_values.layers:
            layer.keys[..., accepted_query + 1:, :].fill_(torch.nan)
        _assert_eager_signal(observer.commit(accepted_query), oracle, image_rows, key_mask, accepted_query, accepted_query)
    finally:
        handle.remove()
    assert len(calls) == 2 and not any(call.get("output_attentions") for call in calls)


@torch.inference_mode()
def test_visual_route_filters_later_images_and_pads_fixed_slots():
    from vlm_dflash.serving.visual_round import VisualRoundConfig, VisualRoundObserver

    target, request = _tiny_model(), _two_image_trunk()
    image_rows = request["input_ids"][0].eq(target.config.image_token_id)
    observer = VisualRoundObserver(target, VisualRoundConfig((0,), top_k=6, sink_tokens=2, key_chunk_size=4),
                                   image_rows)
    with observer.observe(0, image_rows.numel()):
        target(**request, use_cache=True, logits_to_keep=1)
    # Cutoff falls inside the first image and inside a streamed key chunk.
    signal = observer.commit(4)
    assert signal.slots.tolist() == [[2, 3, 4, -1, -1, -1]]
    assert signal.slot_scores[0, :3].min() > 0 and signal.slot_scores[0, 3:].eq(0).all()
    assert signal.visual_mass.item() == pytest.approx(float(signal.slot_scores.sum()))

    # Taking the tail alone bounds retained prompt Q storage, and the observer
    # must not read a queried position dropped by that capture mode.
    with observer.observe(0, image_rows.numel(), tail_only=True):
        target(**request, use_cache=True, logits_to_keep=1)
    with pytest.raises(ValueError, match="latest verifier"):
        observer.commit(4)


@torch.inference_mode()
def test_packed_visual_readout_matches_a_literal_non_spine_target_prefix():
    from vlm_dflash.serving.proposal_tree import ProposalTree
    from vlm_dflash.serving.visual_round import VisualRoundConfig, VisualRoundObserver
    from vlm_dflash.target.proposal_tree import (
        packed_tree_inputs,
        tree_prompt_positions,
    )

    target, request = _tiny_model(), _two_image_trunk()
    eager = deepcopy(target)
    eager.set_attn_implementation("eager")
    prompt = request["input_ids"]
    prefix = prompt.size(1)
    image_rows = prompt[0].eq(target.config.image_token_id)
    key_mask = request["attention_mask"][0].bool()
    observer = VisualRoundObserver(target, VisualRoundConfig((0, 2), 3, 1, 4), image_rows, key_mask)
    positions = tree_prompt_positions(target, prompt, request)
    state = target(**request, position_ids=positions, use_cache=True, logits_to_keep=1)
    tree = ProposalTree(torch.tensor([[7, 2, 3, 4, 3, 5]]), (-1, 0, 1, 0, 3, 1), (0, 1, 2, 1, 2, 2))
    packed = packed_tree_inputs(tree, root_position=positions[..., -1:] + 1, prefix_length=prefix, dtype=target.dtype)
    with observer.observe(prefix, len(tree.parents), packed=True):
        result = target(**packed, past_key_values=state.past_key_values, use_cache=True)
    path = (0, 3, 4)
    for layer in result.past_key_values.layers:
        layer.keys[..., prefix + torch.tensor([1, 2, 5]), :] = torch.nan
    expected_ids = torch.cat((prompt, tree.token_ids[:, path]), dim=1)
    reference = eager(**{
        **request, "input_ids": expected_ids, "attention_mask": torch.ones_like(expected_ids),
        "mm_token_type_ids": expected_ids.eq(target.config.image_token_id).long(),
    }, use_cache=False, output_attentions=True)
    with pytest.raises(ValueError, match="accepted tree path"):
        observer.commit(prefix + path[-1])
    _assert_eager_signal(observer.commit_tree(path), reference, image_rows, key_mask, prefix + len(path) - 1, -1)


@pytest.mark.parametrize("mode, target_round_widths", [
    ("parallel", [4]), ("sequential", [1, 1]), ("strict", [4, 1, 1]),
])
@torch.inference_mode()
def test_generation_routes_from_the_actual_retained_verification(mode, target_round_widths, monkeypatch):
    from tests.test_shared_visual_proposer import tiny_draft
    from vlm_dflash.serving.visual_round import VisualRoundConfig

    target, draft, request = _tiny_model(), tiny_draft(), _two_image_trunk()
    prefix = request["input_ids"]
    prompt_length, generated = prefix.size(1), 8
    greedy = target.generate(**request, max_new_tokens=generated + draft.block_size, do_sample=False,
                             eos_token_id=None, pad_token_id=0)
    eager = deepcopy(target)
    eager.set_attn_implementation("eager")
    reference = eager(**{
        **request,
        "input_ids": greedy[:, :prompt_length + generated],
        "attention_mask": torch.ones(1, prompt_length + generated, dtype=torch.long),
        "mm_token_type_ids": torch.nn.functional.pad(request["mm_token_type_ids"], (0, generated)),
    }, output_attentions=True, use_cache=False)

    draft_calls, target_calls = [], []

    def track_draft(_, args, kwargs):
        position = int(kwargs["position_ids"][0, -draft.block_size])
        slots = kwargs["borrowed_visual_kv"].slots[0].tolist()
        draft_calls.append((position, slots))

    def track_target(_, args, kwargs, output):
        width = args[0].size(1)
        target_calls.append(width)
        assert not kwargs.get("output_attentions")
        if width == draft.block_size:
            # In strict mode none of this forward can supply the next signal.
            # In ordinary parallel verification the last two keys are rejected.
            rejected = width if mode == "strict" else width - 2
            for layer in output.past_key_values.layers:
                layer.keys[..., -rejected:, :].fill_(torch.nan)

    def propose(_, draft_hidden, block):
        start, _ = draft_calls[-1]
        tokens = greedy[:, start + 1:start + draft.block_size].clone()
        tokens[0, 1] = (tokens[0, 1] + 1) % target.config.text_config.vocab_size
        return tokens

    monkeypatch.setattr(draft, "_sample_draft_tokens", propose)
    draft_hook = draft.register_forward_pre_hook(track_draft, with_kwargs=True)
    target_hook = target.register_forward_hook(track_target, with_kwargs=True)
    try:
        tokens, stats = draft.spec_generate(
            target, prefix, generated, None, temperature=0, return_stats=True,
            target_kwargs={key: value for key, value in request.items() if key != "input_ids"},
            borrowed_visual_layers=(2, 0), visual_round_config=VisualRoundConfig((0, 2), 3, 1, 4),
            sequential_target_verification=mode == "sequential",
            strict_parallel_margin=1e6 if mode == "strict" else None,
        )
    finally:
        draft_hook.remove()
        target_hook.remove()

    torch.testing.assert_close(tokens, greedy[:, :prompt_length + generated], rtol=0, atol=0)
    assert target_calls == [prompt_length] + target_round_widths * 4
    assert stats["target_forward_calls"] == len(target_calls)
    assert stats["strict_fallback_rounds"] == (4 if mode == "strict" else 0)
    assert stats["visual_readout_seconds"] > 0
    image_rows, key_mask = prefix[0].eq(target.config.image_token_id), request["attention_mask"][0].bool()
    assert [pos for pos, _ in draft_calls] == list(range(prompt_length, prompt_length + generated, 2))
    for event, (start, slots) in zip(stats["acceptance_events"], draft_calls, strict=True):
        expected_mass, expected_slots, _ = _eager_route(reference, image_rows, key_mask, start - 1, start - 1)
        assert event["accepted_tokens"] == 1 and event["visual_query_position"] == start - 1
        assert event["prior_visual_mass"] == pytest.approx(float(expected_mass), rel=2e-5, abs=2e-6)
        assert slots == event["visual_slots"] == expected_slots.tolist()


@torch.inference_mode()
def test_calibrated_policy_reads_the_live_prior_mass_with_draft_margins():
    from tests.test_shared_visual_proposer import tiny_draft
    from vlm_dflash.serving.calibrated_verification import (
        VerificationObservation,
        VerificationRequest,
        VerifierCostProfile,
        fit_verification_calibration,
        select_verification_widths,
    )
    from vlm_dflash.serving.visual_round import VisualRoundConfig

    target, draft, request = _tiny_model(), tiny_draft(), _two_image_trunk()
    prefix = request["input_ids"]
    greedy = target.generate(**request, max_new_tokens=6, do_sample=False, eos_token_id=None, pad_token_id=0)
    calibration = fit_verification_calibration(
        [VerificationObservation(.4, .01, 3, 3)], calibration_id="calibration-fixture", min_at_risk=1,
    )
    profile = VerifierCostProfile("cpu", 1, "tiny", "profile-fixture", {0: 4., 1: 1., 2: 9., 3: 16.})
    requests, widths = [], []

    def policy(margins, offered, prior_visual_mass):
        live = VerificationRequest(prior_visual_mass, margins[0], 0, offered)
        requests.append(live)
        selection = select_verification_widths(
            calibration, [live], capacity=offered, profile=profile, hardware="cpu", context_bucket="tiny",
        )
        widths.append(selection.allocation.widths[0])
        return widths[-1]

    tokens, stats = draft.spec_generate(
        target, prefix, 6, None, temperature=0, return_stats=True,
        target_kwargs={key: value for key, value in request.items() if key != "input_ids"},
        visual_round_config=VisualRoundConfig((0, 2), 3, 1, 4), visual_verification_policy=policy,
        capture_verification_margins=True,
    )
    torch.testing.assert_close(tokens, greedy, rtol=0, atol=0)
    assert stats["target_forward_calls"] == len(requests) + 1
    events = stats["acceptance_events"]
    assert [event["draft_tokens"] for event in events] == widths
    assert 1 in widths and all(width in (0, 1) for width in widths)
    for event, live in zip(events, requests, strict=True):
        assert 0 < event["prior_visual_mass"] < 1
        assert event["prior_visual_mass"] == live.prior_visual_mass
        if event["draft_tokens"]:
            assert event["draft_margins"][0] == live.first_slot_margin
