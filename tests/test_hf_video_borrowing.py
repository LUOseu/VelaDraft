"""Native Qwen3-VL video prefill, observation, and draft cache ownership."""

import pytest
import torch

from tests.test_branch_scoring import _two_image_trunk
from tests.test_shared_visual_proposer import tiny_draft
from tests.test_single_pass_visual_probe import _tiny_model
from tests.test_video_feature_capture import _video_row
from vlm_dflash.adapters import adapter_for_model
from vlm_dflash.serving import shared_visual_proposer as impl
from vlm_dflash.serving.visual_round import VisualRoundConfig
from vlm_dflash.target.branch_scoring import prefill_branch_teacher


def test_qwen3vl_eval_adapter_passes_native_video_pixels_and_grid():
    model = _tiny_model()
    inputs = _video_row(2)["inputs"]
    kwargs = adapter_for_model(model).forward_kwargs_from_inputs(inputs)
    assert set(kwargs) == {"mm_token_type_ids", "video_grid_thw", "pixel_values_videos"}
    assert all(kwargs[key] is inputs[key] for key in kwargs)


@pytest.mark.parametrize(
    ("borrow", "observe", "include_images"),
    [(True, False, False), (True, True, False), (False, True, False), (True, False, True)],
    ids=("borrow-all", "borrow-live", "observe-projected", "borrow-mixed-media"),
)
@torch.inference_mode()
def test_qwen3vl_video_decode_routes_native_slots_and_keeps_draft_cache_text_only(
    monkeypatch, borrow, observe, include_images,
):
    target, draft = _tiny_model(), tiny_draft()
    request = _video_row(2)["inputs"]
    if include_images:
        images = _two_image_trunk()
        for key in ("input_ids", "mm_token_type_ids"):
            request[key] = torch.cat((images[key], request[key]), dim=1)
        for key in ("pixel_values", "image_grid_thw"):
            request[key] = images[key]
    ids = request["input_ids"]
    kwargs = adapter_for_model(target).forward_kwargs_from_inputs(request)
    visual = ids[0].eq(target.config.video_token_id) | ids[0].eq(target.config.image_token_id)
    visual_positions = visual.nonzero().flatten().tolist()
    mapping = (2, 0)
    generated = 8
    greedy = target.generate(**request, max_new_tokens=generated, do_sample=False, eos_token_id=None, pad_token_id=0)
    native_calls = []
    native_cache = None

    def track_target(_, _args, output):
        nonlocal native_cache
        native_cache = output.past_key_values

    kernel = impl._resolved_visual_kv_attention

    def track_kernel(query, key, value, slots, local_key, local_value, **options):
        source = native_cache.layers[mapping[len(native_calls) % len(mapping)]]
        assert (key.data_ptr(), value.data_ptr()) == (source.keys.data_ptr(), source.values.data_ptr())
        native_calls.append((key.size(1), local_key.size(2), slots[0].tolist()))
        return kernel(query, key, value, slots, local_key, local_value, **options)

    monkeypatch.setattr(impl, "_resolved_visual_kv_attention", track_kernel)
    target_hook = target.register_forward_hook(track_target)
    try:
        actual, stats = draft.spec_generate(
            target, ids, generated, None, 0., target_kwargs=kwargs,
            return_stats=True, sequential_target_verification=True,
            borrowed_visual_layers=mapping if borrow else None,
            visual_round_config=VisualRoundConfig((0, 2), 3, 1, 4) if observe else None,
        )
    finally:
        target_hook.remove()

    torch.testing.assert_close(actual, greedy, rtol=0, atol=0)
    assert stats["verify_steps"] > 1
    if observe:
        for event in stats["acceptance_events"]:
            assert event["prior_visual_mass"] > 0
            assert len(event["visual_slots"]) == 3
            assert set(event["visual_slots"]) <= set(visual_positions)
    if borrow:
        assert len(native_calls) == len(mapping) * stats["verify_steps"]
        for index, (native_rows, local_rows, slots) in enumerate(native_calls):
            assert local_rows == native_rows - len(visual_positions) + draft.block_size
            expected_slots = stats["acceptance_events"][index // len(mapping)]["visual_slots"] if observe else visual_positions
            assert slots == expected_slots


@pytest.mark.parametrize("changed_position", (0, 2), ids=("was-text", "was-image"))
def test_single_round_rejects_video_placeholder_inserted_into_foreign_prefix(changed_position):
    target, draft = _tiny_model(), tiny_draft()
    request = _two_image_trunk()
    state = prefill_branch_teacher(target, request)
    ids = request["input_ids"].clone()
    ids[0, changed_position] = target.config.video_token_id
    with pytest.raises(ValueError, match="different visual positions"):
        impl.draft_with_borrowed_visual_kv(draft, target, state, ids, 8, (2, 0))
