"""Capture native Qwen3-VL video features with the target's MRoPE layout."""

import pytest
import torch

from tests.test_single_pass_visual_probe import _prepared, _tiny_model
from vlm_dflash.adapters import adapter_for_model
from vlm_dflash.target.sample_capture import (
    extend_mm_token_type_ids,
    forward_and_capture,
    forward_and_capture_batch,
)
from vlm_dflash.target.visual_probe import VisualProbeConfig


def _video_row(temporal, *, width=4, answer=(8, 9, 10)):
    height = 4
    prefix = [1]
    for frame in range(temporal):
        prefix.extend([20 + frame, 61, *([63] * (height * width // 4)), 62])
    prefix.append(4)
    ids = torch.tensor([prefix])
    patches = temporal * height * width
    return {
        "inputs": {
            "input_ids": ids,
            "mm_token_type_ids": 2 * ids.eq(63).long(),
            "video_grid_thw": torch.tensor([[temporal, height, width]]),
            "pixel_values_videos": torch.linspace(0, 1, patches * 96).reshape(patches, 96),
        },
        "full_ids": torch.tensor([*prefix, *answer]),
    }


@torch.inference_mode()
def test_qwen3vl_ragged_video_capture_matches_native_mrope_and_individual_features():
    model = _tiny_model()
    rows = [_video_row(2), _video_row(1, width=2, answer=(11,))]
    options = {"layer_ids": [0, 1], "image_token_id": 60, "dtype": torch.float32, "merge_size": 2,
               "store_final_hidden": True}
    records = forward_and_capture_batch(model, rows, **options)
    assert [record["video_spans"] for record in records] == [[(3, 6), (10, 13)], [(3, 4)]]

    for row, record, expected_count in zip(rows, records, (8, 2), strict=True):
        single = forward_and_capture(model, row["inputs"], row["full_ids"], **options)
        ids = row["full_ids"].unsqueeze(0)
        positions = model.model.compute_3d_position_ids(
            input_ids=ids, inputs_embeds=None, attention_mask=torch.ones_like(ids),
            video_grid_thw=row["inputs"]["video_grid_thw"],
            mm_token_type_ids=extend_mm_token_type_ids(row["inputs"]["mm_token_type_ids"], ids.shape[1]),
        )
        assert record["n_video_tokens"] == record["n_video_tokens_expected"] == expected_count
        assert record["n_videos"] == 1 and record["video_token_counts_expected"] == [expected_count]
        assert record["n_image_tokens"] == 0 and record["n_image_tokens_expected"] is None
        assert record["image_span"] == record["video_spans"][0]
        torch.testing.assert_close(record["position3"], positions[:, 0].to(torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(record["hidden"], single["hidden"])
        torch.testing.assert_close(record["final_hidden"], single["final_hidden"])


@torch.inference_mode()
def test_qwen3vl_image_borrowed_capture_matches_text_taps_and_native_kv_layout():
    model = _tiny_model()
    row = _prepared([61, 60, 60, 60, 60, 62, 5], [9, 10])
    layers = [0, 2]
    record = forward_and_capture(
        model, row["inputs"], row["full_ids"], layers, 60, torch.float32, merge_size=2,
        hidden_capture="selected", borrowed_visual_layers=layers,
    )
    full = forward_and_capture(
        model, row["inputs"], row["full_ids"], layers, 60, torch.float32, merge_size=2,
        hidden_capture="selected",
    )
    visual = row["full_ids"].eq(60).nonzero().flatten()
    text = row["full_ids"].ne(60).nonzero().flatten()
    assert record["visual_positions"].tolist() == visual.tolist()
    assert record["text_positions"].tolist() == text.tolist()
    assert set(record["visual_kv"]) == set(layers)
    key = record["visual_kv"][layers[0]][0]
    text_cfg = model.config.text_config
    assert key.shape == (visual.numel(), text_cfg.num_key_value_heads, text_cfg.head_dim)
    assert record["text_hidden"].shape == (text.numel(), text_cfg.hidden_size * len(layers))
    assert torch.isfinite(key).all() and torch.isfinite(record["text_hidden"]).all()
    torch.testing.assert_close(record["text_hidden"], full["hidden"].index_select(0, text), rtol=0, atol=0)


def test_video_probe_ranks_video_placeholder_positions():
    model = _tiny_model()
    row = _video_row(2)
    positions = torch.arange(row["inputs"]["input_ids"].numel() - 1, row["full_ids"].numel() - 1)
    record = forward_and_capture(
        model, row["inputs"], row["full_ids"], [0], 60, torch.float32, merge_size=2,
        visual_probe=VisualProbeConfig(layer_ids=(0,), top_k=3), probe_positions=positions,
    )
    selected = record["visual_topk_indices"].long()
    assert selected.shape == (len(positions), 3) and (selected >= 0).all()
    assert (row["full_ids"][selected] == model.config.video_token_id).all()


@pytest.mark.parametrize("store_final,with_probe", [(False, False), (True, False), (False, True)])
def test_selected_capture_reproduces_native_layers_for_ragged_video(store_final, with_probe):
    model = _tiny_model()
    rows = [_video_row(2), _video_row(1, width=2, answer=(11,))]
    for row in rows:
        prompt = row["inputs"]["input_ids"].numel()
        row["probe_positions"] = torch.arange(prompt - 1, row["full_ids"].numel() - 1)
    # An early DeepStack layer and the final normalized layer must both follow
    # the native hidden_states indexing, in the requested order.
    layers = [2, 0] if not with_probe else [1, 0]
    probe = VisualProbeConfig(layer_ids=(0, 2), top_k=2) if with_probe else None
    opts = {"merge_size": 2, "store_final_hidden": store_final, "visual_probe": probe}
    baseline = forward_and_capture_batch(model, rows, layers, 60, torch.float32, **opts)
    seen = []
    language = model.model.language_model
    with language.register_forward_hook(lambda _m, _a, out: seen.append(out.hidden_states)):
        selected = forward_and_capture_batch(
            model, rows, layers, 60, torch.float32, hidden_capture="selected", **opts,
        )
    assert seen == [None]
    assert len(selected) == len(baseline)
    for found, expected in zip(selected, baseline, strict=True):
        assert found.keys() == expected.keys()
        for key, value in expected.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(found[key], value, rtol=0, atol=0)
            else:
                assert found[key] == value


def test_selected_capture_removes_hooks_on_failed_forward():
    model = _tiny_model()
    row = _video_row(1)
    language = model.model.language_model
    observed = [language, *language.layers]
    original = [tuple(module._forward_hooks) for module in observed]
    adapter = adapter_for_model(model)

    def fail(*_args):
        raise RuntimeError("forced after the selected layer")

    with language.layers[1].register_forward_pre_hook(fail):
        with pytest.raises(RuntimeError, match="forced after the selected layer"):
            forward_and_capture(
                model, row["inputs"], row["full_ids"], [0], 60, torch.float32,
                merge_size=2, hidden_capture="selected",
            )
        with pytest.raises(RuntimeError, match="forced after the selected layer"):
            with adapter.capture_hidden_layers(model, [0]) as partial:
                language(input_ids=torch.tensor([[1, 2, 3]]), output_hidden_states=False, use_cache=False)
        assert not partial
    assert [tuple(module._forward_hooks) for module in observed] == original


def test_nested_selected_capture_keeps_each_forward_separate():
    model = _tiny_model()
    language = model.model.language_model
    adapter = adapter_for_model(model)
    opts = {"output_hidden_states": False, "use_cache": False}
    with adapter.capture_hidden_layers(model, [0]) as outer:
        with adapter.capture_hidden_layers(model, [1]) as inner:
            language(input_ids=torch.tensor([[3, 8, 9]]), **opts)
        assert not outer and inner.keys() == {1}
        language(input_ids=torch.tensor([[1, 4, 5, 6]]), **opts)
    assert outer.keys() == {0} and outer[0].shape[1] == 4 and inner[1].shape[1] == 3


@pytest.mark.parametrize("case", ("mixed batch", "mixed row", "missing tensors", "wrong count", "wrong spans"))
def test_video_capture_rejects_inconsistent_media_before_forward(case):
    model = _tiny_model()
    video = _video_row(2)
    image = _prepared([61, 60, 60, 60, 60, 62, 5], [11])
    rows = [video]
    if case == "mixed batch":
        rows.append(image)
        message = "video-only"
    elif case == "mixed row":
        video["inputs"]["pixel_values"] = image["inputs"]["pixel_values"]
        message = "video-only"
    elif case == "missing tensors":
        video["inputs"].pop("pixel_values_videos")
        message = "pixel_values_videos"
    elif case == "wrong count":
        video["full_ids"][3] = 2
        video["inputs"]["mm_token_type_ids"][0, 3] = 0
        message = "Video token count mismatch"
    else:
        video["full_ids"][[3, 14]] = torch.tensor([2, 63])
        video["inputs"]["mm_token_type_ids"][0, [3, 14]] = torch.tensor([0, 2])
        message = "Video token spans"

    calls = []
    handle = model.register_forward_pre_hook(lambda *_: calls.append(True))
    try:
        with pytest.raises(ValueError, match=message):
            forward_and_capture_batch(model, rows, [0], 60, torch.float32, merge_size=2)
    finally:
        handle.remove()
    assert calls == []
