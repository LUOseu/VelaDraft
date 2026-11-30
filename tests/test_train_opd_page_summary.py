from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.test_branch_scoring import _tiny_model, _two_image_trunk
from tests.test_shared_visual_proposer import tiny_draft


def test_hf_page_summary_uses_only_historical_text_queries_in_one_prefill(monkeypatch):
    from vlm_dflash.target.branch_scoring import AnchorPageSummaryConfig, prefill_page_summary_route
    from vlm_dflash.target.visual_probe import SinglePassVisualProbe

    model, trunk = _tiny_model(), _two_image_trunk()
    anchors = torch.tensor([16, 8, 6, 0, 15])
    captured, forwards, head_calls = [], [], []
    observe_layer = SinglePassVisualProbe._observe_layer

    def observe(probe, layer, query, key, scale):
        captured.append((layer, probe.positions[0].tolist()))
        return observe_layer(probe, layer, query, key, scale)

    monkeypatch.setattr(SinglePassVisualProbe, "_observe_layer", observe)
    with (
        model.model.language_model.register_forward_pre_hook(lambda *_: forwards.append(1)),
        model.lm_head.register_forward_pre_hook(lambda *_: head_calls.append(1)),
    ):
        state = prefill_page_summary_route(model, trunk, anchors, AnchorPageSummaryConfig(layer=1, budget=6))
    assert forwards == [1] and head_calls == []
    assert captured == [(1, [7, 14, 15])]
    routes = state.anchor_visual_routes.for_anchors(anchors)
    assert routes.tolist() == [
        [2, 3, 4, 5, 10, 11], [2, 3, 4, 5, -1, -1], [-1] * 6, [-1] * 6, [2, 3, 4, 5, 10, 11],
    ]
    coords, _ = model.model.get_rope_index(
        trunk["input_ids"], trunk["mm_token_type_ids"], image_grid_thw=trunk["image_grid_thw"],
    )
    torch.testing.assert_close(state.position_ids, coords)


@pytest.mark.parametrize("mode", ["projected", "routed", "borrowed"])
def test_page_summary_packed_masks_match_independent_anchor_rows(mode):
    from vlm_dflash.dflash.post_attention_value_bridge import configure_pavb
    from vlm_dflash.dflash.train_opd import _borrowed_anchor_states, _projected_anchor_states
    from vlm_dflash.serving.shared_visual_proposer import _draft_round
    from vlm_dflash.target.branch_scoring import AnchorVisualRoutes, prefill_branch_teacher

    model, draft, trunk = _tiny_model(), tiny_draft().train(), _two_image_trunk()
    ids, anchors = trunk["input_ids"], torch.tensor([16, 8, 1])
    state = replace(prefill_branch_teacher(model, trunk), anchor_visual_routes=AnchorVisualRoutes(
        torch.tensor([1, 8, 16]), torch.tensor([[-1, -1], [4, 5], [2, 10]]),
    ))
    if mode == "borrowed":
        mapping = [2, 0]
        configure_pavb(draft, "per_head", mapping)
        options = {"target_layer_ids": mapping, "visual_selection": "page_summary", "visual_budget": 2}
        expected = _borrowed_anchor_states(draft, model, state, ids, anchors, horizon=3, options=options)
        actual = _borrowed_anchor_states(
            draft, model, state, ids, anchors, horizon=3, options={**options, "anchor_execution": "packed"},
        )
        assert draft.layers[0].self_attn.last_attention_backend_info["effective_backend"] == "pavb_reference"
    else:
        expected = []
        for anchor, selected in zip(anchors.tolist(), ([2, 10], [4, 5], []), strict=True):
            text = state.text_mask[:anchor].nonzero().flatten()
            context = torch.cat((text, ids.new_tensor(selected))).sort().values
            expected.append(_draft_round(draft, model, state, ids, anchor, context)[:, 1:])
        expected = torch.cat(expected)
        actual = _projected_anchor_states(
            draft, model, state, ids, anchors, horizon=3, budget=2, selection="page_summary",
            routed_attention=mode == "routed",
        )
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)
    actual[..., :5].square().mean().backward()
    assert draft.fc.weight.grad.norm() > 0
    assert all(param.grad is None for param in model.parameters())


def test_page_summary_on_policy_reuses_prefill_for_the_branch_teacher():
    from vlm_dflash.dflash.train_opd import _objective
    from vlm_dflash.target.branch_scoring import AnchorPageSummaryConfig

    model, draft, trunk = _tiny_model(), tiny_draft().train(), _two_image_trunk()
    args = SimpleNamespace(
        objective="on_policy_tv", anchors=2, horizon=3, edr_visual_priority=0., branches=2,
        chunk_rows=2, temperature=1., visual_selection="page_summary",
    )
    vision_calls, decoder_calls = [], []
    with (
        model.model.visual.register_forward_pre_hook(lambda *_: vision_calls.append(1)),
        model.model.language_model.register_forward_pre_hook(lambda *_: decoder_calls.append(1)),
    ):
        loss, stats = _objective(
            model, draft, trunk, torch.tensor([8, 16]), args, torch.Generator().manual_seed(5),
            None, "tree", "sdpa", "atomic", page_summary=AnchorPageSummaryConfig(layer=1, budget=6),
            borrowed_visual={"target_layer_ids": [2, 0], "visual_budget": 6, "visual_selection": "page_summary",
                             "anchor_execution": "packed"},
        )
    assert vision_calls == [1] and decoder_calls == [1, 1]
    assert stats["branch_rows"] == 4
    loss.backward()
    assert draft.fc.weight.grad.norm() > 0


def test_host_prefill_cache_accounts_for_and_restores_anchor_routes(tmp_path):
    from vlm_dflash.target.branch_scoring import AnchorPageSummaryConfig, prefill_page_summary_route
    from vlm_dflash.target.teacher_prefill_cache import VideoTeacherPrefillCache, video_file_stamp

    model, trunk = _tiny_model(), _two_image_trunk()
    anchors = torch.tensor([8, 16])
    state = prefill_page_summary_route(model, trunk, anchors, AnchorPageSummaryConfig(layer=1, budget=6))
    row = {key: tmp_path / key for key in ("frames", "media_metadata", "capture_summary")}
    for path in row.values():
        path.write_bytes(b"stamp")
    row["id"] = "cached"
    prepared = {"cache_source_stamp": video_file_stamp(row), "full_ids": state.input_ids[0],
                "meta": {"loss_mask": torch.ones_like(state.text_mask)}}
    cache = VideoTeacherPrefillCache(1 << 20)
    assert cache.save(row, prepared, replace(state, anchor_visual_routes=None), None) == "stored"
    initial = cache.used_bytes
    assert cache.save(row, prepared, state, None) == "stored"
    assert cache.used_bytes - initial == sum(t.numel() * t.element_size() for t in state.anchor_visual_routes)
    restored, _ = cache.get(row).restore(model, state.input_ids.device)
    torch.testing.assert_close(restored.anchor_visual_routes.for_anchors(anchors), state.anchor_visual_routes.rows)


def test_page_summary_stage_one_cache_is_shared_with_pavb_distillation(tmp_path):
    from transformers import Qwen3VLForConditionalGeneration

    from tests.test_train_opd_gdn import _write_opd_inputs
    from vlm_dflash.cli import main
    from vlm_dflash.utils import read_json, read_jsonl, sha256_file

    config = _tiny_model().config
    config.text_config.num_hidden_layers = 5
    config.text_config.vocab_size = 65
    args = _write_opd_inputs(tmp_path, Qwen3VLForConditionalGeneration(config).eval(), dtype="float32", draft_layers=2)
    cache = tmp_path / "reference-cache"
    base = args + [
        "--objective", "reference_ce", "--set", "drafter.attention_backend=sdpa", "--teacher-hidden-capture", "selected",
        "--save-weights-only", "--reference-prefill-cache", str(cache), "--reference-cache-final-hidden",
        "--visual-route-layers", "2", "4", "--visual-selection", "page_summary", "--visual-summary-layer", "3",
        "--visual-summary-page-size", "64", "--visual-summary-stride", "2",
    ]
    projected = ["--projected-visual-budget", "2"]
    borrowed = ["--borrowed-visual-layers", "2", "4", "--borrowed-visual-budget", "2",
                "--borrowed-anchor-execution", "packed", "--pavb-mode", "per_head",
                "--pavb-trainable", "bridge", "--pavb-distill"]
    with pytest.raises(ValueError, match="Per-anchor page routes require gathered borrowed attention"):
        main(base + borrowed + ["--borrowed-frozen-visual-backward", "--run-dir", str(tmp_path / "unsupported")])
    assert main(base + projected + ["--prepare-reference-prefill-cache", "--run-dir", str(tmp_path / "extract")]) == 0
    manifest = cache / "manifest.json"
    data = read_json(manifest)
    assert data["identity"]["include_final_hidden"] and data["identity"]["page_summary"]["layer"] == 3
    for name, flags in (("projected", projected + ["--reference-kl-weight", "0.3"]), ("borrowed", borrowed)):
        run = tmp_path / name / "train"
        assert main(base + flags + ["--run-dir", str(run.parent)]) == 0
        summary = read_json(run / "train_summary.json")
        assert summary["run"]["options"]["reference_prefill_cache_sha256"] == sha256_file(manifest)
        batches = [batch for step in read_jsonl(run / "train_log.jsonl") for batch in step["micro_batches"]]
        assert all(batch["teacher_prefill_cache"] == "hit" for batch in batches)
        if name == "borrowed":
            assert all(batch["pavb_visual_mse"] > 0 for batch in batches)
    with pytest.raises(ValueError, match="does not match"):
        main(base + projected + ["--visual-summary-page-size", "32", "--run-dir", str(tmp_path / "wrong-settings")])
