"""Check hybrid probe summaries against native dense HF attention and logits."""

import copy
from importlib import import_module

import pytest
import torch

from tests.test_branch_scoring import _two_image_trunk
from tests.test_branch_scoring_gdn import _hybrid_model
from tests.test_single_pass_visual_probe import _finalize, _prepared, _text_forward, _tiny_model
from vlm_dflash.target.visual_probe import SinglePassVisualProbe, visual_probe_from_config


def _settings(model_type, layer_ids):
    cfg = {"capture": {"visual_probe": {"layer_ids": layer_ids, "top_k": 9, "query_chunk_size": 2,
                                         "entropy_chunk_size": 3}}}
    contract = {
        "target": {"model_type": model_type, "model_fingerprint": "target", "processor_fingerprint": "processor"},
        "text": {"num_target_layers": 4},
    }
    return visual_probe_from_config(cfg, contract)


@torch.inference_mode()
@pytest.mark.parametrize("moe", [False, True])
def test_hybrid_probe_matches_eager_multimodal_oracle_in_a_single_forward(moe):
    model = _hybrid_model(moe, layer_types=["linear_attention", "full_attention"] * 2, partial_rotary_factor=0.5)
    reference = copy.deepcopy(model)
    reference.set_attn_implementation("eager")
    config = _settings(model.config.model_type, [1, 3])
    trunk = _two_image_trunk()
    two_images = {
        "inputs": trunk, "full_ids": trunk["input_ids"][0], "allow_multi_span": True,
        "sample_id": "two-images", "probe_positions": torch.tensor([0, 7, 8, 16]),
        "meta": {"sample_id": "two-images", "prompt_len": 16, "answer_len": 2},
    }
    rows = [two_images, _prepared([61, 60, 60, 60, 60, 62, 5], [13, 14])]
    baseline = _finalize(model, rows)
    calls, vision_calls, head_rows = [], [], []

    def record_head(module, args):
        if args[0].ndim == 2:
            head_rows.append(len(args[0]))

    target = model.register_forward_pre_hook(lambda m, args, kw: calls.append(kw), with_kwargs=True)
    vision = model.model.visual.register_forward_pre_hook(lambda *args: vision_calls.append(1))
    head = model.lm_head.register_forward_pre_hook(record_head)
    try:
        actual = _finalize(model, rows, config)
    finally:
        head.remove()
        vision.remove()
        target.remove()

    assert len(calls) == len(vision_calls) == 1
    assert calls[0]["logits_to_keep"] == 1 and not calls[0].get("output_attentions")
    assert head_rows == [3, 1, 2]
    dense = reference(**{**calls[0], "logits_to_keep": 0, "output_attentions": True})
    assert len(dense.attentions) == 2  # Native HF returns only the full-attention layers.
    manifest = config.manifest()
    assert manifest["model_type"] == model.config.model_type
    assert manifest["format"] == "vlm-dflash-qwen35-visual-probe-v1"
    assert manifest["layer_ids"] == [1, 3] and manifest["entropy_chunk_size"] == 3
    assert (actual[0]["position3"][1] != actual[0]["position3"][2]).any()
    for index, (row, record, plain) in enumerate(zip(rows, actual, baseline, strict=True)):
        torch.testing.assert_close(record["hidden"], plain["hidden"], rtol=0, atol=0)
        assert record["visual_probe_fingerprint"] == manifest["fingerprint"]
        assert record["visual_probe"] == manifest
        positions = record["probe_positions"].long()
        images = row["full_ids"].eq(60).nonzero().flatten()
        probs = torch.stack(dense.attentions).mean((0, 2))[index][positions][:, images]
        torch.testing.assert_close(record["visual_mass"], probs.sum(-1))
        entropy = torch.distributions.Categorical(logits=dense.logits[index, positions]).entropy()
        torch.testing.assert_close(record["target_entropy"], entropy)
        for offset, position in enumerate(positions):
            visible = images <= position
            scores = probs[offset, visible]
            order = scores.argsort(descending=True, stable=True)
            width = len(order)
            torch.testing.assert_close(record["visual_topk_indices"][offset, :width].long(), images[visible][order])
            torch.testing.assert_close(record["visual_topk_scores"][offset, :width], scores[order])
            assert (record["visual_topk_indices"][offset, width:] == -1).all()
            assert (record["visual_topk_scores"][offset, width:] == 0).all()


@pytest.mark.parametrize("moe", [False, True])
def test_hybrid_visual_probe_rejects_a_gated_delta_layer(moe):
    model = _hybrid_model(moe)
    config = _settings(model.config.model_type, [0, 1])
    with pytest.raises(ValueError, match=r"layer 0 uses Gated DeltaNet.*full-attention"):
        _finalize(model, [_prepared([61, 60, 60, 60, 60, 62, 5], [9])], config)


def test_nested_text_probes_keep_hf_modeling_registries_independent():
    models = [_tiny_model(), _hybrid_model(), _hybrid_model(True)]
    modules = [import_module(f"transformers.models.{name}.modeling_{name}") for name in
               ("qwen3_vl", "qwen3_5", "qwen3_5_moe")]
    original = [module.ALL_ATTENTION_FUNCTIONS for module in modules]
    ids = [[1, 2, 3], [3, 4, 5, 6], [5, 6, 7, 8, 9]]
    probes = [SinglePassVisualProbe(
        _settings(model.config.model_type, [layer]), [[len(row) - 1]], [torch.arange(2)], [torch.ones(len(row))],
    ) for model, layer, row in zip(models, (0, 1, 1), ids, strict=True)]
    with probes[0].observe(models[0]), probes[1].observe(models[1]), probes[2].observe(models[2]):
        hidden = [_text_forward(model, row) for model, row in zip(models, ids, strict=True)]
    for model, probe, result, row in zip(models, probes, hidden, ids, strict=True):
        actual = probe.records(model, result)[0]
        assert actual["probe_positions"].tolist() == [len(row) - 1]
        assert 0 < actual["visual_mass"].item() < 1
    assert all(module.ALL_ATTENTION_FUNCTIONS is identity for module, identity in zip(modules, original, strict=True))
