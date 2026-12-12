import pytest
import torch

from tests.test_branch_scoring import _tiny_model, _two_image_trunk
from tests.test_shared_visual_proposer import tiny_draft
from vlm_dflash.adapters import adapter_for_model
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.utils import write_json, write_jsonl


def test_mapping_comparison_requires_an_explicit_alternative(monkeypatch, capsys):
    import sys
    from scripts import benchmark_shared_visual_generate as bench

    argv = ["bench", "--config", "cfg", "--dataset-run", "data", "--checkpoint", "weights", "--output", "out",
            "--arms", "borrowed_kv", "borrowed_candidate"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        bench.main()
    assert "requires --compare-target-layer-ids" in capsys.readouterr().err

    monkeypatch.setattr(sys, "argv", argv + ["--compare-target-layer-ids", "1", "16", "33"])
    monkeypatch.setattr(bench, "run", lambda args: args.compare_target_layer_ids)
    assert bench.main() == [1, 16, 33]


def test_heldout_panel_enforces_image_content_disjointness(tmp_path):
    from scripts.benchmark_shared_visual_generate import heldout_panel

    data = tmp_path / "data"
    media = data / "images"
    media.mkdir(parents=True)
    for name, content in (("train", b"a"), ("leaked", b"a"), ("heldout", b"b"), ("duplicate", b"b")):
        (media / name).write_bytes(content)
    write_json(data / "meta.json", {"media_dir": "images"})
    write_jsonl(data / "data.jsonl", [{"id": "train", "images": ["train"]}])
    write_jsonl(data / "val.jsonl", [{"id": "leaked", "images": ["leaked"]}])
    with pytest.raises(ValueError, match="training"):
        heldout_panel(tmp_path, 1)

    write_jsonl(data / "val.jsonl", [{"id": row, "images": [row]} for row in ("heldout", "duplicate")])
    panel, media_dir, provenance = heldout_panel(tmp_path, 1)
    assert media_dir == media
    assert [row["id"] for row, _ in panel] == ["heldout"]
    assert len(panel[0][1][0]["sha256"]) == 64
    assert len(provenance["validation_sha256"]) == 64
    all_unique, _, all_provenance = heldout_panel(tmp_path, None)
    assert all_unique == panel and all_provenance == provenance
    with pytest.raises(ValueError, match="distinct"):
        heldout_panel(tmp_path, 2)


@pytest.mark.parametrize("verification", ["parallel", "strict_parallel"])
def test_rollout_supports_parallel_target_verification(monkeypatch, verification):
    from scripts.benchmark_shared_visual_generate import measure_rollout
    from vlm_dflash.dflash import draft_model

    model, draft, inputs = _tiny_model(), tiny_draft(), _two_image_trunk()
    monkeypatch.setattr(draft_model, "_VERIFY_SDPA_BACKEND_SWITCH", draft_model.verify_sdpa_backend_switch_enabled())
    get_algorithm("dflash").configure_verify_backend(False)
    prompt_len = inputs["input_ids"].size(1)
    visual_positions = inputs["input_ids"][0].eq(model.config.image_token_id).nonzero().flatten()
    with torch.inference_mode():
        target_tokens = model.generate(**inputs, max_new_tokens=7, do_sample=False)[0, prompt_len:].tolist()
    prompt = dict(inputs=inputs, prompt_len=prompt_len, tokens=target_tokens)
    metrics = dict(max_new_tokens=7, stop_ids=[], visual_tokens=visual_positions.numel())
    sequential = measure_rollout(model, draft, adapter_for_model(model), prompt, **metrics)
    measured = measure_rollout(
        model, draft, adapter_for_model(model), prompt, **metrics, verification=verification,
        strict_parallel_margin=2.0,
    )
    assert sequential["token_exact"] and measured["token_exact"]
    assert measured["verification"] == verification
    assert measured["cache_geometry_verified"]
    assert measured["first_draft_cache_rows"] == sequential["first_draft_cache_rows"]
    if verification == "strict_parallel":
        assert measured["strict_parallel_margin"] == 2.0
        assert measured["strict_parallel_rounds"] >= measured["strict_fallback_rounds"] >= 0.0
    else:
        assert measured["strict_parallel_margin"] is None
    with pytest.raises(ValueError, match="positive strict_parallel_margin"):
        measure_rollout(model, draft, adapter_for_model(model), prompt, **metrics,
                        verification="strict_parallel", strict_parallel_margin=None)


def test_rollout_measures_exact_greedy_and_observes_text_only_cache(monkeypatch):
    from scripts.benchmark_shared_visual_generate import measure_rollout
    from vlm_dflash.dflash import draft_model

    model, draft, inputs = _tiny_model(), tiny_draft(), _two_image_trunk()
    monkeypatch.setattr(draft_model, "_VERIFY_SDPA_BACKEND_SWITCH", draft_model.verify_sdpa_backend_switch_enabled())
    get_algorithm("dflash").configure_verify_backend(False)
    stop_ids = []
    prompt_len = inputs["input_ids"].size(1)
    visual_positions = inputs["input_ids"][0].eq(model.config.image_token_id).nonzero().flatten()
    with torch.inference_mode():
        target_tokens = model.generate(**inputs, max_new_tokens=7, do_sample=False)[0, prompt_len:].tolist()
    prompt = dict(inputs=inputs, prompt_len=prompt_len, tokens=target_tokens)
    args = (model, draft, adapter_for_model(model), prompt)
    metrics = dict(max_new_tokens=7, stop_ids=stop_ids, visual_tokens=visual_positions.numel())
    projected = measure_rollout(*args, **metrics)
    borrowed = measure_rollout(*args, **metrics, borrowed_layers=(2, 0), borrowed_positions=visual_positions[1:3])
    assert projected["token_exact"] and borrowed["token_exact"]
    assert projected["wall_seconds"] > 0 and borrowed["wall_seconds"] > 0
    assert borrowed["peak_allocated_bytes"] is None
    assert projected["first_draft_cache_rows"] == [prompt_len + draft.block_size] * len(draft.layers)
    text_rows = prompt_len - visual_positions.numel()
    assert borrowed["first_draft_cache_rows"] == [text_rows + draft.block_size] * len(draft.layers)
    assert borrowed["cache_geometry_verified"]
    assert set(projected["draft_attention_backends"]) == {"sdpa"}
    assert set(borrowed["draft_attention_backends"]) == {"shared_visual_cpu"}

    gathered = measure_rollout(*args, **metrics, borrowed_layers=(2, 0), borrowed_positions=visual_positions[1:3],
                               borrowed_reference=True)
    assert gathered["token_exact"] and gathered["cache_geometry_verified"]
    assert gathered["first_draft_cache_rows"] == borrowed["first_draft_cache_rows"]
    assert set(gathered["draft_attention_backends"]) == {"gathered_sdpa"}

    positions = []

    def record_positions(_model, _args, kwargs):
        positions.append((kwargs["position_ids"], kwargs["multimodal_position_ids"]))

    keep = torch.ones(prompt_len + draft.block_size, dtype=torch.bool)
    keep[visual_positions] = False
    keep[visual_positions[1:3]] = True
    with draft.register_forward_pre_hook(record_positions, with_kwargs=True):
        trimmed = measure_rollout(*args, **metrics, projected_positions=visual_positions[1:3])
        actual = positions[0]
        positions.clear()
        all_visual = measure_rollout(*args, **metrics, projected_positions=visual_positions)
        full = positions[0]
    for absolute, reduced in zip(full, actual, strict=True):
        torch.testing.assert_close(reduced, absolute[..., keep])
    assert trimmed["token_exact"] and trimmed["cache_geometry_verified"]
    assert trimmed["first_draft_cache_rows"] == [text_rows + 2 + draft.block_size] * len(draft.layers)
    assert set(trimmed["draft_attention_backends"]) == {"sdpa"}

    for key in ("tokens", "acceptance_events", "first_draft_cache_rows"):
        assert all_visual[key] == projected[key]

    with pytest.raises(ValueError, match="distinct visual rows"):
        measure_rollout(*args, **metrics, projected_positions=visual_positions.new_tensor([0]))
