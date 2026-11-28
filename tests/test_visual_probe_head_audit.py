import numpy as np
import pytest
import torch

from vlm_dflash.target import visual_probe


def test_head_masses_use_full_causal_denominator_and_preserve_legacy_summaries():
    generator = torch.Generator().manual_seed(192)
    positions = torch.tensor([1, 3, 6])
    image_positions = torch.tensor([0, 2, 4, 6])
    key_mask = torch.tensor([False, True, True, True, True, True, True])
    layers, expected = [], []
    for scale in (0.4, 0.2):
        q = torch.randn(6, 7, 4, generator=generator)
        k = torch.randn(2, 7, 4, generator=generator)
        layers.append((q[:, positions], k, scale))
        keys = k.repeat_interleave(3, dim=0)
        logits = (q @ keys.transpose(-1, -2)) * scale
        visible = torch.ones(7, 7, dtype=torch.bool).tril() & key_mask
        probs = logits.masked_fill(~visible, -torch.inf)[:, positions].softmax(-1)
        expected.append(probs[:, :, image_positions].sum(-1).T)

    args = layers, positions, image_positions, key_mask
    legacy = visual_probe.summarize_visual_attention(*args, top_k=3, query_chunk_size=2)
    audit = visual_probe.summarize_visual_attention(*args, top_k=3, query_chunk_size=2, collect_head_mass=True)
    assert "visual_head_mass" not in legacy
    for key, value in legacy.items():
        torch.testing.assert_close(audit[key], value, rtol=0, atol=0)
    torch.testing.assert_close(audit["visual_head_mass"], torch.stack(expected, dim=1))
    torch.testing.assert_close(audit["visual_head_mass"].mean((1, 2)), legacy["visual_mass"])


def _identity(sample_id, stratum, digest):
    return {"sample_id": sample_id, "stratum": stratum, "image_sha256": f"bytes-{sample_id}",
            "image_rgb_sha256": f"pixels-{digest}"}


def test_split_is_stratified_image_disjoint_and_independent_of_input_order():
    from vlm_dflash.eval.visual_probe_audit import split_probe_images

    rows = [_identity(f"{s}-{i}", s, i if i == 0 else f"{s}-{i}") for s in ("chart", "coco") for i in range(4)]
    rows.append(_identity("alias", "chart", "chart-1"))

    def split_ids(records):
        split = split_probe_images(records, calibration_fraction=0.5, seed=17)
        return {name: {records[i]["sample_id"] for i in indices} for name, indices in split.items()}

    assert split_ids(rows) == split_ids(list(reversed(rows)))
    split = split_probe_images(rows, calibration_fraction=0.5, seed=17)
    assert set(split["calibration"]).isdisjoint(split["heldout"])
    assert set(split["calibration"]) | set(split["heldout"]) == set(range(len(rows)))
    digests = {name: {rows[i]["image_rgb_sha256"] for i in indices} for name, indices in split.items()}
    assert digests["calibration"].isdisjoint(digests["heldout"])
    for indices in split.values():
        for stratum in ("chart", "coco"):
            assert len({rows[i]["image_rgb_sha256"] for i in indices if rows[i]["stratum"] == stratum}) == 2

    with pytest.raises(ValueError, match="two distinct images"):
        split_probe_images([_identity("a", "chart", 0), _identity("b", "chart", 0)],
                           calibration_fraction=0.5, seed=17)


def test_calibration_winner_is_scored_on_heldout_even_when_it_loses():
    from vlm_dflash.eval.visual_probe_audit import summarize_head_audit

    def make_row(phase, heldout):
        matrices = []
        for offset in range(4):
            x = offset / 16
            matrices.append([[0.125 + x, 0.0625 + x], [0.1875 + x, 0.875 - x]] if heldout else
                            [[0.75 - 2*x, 0.625 - x], [0.875 - 2*x, 0.125 + x]])
        return {**_identity(phase, "chart", phase), "visual_head_mass": matrices,
                "tokens": [{"kl_image_to_text": i, "target_entropy": 0.75,
                            "visual_mass": float(np.mean(matrix))} for i, matrix in enumerate(matrices)]}

    report = summarize_head_audit(
        [make_row("calibration", False), make_row("heldout", True)],
        {"calibration": [0], "heldout": [1]}, layer_ids=(0, 3), reference_layer_ids=(0, 3), vocab_size=64,
    )
    candidates = report["candidates"]
    assert len(candidates) == 19
    assert candidates["entropy"]["calibration_spearman_kl"] is None
    assert candidates["layer_3_head_1_mass"]["calibration_spearman_kl"] == pytest.approx(1)
    assert report["selected_candidate"] == "layer_3_head_1_mass"
    assert report["heldout"]["selected"]["spearman_kl"] == pytest.approx(-1)
    assert report["heldout"]["fixed"]["reference_mass_entropy"]["spearman_kl"] == pytest.approx(1)
    assert report["heldout"]["fixed"]["all_max_mass"]["spearman_kl"] == pytest.approx(-1)
    assert report["heldout"]["selected_minus_reference_spearman_kl"] == pytest.approx(-2)
    assert report["split"]["calibration"]["rows"][0]["image_sha256"] == "bytes-calibration"


def test_head_audit_cli_observes_all_layers_with_separate_reference_timings(tmp_path, monkeypatch):
    from PIL import Image

    from scripts import benchmark_visual_probe as bench
    from tests.test_single_pass_visual_probe import _prepared, _tiny_model
    from vlm_dflash.utils import read_json, write_jsonl

    class Processor:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            return "with image" if any(p["type"] == "image" for p in messages[0]["content"]) else "text"

        def __call__(self, text, return_tensors, images=None):
            if images is not None:
                return _prepared([61, 60, 60, 60, 60, 62, 5], [8])["inputs"]
            return {"input_ids": torch.tensor([[7, 5]])}

    rows = []
    for i, color in enumerate(("red", "blue")):
        path = tmp_path / f"{color}.png"
        Image.new("RGB", (16, 16), color).save(path)
        rows.append({"id": color, "image": path.name, "question": "Which color?",
                     "answer_ids": [21, 12+i], "stratum": "shapes"})
    input_path = tmp_path / "rows.jsonl"
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "report.json"
    write_jsonl(input_path, rows)
    config_path.write_text("{}")
    contract = {"target": {"model_type": "qwen3_vl", "model_fingerprint": "weights",
                           "processor_fingerprint": "processor"}, "text": {"num_target_layers": 3}}
    model = _tiny_model()
    monkeypatch.setattr(bench, "resolve_contract", lambda *args, **kwargs: contract)
    monkeypatch.setattr(bench, "load_target", lambda *args: (model, Processor()))
    monkeypatch.setattr("sys.argv", [
        "benchmark_visual_probe.py", "--model-dir", str(tmp_path), "--input", str(input_path),
        "--output", str(output_path), "--config", str(config_path), "--device", "cpu",
        "--layers", "all", "--head-audit", "--reference-layers", "0,2", "--top-k", "2",
        "--warmup", "0", "--repeats", "1",
    ])
    seen = []
    handle = model.register_forward_pre_hook(lambda m, args, kw: seen.append(kw), with_kwargs=True)
    try:
        bench.main()
    finally:
        handle.remove()

    report = read_json(output_path)
    assert report["visual_probe"]["layer_ids"] == [0, 2]
    assert report["head_audit"]["visual_probe"]["layer_ids"] == [0, 1, 2]
    assert len(seen) == 8 and all(not kw.get("output_attentions") for kw in seen)
    for sample in report["samples"]:
        raw = np.asarray(sample["visual_head_mass"])
        assert raw.shape == (2, 3, 4)
        np.testing.assert_allclose(raw[:, (0, 2)].mean((1, 2)), [t["visual_mass"] for t in sample["tokens"]],
                                   rtol=1e-6, atol=1e-6)
        assert sample["target_forwards"] == {"off": 1, "on": 1, "head_audit": 1, "text_reference": 1}
        timing = sample["timings"][0]
        assert set(timing["order"]) == {"off", "on", "head_audit"}
        assert all(timing[f"{arm}_seconds"] > 0 for arm in timing["order"])
    assert report["head_audit"]["timing"]["head_audit_seconds"] > 0
