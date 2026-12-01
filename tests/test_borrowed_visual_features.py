import json
from types import SimpleNamespace as NS

import pytest
import torch

from tests.test_single_pass_visual_probe import _tiny_model
from tests.test_video_feature_capture import _video_row
from vlm_dflash.target.sample_capture import extend_mm_token_type_ids, forward_and_capture


@torch.inference_mode()
def test_borrowed_video_capture_preserves_native_kv_and_only_retains_text_hidden():
    model = _tiny_model()
    row = _video_row(2)
    full_ids = row["full_ids"]
    layers = [2, 0, 1]
    options = dict(merge_size=2, hidden_capture="selected")
    baseline = forward_and_capture(model, row["inputs"], full_ids, layers, 60, torch.float32, **options)
    native_inputs = {**row["inputs"], "input_ids": full_ids[None], "attention_mask": torch.ones_like(full_ids[None]),
                     "mm_token_type_ids": extend_mm_token_type_ids(row["inputs"]["mm_token_type_ids"], full_ids.numel())}
    native = model(**native_inputs, use_cache=True, logits_to_keep=1).past_key_values
    borrowed = forward_and_capture(model, row["inputs"], full_ids, layers, 60, torch.float32,
                                  borrowed_visual_layers=layers, **options)
    assert "hidden" not in borrowed
    visual = full_ids.eq(model.config.video_token_id)
    torch.testing.assert_close(borrowed["visual_positions"], visual.nonzero().flatten())
    torch.testing.assert_close(borrowed["text_positions"], (~visual).nonzero().flatten())
    torch.testing.assert_close(borrowed["text_hidden"], baseline["hidden"][~visual], rtol=0, atol=0)
    torch.testing.assert_close(borrowed["input_ids"], baseline["input_ids"])
    torch.testing.assert_close(borrowed["position3"], baseline["position3"])
    for layer in layers:
        kv = native.layers[layer]
        for actual, expected in zip(borrowed["visual_kv"][layer], (kv.keys, kv.values), strict=True):
            torch.testing.assert_close(actual, expected[0, :, visual].transpose(0, 1), rtol=0, atol=0)


def _record(sample_id):
    positions = torch.tensor([1, 2, 4, 5, 7, 8, 9, 11, 12, 13, 15])
    ids = torch.arange(19)
    keys = torch.arange(11 * 2 * 4).reshape(11, 2, 4).float()
    text = ids[~torch.isin(ids, positions)]
    return {"sample_id": sample_id, "input_ids": ids.int(), "loss_mask": ids >= 16,
            "prompt_len": 16, "answer_len": 3, "position3": ids.expand(3, -1).int(),
            "text_positions": text, "text_hidden": torch.zeros(text.numel(), 12),
            "visual_positions": positions,
            "visual_kv": {layer: (keys + layer, -(keys + layer)) for layer in (2, 0, 1)}}


def test_borrowed_feature_reader_opens_only_owned_shards_and_combines_independent_samples(tmp_path, monkeypatch):
    from vlm_dflash.dflash.borrowed_features import (
        BorrowedFeatureDataset, combine_borrowed_feature_stores, write_borrowed_feature_sample,
    )

    sources = []
    for number in range(2):
        feature_dir = tmp_path / f"clip{number}"
        feature_dir.mkdir()
        (feature_dir / "target_head.pt").write_bytes(b"frozen head")
        manifest = {"identity": {"model_fingerprint": "frozen"}, "capture_layer_ids": [2, 0, 1],
                    "borrowed_layer_ids": [2, 0, 1], "hidden_size": 4, "storage_dtype": "float32"}
        write_borrowed_feature_sample(feature_dir, _record(f"clip{number}"), manifest, visual_shards=4)
        sources.append(feature_dir)
    combined = tmp_path / "combined"
    combine_borrowed_feature_stores(combined, sources)
    opened = []
    original_load = torch.load

    def observe(path, *args, **kwargs):
        opened.append(path.name)
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", observe)
    expected = _record("clip1")
    for world in (1, 2, 4):
        for rank in range(world):
            data = BorrowedFeatureDataset(combined, rank=rank, world_size=world)
            assert len(data) == 2 and data.manifest["borrowed_layer_ids"] == [2, 0, 1]
            assert len(data.digest) == 64
            opened.clear()
            metadata = data.metadata(1)
            assert len(opened) == 1 and "visual_kv" not in metadata and "hidden" not in metadata
            opened.clear()
            local = data[1]
            assert len(opened) == 1 + 4 // world
            assert local["sample_id"] == "clip1"
            start, stop = 11 * rank // world, 11 * (rank + 1) // world
            torch.testing.assert_close(local["visual_positions"], expected["visual_positions"][start:stop])
            for layer in (2, 0, 1):
                for actual, full in zip(local["visual_kv"][layer], expected["visual_kv"][layer], strict=True):
                    torch.testing.assert_close(actual, full[start:stop])
    with pytest.raises(ValueError, match="divide"):
        BorrowedFeatureDataset(combined, rank=0, world_size=3)
    index = json.loads((combined / "index.jsonl").read_text().splitlines()[1])
    assert len({file["path"] for file in index["visual_files"]}) == 4


def test_borrowed_capture_cli_publishes_native_layout_and_checks_reference(tmp_path, monkeypatch):
    from scripts import capture_video_features as cli
    from vlm_dflash.dflash.borrowed_features import BorrowedFeatureDataset
    from vlm_dflash.utils import read_json, sha256_json, write_json

    row = _video_row(2)
    model = _tiny_model()
    source = {"sample_id": "tiny", "video_sha256": "0" * 64, "frames_sha256": "1" * 64,
              "source_frame_indices": [2, 4]}
    processor = NS(video_processor=NS(merge_size=2), tokenizer=None)
    contract = {"target": {"model_fingerprint": "target", "model_path": "target", "processor_fingerprint": "processor"},
                "tokens": {"image_token_id": 60}, "text": {"vocab_size": 64, "hidden_size": 32},
                "head": {"tie_word_embeddings": False}, "layers": {"draft_layer_ids": [0, 1, 2]},
                "image": {"min_pixels": 16, "max_pixels": 32}, "mask": {"token_id": 62},
                "rope": {"sections": [2, 1, 1]}}
    contract_path, reference_path = tmp_path / "contract.json", tmp_path / "reference.json"
    write_json(contract_path, contract)
    prompt_ids = row["inputs"]["input_ids"][0]
    reference = {"model_fingerprint": "target", "question": "What happens?", "source": source,
                 "prompt_ids_sha256": sha256_json(prompt_ids.tolist()), "answer_ids": row["full_ids"][-3:].tolist()}
    monkeypatch.setattr(cli, "load_config", lambda _: {})
    monkeypatch.setattr(cli, "load_target", lambda *_, **__: (model, processor))
    monkeypatch.setattr(cli, "read_sampled_video", lambda *_: (None, None, source))
    monkeypatch.setattr(cli, "encode_video", lambda *_: row["inputs"])
    out = tmp_path / "capture"
    command = ["--config", "unused.json", "--contract", str(contract_path), "--frames", "unused.npy",
               "--media-metadata", "unused.json", "--device", "cpu", "--question", reference["question"],
               "--reference", str(reference_path), "--borrowed-visual-layers", "0", "1", "2", "--out", str(out)]
    write_json(reference_path, {**reference, "prompt_ids_sha256": "wrong"})
    with pytest.raises(ValueError, match="exact prompt"):
        cli.main(command)
    assert not out.exists()
    write_json(reference_path, reference)
    cli.main(command)
    report = read_json(out / "capture_summary.json")
    assert report["hidden_layout"] == "text_rows_only" and report["visual_kv_shape"] == [8, 2, 8]
    data = BorrowedFeatureDataset(out / "features", rank=1, world_size=4)
    actual = data[0]
    assert data.manifest["target_head"]["sha256"] == report["target_head_sha256"]
    torch.testing.assert_close(actual["input_ids"], row["full_ids"].int())
    assert actual["visual_kv"][2][0].shape == (2, 2, 8)
