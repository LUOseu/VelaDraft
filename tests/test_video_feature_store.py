import json

import pytest
import torch
from torch import distributed as dist

from vlm_dflash.dflash.features import FeatureDataset, collate_features, offline_feature_digest
from vlm_dflash.utils import sha256_file, write_json, write_jsonl


def _feature_store(path, input_ids, **manifest):
    path.mkdir()
    position_ids = torch.arange(len(input_ids))
    sample = {
        "input_ids": torch.tensor(input_ids, dtype=torch.int32),
        "loss_mask": (position_ids >= 6).float(),
        "hidden": torch.randn(len(input_ids), 32),
        "position3": position_ids.expand(3, -1),
        "image_span": (1, 1),
        "sample_id": path.name,
    }
    torch.save({"samples": [sample]}, path / "shard_00000.pt")
    write_jsonl(path / "index.jsonl", [{"shard": "shard_00000.pt", "shard_index": 0}])
    write_json(path / "manifest.json", manifest)


def test_video_features_mark_visual_rows_without_classifying_padding_or_other_rows(tmp_path):
    video_store = tmp_path / "video"
    legacy_store = tmp_path / "image"
    _feature_store(video_store, [3, 10, 11, 0, 4], visual_token_ids=[11, 0])
    _feature_store(legacy_store, [3, 10, 11, 0, 1, 6])

    batch = collate_features([FeatureDataset(video_store)[0], FeatureDataset(legacy_store)[0]], 10)
    assert batch["image_mask"].tolist() == [
        [False, True, True, True, False, False],
        [False, True, False, False, False, False],
    ]


@pytest.mark.parametrize("value", [None, 11, [-1], [True], ["11"]])
def test_feature_store_rejects_malformed_visual_token_ids(tmp_path, value):
    path = tmp_path / "features"
    _feature_store(path, [10], visual_token_ids=value)
    with pytest.raises(ValueError, match="visual_token_ids"):
        FeatureDataset(path)


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_visual_sharded_launcher_profiles_video_updates_without_writing_weights(tmp_path, monkeypatch):
    from transformers import Qwen3Config

    from scripts import train_visual_sharded
    from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
    from vlm_dflash.provenance import identity_from_contract

    config = Qwen3Config(
        vocab_size=29, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_target_layers=2,
        block_size=4, dflash_config={"mask_token_id": 28, "target_layer_ids": [1]},
    )
    config._attn_implementation = "sdpa"
    draft = Qwen3DFlashDraftModel(config)
    contract = {
        "target": {"model_path": "fixture", "model_fingerprint": "target", "processor_fingerprint": "processor"},
        "mask": {"token_id": 28},
        "rope": {"sections": None},
        "layers": {"draft_layer_ids": [1]},
        "image": {"min_pixels": 1, "max_pixels": 2},
        "text": {"hidden_size": 32},
        "tokens": {"image_token_id": 10},
    }
    identity = identity_from_contract(contract)
    contract_path = tmp_path / "contract.json"
    checkpoint = tmp_path / "draft.pt"
    features = tmp_path / "features"
    write_json(contract_path, contract)
    torch.save({
        "format": "vlm-dflash-ckpt-v1", "model": draft.state_dict(),
        "draft_config": config.to_dict(), "attention_backend": "sdpa", "identity": identity,
    }, checkpoint)
    _feature_store(
        features, [1, 10, 11, 11, 12, 2, 3, 4, 5, 6, 7, 8],
        visual_token_ids=[11], identity=identity, capture_layer_ids=[1], hidden_size=32,
    )
    torch.save({"model_fingerprint": "target", "embed_tokens": torch.randn(29, 32)}, features / "target_head.pt")

    init_group = dist.init_process_group
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(
        dist, "init_process_group",
        lambda backend: init_group(
            backend, init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1,
        ),
    )
    out = tmp_path / "summary"
    previous_threads = torch.get_num_threads()
    try:
        train_visual_sharded.main([
            "--features", str(features), "--contract", str(contract_path), "--checkpoint", str(checkpoint),
            "--visual-token-id", "12", "--steps", "1", "--profile-phases", "--no-save-weights", "--out", str(out),
        ])
    finally:
        torch.set_num_threads(previous_threads)

    summary = json.loads((out / "train_summary.json").read_text())
    assert summary["updated_draft"]
    assert summary["visual_rows_per_rank"] == [4]
    assert summary["visual_token_ids"] == [10, 11, 12]
    assert summary["feature_digest"] == offline_feature_digest(features)
    assert summary["initial_checkpoint_sha256"] == sha256_file(checkpoint)
    assert not (out / "ckpt_final.pt").exists()
    update, = summary["profile"]["updates"]
    assert update["sample_id"] == "features"
    assert update["sequence_tokens"] == 12
    assert update["visual_rows"] == 4
    assert update["anchor_blocks"] == 3
    assert update["supervised_slots"] == 9
    assert update["train_step_seconds"] > 0
    assert update["input_seconds"] > 0
    assert update["update_seconds"] == pytest.approx(update["input_seconds"] + update["train_step_seconds"])
    assert update["peak_allocated_bytes_per_rank"] == [None]
    assert update["peak_reserved_bytes_per_rank"] == [None]
