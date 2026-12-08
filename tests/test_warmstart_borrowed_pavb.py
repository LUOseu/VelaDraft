import json
from types import SimpleNamespace

import pytest
import torch
import yaml

from tests.test_shared_visual_proposer import tiny_draft


def _fixture(tmp_path, *, identity_mismatch=False, already_pavb=False):
    draft = tiny_draft()
    config = draft.config.to_dict()
    if already_pavb:
        config["dflash_config"] = {**config["dflash_config"],
                                   "pavb": {"mode": "cross_head", "target_layer_ids": [0, 1], "separate_query": False}}
    identity = {
        "model_fingerprint": "a" * 64, "processor_fingerprint": "b" * 64, "mask_token_id": 59,
        "spatial_rope_sections": [2, 1, 1], "draft_layer_ids": [0, 1], "capture_layer_ids": [0, 1],
        "image_min_pixels": 4, "image_max_pixels": 64, "chat_template_kwargs": {"enable_thinking": False},
    }
    if identity_mismatch:
        identity["mask_token_id"] = 58
    checkpoint = {
        "format": "vlm-dflash-ckpt-v1", "algorithm": "dflash", "draft_config": config,
        "block_size": 4, "mask_token_id": 59, "target_layer_ids": [0, 1], "identity": identity,
        "model": draft.state_dict(),
    }
    checkpoint_path = tmp_path / "ckpt_final.pt"
    torch.save(checkpoint, checkpoint_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({
        "target": {"model": str(tmp_path / "model")},
        "drafter": {"num_hidden_layers": 2, "block_size": 4, "mask_token_id": 59},
    }))
    return config_path, checkpoint_path, identity


def _patch_contract(monkeypatch, identity):
    from scripts import warmstart_borrowed_pavb as warmstart

    contract = {"target": {}, "text": {"num_target_layers": 3},
                "layers": {"draft_layer_ids": [0, 1]}, "prompt": {}}
    monkeypatch.setattr(warmstart, "resolve_contract", lambda *args, **kwargs: contract)
    monkeypatch.setattr(warmstart, "identity_from_contract", lambda _contract: identity)


def test_compatible_checkpoint_reports_pavb_geometry(monkeypatch, tmp_path):
    from scripts import warmstart_borrowed_pavb as warmstart

    config_path, checkpoint_path, identity = _fixture(tmp_path)
    _patch_contract(monkeypatch, identity)
    report = warmstart.compatibility_report(
        config_path, checkpoint_path, layers=[0, 1], pavb_mode="cross_head", pavb_init="draft",
        visual_budget=8,
    )
    assert report["compatible"], report["errors"]
    assert report["identity_differences"] == []
    assert report["modules"]["bridge_mode"] == "cross_head"
    assert report["modules"]["bridge_target_layers"] == [0, 1]
    assert report["modules"]["pavb_parameters"] > 0
    assert report["modules"]["checkpoint_parameters"] == sum(t.numel() for t in torch.load(
        checkpoint_path, map_location="cpu", weights_only=True)["model"].values())


@pytest.mark.parametrize("case", ["identity", "pavb"])
def test_incompatible_checkpoints_fail_loudly(monkeypatch, tmp_path, case):
    from scripts import warmstart_borrowed_pavb as warmstart

    config_path, checkpoint_path, identity = _fixture(
        tmp_path, identity_mismatch=case == "identity", already_pavb=case == "pavb"
    )
    _patch_contract(monkeypatch, {**identity, "mask_token_id": 59})
    report = warmstart.compatibility_report(
        config_path, checkpoint_path, layers=[0, 1], pavb_mode="cross_head", pavb_init="draft",
        visual_budget=8,
    )
    assert not report["compatible"]
    joined = "\n".join(report["errors"])
    assert ("identity mismatch" if case == "identity" else "already carries PAVB") in joined


def test_training_command_matches_the_continuation_recipe(tmp_path):
    from scripts import warmstart_borrowed_pavb as warmstart

    args = SimpleNamespace(
        config=tmp_path / "cfg.yaml", checkpoint=tmp_path / "ckpt.pt", dataset_run=tmp_path / "data",
        run_dir=tmp_path / "run", layers=[17, 25, 33], pavb_mode="cross_head", pavb_init="draft",
        visual_budget=128, visual_selection="topk_attn", steps=256, anchors=32, accumulation=8,
        kl_weight=0.3, seed=42, save_weights_only=True,
        set=["target.chat_template_kwargs.enable_thinking=false"],
    )
    command = warmstart.training_command(args)
    joined = " ".join(command)
    assert "train-opd" in command
    assert command[command.index("--checkpoint") + 1].endswith("ckpt.pt")
    assert command[command.index("--visual-route-layers") + 1:command.index("--visual-route-layers") + 4] == \
        ["17", "25", "33"]
    assert command[command.index("--borrowed-visual-budget") + 1] == "128"
    assert command[command.index("--borrowed-anchor-execution") + 1] == "packed"
    assert "--borrowed-frozen-visual-backward" in command
    assert command[command.index("--pavb-mode") + 1] == "cross_head"
    assert command[command.index("--reference-kl-weight") + 1] == "0.3"
    assert "--save-weights-only" in command
    assert "target.chat_template_kwargs.enable_thinking=false" in command
