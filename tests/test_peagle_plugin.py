"""Exercise the public P-EAGLE training, checkpoint and export paths on CPU."""

import json
import math
from pathlib import Path

import pytest
import torch
from PIL import Image

from tests.test_online_mode import _sync_online_run_dir, _tiny_contract, _tiny_qwen25_vl_model
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.cli import build_parser, build_train_config
from vlm_dflash.dflash.train import preflight_resume, train_dflash
from vlm_dflash.export.hf import export_run, load_export
from vlm_dflash.target import capture, regen
from vlm_dflash.utils import read_json, write_json, write_jsonl


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "smoke_peagle.yaml"


def _config(*args):
    return build_train_config(build_parser().parse_args(["train", "--config", str(CONFIG), *args]))


@pytest.mark.parametrize("algorithm,device,ok", [
    ("peagle", "npu:0", False),
    ("peagle", "cpu", True),
    ("dflash", "npu:0", True),
])
def test_doctor_checks_algorithm_even_on_available_device(monkeypatch, capsys, algorithm, device, ok):
    from vlm_dflash import cli, runtime

    monkeypatch.setattr(cli, "_package_version", lambda name: "1.0")
    monkeypatch.setattr(runtime, "environment_report", lambda: {"cuda": {}, "npu": {"available": True}})
    monkeypatch.setattr(runtime, "device_report", lambda value, *, context: {
        "type": runtime.device_type(value), "available": True,
    })
    args = build_parser().parse_args(["doctor", "--json", "--algorithm", algorithm, "--device", device])
    assert cli.cmd_doctor(args) == (0 if ok else 2)
    report = json.loads(capsys.readouterr().out)
    assert report["selected_device"]["available"] is True
    assert report["ok"] is ok
    if not ok:
        assert any("peagle" in error and "NPU" in error for error in report["errors"])


@pytest.mark.parametrize(("algorithm", "model_type", "ok"), [
    ("peagle", "gemma4", False),
    ("peagle", "qwen3_vl", True),
    ("dflash", "gemma4", True),
])
def test_doctor_checks_algorithm_target_pair(monkeypatch, tmp_path, algorithm, model_type, ok):
    from vlm_dflash import cli, contract, runtime

    write_json(tmp_path / "config.json", {"model_type": model_type})
    resolved = _tiny_contract(model_type)
    resolved["text"]["num_target_layers"] = 4
    monkeypatch.setattr(contract, "resolve_contract", lambda *args, **kwargs: resolved)
    monkeypatch.setattr(cli, "_package_version", lambda name: "1.0")
    monkeypatch.setattr(runtime, "environment_report", lambda: {
        "cuda": {"available": False}, "npu": {"available": False},
    })
    report = cli.collect_doctor_report(str(tmp_path), None, 16, 512, algorithm=algorithm)
    assert report["ok"] is ok
    if not ok:
        assert any("P-EAGLE requires" in error for error in report["errors"])


@pytest.mark.parametrize(("section", "placement"), [
    ("train", {"device": "NPU:0"}),
    ("target", {"device": " npu:1 "}),
    ("target", {"device_map": {"model": "npu:0"}}),
])
def test_training_rejects_npu_placements(section, placement):
    cfg = _config()
    cfg[section].update(placement)
    with pytest.raises(ValueError, match="NPU"):
        get_algorithm(cfg["algorithm"]).validate_config(cfg)


def test_cli_validates_effective_mode_and_plan(tmp_path):
    cfg = _config("--set", "train.feature_mode=online", "--mode", "offline")
    plugin = get_algorithm(cfg["algorithm"])
    assert plugin.name == "peagle"
    assert cfg["train"]["feature_mode"] == "offline"
    assert plugin.plan_knobs(cfg) == {"context_layer_ids": [1, 17, 33], "num_attention_heads": 16}
    with pytest.raises(ValueError, match="offline"):
        _config("--mode", "online")
    with pytest.raises(ValueError, match="offline"):
        train_dflash(cfg, tmp_path, _tiny_contract(), steps=1, feature_mode="online")


@pytest.mark.parametrize(("override", "message"), [
    ("capture.store_final_hidden=false", "store_final_hidden"),
    ("algorithm.train_recipe=controlled_ce", "not supported for algorithm='peagle'"),
    ("algorithm.peagle.context_layer_ids=[1,17,17]", "distinct"),
    ("algorithm.peagle.context_layer_ids=[1,17,19]", "capture_layer_ids"),
    ("algorithm.peagle.num_attention_heads=0", "positive integer"),
    ("drafter.num_hidden_layers=3", "one or two"),
    ("drafter.block_size=1", "block_size"),
    ("drafter.loss_decay_gamma=0.9", "uniform KL"),
    ("drafter.spatial_rope_enabled=true", "spatial_rope_enabled"),
    ("drafter.attention_memory_budget_gb=1", "attention_memory_budget_gb"),
    ("drafter.recipe_precompute_grad=true", "recipe_precompute_grad"),
])
def test_cli_rejects_incompatible_settings(override, message):
    with pytest.raises(ValueError, match=message):
        _config("--set", override)


@pytest.mark.parametrize(("manifest", "message"), [
    ({"stores_final_hidden": False}, "store_final_hidden"),
    ({"stores_final_hidden": True, "num_multi_turn": 1, "schema_version": 1}, "single-image"),
    ({"stores_final_hidden": True, "num_multi_turn": 0, "schema_version": 2}, "single-image"),
    ({"stores_final_hidden": True, "schema_version": 1}, "num_multi_turn"),
    ({"stores_final_hidden": True, "num_multi_turn": 0}, "schema_version"),
])
def test_rejects_incompatible_features(manifest, message):
    with pytest.raises(ValueError, match=message):
        get_algorithm("peagle").validate_feature_manifest(manifest)


@pytest.fixture
def tiny_setup():
    cfg = _config()
    cfg["target"].update(device="cpu", dtype="float32")
    cfg["train"].update(device="cpu", save_final_state=True)
    cfg["capture"]["seq_length"] = 64
    cfg["drafter"].update(mask_token_id=255, capture_layer_ids=[0, 1, 2])
    # Train with a different order from the feature store to check the layout survives export.
    cfg["algorithm"]["peagle"].update(context_layer_ids=[2, 0, 1], num_attention_heads=4)
    contract = _tiny_contract()
    contract["text"]["vocab_size"] = 512
    contract["layers"].update(draft_layer_ids=[1], num_draft_layers=1,
                              num_target_layers=4, capture_layer_ids=[0, 1, 2])
    return get_algorithm(cfg["algorithm"]), cfg, contract


@pytest.mark.parametrize("entry", [train_dflash, preflight_resume])
def test_training_rejects_recipe_precompute_grad(tiny_setup, tmp_path, entry):
    _, cfg, contract = tiny_setup
    cfg["drafter"]["recipe_precompute_grad"] = True
    with pytest.raises(ValueError, match="recipe_precompute_grad"):
        entry(cfg, tmp_path, contract)


def test_rejects_incompatible_target_and_teacher(tiny_setup):
    plugin, cfg, contract = tiny_setup
    with pytest.raises(ValueError, match="dense Qwen3-VL"):
        plugin.build_draft_config(_tiny_contract("qwen3_vl_moe"), cfg)
    softcapped = {**contract, "head": {**contract["head"], "final_logit_softcapping": 30.0}}
    with pytest.raises(ValueError, match="linear teacher head"):
        plugin.build_draft_config(softcapped, cfg)
    draft_config = plugin.build_draft_config(contract, cfg)
    embed = torch.randn(512, 32)
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        plugin.build_trainer_module(draft_config, contract, cfg, embed, lm_head_weight=embed.clone())
    contract["head"]["tie_word_embeddings"] = False
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        plugin.build_trainer_module(draft_config, contract, cfg, embed)


@pytest.mark.parametrize("row", [
    {"image_span": [1, 4], "n_turns": 2},
    {"image_span": [1, 4], "image_spans": [[1, 4], [6, 9]]},
    {"image_span": [1, 4], "n_turns": 1, "n_conversation_turns": 4},
    {},
])
def test_external_index_contradicts_single_turn_manifest(tiny_setup, tmp_path, row):
    _, cfg, contract = tiny_setup
    store = tmp_path / "shared"
    store.mkdir()
    write_json(store / "manifest.json", {"stores_final_hidden": True, "schema_version": 1, "num_multi_turn": 0})
    write_jsonl(store / "index.jsonl", [{"sample_id": "invalid", **row}])
    # Both entry points should reject this before reading any tensor files.
    for entry in (train_dflash, preflight_resume):
        with pytest.raises(ValueError, match="index.jsonl.*invalid"):
            entry(cfg, tmp_path / "new", contract, features_dir=store)


@pytest.mark.parametrize("stage", [regen, capture])
@pytest.mark.parametrize(("images", "turns", "message"), [
    (["a", "b"], 1, "exactly one image"),
    (["a"], 2, "single-turn"),
])
def test_training_rejects_incompatible_rows_before_loading_target(
    stage, tiny_setup, tmp_path, monkeypatch, images, turns, message,
):
    _, cfg, contract = tiny_setup
    row = {"id": "bad", "images": images, "conversations": [{"from": "human"}, {"from": "gpt"}] * turns}
    monkeypatch.setattr(stage, "load_sharegpt", lambda *args, **kwargs: ([row], tmp_path))
    monkeypatch.setattr(stage, "load_target", lambda *_: pytest.fail("Unexpected target load"))
    run = regen.run_regen if stage is regen else capture.run_capture
    with pytest.raises(ValueError, match=f"{message}.*bad"):
        run(cfg, tmp_path, contract)


@pytest.mark.parametrize("stage", [regen.run_regen, capture.run_capture])
def test_standalone_stages_reject_unsupported_target(tiny_setup, tmp_path, monkeypatch, stage):
    _, cfg, _ = tiny_setup
    for mod in (regen, capture):
        monkeypatch.setattr(mod, "load_sharegpt", lambda *args, **kwargs: ([], tmp_path))
        monkeypatch.setattr(mod, "load_target", lambda *_: pytest.fail("Unexpected target load"))
    with pytest.raises(ValueError, match="dense Qwen3-VL"):
        stage(cfg, tmp_path, _tiny_contract("qwen3_vl_moe"))


@pytest.fixture
def captured_run(tiny_setup, monkeypatch, tmp_path):
    _, cfg, contract = tiny_setup
    model, processor = _tiny_qwen25_vl_model(seed=17)
    run_dir = _sync_online_run_dir(tmp_path, model, processor, answer_len=24)
    # Contrast the dark first image with a bright second one in the swap check.
    Image.new("RGB", (56, 56), "white").save(run_dir / "data" / "images" / "s1.png")
    monkeypatch.setattr(capture, "load_target", lambda *_: (model, processor))
    write_json(run_dir / "config.json", cfg)
    write_json(run_dir / "contract.json", contract)

    manifest = capture.run_capture(cfg, run_dir, contract)
    assert manifest["stores_final_hidden"]
    assert read_json(run_dir / "capture" / "visual_path_check.json")["passed"]
    return run_dir


def test_external_features_use_only_their_own_swap_pair(tiny_setup, captured_run, tmp_path):
    _, cfg, contract = tiny_setup
    store = captured_run / "features"
    run = tmp_path / "reuse"
    summary = train_dflash(cfg, run, contract, steps=2, features_dir=store)
    assert summary["visual_dependence"]["passed"]
    assert read_json(run / "provenance.json")["stages"]["train"]["feature_source"]["external"]

    # If the external pair is absent, never fall back to a stale local pair.
    local = tmp_path / "stale"
    (local / "features").mkdir(parents=True)
    (store / "swap_pair.pt").rename(local / "features" / "swap_pair.pt")
    skipped = train_dflash(cfg, local, contract, steps=2, features_dir=store)["visual_dependence"]
    assert skipped["skipped"] and str(store / "swap_pair.pt") in skipped["reason"]


def test_capture_train_and_export_roundtrip(tiny_setup, captured_run, tmp_path):
    plugin, cfg, contract = tiny_setup
    run_dir = captured_run
    overridden = {**cfg, "train": {**cfg["train"], "feature_mode": "online"}}
    summary = train_dflash(overridden, run_dir, contract, steps=2, feature_mode="offline")
    assert summary["steps"] == 2 and math.isfinite(summary["final_loss"])
    assert summary["feature_mode"] == "offline"
    assert overridden["train"]["feature_mode"] == "online"

    _, initial = plugin.load_decoder(run_dir / "train" / "ckpt_init.pt")
    decoder, checkpoint = plugin.load_decoder(run_dir / "train" / "ckpt_final.pt")
    assert any(not torch.equal(initial["model"][k], v) for k, v in checkpoint["model"].items())
    exported, metadata = load_export(export_run(run_dir))
    assert metadata["method"] == "peagle"
    assert metadata["feature_mode"] == "offline"
    assert metadata["method_details"] == checkpoint["peagle"] == plugin.plan_knobs(cfg)
    assert metadata["drafter"]["target_layer_ids"] == [2, 0, 1]
    assert metadata["drafter"]["capture_layer_ids"] == [0, 1, 2]
    torch.testing.assert_close(exported.state_dict(), decoder.state_dict(), rtol=0, atol=0)
    embeddings, hidden = torch.randn(2, 7, 32), torch.randn(2, 7, 96)
    with torch.no_grad():
        expected = decoder(embeddings, hidden, 4)
        assert torch.equal(exported(embeddings, hidden, 4), expected)

    invalid = tmp_path / "invalid.pt"
    torch.save({**checkpoint, "algorithm": "dflash"}, invalid)
    with pytest.raises(ValueError, match="P-EAGLE checkpoint"):
        plugin.load_decoder(invalid)
    del checkpoint["model"]["mask_embedding"]
    torch.save(checkpoint, invalid)
    with pytest.raises(RuntimeError, match="mask_embedding"):
        plugin.load_decoder(invalid)

    # Same capture and shapes, different learned meaning of the input channels.
    cfg["algorithm"]["peagle"]["context_layer_ids"] = [0, 1, 2]
    with pytest.raises(ValueError, match="training-plan mismatch"):
        train_dflash(cfg, run_dir, contract, steps=2, resume=True, feature_mode="offline")


@pytest.mark.parametrize(("enabled", "limit"), [(False, None), (True, 1)])
def test_recapture_without_visual_check_drops_stale_pair(tiny_setup, captured_run, tmp_path, enabled, limit):
    _, cfg, contract = tiny_setup
    store = captured_run / "features"
    assert (store / "swap_pair.pt").is_file()

    # Rebuild the same store, as train --force does. A subsequent consumer
    # must not report visual dependence using the previous capture's images.
    cfg["capture"]["visual_path_check"] = enabled
    capture.run_capture(cfg, captured_run, contract, limit=limit)
    assert not (store / "swap_pair.pt").exists()
    assert not (captured_run / "capture" / "visual_path_check.json").exists()
    reused = train_dflash(cfg, tmp_path / "reused", contract, steps=1, features_dir=store)
    assert reused["visual_dependence"]["skipped"]


def test_fixed_prefix_diagnostic_catches_constant_predictions_and_changed_capture(tiny_setup, captured_run, tmp_path):
    from scripts.diag_peagle_slots import diagnose

    _, cfg, contract = tiny_setup
    run, store = tmp_path / "reuse_diag", captured_run / "features"
    train_dflash(cfg, run, contract, steps=1, features_dir=store)
    write_json(run / "config.json", cfg)
    write_json(run / "contract.json", contract)
    path = run / "train" / "ckpt_final.pt"
    checkpoint = torch.load(path, weights_only=True)
    # Zero logits force argmax to the same ID for every position.
    checkpoint["model"]["final_norm.weight"].zero_()
    torch.save(checkpoint, path)
    report = diagnose(run, features=store, device="cpu")
    assert report["selected_prefixes"] == 8
    for slot in report["after"]["slots"]:
        assert slot["constant_top1"] and slot["top_id"] == 0 and slot["top_fraction"] == 1
        assert slot["correct"] == slot["mode_baseline_correct"]
    checkpoint["training_plan_digest"] = "unrelated"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="different training plans"):
        diagnose(run, features=store, device="cpu")
    with (store / "index.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="different capture"):
        diagnose(run, features=store, device="cpu")
