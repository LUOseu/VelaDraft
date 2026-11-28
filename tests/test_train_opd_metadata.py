import pytest
import torch


@pytest.mark.parametrize(
    "train, target, expected",
    [("cuda", "cuda:0", "cuda:0"), ("cuda:1", "cuda:1", "cuda:1"),
     ("cuda:2", None, "cuda:2"), ("cpu:0", "cpu", "cpu")],
)
def test_opd_probes_one_normalized_shared_device(monkeypatch, train, target, expected):
    from vlm_dflash.dflash import train_opd

    calls = []
    def probe(value, *, context):
        calls.append(str(value))
        return torch.device(expected)
    monkeypatch.setattr(train_opd.runtime, "ensure_runtime_device", probe)
    cfg = {"train": {"device": train}, "target": {"device": target}, "drafter": {"attention_backend": "sdpa"}}
    assert train_opd._shared_training_device(cfg) == torch.device(expected)
    assert calls == [train]


@pytest.mark.parametrize("train,target", [("cuda:1", "cuda"), ("cpu", "cuda:0")])
def test_conflicting_device_assignments_fail_before_any_gpu_probe(monkeypatch, train, target):
    from vlm_dflash.dflash import train_opd

    monkeypatch.setattr(train_opd.runtime, "ensure_runtime_device",
                        lambda *a, **k: pytest.fail("conflicting placements reached hardware detection"))
    cfg = {"train": {"device": train}, "target": {"device": target}, "drafter": {"attention_backend": "sdpa"}}
    with pytest.raises(ValueError, match=r"train.device.*target.device"):
        train_opd._shared_training_device(cfg)


def test_completed_update_memory_summary_handles_legacy_and_cpu_rows():
    from vlm_dflash.dflash.train_opd import _update_measurements

    old_rows = [{"wall_seconds": 0.5}, {"wall_seconds": 1.5, "peak_allocated_bytes": None}]
    assert _update_measurements(old_rows) == {
        "updates": 2, "completed_update_wall_seconds": 2., "peak_allocated_bytes": None, "updates_with_memory_peak": 0,
    }
    result = _update_measurements(old_rows + [{"wall_seconds": 1., "peak_allocated_bytes": n} for n in (180, 140)])
    assert result == {"updates": 4, "completed_update_wall_seconds": 4.,
                      "peak_allocated_bytes": 180, "updates_with_memory_peak": 2}


@pytest.mark.parametrize("objective", ["on_policy_tv", "off_policy_tv", "edr"])
def test_continued_checkpoint_preserves_inference_and_identifies_its_own_training(tmp_path, objective):
    from tests.test_trainer_smoke import _tiny_module
    from vlm_dflash.dflash.factory import load_checkpoint
    from vlm_dflash.dflash.train_opd import _continuation_metadata
    from vlm_dflash.utils import sha256_json

    draft = _tiny_module().draft_model
    original = {
        "format": "vlm-dflash-ckpt-v1", "algorithm": "dflash", "model": draft.state_dict(),
        "draft_config": draft.config.to_dict(), "step": 75000, "block_size": 8, "mask_token_id": 255,
        "identity": {"model_fingerprint": "target"}, "head": "target_lm_head",
        "target_layer_ids": [0, 1], "capture_layer_ids": [0, 1],
        "attention_backend": "sdpa_chunked", "num_anchors": 256, "loss_decay_gamma": 7.,
        "objective_profile": "controlled_ce", "train_recipe": {"name": "controlled_ce"},
        "feature_mode": "offline", "feature_backend": "feature_store", "feature_source_digest": "old-data",
        "training_plan_digest": "old-plan", "training_plan_version": "vlm-dflash-training-plan-v1",
        "draft_device": "cuda:7", "draft_backend": "cuda", "target_device": "cuda:6",
        "visual_objective": {"lambda": 0.2},
    }
    options = {"objective": objective, "steps": 24, "branches": 2, "anchors": 4, "horizon": 7, "temperature": 1.}
    identity = {"options": options, "dataset_sha256": "new-data", "config_sha256": "new-config",
                "draft_checkpoint_sha256": "initial-weights"}
    metadata = _continuation_metadata(original, identity, training_backend="vela_attn",
                                      draft_device=torch.device("cpu"), target_device=torch.device("cpu"),
                                      references_per_update=3)
    prior = metadata["base_checkpoint"]
    assert (prior["sha256"], prior["step"], prior["feature_mode"], prior["training_plan_digest"]) == (
        "initial-weights", 75000, "offline", "old-plan")
    assert prior["attention_backend"] == "sdpa_chunked" and prior["visual_objective"] == original["visual_objective"]
    assert "model" not in prior and "model" not in metadata and "visual_objective" not in metadata
    assert metadata["attention_backend"] == metadata["inference_attention_backend"] == "sdpa"
    assert metadata["training_attention_backend"] == "vela_attn"
    assert metadata["objective_profile"] == metadata["train_recipe"]["name"] == objective
    assert (metadata["feature_source_digest"], metadata["feature_backend"], metadata["feature_mode"]) == (
        "new-data", "huggingface", "online")
    assert metadata["training_plan_digest"] == sha256_json(identity)
    assert metadata["training_plan_version"] != prior["training_plan_version"]
    assert metadata["draft_device"] == metadata["target_device"] == metadata["draft_backend"] == "cpu"
    assert metadata["num_anchors"] == 4 and metadata["loss_decay_gamma"] is None
    training = metadata["on_policy_training"]
    assert (training["references_per_microstep"], training["references_per_update"]) == (1, 3)
    assert training["horizon"] == 7 and training["initial_step"] == 75000
    for key in ("draft_config", "identity", "head", "target_layer_ids", "capture_layer_ids", "block_size"):
        assert metadata[key] == original[key]
    path = tmp_path / "ckpt_final.pt"
    torch.save({**metadata, "model": draft.state_dict(), "step": 3}, path)
    restored, _ = load_checkpoint(path)
    assert restored.config._attn_implementation == "sdpa"
    assert original["train_recipe"]["name"] == "controlled_ce"
