import pytest
import torch


def test_route_never_uses_future_probe_or_late_image():
    from vlm_dflash.dflash.visual_routing import select_anchor_visual_indices

    image = torch.tensor([[False, True, True, True, True, False, False, False, True, False, False]])
    anchors = torch.tensor([[5, 7, 10, 0]])
    keep = torch.tensor([[True, True, True, False]])
    pos = torch.tensor([[4, 6, 9, -1]])
    ids = torch.tensor([[[3, 1, 4], [8, 2, 4], [8, 4, 3], [-1, -1, -1]]])
    out = select_anchor_visual_indices(anchors, keep, image, pos, ids, top_k=3, sink_tokens=1)
    assert out.tolist() == [[[1, 3, 4], [1, 2, 4], [1, 4, 8], [-1, -1, -1]]]
    ids[:, 1:] = -1
    assert torch.equal(
        select_anchor_visual_indices(anchors, keep, image, pos, ids, top_k=3, sink_tokens=1)[:, 0], out[:, 0]
    )


def test_route_absent_past_probe_keeps_only_visible_sinks():
    from vlm_dflash.dflash.visual_routing import select_anchor_visual_indices

    result = select_anchor_visual_indices(
        torch.tensor([[2]]),
        torch.tensor([[True]]),
        torch.tensor([[True, False, False, True]]),
        torch.tensor([[3]]),
        torch.tensor([[[3]]]),
        top_k=2,
        sink_tokens=1,
    )
    assert result.tolist() == [[[0, -1]]]


def test_v2_execution_switches_guard_compatibility_and_exact_resume():
    from vlm_dflash.config import validate_runtime_config
    from vlm_dflash.training_plan import training_plan_digest

    cfg = {"algorithm": "dflash", "drafter": {"attention_backend": "vela_attn", "visual_top_k": 8}}
    validate_runtime_config(cfg)
    baseline = training_plan_digest({"drafter": {"attention_backend": "vela_attn"}}, "dflash")
    assert training_plan_digest(cfg, "dflash") != baseline
    assert training_plan_digest({"drafter": {"anchor_layout": "padded"}}, "dflash") == training_plan_digest(
        {}, "dflash"
    )
    assert training_plan_digest({"drafter": {"anchor_layout": "compact"}}, "dflash") != training_plan_digest(
        {}, "dflash"
    )
    with pytest.raises(ValueError, match="visual_top_k"):
        validate_runtime_config({"drafter": {"attention_backend": "sdpa", "visual_top_k": 8}})


def test_visual_proxy_objective_config_and_digests():
    from vlm_dflash.config import validate_runtime_config
    from vlm_dflash.training_plan import training_plan_digest

    params = {"visual_loss_lambda": 0.5, "visual_proxy_quantiles": [0.0, 0.1, 0.4]}
    cfg = {"algorithm": "dflash", "drafter": params}
    validate_runtime_config(cfg)
    assert training_plan_digest(cfg, "dflash") != training_plan_digest({}, "dflash")
    for updates in (
        {"visual_proxy_quantiles": []},
        {"visual_loss_lambda": -1.0},
        {"visual_proxy_quantiles": [0.5, 0.3]},
    ):
        with pytest.raises(ValueError, match="visual"):
            validate_runtime_config({"drafter": {**params, **updates}})
    with pytest.raises(ValueError, match="regroup"):
        validate_runtime_config({**cfg, "train": {"regroup": {"mode": "lpt", "sub_batch": 2}}})


def test_routed_checkpoint_preserves_contract_and_refuses_an_unrouted_decoder(tmp_path):
    from tests.test_trainer_smoke import _tiny_module
    from vlm_dflash.algorithms import get_algorithm
    from vlm_dflash.dflash.factory import load_checkpoint
    from vlm_dflash.export.hf import export_run

    alg = get_algorithm("dflash")
    m = _tiny_module()
    cfg = {"algorithm": "dflash", "drafter": {"visual_top_k": 12, "mask_token_id": 255, "block_size": 8}}
    metadata = alg.checkpoint_metadata({"layers": {"draft_layer_ids": [0, 1]}}, cfg, m.draft_model.config)
    assert metadata["visual_routing"]["top_k"] == 12
    directory = tmp_path / "train"
    directory.mkdir()
    path = directory / "ckpt_final.pt"
    torch.save({"format": "vlm-dflash-ckpt-v1", "model": m.draft_model.state_dict(), **metadata}, path)
    with pytest.raises(ValueError, match="routed"):
        load_checkpoint(path)
    with pytest.raises(ValueError, match="routed"):
        export_run(tmp_path)
    assert not (tmp_path / "export").exists()


def test_inplace_ce_resume_tracks_width_and_math_path():
    from vlm_dflash.training_plan import training_plan_digest

    def digest(chunk, mode):
        return training_plan_digest({"drafter": {"ce_chunk_size": chunk, "ce_backward": mode}}, "dflash")

    assert digest(128, "inplace") != digest(256, "inplace")
    assert digest(128, "inplace") != digest(128, "precompute")


def test_incompatible_route_and_memory_controls_fail_before_training():
    from types import SimpleNamespace
    from vlm_dflash.config import validate_runtime_config
    from vlm_dflash.dflash.visual_routing import visual_probe_kwargs

    validate_runtime_config({"drafter": {"anchor_layout": "compact", "attention_backend": "sdpa"}})
    with pytest.raises(ValueError, match="memory_budget"):
        validate_runtime_config({"drafter": {"attention_backend": "vela_attn", "attention_memory_budget_gb": 1}})
    with pytest.raises(ValueError, match="captured"):
        visual_probe_kwargs(
            SimpleNamespace(visual_top_k=128),
            {
                "probe_positions": torch.tensor([[2]]),
                "visual_topk_indices": torch.zeros((1, 1, 32), dtype=torch.long),
            },
        )
