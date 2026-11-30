"""The V2 training stages can update DFlare's real per-layer fusion."""

import torch
from transformers import Qwen3VLForConditionalGeneration

from tests.test_single_pass_visual_probe import _tiny_model
from tests.test_train_opd_gdn import _write_opd_inputs


def test_dflare_checkpoint_trains_fusion_under_visual_edr_and_cached_tv(tmp_path):
    from vlm_dflash.algorithms import get_algorithm
    from vlm_dflash.cli import main
    from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
    from vlm_dflash.provenance import identity_from_contract
    from vlm_dflash.utils import read_json, sha256_file, write_json

    config = _tiny_model().config
    config.text_config.num_hidden_layers = 4
    config.text_config.vocab_size = 65
    args = _write_opd_inputs(tmp_path, Qwen3VLForConditionalGeneration(config).eval())
    config_path = tmp_path / "config.json"
    config = read_json(config_path)
    config["algorithm"] = {"name": "dflare", "dflare": {"context_layer_ids": [0, 2, 3]}}
    config["drafter"]["capture_layer_ids"] = [0, 2, 3]
    config["capture"] = {"visual_probe": {"layer_ids": [1, 2], "top_k": 2}}
    write_json(config_path, config)
    contract = resolve_contract(config["target"]["model"], contract_defaults_from_config(config))
    algorithm = get_algorithm("dflare")
    draft_config = algorithm.build_draft_config(contract, config)
    draft = algorithm.build_inference_module(draft_config.to_dict(), "sdpa")
    meta = algorithm.checkpoint_metadata(contract, config, draft_config)
    initial = tmp_path / "base.pt"
    torch.save({
        **meta, "format": "vlm-dflash-ckpt-v1", "algorithm": algorithm.name,
        "identity": identity_from_contract(contract), "step": 0, "model": draft.state_dict(),
    }, initial)

    stages = [tmp_path / "edr", tmp_path / "tv"]
    assert main(args + ["--run-dir", str(stages[0]), "--objective", "edr", "--edr-visual-priority", "0.4"]) == 0
    first_checkpoint = stages[0] / "train" / "ckpt_final.pt"
    args[args.index("--checkpoint") + 1] = str(first_checkpoint)
    assert main(args + ["--run-dir", str(stages[1]), "--objective", "on_policy_tv"]) == 0
    base, first, second = [
        torch.load(path, weights_only=True)
        for path in (initial, first_checkpoint, stages[1] / "train" / "ckpt_final.pt")
    ]
    fusion = next(name for name in base["model"] if "fusion" in name)
    assert all(checkpoint["algorithm"] == "dflare" for checkpoint in (first, second))
    assert all(checkpoint["dflare"]["context_layer_ids"] == [0, 2, 3] for checkpoint in (first, second))
    assert not torch.equal(base["model"][fusion], first["model"][fusion])
    assert not torch.equal(first["model"][fusion], second["model"][fusion])
    assert second["base_checkpoint"]["sha256"] == sha256_file(first_checkpoint)
    assert second["on_policy_training"]["teacher_mode"] == "tree"
    for run, parent, trained in zip(stages, (base, first), (first, second), strict=True):
        snapshot = read_json(run / "train" / "train_summary.json")["dflare_fusion"]
        assert snapshot["context_layer_ids"] == [0, 2, 3]
        assert snapshot["initial"]["live_logits"] == parent["model"][fusion].tolist()
        assert snapshot["final"]["live_logits"] == trained["model"][fusion].tolist()
        assert snapshot["initial"]["master_logits"] != snapshot["final"]["master_logits"]
        expected = torch.softmax(trained["model"][fusion], dim=-1).tolist()
        assert snapshot["final"]["live_probabilities"] == expected
