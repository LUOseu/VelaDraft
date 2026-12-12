"""Boundaries between hard-label training and reconstructed teacher distributions."""

import pytest
import torch

from vlm_dflash.contract import ContractError, validate_yaml_against_contract
from vlm_dflash.dflash.factory import _ScaledTargetEmbedding


def training_config(algorithm):
    return {
        "algorithm": algorithm,
        "drafter": {
            "mask_token_id": 4, "block_size": 4, "num_hidden_layers": 1,
            "spatial_rope_enabled": False, "attention_backend": "sdpa",
        },
        "capture": {"store_final_hidden": True},
    }


def target_contract(cap):
    return {
        "head": {"final_logit_softcapping": cap},
        "mask": {"token_id": 4},
        "layers": {"block_size": 4, "num_draft_layers": 1, "num_target_layers": 4, "draft_layer_ids": [1]},
        "rope": {"mode": "1d", "sections": None},
        "image": {"min_pixels": 2304, "max_pixels": 645120},
    }


@pytest.mark.parametrize("algorithm", [
    "jetspec", "dflash2",
    {"name": "dflash", "train_recipe": "upstream_two_stage"},
    {"name": "dspark", "train_recipe": "upstream_dspark"},
])
def test_distillation_checks_teacher_projection_at_config_validation(algorithm):
    cfg = training_config(algorithm)
    with pytest.raises(ContractError, match=r"teacher probabilities.*final_logit_softcapping=30"):
        validate_yaml_against_contract(cfg, target_contract(30.0))
    validate_yaml_against_contract(cfg, target_contract(None))


@pytest.mark.parametrize("algorithm", ["dflash", {"name": "dflash", "train_recipe": "controlled_ce"}])
def test_softcapped_target_accepts_hard_labels(algorithm):
    # Even a source that captures final hidden states may be used for hard-label CE.
    validate_yaml_against_contract(training_config(algorithm), target_contract(30.0))


def test_plugin_cannot_inject_distillation_into_hard_label_config():
    from transformers import Qwen3Config
    from vlm_dflash.dflash.factory import build_trainer_module
    from vlm_dflash.objectives import resolve_recipe

    recipe = resolve_recipe({"algorithm": {"train_recipe": "upstream_two_stage"}}, "dflash")
    draft = Qwen3Config(
        vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_target_layers=4, block_size=4,
    )
    with pytest.raises(ContractError, match=r"upstream_two_stage.*final_logit_softcapping=30"):
        build_trainer_module(
            draft, target_contract(30.0), training_config("dflash"), torch.zeros(48, 32),
            module_kwargs={"train_recipe": recipe},
        )


@pytest.mark.parametrize("method,configured_algorithm", [("jetspec", None), ("dflash2", "dflash")])
def test_direct_distillation_factory_recovers_teacher_cap_from_legacy_contract(tmp_path, method, configured_algorithm):
    from transformers import Gemma4Config
    from vlm_dflash.algorithms import get_algorithm

    cfg = training_config(configured_algorithm)
    if configured_algorithm is None:
        del cfg["algorithm"]
    contract = target_contract(30.0)
    del contract["head"]["final_logit_softcapping"]
    contract["target"] = {"model_type": "gemma4", "model_path": str(tmp_path)}
    Gemma4Config(text_config={"final_logit_softcapping": 30.0}).save_pretrained(tmp_path)
    algorithm = get_algorithm(method)
    draft_config = algorithm.build_draft_config(contract, cfg)
    with pytest.raises(ContractError, match=rf"{method}.*final_logit_softcapping=30"):
        algorithm.build_trainer_module(draft_config, contract, cfg, torch.empty(0))


def test_gemma_embedding_keeps_scale_precision_for_fp32_weights():
    scale = 2560 ** 0.5
    embed = _ScaledTargetEmbedding(2, 3, dtype=torch.float32, scale=scale).bfloat16()
    with torch.no_grad():
        embed.weight.fill_(1)
    ids = torch.tensor([1])
    expected_bf16 = torch.full((1, 3), scale, dtype=torch.bfloat16)
    assert torch.equal(embed(ids), expected_bf16)
    expected_fp32 = torch.full((1, 3), scale, dtype=torch.float32)
    assert torch.equal(embed.float()(ids), expected_fp32)
