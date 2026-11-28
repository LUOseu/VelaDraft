"""Load a tiny checkpoint in the published MMFlash format without target weights."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
from vlm_dflash.export.hf import load_mmflash_drafter
from vlm_dflash.utils import sha256_file


@pytest.fixture
def checkpoint(tmp_path):
    config = {
        "architectures": ["DFlashDraftModel"],
        "model_type": "qwen3",
        "vocab_size": 128,
        "draft_vocab_size": 128,
        "hidden_size": 24,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_target_layers": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "layer_types": ["full_attention"] * 2,
        "max_position_embeddings": 128,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10_000_000},
        "block_size": 4,
        "dflash_config": {"mask_token_id": 127, "target_layer_ids": [6, 2]},
        "dtype": "bfloat16",
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    reference_config = Qwen3Config.from_dict(config)
    reference_config._attn_implementation = "sdpa"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        reference = Qwen3DFlashDraftModel(reference_config).eval()
    weights = {name: tensor.bfloat16() for name, tensor in reference.state_dict().items()}
    save_file(weights, tmp_path / "model.safetensors")
    reference.load_state_dict(weights)
    return reference


def test_load_mmflash_drafter_preserves_published_weights_and_forward(tmp_path, checkpoint):
    # The loader promises a CPU module even when the caller uses another default device.
    with torch.device("meta"):
        loaded = load_mmflash_drafter(tmp_path)
    assert loaded.fc.weight.device.type == "cpu"
    assert loaded.rotary_emb.inv_freq.device.type == "cpu"
    assert not loaded.training
    assert loaded.config._attn_implementation == "sdpa"
    assert loaded.target_layer_ids == [6, 2]
    assert loaded.mask_token_id == 127
    assert loaded.block_size == 4
    assert loaded.rotary_dim == 8
    assert not loaded.spatial_rope_enabled
    torch.testing.assert_close(loaded.rotary_emb.inv_freq, checkpoint.rotary_emb.inv_freq)
    original_state = checkpoint.state_dict()
    loaded_state = loaded.state_dict()
    assert loaded_state.keys() == original_state.keys()
    for name, tensor in loaded_state.items():
        assert tensor.dtype == torch.bfloat16, name
        assert torch.equal(tensor.float(), original_state[name]), name

    # Comparing in float32 keeps this offline test runnable on CPUs without BF16 SDPA.
    generator = torch.Generator().manual_seed(7)
    inputs = {
        "position_ids": torch.arange(7).unsqueeze(0),
        "noise_embedding": torch.randn(1, 4, 24, generator=generator),
        "target_hidden": torch.randn(1, 3, 48, generator=generator),
    }
    with torch.inference_mode():
        actual = loaded.float()(**inputs)
        expected = checkpoint.float()(**inputs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_load_mmflash_drafter_preserves_cpu_construction_in_other_threads(tmp_path, checkpoint, monkeypatch):
    from vlm_dflash.algorithms.dflash import DFlashAlgorithm

    build = DFlashAlgorithm.build_inference_module
    devices = []

    def build_while_another_thread_creates_a_layer(self, config, attention_backend):
        with ThreadPoolExecutor(max_workers=1) as pool:
            layer = pool.submit(torch.nn.Linear, 2, 2, device="cpu").result()
        devices.append(layer.weight.device.type)
        return build(self, config, attention_backend)

    monkeypatch.setattr(DFlashAlgorithm, "build_inference_module", build_while_another_thread_creates_a_layer)
    load_mmflash_drafter(tmp_path)
    assert devices == ["cpu"]


@pytest.mark.parametrize("damage", ["missing", "wrong_shape"])
def test_load_mmflash_drafter_rejects_invalid_weights(tmp_path, checkpoint, damage):
    weights = checkpoint.state_dict()
    if damage == "missing":
        del weights["fc.weight"]
    else:
        weights["fc.weight"] = weights["fc.weight"][:-1]
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises((RuntimeError, ValueError), match=r"fc\.weight"):
        load_mmflash_drafter(tmp_path)


def test_load_mmflash_drafter_rejects_out_of_range_target_layer(tmp_path, checkpoint):
    path = tmp_path / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["dflash_config"]["target_layer_ids"] = [1, config["num_target_layers"]]
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="target_layer_ids"):
        load_mmflash_drafter(tmp_path)


def test_load_mmflash_drafter_rejects_target_config(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_mmflash_drafter(tmp_path)


@pytest.mark.integration
def test_published_mmflash_4b_draft_block():
    path = os.environ.get("VLM_DFLASH_TEST_MMFLASH")
    if not path:
        pytest.skip("set VLM_DFLASH_TEST_MMFLASH to a local FSCCS/Qwen3.5-4B-MMFlash directory")
    digest = sha256_file(Path(path) / "model.safetensors")
    assert digest == "f4ecb94a786c09ccda3b7d9b1a32d95161dd90dd59d9ab8a3cbb42380b2c5d35", (
        f"Expected the published FSCCS/Qwen3.5-4B-MMFlash weights; got SHA-256 {digest}"
    )
    draft = load_mmflash_drafter(path)
    assert (draft.block_size, draft.mask_token_id, draft.target_layer_ids) == (16, 248070, [1, 8, 15, 22, 29])
    weight = draft.fc.weight
    assert weight.dtype == torch.bfloat16
    generator = torch.Generator().manual_seed(7)
    with torch.inference_mode():
        hidden = draft(
            position_ids=torch.arange(18).unsqueeze(0),
            noise_embedding=torch.randn(1, 16, 2560, dtype=weight.dtype, generator=generator),
            target_hidden=torch.randn(1, 2, 5 * 2560, dtype=weight.dtype, generator=generator),
        )
    assert hidden.shape == (1, 16, 2560)
    assert torch.isfinite(hidden).all() and torch.count_nonzero(hidden) > 0
