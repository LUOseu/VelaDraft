"""CPU coverage for the dense, hybrid-attention Qwen3.5 vision-language target."""

import pytest
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5

from vlm_dflash.adapters import adapter_for_model, adapter_from_config_path, get_adapter
from vlm_dflash.eval.run import evaluate
from vlm_dflash.target.sample_capture import forward_and_capture


def _tiny_dense_config():
    return Qwen3_5Config(
        text_config={
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "layer_types": ["linear_attention", "full_attention"],
            "linear_key_head_dim": 8, "linear_value_head_dim": 8,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "rope_parameters": {
                "rope_type": "default", "rope_theta": 10000000.0,
                "mrope_section": [2, 1, 1], "mrope_interleaved": True,
                "partial_rotary_factor": 0.5,
            },
            "tie_word_embeddings": True,
        },
        vision_config={
            "depth": 1, "hidden_size": 32, "intermediate_size": 64,
            "num_heads": 4, "out_hidden_size": 32, "num_position_embeddings": 16,
            "patch_size": 2, "temporal_patch_size": 1, "spatial_merge_size": 2,
        },
        vision_start_token_id=3, image_token_id=4, vision_end_token_id=5, video_token_id=8,
        tie_word_embeddings=True,
    )


def test_dense_eval_refuses_hybrid_cache_before_loading(tmp_path):
    with pytest.raises(RuntimeError, match="eval: target family 'qwen3_5'.*DynamicCache.crop"):
        evaluate({}, tmp_path, {"target": {"model_type": "qwen3_5"}})


@torch.no_grad()
def test_dense_checkpoint_capture_uses_image_and_reference_kernels(tmp_path, monkeypatch):
    config = _tiny_dense_config()
    # Build the fixture on CPU even where optional CUDA kernels are installed.
    with monkeypatch.context() as fixture_patch, torch.random.fork_rng(devices=[]):
        fixture_patch.setattr(modeling_qwen3_5, "FusedRMSNormGated", None)
        torch.manual_seed(42)
        Qwen3_5ForConditionalGeneration(config).save_pretrained(tmp_path)

    adapter = adapter_from_config_path(tmp_path)
    assert adapter is get_adapter("qwen3_5")
    assert adapter is not get_adapter("qwen3_5_moe")
    monkeypatch.setenv("VLM_DFLASH_QWEN35_TORCH_REFERENCE", "1")
    # The loaded Gated DeltaNet must retain the reference function even after
    # the load context restores the dense transformers module's globals.
    unavailable_kernel = object()
    monkeypatch.setattr(modeling_qwen3_5, "chunk_gated_delta_rule", unavailable_kernel)
    model = adapter.load_model(
        str(tmp_path), dtype=torch.float32, attn_implementation="eager",
        local_files_only=True, backend_hint="cpu",
    ).eval()
    assert isinstance(model, Qwen3_5ForConditionalGeneration)
    assert adapter_for_model(model) is adapter
    assert modeling_qwen3_5.chunk_gated_delta_rule is unavailable_kernel

    # A 4 x 4 patch grid yields 2 x 2 image tokens at sequence positions 1..4.
    tokens = torch.tensor([3, 4, 4, 4, 4, 5, 6, 7])
    inputs = {
        "mm_token_type_ids": (tokens == config.image_token_id).long().unsqueeze(0),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
        "pixel_values": torch.randn(16, 12, generator=torch.Generator().manual_seed(7)),
    }

    def capture(pixels):
        return forward_and_capture(
            model, {**inputs, "pixel_values": pixels}, tokens,
            layer_ids=[0, 1], image_token_id=config.image_token_id,
            dtype=torch.float32, merge_size=2, store_final_hidden=True,
        )

    record = capture(inputs["pixel_values"])
    assert record["image_span"] == (1, 4)
    assert record["n_image_tokens"] == record["n_image_tokens_expected"] == 4
    assert record["hidden"].shape == (8, 64)
    assert record["position3"].shape == (3, 8)
    assert record["position3"][:, 1:5].tolist() == [[1, 1, 1, 1], [1, 1, 2, 2], [1, 2, 1, 2]]
    expected = model(input_ids=tokens[None], **inputs, output_hidden_states=True, use_cache=False)
    torch.testing.assert_close(record["hidden"], torch.cat(expected.hidden_states[1:], dim=-1)[0])
    torch.testing.assert_close(model.lm_head(record["final_hidden"]), expected.logits[0])
    blank = capture(torch.zeros_like(inputs["pixel_values"]))
    assert not torch.allclose(record["final_hidden"][-1], blank["final_hidden"][-1])
