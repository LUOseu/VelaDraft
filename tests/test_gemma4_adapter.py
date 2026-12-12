"""Single-image target contracts, exercised with a small native Gemma 4."""

from types import SimpleNamespace

import pytest
import torch

from vlm_dflash.adapters.gemma4 import Gemma4Adapter
from vlm_dflash.contract import ContractError
from vlm_dflash.target.sample_capture import forward_and_capture_batch


def tiny_gemma4_image():
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    config = Gemma4Config(
        text_config=dict(
            vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, global_head_dim=8,
            sliding_window=32, layer_types=["sliding_attention", "full_attention"] * 2,
            hidden_size_per_layer_input=4, vocab_size_per_layer_input=48, num_kv_shared_layers=2,
            final_logit_softcapping=30.0, pad_token_id=0,
        ),
        vision_config=dict(
            hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=4, head_dim=8, patch_size=2, pooling_kernel_size=2,
            position_embedding_size=16,
        ),
        image_token_id=40, boi_token_id=41, eoi_token_id=42,
        video_token_id=43, audio_token_id=44,
        attn_implementation="eager",
    )
    model = Gemma4ForConditionalGeneration(config).eval()
    ids = torch.tensor([[2, 41, 40, 42, 10, 11]])
    mm_types = ids.eq(40).long()
    coords = torch.tensor([[[0, 0], [1, 0], [0, 1], [1, 1]] + [[-1, -1]] * 4])
    inputs = {
        "pixel_values": torch.randn(1, 8, 12), "image_position_ids": coords,
        "mm_token_type_ids": mm_types, "attention_mask": torch.ones_like(ids),
    }
    return model, ids, inputs


def test_pooled_patch_budget_and_tokens():
    adapter = Gemma4Adapter()
    image = SimpleNamespace(patch_size=16, pooling_kernel_size=3, max_soft_tokens=280)
    bounds = adapter.processor_pixel_bounds(SimpleNamespace(image_processor=image), None)
    assert bounds["min_pixels"] == 48**2
    assert bounds["max_pixels"] == 280 * 48**2
    assert adapter.batch_processor_images(["imgA", "imgB"]) == [["imgA"], ["imgB"]]
    assert adapter.input_embedding_scale(SimpleNamespace(hidden_size=2560)) == 2560**0.5
    tokens = {"<|image|>": 258880, "<|image>": 255999, "<image|>": 258882}
    tokenizer = SimpleNamespace(convert_tokens_to_ids=tokens.get, unk_token_id=3)
    config = SimpleNamespace(image_token_id=258880, boi_token_id=255999, eoi_token_id=258882)
    assert adapter.resolve_tokens(tokenizer, config, None)["image_token_id"] == 258880
    config.image_token_id = 255999
    with pytest.raises(ContractError, match="image_token_id"):
        adapter.resolve_tokens(tokenizer, config, None)
    del config.image_token_id
    with pytest.raises(ContractError, match="image_token_id"):
        adapter.resolve_tokens(tokenizer, config, None)
    assert "masking" in adapter.review_mask_token("<mask>")
    with pytest.raises(ContractError):
        adapter.review_mask_token("<pad>")


def test_contract_resolves_base_width_with_heterogeneous_full_attention(tmp_path, monkeypatch, capsys):
    from transformers import AutoProcessor, AutoTokenizer, Gemma4Config
    from vlm_dflash.contract import _PROCESSOR_FILES, _file_fingerprint, resolve_contract
    from vlm_dflash.utils import sha256_file, sha256_json

    config = Gemma4Config(text_config=dict(head_dim=256, global_head_dim=512, final_logit_softcapping=30.0))
    config.save_pretrained(tmp_path)
    tokens = {"<|image|>": 258880, "<|image>": 255999, "<image|>": 258882}
    tokenizer = SimpleNamespace(
        convert_tokens_to_ids=tokens.get, convert_ids_to_tokens={4: "<mask>"}.get,
        unk_token_id=3, vocab_size=262144,
    )
    processor = SimpleNamespace(image_processor=SimpleNamespace(patch_size=16, pooling_kernel_size=3, max_soft_tokens=280))
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *a, **kw: processor)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    defaults = {"mask_token_id": 4, "draft_num_hidden_layers": 1, "block_size": 4}
    contract = resolve_contract(tmp_path, defaults)
    message = capsys.readouterr().out
    assert "training only" in message
    assert "cache rollback" not in message
    assert contract["text"]["head_dim"] == 256
    assert contract["image"]["max_tokens"] == 280
    assert contract["head"]["input_embedding_scale"] == float(config.text_config.hidden_size) ** 0.5
    assert contract["head"]["final_logit_softcapping"] == 30.0
    previous_files = _file_fingerprint(tmp_path, _PROCESSOR_FILES)
    assert contract["target"]["processor_fingerprint"] == sha256_json({"files": previous_files})
    template = tmp_path / "chat_template.jinja"
    template.write_text("{{ bos_token }}", encoding="utf-8")
    updated = resolve_contract(tmp_path, defaults)["target"]
    assert updated["processor_files"] == {**previous_files, template.name: sha256_file(template)}
    assert updated["processor_fingerprint"] != contract["target"]["processor_fingerprint"]
    with pytest.raises(ContractError, match="processor-defined image bounds"):
        resolve_contract(tmp_path, {
            "mask_token_id": 4, "draft_num_hidden_layers": 1, "block_size": 4, "image_max_pixels": 20480,
        })


def test_capture_matches_native_hidden_states_with_padding_and_ple():
    from vlm_dflash.adapters import get_adapter

    model, ids, inputs = tiny_gemma4_image()
    config = model.config
    adapter = get_adapter(config.model_type)
    assert adapter.expected_image_token_counts(inputs, merge_size=2, model_config=config) == [1]
    with pytest.raises(ValueError, match="pooling size"):
        adapter.expected_image_token_counts(inputs, merge_size=3, model_config=config)
    shorter = ids[:, :-1]
    second_inputs = dict(
        inputs,
        pixel_values=torch.zeros_like(inputs["pixel_values"]),
        attention_mask=torch.ones_like(shorter),
        mm_token_type_ids=shorter.eq(40).long(),
    )
    rows = [(ids, inputs), (shorter, second_inputs)]
    prepared = [{"inputs": row_inputs, "full_ids": row_ids[0]} for row_ids, row_inputs in rows]
    records = forward_and_capture_batch(
        model, prepared, [1], 40, torch.float32, merge_size=2, store_final_hidden=True,
    )
    assert len(records) == 2
    for record, (row_ids, row_inputs) in zip(records, rows):
        with torch.inference_mode():
            reference = model(input_ids=row_ids, **row_inputs, use_cache=False, output_hidden_states=True)
        torch.testing.assert_close(record["hidden"], reference.hidden_states[2][0])
        torch.testing.assert_close(record["final_hidden"], reference.hidden_states[-1][0])
        assert record["n_image_tokens"] == record["n_image_tokens_expected"] == 1
        assert torch.equal(record["position3"][0], torch.arange(row_ids.size(1)))


@pytest.mark.parametrize("key", ["pixel_values", "image_position_ids"])
def test_image_capture_rejects_inconsistent_batch_inputs(key):
    inputs = {"pixel_values": torch.zeros(1, 8, 12), "image_position_ids": torch.zeros(1, 8, 2)}
    adapter = Gemma4Adapter()
    for bad_value, reason in [(None, "every row"), (inputs[key][:, :4], "matching")]:
        second = {**inputs, key: bad_value}
        with pytest.raises(ValueError, match=reason):
            adapter.capture_forward_inputs([{"inputs": inputs}, {"inputs": second}], "cpu")


def test_dflash_step_learns_from_gemma_image_features(tmp_path):
    from vlm_dflash.dflash.factory import build_draft_config, build_trainer_module

    model, ids, inputs = tiny_gemma4_image()
    ids = torch.cat((ids, torch.tensor([[12, 13, 14, 15, 16, 17]])), dim=1)
    inputs.update(attention_mask=torch.ones_like(ids), mm_token_type_ids=ids.eq(40).long())
    record, = forward_and_capture_batch(
        model, [{"inputs": inputs, "full_ids": ids[0]}], [1], 40, torch.float32, merge_size=2,
    )

    text = model.config.text_config
    model.config.save_pretrained(tmp_path)
    contract = {
        "target": {"model_path": str(tmp_path)},
        "layers": {"num_target_layers": text.num_hidden_layers, "draft_layer_ids": [1]},
        "rope": {"mode": "1d", "sections": None},
        "head": {"input_embedding_scale": Gemma4Adapter().input_embedding_scale(text)},
    }
    cfg = {"drafter": {
        "num_hidden_layers": 1, "block_size": 4, "mask_token_id": 47,
        "attention_backend": "sdpa", "spatial_rope_enabled": False, "num_anchors": 2,
    }}
    draft_config = build_draft_config(contract, cfg)
    assert draft_config.rope_parameters["rope_theta"] == text.rope_parameters["full_attention"]["rope_theta"]
    assert draft_config.sliding_window is None

    native_embed = model.get_input_embeddings()
    trainer = build_trainer_module(draft_config, contract, cfg, native_embed.weight.detach())
    torch.testing.assert_close(trainer.embed_tokens(ids), native_embed(ids))
    assert trainer.embed_tokens.weight is trainer.lm_head.weight
    assert not trainer.lm_head.weight.requires_grad
    features = record["hidden"].unsqueeze(0).clone()
    torch.testing.assert_close(trainer.lm_head(features), model.lm_head(features))

    loss_mask = torch.ones_like(ids)
    loss_mask[:, :6] = 0
    optimizer = torch.optim.SGD(trainer.parameters(), lr=0.01)
    metrics = trainer(input_ids=ids, hidden_states=features, loss_mask=loss_mask)
    assert torch.isfinite(metrics.loss)
    metrics.loss.backward()
    weight = trainer.draft_model.fc.weight
    assert torch.isfinite(weight.grad).all() and weight.grad.norm() > 0
    before = weight.detach().clone()
    optimizer.step()
    assert not torch.equal(weight, before)


@pytest.mark.parametrize("mode", ["sequential", "parallel", "strict_parallel"])
def test_gemma_training_adapter_refuses_speculative_eval(tmp_path, mode):
    from vlm_dflash.eval.run import evaluate

    with pytest.raises(RuntimeError, match=r"eval: speculative decoding .* not implemented .*'gemma4'"):
        evaluate({"eval": {"verification": mode}}, tmp_path, {"target": {"model_type": "gemma4"}})


def test_gemma_training_adapter_refuses_speculative_benchmark(tmp_path):
    from vlm_dflash.benchmark.harness import run_benchmark

    with pytest.raises(RuntimeError, match=r"benchmark: speculative decoding .* not implemented .*'gemma4'"):
        run_benchmark({}, tmp_path, {"target": {"model_type": "gemma4"}}, [], out_dir=tmp_path / "out")
