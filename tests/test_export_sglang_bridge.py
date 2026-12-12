"""Native SGLang draft conversion against a local, miniature VelaDraft export."""

import copy

import pytest
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, Qwen3Config

from vlm_dflash.contract import (
    _MODEL_FILES,
    _PROCESSOR_FILES,
    _file_fingerprint,
    _weight_shard_signature,
)
from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
from vlm_dflash.export.sglang_bridge import build_sglang_config, export_sglang_draft
from vlm_dflash.utils import read_json, sha256_file, sha256_json, write_json


@pytest.fixture
def local_export(tmp_path):
    target = tmp_path / "target"
    source = tmp_path / "export"
    target.mkdir()
    source.mkdir()
    geometry = {
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "intermediate_size": 48,
        "vocab_size": 64,
        "max_position_embeddings": 512,
    }
    base_rope = {"rope_type": "default", "rope_theta": 1000000.0}
    target_config = {
        "model_type": "qwen3_vl",
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "text_config": {
            **geometry,
            "num_hidden_layers": 6,
            "rope_parameters": {
                **base_rope,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
        },
    }
    write_json(target / "config.json", target_config)
    identity = {
        "model_path": "/former/path/target",
        "model_type": "qwen3_vl",
        "model_fingerprint": sha256_json(
            {
                "files": _file_fingerprint(target, _MODEL_FILES),
                "weights": _weight_shard_signature(target),
            }
        ),
        "processor_fingerprint": sha256_json(
            {"files": _file_fingerprint(target, _PROCESSOR_FILES)}
        ),
    }
    dflash = {
        "mask_token_id": 60,
        "target_layer_ids": [1, 4],
        "spatial_rope_enabled": True,
        "spatial_rope_mode": "replace",
        "spatial_rope_sections": [2, 1, 1],
        "spatial_rope_interleaved": True,
    }
    draft = Qwen3Config(
        **geometry,
        num_hidden_layers=2,
        num_target_layers=6,
        block_size=3,
        rope_parameters=base_rope,
        architectures=["Qwen3DFlashDraftModel"],
        dflash_config=dflash,
    )
    config = {
        "format": "vlm-dflash-export-v1",
        "method": "dflash",
        "target": identity,
        "code_commit": "1234abc",
        "checkpoint": "ckpt_final.pt",
        "drafter": {
            "num_hidden_layers": 2,
            "block_size": 3,
            "mask_token_id": 60,
            "target_layer_ids": [1, 4],
            "draft_config": draft.to_dict(),
            "spatial_rope": {
                "enabled": True,
                "mode": "replace",
                "interleaved": True,
                "sections": [2, 1, 1],
            },
        },
    }
    contract = {
        "contract_version": 1,
        "target": identity,
        "mask": {"token_id": 60},
        "layers": {
            "num_target_layers": 6,
            "num_draft_layers": 2,
            "draft_layer_ids": [1, 4],
            "block_size": 3,
        },
        "rope": {
            "interleaved": True,
            "sections": [2, 1, 1],
            "partial_rotary_factor": 1.0,
        },
    }
    write_json(source / "config.json", config)
    write_json(source / "target_contract.json", contract)
    model = Qwen3DFlashDraftModel(draft)
    save_file(model.state_dict(), source / "model.safetensors")
    checksums = {
        name: sha256_file(source / name)
        for name in ("config.json", "target_contract.json", "model.safetensors")
    }
    write_json(source / "checksums.json", checksums)
    return source, target, config, contract, target_config


def test_conversion_preserves_weights_and_stock_capture_ids(local_export, tmp_path):
    source, target, _, _, _ = local_export
    out = tmp_path / "native"
    summary = export_sglang_draft(
        source, out, target_path=target, visual_layer_ids=(2, 5)
    )
    assert summary["sglang_pin"] == "0.5.23"
    assert summary["target_path"] == str(target)
    assert summary["target_layer_ids"] == [1, 4]
    assert summary["visual_target_layer_ids"] == [2, 5]
    assert summary["source_code_commit"] == "1234abc"
    assert summary["weights_sha256"] == sha256_file(source / "model.safetensors")
    assert (source / "model.safetensors").read_bytes() == (
        out / "model.safetensors"
    ).read_bytes()
    assert (source / "target_contract.json").read_bytes() == (
        out / "target_contract.json"
    ).read_bytes()
    native = AutoConfig.from_pretrained(out, local_files_only=True)
    assert native.architectures == ["DFlashDraftModel"]
    assert native.model_type == "qwen3"
    assert native.dflash_config["target_layer_ids"] == [1, 4]
    assert native.dflash_config["mask_token_id"] == 60
    assert native.dflash_config["block_size"] == 3
    assert native.rope_parameters == {"rope_type": "default", "rope_theta": 1000000.0}
    assert read_json(out / "bridge.json") == summary
    with pytest.raises(FileExistsError):
        export_sglang_draft(source, out, target_path=target, visual_layer_ids=(2, 5))


def test_conversion_rejects_wrong_mrope_and_uncapturable_layers(local_export):
    _, _, source_config, contract, target_config = local_export
    wrong_target = copy.deepcopy(target_config)
    wrong_target["text_config"]["rope_parameters"]["rope_theta"] = 500000.0
    with pytest.raises(ValueError, match="RoPE"):
        build_sglang_config(source_config, contract, wrong_target, (2, 5))
    source_config["drafter"]["target_layer_ids"][-1] = 5
    with pytest.raises(ValueError, match="capture"):
        build_sglang_config(source_config, contract, target_config, (2, 5))


def test_conversion_checks_source_digest_and_full_native_tensor_geometry(
    local_export, tmp_path
):
    source, target, _, _, _ = local_export
    weights = source / "model.safetensors"
    values = load_file(weights)
    values["layers.0.self_attn.q_proj.weight"] = values[
        "layers.0.self_attn.q_proj.weight"
    ][:-1].contiguous()
    save_file(values, weights)
    out = tmp_path / "native"
    with pytest.raises(ValueError, match="checksum.*model.safetensors"):
        export_sglang_draft(source, out, target_path=target, visual_layer_ids=(2, 5))
    checksums = read_json(source / "checksums.json")
    checksums["model.safetensors"] = sha256_file(weights)
    write_json(source / "checksums.json", checksums)
    with pytest.raises(ValueError, match="q_proj.weight.*shape"):
        export_sglang_draft(source, out, target_path=target, visual_layer_ids=(2, 5))
    assert not out.exists()


def test_target_verification_checks_jinja_when_recorded(local_export):
    from vlm_dflash.contract import _processor_file_fingerprint
    from vlm_dflash.export.sglang_bridge import _verify_target

    _, target, export, contract, _ = local_export
    template = target / "chat_template.jinja"
    template.write_text("{{ messages }}", encoding="utf-8")
    _verify_target(target, export, contract)  # Existing export without a Jinja fingerprint.

    files = _processor_file_fingerprint(target)
    contract["target"]["processor_files"] = files
    digest = sha256_json({"files": files})
    contract["target"]["processor_fingerprint"] = export["target"]["processor_fingerprint"] = digest
    _verify_target(target, export, contract)
    template.write_text("{{ bos_token }}{{ messages }}", encoding="utf-8")
    with pytest.raises(ValueError, match="processor fingerprint"):
        _verify_target(target, export, contract)


def test_conversion_rejects_different_local_target(local_export, tmp_path):
    source, target, _, _, _ = local_export
    write_json(target / "processor_config.json", {"changed": True})
    with pytest.raises(ValueError, match="processor fingerprint"):
        export_sglang_draft(
            source, tmp_path / "native", target_path=target, visual_layer_ids=(2, 5)
        )


@pytest.mark.parametrize("mode,separate,score_extensions", [
    ("per_head", False, {}), ("cross_head", True, {}),
    ("cross_head", True, {"visual_lse_bias": True, "key_bridge": True}),
])
def test_pavb_conversion_keeps_trained_mapping_and_extension_weights(
    local_export, tmp_path, mode, separate, score_extensions,
):
    source, target, config, contract, target_config = local_export
    draft_config = config["drafter"]["draft_config"]
    settings = {"mode": mode, "target_layer_ids": [2, 5], "separate_query": separate, **score_extensions}
    draft_config["dflash_config"]["pavb"] = settings
    write_json(source / "config.json", config)
    draft = Qwen3DFlashDraftModel(Qwen3Config.from_dict(draft_config))
    weights = source / "model.safetensors"
    save_file(draft.state_dict(), weights)
    checksums = read_json(source / "checksums.json")
    checksums.update({name: sha256_file(source / name) for name in checksums})
    write_json(source / "checksums.json", checksums)

    with pytest.raises(ValueError, match="PAVB.*layer mapping"):
        build_sglang_config(config, contract, target_config, (5, 2))
    out = tmp_path / "native"
    summary = export_sglang_draft(source, out, target_path=target, visual_layer_ids=(2, 5))
    native = AutoConfig.from_pretrained(out, local_files_only=True)
    assert native.architectures == ["VelaPavbDFlashDraftModel"]
    assert native.dflash_config["pavb"] == summary["pavb"] == settings
    assert (out / weights.name).read_bytes() == weights.read_bytes()

    malformed = load_file(weights)
    key = "pavb.output_projection.weight" if separate else "pavb.head_matrix"
    if score_extensions:
        key = "pavb.key_bridge"
    del malformed[f"layers.0.self_attn.{key}"]
    save_file(malformed, weights)
    checksums[weights.name] = sha256_file(weights)
    write_json(source / "checksums.json", checksums)
    bad_out = tmp_path / "bad_native"
    with pytest.raises(ValueError, match=r"Missing.*pavb\."):
        export_sglang_draft(source, bad_out, target_path=target, visual_layer_ids=(2, 5))
    assert not bad_out.exists()


def test_pavb_conversion_requires_matching_donor_query_geometry(local_export):
    _, _, config, contract, target_config = local_export
    config["drafter"]["draft_config"]["dflash_config"]["pavb"] = {
        "mode": "cross_head", "target_layer_ids": [2, 5], "separate_query": True
    }
    target_config["text_config"]["num_attention_heads"] = 8
    with pytest.raises(ValueError, match="PAVB.*query geometry"):
        build_sglang_config(config, contract, target_config, (2, 5))


def test_conversion_can_share_published_safetensors_inode(local_export, tmp_path):
    source, target, _, _, _ = local_export
    out = tmp_path / "native"
    summary = export_sglang_draft(source, out, target_path=target, visual_layer_ids=(2, 5), link_weights=True)
    assert (source / "model.safetensors").samefile(out / "model.safetensors")
    assert summary["weights_sha256"] == sha256_file(out / "model.safetensors")
