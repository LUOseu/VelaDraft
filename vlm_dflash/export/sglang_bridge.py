"""Build a native SGLang 0.5.23 DFlash checkpoint from a local VelaDraft export."""

from __future__ import annotations

import math
import shutil
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

from ..contract import (
    _MODEL_FILES,
    _file_fingerprint,
    _processor_file_fingerprint,
    _weight_shard_signature,
)
from ..rope_layout import mrope_section_error
from ..serving._sglang_pavb import PAVB_ARCH, validate_pavb_config
from ..serving.sglang_worker import SGLANG_PIN
from ..utils import read_json, sha256_file, sha256_json, write_json
from .hf import EXPORT_FORMAT

_FORMAT = "vlm-dflash-sglang-draft-v1"
_SOURCE_FILES = ("config.json", "model.safetensors", "target_contract.json")


def _rope(config):
    params = config.get("rope_parameters") or config.get("rope_scaling") or {}
    theta = float(params.get("rope_theta", config.get("rope_theta") or 0))
    if (
        params.get("rope_type", params.get("type", "default")) != "default"
        or float(
            params.get(
                "partial_rotary_factor", config.get("partial_rotary_factor", 1.0)
            )
        )
        != 1.0
        or not math.isfinite(theta)
        or theta <= 0
    ):
        raise ValueError(
            "SGLang VelaServe requires default full-width RoPE with a positive base."
        )
    return params, theta


def build_sglang_config(
    export: dict,
    contract: dict,
    target_config: dict,
    visual_layer_ids: Iterable[int],
) -> dict:
    """Validate the dense Qwen3-VL contract and retain native capture-layer IDs."""
    if export.get("format") != EXPORT_FORMAT or export.get("method") != "dflash":
        raise ValueError("SGLang VelaServe requires a local VelaDraft DFlash export.")
    if (
        export["target"].get("model_type") != "qwen3_vl"
        or target_config.get("model_type") != "qwen3_vl"
        or target_config.get("architectures") != ["Qwen3VLForConditionalGeneration"]
        or target_config.get("quantization_config")
    ):
        raise ValueError(
            "SGLang VelaServe requires an unquantized dense Qwen3-VL target."
        )
    drafter = export["drafter"]
    draft = dict(drafter["draft_config"])
    options = dict(draft.get("dflash_config") or {})
    text = target_config["text_config"]
    if (
        draft.get("architectures") != ["Qwen3DFlashDraftModel"]
        or draft.get("hidden_act", "silu") != "silu"
        or draft.get("attention_bias")
        or draft.get("quantization_config")
        or export.get("visual_conditioning")
        or any(
            options.get(key)
            for key in (
                "visual_num_query_tokens",
                "inference_in_block_causal",
                "sample_from_anchor",
                "layer_routing_enabled",
                "pure_draft_prefix_len",
                "projector_type",
                "conv_kernel_size",
                "selector_rank",
                "attention_sink_bias",
            )
        )
    ):
        raise ValueError(
            "SGLang VelaServe requires a plain fixed-anchor bidirectional Qwen3 DFlash draft."
        )

    target_depth = int(text["num_hidden_layers"])
    draft_depth = int(draft["num_hidden_layers"])
    block = int(drafter["block_size"])
    mask_id = int(drafter["mask_token_id"])
    feature_layers = list(drafter["target_layer_ids"])
    if (
        not feature_layers
        or feature_layers != sorted(set(feature_layers))
        or feature_layers[0] < 0
        or feature_layers[-1] >= target_depth - 1
    ):
        raise ValueError(
            "SGLang Qwen3-VL can capture ordered DFlash feature layers before the final decoder layer."
        )
    visuals = list(visual_layer_ids)
    if len(visuals) != draft_depth or any(
        not isinstance(layer, int) or not 0 <= layer < target_depth for layer in visuals
    ):
        raise ValueError(
            "Provide one valid zero-based visual target layer ID per draft layer."
        )
    pavb = options.get("pavb")
    if pavb is not None:
        validate_pavb_config(pavb, visuals)
    if (
        draft_depth < 1
        or draft_depth != int(drafter["num_hidden_layers"])
        or block < 2
        or not 0 <= mask_id < int(text["vocab_size"])
        or draft.get("num_target_layers", target_depth) != target_depth
        or draft.get("block_size", block) != block
        or options.get("block_size", block) != block
        or options.get("mask_token_id", mask_id) != mask_id
        or list(options.get("target_layer_ids", feature_layers)) != feature_layers
        or contract["layers"]["num_target_layers"] != target_depth
        or contract["layers"]["num_draft_layers"] != draft_depth
        or contract["layers"]["block_size"] != block
        or contract["layers"]["draft_layer_ids"] != feature_layers
        or contract["mask"]["token_id"] != mask_id
    ):
        raise ValueError(
            "Inconsistent DFlash depth, block, mask or captured layers in the VelaDraft export."
        )
    for config, depth in ((text, target_depth), (draft, draft_depth)):
        layer_types = config.get("layer_types")
        if config.get("use_sliding_window") or (
            layer_types is not None and layer_types != ["full_attention"] * depth
        ):
            raise ValueError(
                "SGLang VelaServe requires full attention in the draft and target."
            )

    heads = int(draft["num_attention_heads"])
    kv_heads = int(draft["num_key_value_heads"])
    target_kv_heads = int(text["num_key_value_heads"])
    hidden = int(draft["hidden_size"])
    head_dim = int(draft.get("head_dim") or hidden // heads)
    target_head_dim = int(
        text.get("head_dim")
        or int(text["hidden_size"]) // int(text["num_attention_heads"])
    )
    if (
        min(
            heads,
            kv_heads,
            target_kv_heads,
            hidden,
            head_dim,
            int(draft["intermediate_size"]),
        )
        < 1
        or head_dim > 256
        or head_dim != target_head_dim
        or heads % kv_heads
        or heads % target_kv_heads
        or hidden != int(text["hidden_size"])
        or int(draft["vocab_size"]) != int(text["vocab_size"])
    ):
        raise ValueError(
            "Incompatible draft/target attention, hidden or vocabulary geometry."
        )
    if pavb is not None and pavb["separate_query"] and (
        heads != int(text["num_attention_heads"])
        or draft.get("rms_norm_eps", 1e-6) != text.get("rms_norm_eps", 1e-6)
        or text.get("attention_bias", False)
    ):
        raise ValueError("SGLang PAVB requires matching verifier query geometry and RMSNorm.")

    target_rope, target_theta = _rope(text)
    draft_rope, draft_theta = _rope(draft)
    sections = target_rope.get("mrope_section")
    interleaved = bool(target_rope.get("mrope_interleaved"))
    if (
        sections is None
        or any(section < 0 for section in sections)
        or mrope_section_error(sections, head_dim, interleaved)
        or draft_theta != target_theta
        or draft_rope.get("rope_dim", head_dim) != head_dim
        or not draft.get("rope_is_neox_style", draft.get("is_neox_style", True))
        or contract["rope"]["sections"] != sections
        or bool(contract["rope"]["interleaved"]) != interleaved
    ):
        raise ValueError(
            "Incompatible draft/target RoPE or recorded Qwen3-VL MRoPE layout."
        )
    spatial = drafter["spatial_rope"]
    if bool(spatial["enabled"]) != bool(options.get("spatial_rope_enabled")) or (
        spatial["enabled"]
        and (
            spatial["mode"] != "replace"
            or spatial["sections"] != sections
            or bool(spatial["interleaved"]) != interleaved
            or options.get("spatial_rope_mode") != "replace"
            or options.get("spatial_rope_sections") != sections
            or bool(options.get("spatial_rope_interleaved")) != interleaved
        )
    ):
        raise ValueError(
            "DFlash spatial RoPE must use the target's replacement MRoPE layout."
        )

    draft.pop("rope_scaling", None)
    draft["rope_parameters"] = {"rope_type": "default", "rope_theta": target_theta}
    draft.update(
        model_type="qwen3",
        architectures=["DFlashDraftModel" if pavb is None else PAVB_ARCH],
        num_target_layers=target_depth,
        block_size=block,
        dflash_config={
            **options,
            "target_layer_ids": feature_layers,
            "mask_token_id": mask_id,
            "block_size": block,
        },
        vela_serve={"visual_target_layer_ids": visuals},
    )
    return draft


def _check_weight_layout(path: Path, config: dict) -> int:
    from safetensors import safe_open

    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    head_dim = config.get("head_dim") or hidden // config["num_attention_heads"]
    query = head_dim * config["num_attention_heads"]
    kv = head_dim * config["num_key_value_heads"]
    features = len(config["dflash_config"]["target_layer_ids"])
    layer_shapes = {
        "input_layernorm.weight": (hidden,),
        "post_attention_layernorm.weight": (hidden,),
        "self_attn.q_proj.weight": (query, hidden),
        "self_attn.k_proj.weight": (kv, hidden),
        "self_attn.v_proj.weight": (kv, hidden),
        "self_attn.o_proj.weight": (hidden, query),
        "self_attn.q_norm.weight": (head_dim,),
        "self_attn.k_norm.weight": (head_dim,),
        "mlp.gate_proj.weight": (intermediate, hidden),
        "mlp.up_proj.weight": (intermediate, hidden),
        "mlp.down_proj.weight": (hidden, intermediate),
    }
    pavb = config["dflash_config"].get("pavb")
    if pavb is not None:
        if pavb["mode"] == "per_head":
            layer_shapes["self_attn.pavb.head_matrix"] = (
                config["num_attention_heads"], head_dim, head_dim,
            )
        else:
            layer_shapes["self_attn.pavb.output_projection.weight"] = (hidden, query)
        if pavb.get("visual_lse_bias", False):
            layer_shapes["self_attn.pavb.visual_lse_bias"] = (config["num_attention_heads"],)
        if pavb.get("key_bridge", False):
            layer_shapes["self_attn.pavb.key_bridge"] = (config["num_attention_heads"], head_dim // 2, 2)
        if pavb["separate_query"]:
            layer_shapes["self_attn.pavb_query.weight"] = (query, hidden)
            layer_shapes["self_attn.pavb_query_norm.weight"] = (head_dim,)
    expected = {
        "fc.weight": (hidden, hidden * features),
        "hidden_norm.weight": (hidden,),
        "norm.weight": (hidden,),
    }
    for layer in range(config["num_hidden_layers"]):
        expected.update(
            {f"layers.{layer}.{key}": shape for key, shape in layer_shapes.items()}
        )
    with safe_open(path, framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        if keys != expected.keys():
            raise ValueError(
                f"Unexpected native draft weight keys. Missing {sorted(expected.keys() - keys)}. "
                f"Extra {sorted(keys - expected.keys())}."
            )
        for key, shape in expected.items():
            tensor = weights.get_slice(key)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() not in (
                "BF16",
                "F16",
                "F32",
            ):
                raise ValueError(
                    f"{key} has shape {tensor.get_shape()} and dtype {tensor.get_dtype()}. "
                    f"Expected shape {shape} and a floating-point model dtype."
                )
    return len(expected)


def _verify_target(target: Path, export: dict, contract: dict) -> None:
    recorded = export["target"]
    # Match the file set recorded at training time, including older contracts
    # that did not fingerprint standalone Jinja chat templates.
    include_jinja = "chat_template.jinja" in contract["target"].get("processor_files", {})
    actual = {
        "model_fingerprint": sha256_json(
            {
                "files": _file_fingerprint(target, _MODEL_FILES),
                "weights": _weight_shard_signature(target),
            }
        ),
        "processor_fingerprint": sha256_json(
            {"files": _processor_file_fingerprint(target, include_jinja=include_jinja)}
        ),
    }
    for key, digest in actual.items():
        if recorded.get(key) != digest or contract["target"].get(key) != digest:
            raise ValueError(
                f"The selected local target's {key.replace('_', ' ')} differs from the VelaDraft export."
            )


def export_sglang_draft(
    export_dir: str | Path,
    out_dir: str | Path,
    *,
    target_path: str | Path | None = None,
    visual_layer_ids: Iterable[int],
    link_weights: bool = False,
) -> dict:
    """Stage a verified native checkpoint atomically, optionally sharing immutable weights."""
    source = Path(export_dir).resolve()
    out = Path(out_dir).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(
            f"SGLang draft output already exists and is not empty: {out}"
        )
    checksums = read_json(source / "checksums.json")
    for name in _SOURCE_FILES:
        if checksums.get(name) != sha256_file(source / name):
            raise ValueError(f"Source checksum mismatch for {name}.")
    export = read_json(source / "config.json")
    contract = read_json(source / "target_contract.json")
    target = Path(target_path or export["target"]["model_path"]).resolve()
    target_config = read_json(target / "config.json")
    _verify_target(target, export, contract)
    config = build_sglang_config(export, contract, target_config, visual_layer_ids)
    weights = source / "model.safetensors"
    count = _check_weight_layout(weights, config)
    summary = {
        "format": _FORMAT,
        "sglang_pin": SGLANG_PIN,
        "source_export": str(source),
        "source_code_commit": export.get("code_commit"),
        "source_checkpoint": export.get("checkpoint"),
        "source_checksums": checksums,
        "target_path": str(target),
        "target": export["target"],
        "target_layer_ids": config["dflash_config"]["target_layer_ids"],
        "visual_target_layer_ids": config["vela_serve"]["visual_target_layer_ids"],
        "block_size": config["block_size"],
        "weights_sha256": checksums[weights.name],
        "weight_tensors": count,
    }
    if pavb := config["dflash_config"].get("pavb"):
        summary["pavb"] = pavb
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".sglang-draft-") as temporary:
        staged = Path(temporary) / "draft"
        staged.mkdir()
        if link_weights:
            (staged / weights.name).hardlink_to(weights)
        else:
            shutil.copyfile(weights, staged / weights.name)
        shutil.copyfile(
            source / "target_contract.json", staged / "target_contract.json"
        )
        shutil.copyfile(source / "config.json", staged / "vela_export_config.json")
        for src_name, dest_name in zip(
            _SOURCE_FILES,
            ("vela_export_config.json", weights.name, "target_contract.json"),
        ):
            if sha256_file(staged / dest_name) != checksums[src_name]:
                raise ValueError(f"Source changed while copying {src_name}.")
        write_json(staged / "config.json", config)
        write_json(staged / "bridge.json", summary)
        staged.rename(out)
    return summary
