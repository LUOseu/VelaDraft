"""Trainable alignment of the visual contribution to a joint softmax."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


PAVB_SCORE_EXTENSIONS = ("visual_lse_bias", "key_bridge")


def _flatten_heads(rows):
    return rows.transpose(1, 2).flatten(2)


class PostAttentionValueBridge(nn.Module):
    """Map weighted visual rows to the drafter without projecting visual KV."""

    def __init__(self, mode, heads, head_dim, hidden_size, *, visual_lse_bias=False, key_bridge=False):
        super().__init__()
        self.mode = mode
        self.heads, self.head_dim = heads, head_dim
        if mode == "per_head":
            self.head_matrix = nn.Parameter(torch.eye(head_dim).repeat(heads, 1, 1))
        elif mode == "cross_head":
            self.output_projection = nn.Linear(heads * head_dim, hidden_size, bias=False)
        else:
            raise ValueError("PAVB mode must be per_head or cross_head.")
        self.register_parameter("visual_lse_bias", None)
        self.register_parameter("key_bridge", None)
        self.enable_score_extensions(visual_lse_bias=visual_lse_bias, key_bridge=key_bridge)

    def enable_score_extensions(self, *, visual_lse_bias=False, key_bridge=False):
        if key_bridge and self.head_dim % 2:
            raise ValueError("The PAVB key bridge requires an even head dimension for HF rotary pairs.")
        weight = self.head_matrix if self.mode == "per_head" else self.output_projection.weight
        if visual_lse_bias and self.visual_lse_bias is None:
            self.visual_lse_bias = nn.Parameter(weight.new_zeros(self.heads))
        if key_bridge and self.key_bridge is None:
            coefficients = weight.new_zeros(self.heads, self.head_dim // 2, 2)
            coefficients[..., 0] = 1
            self.key_bridge = nn.Parameter(coefficients)

    def transform_visual_query(self, query):
        """Apply A^T to [...,H,D] queries using HF rotate_half channel pairs."""
        # A acts as complex multiplication by (real + imaginary*i) and
        # commutes with the independent rotations of the native key pairs.
        real, imaginary = self.key_bridge.unbind(-1)
        x, y = query.chunk(2, dim=-1)
        return torch.cat((real * x + imaginary * y, real * y - imaginary * x), dim=-1)

    def visual_contribution(self, visual, local_projection):
        if self.mode == "cross_head":
            return self.output_projection(_flatten_heads(visual))
        visual = torch.einsum("bhqd,hde->bhqe", visual, self.head_matrix)
        return F.linear(_flatten_heads(visual), local_projection.weight)

    def combine(self, local, visual, local_projection):
        """Consume the separately weighted [B,H,Q,D] softmax contributions."""
        if self.mode == "cross_head":
            return local_projection(_flatten_heads(local)) + self.output_projection(_flatten_heads(visual))
        visual = torch.einsum("bhqd,hde->bhqe", visual, self.head_matrix)
        return local_projection(_flatten_heads(local + visual))


def validate_pavb_mapping(draft, target_layer_ids):
    settings = draft.config.dflash_config.get("pavb")
    if settings is not None and list(target_layer_ids) != settings["target_layer_ids"]:
        raise ValueError("PAVB requires the checkpoint's trained target layer mapping.")


def enable_pavb_score_extensions(draft, *, visual_lse_bias=False, key_bridge=False):
    """Add score parameters to an existing PAVB checkpoint at neutral initialization."""
    settings = draft.config.dflash_config["pavb"]
    extensions = {name: True for name, enabled in zip(
        PAVB_SCORE_EXTENSIONS, (visual_lse_bias, key_bridge), strict=True,
    ) if enabled and not settings.get(name, False)}
    if extensions:
        for layer in draft.layers:
            layer.self_attn.pavb.enable_score_extensions(**extensions)
        settings.update(extensions)


@torch.no_grad()
def configure_pavb(draft, mode, target_layer_ids, *, target=None):
    """Add a bridge to a projected checkpoint, optionally borrowing target projections."""
    layer_ids = list(target_layer_ids)
    if mode not in {"per_head", "cross_head"}:
        raise ValueError("PAVB mode must be per_head or cross_head.")
    if len(layer_ids) != len(draft.layers) or min(layer_ids) < 0:
        raise ValueError("PAVB requires one valid target layer per draft layer.")
    settings = {"mode": mode, "target_layer_ids": layer_ids, "separate_query": target is not None}
    if draft.config.dflash_config.get("pavb") is not None:
        if draft.config.dflash_config["pavb"] != settings:
            raise ValueError("PAVB settings differ from the loaded checkpoint.")
        return
    if target is not None:
        if getattr(target.config, "model_type", None) != "qwen3_vl":
            raise ValueError("Target-initialized PAVB requires native Qwen3-VL attention.")
        layers = target.model.language_model.layers
        if max(layer_ids) >= len(layers):
            raise ValueError("PAVB target layer is outside the verifier.")
        donors = [layers[index].self_attn for index in layer_ids]
        for layer, source in zip(draft.layers, donors, strict=True):
            local = layer.self_attn
            if (source.q_proj.weight.shape != local.q_proj.weight.shape
                    or source.o_proj.weight.shape != local.o_proj.weight.shape
                    or source.q_norm.weight.shape != local.q_norm.weight.shape
                    or source.q_norm.variance_epsilon != local.q_norm.variance_epsilon
                    or (source.q_proj.bias is None) != (local.q_proj.bias is None)):
                raise ValueError("PAVB needs matching verifier query, normalization and output geometry.")
    else:
        donors = [None] * len(draft.layers)
    for layer, source in zip(draft.layers, donors, strict=True):
        local = layer.self_attn
        local._install_pavb(settings)
        if mode == "cross_head":
            visual_out = local.o_proj if source is None else source.o_proj
            local.pavb.output_projection.weight.copy_(visual_out.weight)
        if source is not None:
            local.pavb_query.load_state_dict(source.q_proj.state_dict())
            local.pavb_query_norm.load_state_dict(source.q_norm.state_dict())
    draft.config.dflash_config["pavb"] = settings


def pavb_query_rope(draft, target, position_ids):
    """Rotate only the compact visual queries in the native target coordinates."""
    settings = draft.config.dflash_config.get("pavb")
    if settings is None or not settings["separate_query"]:
        return None
    return target.model.language_model.rotary_emb(target.get_input_embeddings().weight, position_ids)
