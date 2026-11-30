"""Trainable alignment of the visual contribution to a joint softmax."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _flatten_heads(rows):
    return rows.transpose(1, 2).flatten(2)


class PostAttentionValueBridge(nn.Module):
    """Map weighted visual rows to the drafter without projecting visual KV."""

    def __init__(self, mode, heads, head_dim, hidden_size):
        super().__init__()
        self.mode = mode
        if mode == "per_head":
            self.head_matrix = nn.Parameter(torch.eye(head_dim).repeat(heads, 1, 1))
        elif mode == "cross_head":
            self.output_projection = nn.Linear(heads * head_dim, hidden_size, bias=False)
        else:
            raise ValueError("PAVB mode must be per_head or cross_head.")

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
