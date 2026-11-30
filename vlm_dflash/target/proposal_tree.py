"""Qwen3-VL packed ancestor attention and greedy tree cache commits."""

from __future__ import annotations

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

from ..serving.proposal_tree import ProposalTree


def tree_prompt_positions(model, input_ids: torch.Tensor, prompt: dict) -> torch.Tensor:
    """Build request-local [absolute, temporal, height, width] prefix positions."""
    if getattr(model.config, "model_type", None) != "qwen3_vl" or model.training:
        raise ValueError("Proposal tree verification requires an eval-mode Qwen3-VL target.")
    decoder = model.model.language_model
    cfg = decoder.config
    if (any(kind != "full_attention" for kind in (getattr(cfg, "layer_types", None) or ()))
            or getattr(cfg, "sliding_window", None) or getattr(cfg, "attention_chunk_size", None)):
        raise ValueError("Proposal tree verification requires full attention in every target layer.")
    if cfg._attn_implementation not in {"eager", "sdpa"}:
        raise ValueError("The packed proposal tree requires eager or SDPA target attention.")
    rope_type = decoder.rotary_emb.rope_type
    if "dynamic" in rope_type or rope_type == "longrope":
        raise ValueError("Proposal tree verification requires length-independent RoPE.")
    fields = {"input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw",
              "video_grid_thw", "pixel_values", "pixel_values_videos"}
    unknown = set(prompt) - fields
    if unknown:
        raise ValueError(f"Unsupported proposal tree prompt inputs: {sorted(unknown)}.")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0 or input_ids.dtype != torch.long:
        raise ValueError("Proposal tree verification requires one nonempty unpadded [1, S] row of token IDs.")
    attention_mask = prompt.get("attention_mask")
    if attention_mask is not None and (attention_mask.shape != input_ids.shape or not (attention_mask == 1).all()):
        raise ValueError("Proposal tree verification requires an unpadded prompt with all keys visible.")
    absolute = torch.arange(input_ids.shape[1], device=input_ids.device).view(1, 1, -1)
    grids = {name: prompt.get(name) for name in ("image_grid_thw", "video_grid_thw")}
    if any(grid is not None for grid in grids.values()):
        token_types = prompt.get("mm_token_type_ids")
        if token_types is None:
            raise ValueError("A multimodal proposal tree prompt requires mm_token_type_ids.")
        spatial, _ = model.model.get_rope_index(input_ids, token_types, attention_mask=attention_mask, **grids)
    else:
        spatial = absolute.expand(3, -1, -1)
    return torch.cat((absolute, spatial), dim=0)


def packed_tree_inputs(tree: ProposalTree, *, root_position: torch.Tensor, prefix_length: int,
                      dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Encode physical KV columns separately from logical positions on each path."""
    device = tree.token_ids.device
    node_count = len(tree.parents)
    mask = torch.zeros((node_count, prefix_length + node_count), device=device, dtype=dtype)
    mask[:, prefix_length:] = -torch.inf
    rows, ancestors = [], []
    for row in range(node_count):
        ancestor = row
        while ancestor >= 0:
            rows.append(row)
            ancestors.append(prefix_length + ancestor)
            ancestor = tree.parents[ancestor]
    mask[tree.token_ids.new_tensor(rows), tree.token_ids.new_tensor(ancestors)] = 0
    return {
        "input_ids": tree.token_ids,
        "attention_mask": mask[None, None],
        "position_ids": root_position + tree.token_ids.new_tensor(tree.depths),
    }


def require_tree_cache(cache: DynamicCache) -> None:
    if type(cache) is not DynamicCache or not cache.layers or any(type(layer) is not DynamicLayer for layer in cache.layers):
        raise ValueError("Proposal tree verification requires native full-attention DynamicCache layers.")


def compact_tree_cache(cache: DynamicCache, *, prefix_length: int, path: tuple[int, ...]) -> None:
    """Keep the accepted target K/V rows in place and crop the rejected siblings."""
    if path != tuple(range(len(path))):
        indices = torch.tensor(path, device=cache.layers[0].keys.device, dtype=torch.long)
        for layer in cache.layers:
            for tensor in (layer.keys, layer.values):
                suffix = tensor[..., prefix_length:, :]
                suffix[..., :len(path), :].copy_(suffix.index_select(-2, indices))
    cache.crop(prefix_length + len(path))
