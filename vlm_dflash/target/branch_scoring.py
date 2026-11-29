"""Score sampled text branches against one frozen multimodal Qwen3-VL trunk."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial
from threading import RLock, get_ident
from unittest.mock import patch

import torch
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer

from ..adapters import adapter_for_model

_mlp_patch_lock = RLock()


@dataclass(frozen=True, eq=False)
class BranchTeacherState:
    """Native post-layer states and cache for one unpadded verifier request."""

    hidden_states: tuple[torch.Tensor | None, ...]
    position_ids: torch.Tensor  # original Qwen MRoPE coordinates [3, 1, S]
    past_key_values: DynamicCache
    text_mask: torch.Tensor  # [S]
    _model: torch.nn.Module
    input_ids: torch.Tensor  # [1, S], kept even when embeddings are not captured


class _PrefixCache(Cache):
    """Expose a trunk prefix to one decoder forward; appended K/V die after each layer."""

    def __init__(self, trunk: DynamicCache, length: int):
        super().__init__(layers=trunk.layers)
        self.length = length

    def get_seq_length(self, layer_idx=0):
        return self.length

    def get_mask_sizes(self, query_length, layer_idx):
        return self.length + query_length, 0

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        layer = self.layers[layer_idx]
        return (torch.cat((layer.keys[..., :self.length, :], key_states), dim=-2),
                torch.cat((layer.values[..., :self.length, :], value_states), dim=-2))


def _mlp_by_rows(forward, chunk_rows, owner, hidden_states):
    if hidden_states.size(-2) <= chunk_rows or get_ident() != owner:
        return forward(hidden_states)
    output = torch.empty_like(hidden_states)
    for start in range(0, hidden_states.size(-2), chunk_rows):
        rows = slice(start, start + chunk_rows)
        output[..., rows, :] = forward(hidden_states[..., rows, :])
    return output


@contextmanager
def _chunked_prefill_mlp(layers, chunk_rows):
    if not chunk_rows:
        yield
        return
    with _mlp_patch_lock, ExitStack() as patched:
        owner = get_ident()
        for layer in layers:
            mlp = layer.mlp
            patched.enter_context(patch.object(mlp, "forward", partial(_mlp_by_rows, mlp.forward, chunk_rows, owner)))
        yield


@torch.no_grad()
def prefill_branch_teacher(model, trunk_inputs: dict, *, hidden_layer_ids=None, mlp_chunk_rows=0) -> BranchTeacherState:
    """Run the vision and text stacks once on a complete multimodal reference row.

    Accepts Qwen3-VL processor tensors, optionally with the original [3,1,S]
    spatial positions or [4,1,S] text-plus-spatial positions. Positions are
    computed from this request so interleaved media and text keep their native
    coordinates. With zero-based `hidden_layer_ids`, keep only the requested
    draft taps and normalized final state. Other slots are None and the HF
    layer indexing is preserved.
    """
    if getattr(model.config, "model_type", None) != "qwen3_vl" or model.training:
        raise ValueError("The branch teacher requires a Qwen3-VL target in eval mode.")
    if mlp_chunk_rows < 0:
        raise ValueError("Teacher MLP chunk rows must be nonnegative.")
    core = model.model
    config = core.language_model.config
    if (any(t != "full_attention" for t in (getattr(config, "layer_types", None) or []))
            or getattr(config, "sliding_window", None) or getattr(config, "attention_chunk_size", None)):
        raise ValueError("The branch teacher requires full causal attention in every layer.")
    rope_type = core.language_model.rotary_emb.rope_type
    if "dynamic" in rope_type or rope_type == "longrope":
        raise ValueError("Length-dependent RoPE cannot share exact cache states between different prefixes.")
    fields = {"input_ids", "attention_mask", "mm_token_type_ids", "position_ids",
              "image_grid_thw", "pixel_values", "video_grid_thw", "pixel_values_videos"}
    controls = {"output_hidden_states", "use_cache", "return_dict", "logits_to_keep"}
    unknown = set(trunk_inputs) - fields - controls
    if unknown:
        raise ValueError(f"Unsupported packed, cached or non-native trunk inputs: {sorted(unknown)}")
    device = model.get_input_embeddings().weight.device
    args = {k: v.to(device) for k, v in trunk_inputs.items() if k in fields and v is not None}
    ids = args.get("input_ids")
    if ids is None or ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != torch.long or not ids.shape[1]:
        raise ValueError("input_ids must contain one nonempty unpadded [1,S] row of token IDs.")
    mask = args.get("attention_mask")
    if mask is not None and (mask.shape != ids.shape or not (mask == 1).all()):
        raise ValueError("The trunk requires an unpadded, unpacked sequence with all real keys.")
    image_mask = ids.eq(model.config.image_token_id)
    video_mask = ids.eq(model.config.video_token_id)
    types = args.get("mm_token_type_ids", torch.zeros_like(ids))
    expected_types = image_mask.long() + 2 * video_mask.long()
    if types.shape != ids.shape or not torch.equal(types, expected_types):
        raise ValueError("mm_token_type_ids must match the native Qwen3-VL image, video and text positions.")
    for modality, present, pixels in (
        ("image", bool(image_mask.any()), "pixel_values"),
        ("video", bool(video_mask.any()), "pixel_values_videos"),
    ):
        if (pixels in args) != present or (f"{modality}_grid_thw" in args) != present:
            raise ValueError(f"Each {modality} needs its pixels and original grid, matching the token span.")
    positions, _ = core.get_rope_index(
        ids, types, image_grid_thw=args.get("image_grid_thw"), video_grid_thw=args.get("video_grid_thw")
    )
    absolute = torch.arange(ids.shape[1], device=device).reshape(1, 1, -1)
    position4 = torch.cat((absolute, positions), dim=0)
    provided = args.get("position_ids")
    if provided is not None and not (torch.equal(provided, positions) or torch.equal(provided, position4)):
        raise ValueError("Explicit positions must match the original unpacked text and media coordinates.")
    # Supplying the positions bypasses HF's model-wide rope_deltas state.
    args["position_ids"] = position4
    layers = core.language_model.layers
    with _chunked_prefill_mlp(layers, mlp_chunk_rows):
        if hidden_layer_ids is None:
            output = core(**args, use_cache=True, output_hidden_states=True, return_dict=True)
            hidden_states = output.hidden_states
        else:
            adapter = adapter_for_model(model)
            with adapter.capture_hidden_layers(model, hidden_layer_ids, include_final=True) as captured:
                output = core(**args, use_cache=True, output_hidden_states=False, return_dict=True)
            # Index zero is the initial embedding. Decoder layer i has index i + 1.
            hidden_states = (None, *(captured.get(i) for i in range(len(layers))))
    cache = output.past_key_values
    if not isinstance(cache, DynamicCache) or any(type(layer) is not DynamicLayer for layer in cache.layers):
        raise ValueError("Branch scoring requires full-attention DynamicCache layers.")
    return BranchTeacherState(hidden_states, positions, cache, expected_types[0].eq(0), model, ids.clone())


def _tree_suffix(model, state, anchors, tokens):
    # Node identity includes the trunk anchor and the entire preceding history.
    # The negative parent IDs represent trunk roots and cannot collide with nodes.
    node_for_edge = {}
    nodes, roots, depths = [], [], []
    rows, ancestors, paths = [], [], []
    histories = torch.cat((anchors[:, None], tokens), dim=1).tolist()
    for anchor, *history in histories:
        parent = -anchor - 1
        path = []
        for depth, token in enumerate(history, start=1):
            edge = (parent, token)
            node = node_for_edge.get(edge)
            if node is None:
                node = node_for_edge[edge] = len(nodes)
                nodes.append(token)
                roots.append(anchor)
                depths.append(depth)
                rows.extend([node] * depth)
                ancestors.extend(path)
                ancestors.append(node)
            path.append(node)
            parent = node
        paths.append(path)

    prefix = max(roots) + 1
    root_ids = anchors.new_tensor(roots)
    coords = state.position_ids.index_select(2, root_ids) + anchors.new_tensor(depths)
    dtype = state.hidden_states[-1].dtype
    mask = torch.full((len(nodes), prefix + len(nodes)), -torch.inf, dtype=dtype, device=anchors.device)
    mask[:, :prefix].masked_fill_(torch.arange(prefix, device=anchors.device) <= root_ids[:, None], 0)
    mask[anchors.new_tensor(rows), prefix + anchors.new_tensor(ancestors)] = 0
    out = model.model.language_model(input_ids=anchors.new_tensor([nodes]), position_ids=coords,
                                     attention_mask=mask[None, None], past_key_values=_PrefixCache(state.past_key_values, prefix),
                                     use_cache=False, output_hidden_states=False, return_dict=True)
    hidden = out.last_hidden_state[0]
    return hidden[torch.tensor(paths, dtype=torch.long, device=hidden.device)]


@torch.no_grad()
def score_teacher_branches(model, state: BranchTeacherState, anchors: torch.Tensor, proposal_tokens: torch.Tensor,
                           *, mode: str = "tree") -> torch.Tensor:
    """Return normalized pre-head states [R,L,H] for the next-token score at each proposal.

    Anchor indices are absolute and inclusive. Slot zero uses the trunk hidden
    at the anchor. Each subsequent slot consumes the preceding proposal token.
    Tree mode uses one decoder call for all distinct nonempty histories. Serial
    mode uses one native causal decoder call per branch, reusing the same trunk.
    """
    if mode not in ("tree", "serial"):
        raise ValueError("Branch scoring mode must be tree or serial.")
    if model is not state._model or model.training:
        raise ValueError("Branch states must be scored by their original verifier in eval mode.")
    if (anchors.ndim != 1 or anchors.dtype != torch.long or proposal_tokens.ndim != 2
            or proposal_tokens.dtype != torch.long or proposal_tokens.shape[0] != len(anchors)):
        raise ValueError("Expected inclusive long anchors [R] and matching long proposal_tokens [R,L].")
    device = state.position_ids.device
    anchors, proposal_tokens = anchors.to(device), proposal_tokens.to(device)
    if ((anchors < 0) | (anchors >= state.position_ids.shape[-1])).any():
        raise ValueError("An anchor is outside the original trunk.")
    if not state.text_mask[anchors].all():
        raise ValueError("A branch needs a known text anchor outside media spans.")
    cfg = model.config
    # Generated IDs have no attached media, including any sampled image/video
    # control tokens. HF cached generation embeds them as text.
    if ((proposal_tokens < 0) | (proposal_tokens >= cfg.text_config.vocab_size)).any():
        raise ValueError("Proposal token IDs must fall within the teacher vocabulary.")
    end = state.hidden_states[-1]
    count, width = proposal_tokens.shape
    if not count or not width:
        return end.new_empty((count, width, end.shape[-1]))
    first = end[0].index_select(0, anchors.to(end.device)).unsqueeze(1)
    if width == 1:
        return first
    tokens = proposal_tokens[:, :-1]
    if mode == "tree":
        if cfg.text_config._attn_implementation not in ("eager", "sdpa"):
            raise ValueError("The packed tree ancestor mask requires the eager or SDPA Qwen3-VL attention backend.")
        suffix = _tree_suffix(model, state, anchors, tokens)
    else:
        states = []
        depth = torch.arange(1, width, device=device)
        for anchor, branch in zip(anchors.tolist(), tokens):
            coords = state.position_ids[:, :, anchor:anchor + 1] + depth
            out = model.model.language_model(input_ids=branch[None], position_ids=coords,
                                             past_key_values=_PrefixCache(state.past_key_values, anchor + 1),
                                             use_cache=False, output_hidden_states=False, return_dict=True)
            states.append(out.last_hidden_state[0])
        suffix = torch.stack(states)
    return torch.cat((first, suffix), dim=1)
