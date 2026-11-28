"""Indexed native Gated DeltaNet replay for HF Qwen3.5 multimodal verifiers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch
import transformers
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer


GDN_MODEL_TYPES = frozenset(("qwen3_5", "qwen3_5_moe"))


@dataclass(frozen=True, eq=False)
class GDNBranchState:
    """One request's immutable-by-convention trunk and per-anchor linear states."""

    hidden_states: tuple[torch.Tensor, ...]
    position_ids: torch.Tensor
    anchor_positions: tuple[int, ...]
    snapshots: dict[int, dict[int, tuple[torch.Tensor, torch.Tensor]]]  # anchor -> layer -> conv, recurrent
    full_kv: dict[int, tuple[torch.Tensor, torch.Tensor]]  # one whole trunk per full-attention layer
    provenance: dict
    _model: torch.nn.Module


class _ReplayCache(DynamicCache):
    """Private linear states for a batch of independent branches at one prefix."""

    def __init__(self, state, anchor, batch):
        super().__init__(config=state._model.model.language_model.config)
        for i, (key, value) in state.full_kv.items():
            layer = self.layers[i]
            layer.keys = key[..., :anchor + 1, :].expand(batch, -1, -1, -1)
            layer.values = value[..., :anchor + 1, :].expand(batch, -1, -1, -1)
            layer.is_initialized = True
        for i, (conv, recurrent) in state.snapshots[anchor].items():
            # HF's decode kernel mutates convolution state in place. Both
            # update methods copy into freshly allocated, independent rows.
            self.update_conv_state(conv.expand(batch, -1, -1), i)
            self.update_recurrent_state(recurrent.expand(batch, -1, -1, -1), i)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        # One suffix call per fork. The native layer consumes the joined K/V;
        # retaining a second copy of every full-attention prefix is unnecessary.
        layer = self.layers[layer_idx]
        return torch.cat((layer.keys, key_states), -2), torch.cat((layer.values, value_states), -2)


def _trunk_tensors(model, inputs):
    fields = {"input_ids", "attention_mask", "mm_token_type_ids", "position_ids", "image_grid_thw", "pixel_values"}
    controls = {"use_cache", "output_hidden_states", "return_dict", "logits_to_keep"}
    if unknown := set(inputs) - fields - controls:
        raise ValueError(f"Unsupported packed, cached or non-image trunk inputs: {sorted(unknown)}")
    core = model.model
    device = core.get_input_embeddings().weight.device
    args = {k: v.to(device) for k, v in inputs.items() if k in fields and v is not None}
    ids = args.get("input_ids")
    if ids is None or ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype != torch.long or not ids.shape[1]:
        raise ValueError("The trunk requires a single nonempty unpadded row of long input_ids.")
    mask = args.get("attention_mask")
    if mask is not None and (mask.shape != ids.shape or not (mask == 1).all()):
        raise ValueError("GDN replay requires an unpadded, unpacked trunk.")
    image_mask = ids == model.config.image_token_id
    types = args.get("mm_token_type_ids", torch.zeros_like(ids))
    has_image = bool(image_mask.any())
    if (not torch.equal(types, image_mask.to(types.dtype)) or has_image != ("pixel_values" in args)
            or has_image != ("image_grid_thw" in args) or (ids == model.config.video_token_id).any()):
        raise ValueError("Image placeholders need matching pixel values, grid and token types in the text/image trunk.")
    pos, _ = core.get_rope_index(ids, types, image_grid_thw=args.get("image_grid_thw"))
    absolute = torch.arange(ids.shape[1], device=device).reshape(1, 1, -1)
    pos4 = torch.cat((absolute, pos), dim=0)
    explicit = args.get("position_ids")
    if explicit is not None and not (torch.equal(explicit, pos4) or torch.equal(explicit, pos)):
        raise ValueError("Explicit positions must match the original unpacked MRoPE coordinates.")
    return args, image_mask[0], pos4


def _kernel_name(fn):
    if fn is None:
        return "torch.nn.Conv1d + silu"
    if isinstance(fn, partial):
        fn = fn.func
    return f"{getattr(fn, '__module__', type(fn).__module__)}.{getattr(fn, '__qualname__', type(fn).__qualname__)}"


def _replay_layout(model):
    if model.config.model_type not in GDN_MODEL_TYPES or model.training:
        raise ValueError("GDN replay requires an eval-mode Qwen3.5 or Qwen3.5-MoE multimodal target.")
    decoder = model.model.language_model
    cache = DynamicCache(config=decoder.config)
    linear_ids = [i for i, layer in enumerate(cache.layers) if type(layer) is LinearAttentionLayer]
    full_ids = [i for i, layer in enumerate(cache.layers) if type(layer) is DynamicLayer]
    if (not linear_ids or not full_ids or len(linear_ids) + len(full_ids) != len(cache.layers)
            or set(decoder.config.layer_types) != {"linear_attention", "full_attention"}):
        raise ValueError("Expected alternating native full-attention and Gated DeltaNet cache layers.")
    if "dynamic" in decoder.rotary_emb.rope_type or decoder.rotary_emb.rope_type == "longrope":
        raise ValueError("Length-dependent RoPE cannot reuse states from different prefix lengths.")
    return decoder, cache, linear_ids, full_ids


def _native_provenance(model, decoder, linear_ids, full_ids, *, replay_branches):
    gdn = decoder.layers[linear_ids[0]].linear_attn
    return {
        "method": "indexed_native_gdn_state_replay" if replay_branches else "native_gdn_reference_prefill",
        "transformers": transformers.__version__, "torch": str(torch.__version__),
        "model_type": model.config.model_type, "model_name_or_path": model.config.name_or_path,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "text_attention": decoder.config._attn_implementation,
        "linear_layer_ids": linear_ids, "full_attention_layer_ids": full_ids,
        "gdn_chunk": _kernel_name(gdn.chunk_gated_delta_rule),
        "gdn_single_token": _kernel_name(gdn.recurrent_gated_delta_rule),
        "conv_prefill": _kernel_name(gdn.causal_conv1d_fn), "conv_decode": _kernel_name(gdn.causal_conv1d_update),
    }


def gdn_teacher_provenance(model, *, replay_branches: bool) -> dict:
    """Identify the native decoder and kernels before any training forward."""
    decoder, _, linear_ids, full_ids = _replay_layout(model)
    return _native_provenance(model, decoder, linear_ids, full_ids, replay_branches=replay_branches)


@torch.no_grad()
def prefill_gdn_branch_teacher(model, trunk_inputs: dict, anchors: torch.Tensor) -> GDNBranchState:
    """Encode all images once and advance the native hybrid decoder through sorted text anchors.

    Each reference token enters the decoder once. At each requested inclusive
    anchor, copy the mutable convolution and recurrent state. Full-attention
    K/V remains a single trunk, which replay slices by its physical token index.
    Pass no anchors for objectives using only reference states, with no cache.
    """
    decoder, cache, linear_ids, full_ids = _replay_layout(model)
    core = model.model
    args, image_mask, pos4 = _trunk_tensors(model, trunk_inputs)
    ids = args["input_ids"]
    if anchors.ndim != 1 or anchors.dtype != torch.long:
        raise ValueError("Requested anchor indices must be a one-dimensional long tensor.")
    saved = tuple(sorted(set(anchors.tolist())))
    if saved and (saved[0] < 0 or saved[-1] >= ids.shape[1] or image_mask[list(saved)].any()):
        raise ValueError("Every checkpoint must be an in-range text anchor outside image placeholders.")

    # Qwen3.5 dense and MoE insert the vision pooler output at placeholders
    # before their language decoder. Use the native tower and count validation.
    embeddings = core.get_input_embeddings()(ids)
    if "pixel_values" in args:
        vision = core.get_image_features(args["pixel_values"], args["image_grid_thw"], return_dict=True)
        features = torch.cat(vision.pooler_output).to(embeddings)
        placeholders, _ = core.get_placeholder_mask(ids, inputs_embeds=embeddings, image_features=features)
        embeddings = embeddings.masked_scatter(placeholders, features)
        del vision, features, placeholders
    ends = sorted({a + 1 for a in saved} | {ids.shape[1]})
    snapshots = {}
    all_hidden = None
    start = 0
    use_cache = bool(saved)
    for end in ends:
        out = decoder(inputs_embeds=embeddings[:, start:end], position_ids=pos4[:, :, start:end],
                      past_key_values=cache if use_cache else None, use_cache=use_cache,
                      output_hidden_states=True, return_dict=True)
        if len(ends) == 1:
            all_hidden = out.hidden_states
        else:
            if all_hidden is None:
                all_hidden = tuple(h.new_empty((1, ids.shape[1], h.shape[-1])) for h in out.hidden_states)
            for dest, h in zip(all_hidden, out.hidden_states, strict=True):
                dest[:, start:end].copy_(h)
            del h
        del out
        if end - 1 in saved:
            snapshots[end - 1] = {i: (cache.layers[i].conv_states.clone(), cache.layers[i].recurrent_states.clone())
                                  for i in linear_ids}
        start = end
    full_kv = {i: (cache.layers[i].keys, cache.layers[i].values) for i in full_ids} if use_cache else {}
    linear = cache.layers[linear_ids[0]] if use_cache else None
    provenance = {
        **_native_provenance(model, decoder, linear_ids, full_ids, replay_branches=use_cache),
        "reference_segments": len(ends), "vision_calls": int("pixel_values" in args),
        "snapshot_count": len(snapshots),
        "conv_state_dtype": str(linear.conv_states.dtype) if linear is not None else None,
        "recurrent_state_dtype": str(linear.recurrent_states.dtype) if linear is not None else None,
        "snapshot_bytes": sum(t.nbytes for by_layer in snapshots.values() for pair in by_layer.values() for t in pair),
        "full_kv_bytes": sum(t.nbytes for pair in full_kv.values() for t in pair),
    }
    return GDNBranchState(all_hidden, pos4[1:], saved, snapshots, full_kv, provenance, model)


@torch.no_grad()
def score_gdn_teacher_branches(model, state: GDNBranchState, anchors: torch.Tensor, proposal_tokens: torch.Tensor,
                               *, mode: str = "indexed") -> torch.Tensor:
    """Score [R,L] proposals as [R,L,H] normalized teacher states at exact saved anchors.

    Indexed mode batches native decoder suffixes sharing one recurrent checkpoint.
    Serial mode replays one row per call. Slot zero comes from the trunk anchor;
    each later slot uses the actual sampled predecessor. Both preserve snapshots.
    """
    if model is not state._model or model.training:
        raise ValueError("Score this request with its original verifier in eval mode.")
    if mode not in ("indexed", "serial"):
        raise ValueError("GDN replay mode must be indexed or serial.")
    if (anchors.ndim != 1 or anchors.dtype != torch.long or proposal_tokens.ndim != 2
            or proposal_tokens.dtype != torch.long or proposal_tokens.size(0) != len(anchors)):
        raise ValueError("Expected long anchors [R] and matching long proposal_tokens [R,L].")
    positions = anchors.tolist()
    if any(a not in state.snapshots for a in positions):
        raise ValueError("A requested anchor has no exact GDN state checkpoint.")
    if ((proposal_tokens < 0) | (proposal_tokens >= model.config.text_config.vocab_size)).any():
        raise ValueError("Proposal token IDs must fall within the verifier vocabulary.")
    count, width = proposal_tokens.shape
    trunk = state.hidden_states[-1]
    result = trunk.new_empty((count, width, trunk.shape[-1]))
    if not count or not width:
        return result
    result[:, 0] = trunk[0].index_select(0, anchors.to(trunk.device))
    if width == 1:
        return result
    tokens = proposal_tokens.to(state.position_ids.device)
    depth = torch.arange(1, width, device=tokens.device)
    groups = {}
    for row, anchor in enumerate(positions):
        groups.setdefault(anchor if mode == "indexed" else row, []).append(row)
    for rows in groups.values():
        anchor = positions[rows[0]]
        batch = len(rows)
        coords = (state.position_ids[:, :, anchor:anchor + 1] + depth).expand(3, batch, -1)
        out = model.model.language_model(
            input_ids=tokens[rows, :-1], position_ids=coords, past_key_values=_ReplayCache(state, anchor, batch),
            use_cache=False, output_hidden_states=False, return_dict=True,
        )
        result[rows, 1:] = out.last_hidden_state
    return result
