"""Ascend VelaAttn: three-region fusion in three Cube launches.

Every visual region packs into one TND varlen call and every text region into a
second one; all equal-length noise blocks still share one batched BNSD call.
The per-anchor Python loop that used to launch one kernel per region is gone.
The packed calls run through :class:`_NPUFusedTNDState`, whose forward and
backward are both fused (the same statistics drive ``npu_fusion_attention_grad``
and the analytic log-normalizer terms). Region log-normalizers merge with the
exact per-row softmax used by ``_reference``, vectorized over all regions.

Any unsupported case raises ``RuntimeError`` so :func:`tri_attention` falls back
to the PyTorch oracle.
"""

from __future__ import annotations

import torch

from . import _visual_sharded_npu as _fused
from ._visual_sharded_npu import _NPUAttentionState, _NPUFusedTNDState


def _cumulative(lengths):
    running = 0
    result = []
    for count in lengths:
        running += count
        result.append(running)
    return result


def _region_state(query_blocks, bounds, low, high, spec, key, value, block, scale,
                  frozen_visual_kv, anchors, ctx_keys, ctx_values):
    """Pack and attend one modality across every anchor; ``None`` if empty."""
    batch, heads = key.size(0), query_blocks.size(1)
    dim = key.size(-1)
    starts = bounds[..., low].reshape(-1)
    stops = bounds[..., high].reshape(-1)
    active = (stops > starts).nonzero(as_tuple=False).flatten()
    if active.numel() == 0:
        return None
    counts = (stops - starts).index_select(0, active)
    q_packed = (query_blocks.index_select(0, active)
                .permute(0, 2, 1, 3).reshape(-1, heads, dim))
    pieces_k, pieces_v = [], []
    for flat in active.tolist():
        owner, anchor = divmod(flat, anchors)
        start, stop = int(starts[flat]), int(stops[flat])
        if low == 0 and spec.routed_visual_indices is not None:
            visual = spec.routed_visual_indices[owner, anchor, :stop - start].long()
            piece_k = key[owner].index_select(1, visual)
            piece_v = value[owner].index_select(1, visual)
        else:
            piece_k = ctx_keys[owner][:, start:stop]
            piece_v = ctx_values[owner][:, start:stop]
        if low == 0 and frozen_visual_kv:
            piece_k, piece_v = piece_k.detach(), piece_v.detach()
        pieces_k.append(piece_k.transpose(0, 1))
        pieces_v.append(piece_v.transpose(0, 1))
    packed_k = torch.cat(pieces_k, dim=0)
    packed_v = torch.cat(pieces_v, dim=0)
    lengths = [int(count) for count in counts.tolist()]
    out, lse = _NPUFusedTNDState.apply(
        q_packed, packed_k, packed_v, _cumulative([block] * len(lengths)),
        _cumulative(lengths), scale)
    regions = len(lengths)
    region_out = out.reshape(regions, block, heads, dim).permute(0, 2, 1, 3)
    region_lse = lse.reshape(regions, block, heads).transpose(1, 2)
    full_out = torch.index_put(
        torch.zeros(query_blocks.size(0), heads, block, dim, dtype=out.dtype, device=out.device),
        (active,), region_out)
    full_lse = torch.index_put(
        torch.full((query_blocks.size(0), heads, block), -torch.inf, dtype=lse.dtype, device=lse.device),
        (active,), region_lse)
    return full_out, full_lse


def _fused_tri(query, key, value, spec, scale, frozen_visual_kv):
    batch, heads, rows, dim = query.shape
    block = spec.block_size
    ctx_len = spec.ctx_len
    anchors = spec.num_blocks
    kv_heads = key.size(1)
    bounds = spec.segment_bounds.long()

    # [B*A, H, block, D]: one query view per anchor.
    q_blocks = query.reshape(batch, heads, anchors, block, dim).permute(0, 2, 1, 3, 4)
    q_blocks = q_blocks.reshape(batch * anchors, heads, block, dim)

    ctx_keys, ctx_values = [], []
    if ctx_len:
        indices = spec.context_indices.long()
        ctx_keys = [key[b].index_select(1, indices[b]) for b in range(batch)]
        ctx_values = [value[b].index_select(1, indices[b]) for b in range(batch)]

    visual = text = None
    if ctx_len:
        visual = _region_state(q_blocks, bounds, 0, 1, spec, key, value, block, scale,
                               frozen_visual_kv, anchors, ctx_keys, ctx_values)
        text = _region_state(q_blocks, bounds, 2, 3, spec, key, value, block, scale,
                             frozen_visual_kv, anchors, ctx_keys, ctx_values)

    noise_key = key[:, :, ctx_len:ctx_len + anchors * block]
    noise_val = value[:, :, ctx_len:ctx_len + anchors * block]
    noise_key = noise_key.reshape(batch, kv_heads, anchors, block, dim).permute(0, 2, 1, 3, 4)
    noise_val = noise_val.reshape(batch, kv_heads, anchors, block, dim).permute(0, 2, 1, 3, 4)
    noise_key = noise_key.reshape(batch * anchors, kv_heads, block, dim)
    noise_val = noise_val.reshape(batch * anchors, kv_heads, block, dim)
    noise_visible = None
    if spec.causal:
        future = torch.ones(block, block, dtype=torch.bool, device=query.device).triu(1)
        noise_visible = (~future).expand(batch * anchors, block, block)
    noise_out, noise_lse = _NPUAttentionState.apply(
        q_blocks, noise_key, noise_val, noise_visible, scale)

    outs = [region[0] for region in (visual, text) if region is not None]
    lses = [region[1] for region in (visual, text) if region is not None]
    outs.append(noise_out)
    lses.append(noise_lse)
    if len(outs) == 1:
        merged = noise_out
    else:
        mix = torch.stack(lses).softmax(0).unsqueeze(-1)
        merged = (torch.stack(outs) * mix).sum(0)
    return (merged.reshape(batch, anchors, heads, block, dim).permute(0, 2, 1, 3, 4)
            .reshape(batch, heads, rows, dim).to(query.dtype))


def npu_tri_attention(query, key, value, spec, *, scale=None, grouped_forward=False,
                      frozen_visual_kv=False):
    scale = query.size(-1) ** -0.5 if scale is None else float(scale)
    try:
        if query.dtype not in _fused._HALF_DTYPES and _fused._FUSION_OVERRIDE is None:
            # The fused path is validated on half precision; FP32 stays on the
            # exact oracle rather than using the kernel's wider numeric path.
            raise RuntimeError("The fused attention path is validated on bfloat16/float16 operands.")
        with_fused = _fused_tri(query, key, value, spec, scale, frozen_visual_kv)
    except RuntimeError:
        _fused._COUNTERS["tri_fallback_calls"] += 1
        from .tri_attention import tri_attention_reference

        return tri_attention_reference(query, key, value, spec, scale=scale,
                                       frozen_visual_kv=frozen_visual_kv)
    return with_fused


__all__ = ["npu_tri_attention"]
