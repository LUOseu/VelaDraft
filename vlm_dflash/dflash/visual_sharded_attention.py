"""Reference visual-shard forward/backward for a single DFlash request."""

from __future__ import annotations

import torch
from torch import distributed as dist
from torch.distributed.nn import functional as dist_nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _attention_state(query, key, value, visible, scale):
    """Normalized output and logsumexp with zero output for empty rows."""
    world, heads, rows, dim = query.shape
    kv_heads, tokens, _ = key.shape
    if not tokens:
        # Keep an autograd connection even for a rank without any visual keys.
        zeros = query * 0 + (key.sum() + value.sum()) * 0
        return zeros, query.new_full((world, heads, rows), -torch.inf)
    grouped = query.reshape(world, kv_heads, heads // kv_heads, rows, dim)
    score = torch.einsum("whgqd,hkd->whgqk", grouped, key) * scale
    valid = visible.any(-1)[:, None, None]
    score = score.masked_fill(~visible[:, None, None], -torch.inf)
    score = score.masked_fill(~valid[..., None], 0)
    lse = score.logsumexp(-1).masked_fill(~valid, -torch.inf).reshape(world, heads, rows)
    by_value = torch.einsum("whgqk,hkd->whgqd", score.softmax(-1), value)
    output = by_value.masked_fill(~valid[..., None], 0).reshape(world, heads, rows, dim)
    return output, lse


def _combine(out_a, lse_a, out_b, lse_b):
    maximum = torch.maximum(lse_a, lse_b).detach()
    maximum = maximum.masked_fill(maximum == -torch.inf, 0)
    a, b = (lse_a - maximum).exp(), (lse_b - maximum).exp()
    total = a + b
    safe = total.masked_fill(total == 0, 1)
    return (a[..., None] * out_a + b[..., None] * out_b) / safe[..., None], (maximum + safe.log()).masked_fill(
        total == 0, -torch.inf
    )


def visual_sharded_attention(
    query,
    cutoffs,
    visual_key,
    visual_value,
    visual_positions,
    local_key,
    local_value,
    local_visibility,
    *,
    group=None,
    chunk_rows=256,
):
    """Run exact attention while keeping visual K/V sharded and local state owned.

    A process group collaborates on one multimodal request. Queries [Hq,Q,D]
    and the corresponding private K/V [Hkv,L,D] belong to their current rank.
    Each rank owns a disjoint subset of [Hkv,V,D] visual rows, on the original
    token axis. Only positions strictly below each query's cutoff are visible.
    local_visibility [Q,L] binds the original text prefix and block-local noise.

    The reference exchanges queries and softmax statistics, and the backward
    exchanges their gradients. Text, noise, and visual K/V are never gathered.
    Every rank must participate in synchronized forward and backward calls.
    """
    if query.ndim != 3 or not query.size(0) or not query.size(2) or chunk_rows < 1:
        raise ValueError("Expected [Hq,Q,D] with positive head dimensions and chunk_rows.")
    for k, v in ((visual_key, visual_value), (local_key, local_value)):
        if (
            k.ndim != 3
            or k.shape != v.shape
            or not k.size(0)
            or k.size(-1) != query.size(-1)
            or query.size(0) % k.size(0)
        ):
            raise ValueError("Both K/V segments must be GQA-compatible [Hkv,L,D] pairs.")
    if (
        cutoffs.shape != (query.size(1),)
        or visual_positions.shape != (visual_key.size(1),)
        or local_visibility.shape != (query.size(1), local_key.size(1))
        or local_visibility.dtype != torch.bool
        or cutoffs.dtype != torch.long
        or visual_positions.dtype != torch.long
    ):
        raise ValueError("Use int64 positions and cutoffs, and a matching boolean local visibility mask.")
    tensors = (cutoffs, visual_positions, local_visibility, visual_key, visual_value, local_key, local_value)
    if (
        any(t.device != query.device for t in tensors)
        or any(t.dtype != query.dtype for t in (visual_key, visual_value, local_key, local_value))
        or not query.is_floating_point()
    ):
        raise ValueError("Place floating Q/K/V with the same dtype and all metadata on the current rank's device.")
    initialized = dist.is_available() and dist.is_initialized()
    world = dist.get_world_size(group) if initialized else 1
    rank = dist.get_rank(group) if initialized else 0
    rows = query.size(1)
    needs_backward = False
    if world > 1:
        # 0 = grad mode with constant inputs, 1 = trainable, 2 = no-grad.
        grad_state = int(any(t.requires_grad for t in (query, visual_key, visual_value, local_key, local_value)))
        if not torch.is_grad_enabled():
            grad_state = 2
        local_shape = cutoffs.new_tensor([rows, grad_state])
        gathered = [torch.empty_like(local_shape) for _ in range(world)]
        dist.all_gather(gathered, local_shape, group=group)
        shapes = torch.stack(gathered).tolist()
        width = max(shape[0] for shape in shapes)
        needs_backward = any(shape[1] == 1 for shape in shapes)
        if needs_backward and any(shape[1] == 2 for shape in shapes):
            raise ValueError("All ranks must use grad mode when any visual-shard rank trains.")
    else:
        width = rows
    if not width:
        raise ValueError("At least one rank must own at least one query.")
    precision = torch.float64 if query.dtype == torch.float64 else torch.float32
    query = query.to(precision)
    if world > 1:
        padded = F.pad(query, (0, 0, 0, width - rows))
        # Gradient requests that name only K/V can otherwise prune the
        # query collective on one rank. Link the collective with zero local
        # derivative to any trainable K/V, including an empty shard.
        if needs_backward:
            for values in (visual_key, visual_value, local_key, local_value):
                if values.requires_grad:
                    padded = padded + values[0, :1, 0].sum().to(precision) * 0
            if not padded.requires_grad:
                padded = padded.detach().requires_grad_(True)
        all_queries = torch.stack(dist_nn.all_gather(padded, group))
        cutoff = F.pad(cutoffs, (0, width - rows), value=-1)
        gathered_cutoffs = [torch.empty_like(cutoff) for _ in range(world)]
        dist.all_gather(gathered_cutoffs, cutoff, group=group)
        all_cutoffs = torch.stack(gathered_cutoffs)
    else:
        all_queries, all_cutoffs = query.unsqueeze(0), cutoffs.unsqueeze(0)
    scale = query.size(-1) ** -0.5
    visual_out, visual_lse = None, None
    for key, value, pos in zip(
        visual_key.to(precision).split(chunk_rows, dim=1),
        visual_value.to(precision).split(chunk_rows, dim=1),
        visual_positions.split(chunk_rows),
        strict=True,
    ):
        visible = pos < all_cutoffs[..., None]
        state = checkpoint(_attention_state, all_queries, key, value, visible, scale, use_reentrant=False)
        if visual_out is None:
            visual_out, visual_lse = state
        else:
            visual_out, visual_lse = _combine(visual_out, visual_lse, *state)

    global_peak = visual_lse.detach().clone()
    pending = None
    if world > 1:
        pending = dist.all_reduce(global_peak, op=dist.ReduceOp.MAX, group=group, async_op=True)
    private_out, private_lse = _attention_state(
        query.unsqueeze(0),
        local_key.to(precision),
        local_value.to(precision),
        local_visibility.unsqueeze(0),
        scale,
    )
    if pending is not None:
        pending.wait()
    global_peak = global_peak.masked_fill(global_peak == -torch.inf, 0)
    weights = (visual_lse - global_peak).exp()
    state = torch.cat((visual_out * weights[..., None], weights[..., None]), dim=-1)
    if world > 1 and dist.get_backend(group) == "nccl":
        owner = dist_nn.reduce_scatter(torch.empty_like(state[rank]), list(state.unbind()), group=group)
    elif world > 1:
        owner = dist_nn.all_reduce(state, group=group)[rank]
    else:
        owner = state[rank]
    normalizer = owner[:, :rows, -1]
    safe = normalizer.masked_fill(normalizer == 0, 1)
    result_visual = owner[:, :rows, :-1] / safe[..., None]
    lse_visual = (global_peak[rank, :, :rows] + safe.log()).masked_fill(normalizer == 0, -torch.inf)
    output, _ = _combine(private_out[0], private_lse[0], result_visual, lse_visual)
    return output.to(local_value.dtype)
