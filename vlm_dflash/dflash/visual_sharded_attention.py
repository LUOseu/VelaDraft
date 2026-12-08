"""Visual-shard attention for a single DFlash request."""

from __future__ import annotations

from contextlib import ExitStack

import torch
from torch import distributed as dist
from torch.distributed.nn import functional as dist_nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

_NATIVE_COLLECTIVE_BACKENDS = ("nccl", "hccl")

# Measured on 910B3 at 128K visual rows: 16K-row chunks cut the fused state to
# 192 ms forward + 780 ms backward with a 7.7 GiB peak, versus 44x longer and
# 15 GiB at the 256-row CUDA default (the number of autograd chunk states, not
# the chunk itself, drives the memory).
NPU_VISUAL_CHUNK_ROWS = 16384


def _group_backend(group) -> str:
    try:
        return str(dist.get_backend(group)).lower()
    except Exception:
        return ""


def _uses_native_collectives(group) -> bool:
    return _group_backend(group) in _NATIVE_COLLECTIVE_BACKENDS and hasattr(dist, "all_gather_into_tensor")


class _GatherInto(torch.autograd.Function):
    """Differentiable all-gather with a native reduce-scatter backward."""

    @staticmethod
    def forward(ctx, local, group):
        world = dist.get_world_size(group)
        gathered = local.new_empty((world, *local.shape))
        dist.all_gather_into_tensor(gathered, local.contiguous(), group=group)
        ctx.group = group
        ctx.rank = dist.get_rank(group)
        return gathered

    @staticmethod
    def backward(ctx, gradients):
        local = torch.empty_like(gradients[ctx.rank])
        dist.reduce_scatter_tensor(local, gradients.contiguous(), group=ctx.group)
        return local, None


class _ReduceScatterSum(torch.autograd.Function):
    """Differentiable native reduce-scatter (SUM) for NCCL and HCCL."""

    @staticmethod
    def forward(ctx, state, group):
        world = dist.get_world_size(group)
        out = torch.empty_like(state[0])
        dist.reduce_scatter_tensor(out, state.contiguous(), group=group)
        ctx.group = group
        ctx.world = world
        return out

    @staticmethod
    def backward(ctx, gradient):
        gathered = torch.empty((ctx.world, *gradient.shape), dtype=gradient.dtype, device=gradient.device)
        dist.all_gather_into_tensor(gathered, gradient.contiguous(), group=ctx.group)
        return gathered, None


def _reduce_scatter_owner(state, group, rank):
    """Sum the first axis onto its owner, differentiating through the gather."""
    if _uses_native_collectives(group):
        return _ReduceScatterSum.apply(state, group)
    # The caller only reaches this path when the world size exceeds one.
    return dist_nn.all_reduce(state, group=group)[rank]


def _attention_scores(query, key, visible, scale):
    world, heads, rows, dim = query.shape
    kv_heads, tokens, _ = key.shape
    if not tokens:
        return None
    grouped = query.reshape(world, kv_heads, heads // kv_heads, rows, dim)
    score = torch.einsum("whgqd,hkd->whgqk", grouped, key) * scale
    valid = visible.any(-1)[:, None, None]
    score = score.masked_fill(~visible[:, None, None], -torch.inf)
    score = score.masked_fill(~valid[..., None], 0)
    return score, valid


def _attention_from_scores(query, key, value, scores):
    world, heads, rows, dim = query.shape
    if scores is None:
        # Keep all three autograd edges even when a segment owns no keys.
        zeros = query * 0 + (key.sum() + value.sum()) * 0
        return zeros, query.new_full((world, heads, rows), -torch.inf)
    score, valid = scores
    lse = score.logsumexp(-1).masked_fill(~valid, -torch.inf).reshape(world, heads, rows)
    by_value = torch.einsum("whgqk,hkd->whgqd", score.softmax(-1), value)
    output = by_value.masked_fill(~valid[..., None], 0).reshape(world, heads, rows, dim)
    return output, lse


def _attention_state(query, key, value, visible, scale):
    """Normalized output and logsumexp with zero output for empty rows."""
    key, value = key.to(query.dtype), value.to(query.dtype)
    return _attention_from_scores(query, key, value, _attention_scores(query, key, visible, scale))


class _GatheredShards(torch.autograd.Function):
    """Attach a completed c10d all-gather to its local differentiable input."""

    @staticmethod
    def forward(ctx, padded, gathered, group, rank, dependency):
        ctx.group, ctx.rank = group, rank
        return gathered

    @staticmethod
    def backward(ctx, gradients):
        chunks = list(gradients.unbind())
        local = chunks[ctx.rank]
        if _uses_native_collectives(ctx.group):
            grad = torch.empty_like(local)
            dist.reduce_scatter_tensor(grad, gradients.contiguous(), group=ctx.group)
        elif ctx.group is not None:
            # The Gloo all-to-all emulation assumes global source ranks.
            # Reduce within the subgroup and take the local owner's slice.
            grad = dist_nn.all_reduce(gradients, group=ctx.group)[ctx.rank]
        else:
            # This is the same all-to-all SUM used by the differentiable
            # all_gather on backends without native reduce-scatter.
            received = dist_nn.all_to_all([torch.empty_like(chunk) for chunk in chunks], chunks, group=ctx.group)
            grad = torch.stack(received).sum(0)
        return grad, None, None, None, None


def _partition_weights(lse_a, lse_b):
    maximum = torch.maximum(lse_a, lse_b).detach()
    maximum = maximum.masked_fill(maximum == -torch.inf, 0)
    a, b = (lse_a - maximum).exp(), (lse_b - maximum).exp()
    total = a + b
    safe = total.masked_fill(total == 0, 1)
    return a, b, safe, (maximum + safe.log()).masked_fill(total == 0, -torch.inf)


def _combine(out_a, lse_a, out_b, lse_b):
    a, b, safe, lse = _partition_weights(lse_a, lse_b)
    return (a[..., None] * out_a + b[..., None] * out_b) / safe[..., None], lse


def _exchange_visual_kv(key, value, positions, group, world, rank, local_inputs):
    metadata = positions.new_tensor([
        positions.numel(), 2 if not torch.is_grad_enabled() else int(key.requires_grad or value.requires_grad),
    ])
    gathered_metadata = [torch.empty_like(metadata) for _ in range(world)]
    dist.all_gather(gathered_metadata, metadata, group=group)
    metadata = torch.stack(gathered_metadata).tolist()
    lengths, modes = zip(*metadata, strict=True)
    if 1 in modes and 2 in modes:
        raise ValueError("All ranks must use grad mode when any visual K/V shard trains.")
    width = max(lengths)
    if not width:
        return key, value, positions
    local = torch.stack((F.pad(key, (0, 0, 0, width - key.size(1))),
                         F.pad(value, (0, 0, 0, width - value.size(1)))))
    gathered = local.new_empty((world, *local.shape))
    if _uses_native_collectives(group):
        dist.all_gather_into_tensor(gathered, local.detach().contiguous(), group=group)
    else:
        dist.all_gather(list(gathered.unbind()), local.detach(), group=group)
    if 1 in modes:
        # Even a rank with a frozen shard must contribute the gradients from
        # its local queries to peers whose visual K/V are trainable. Register
        # the local inputs so a restricted grad() still visits the collective.
        dependency = sum((tensor[0, :1, 0].sum() for tensor in local_inputs if tensor.requires_grad), key.new_zeros(()))
        if not local.requires_grad:
            local.requires_grad_(True)
        gathered = _GatheredShards.apply(local, gathered, group, rank, dependency)
    local_positions = F.pad(positions, (0, width - positions.numel()))
    global_positions = positions.new_empty((world, width))
    if _uses_native_collectives(group):
        dist.all_gather_into_tensor(global_positions, local_positions.contiguous(), group=group)
    else:
        dist.all_gather(list(global_positions.unbind()), local_positions, group=group)
    packed = torch.cat([shard[:, :, :length] for shard, length in zip(gathered, lengths, strict=True)], dim=2)
    positions = torch.cat([shard[:length] for shard, length in zip(global_positions, lengths, strict=True)])
    return packed[0], packed[1], positions


def _gathered_kv_attention(query, cutoffs, visual_key, visual_value, positions,
                           local_key, local_value, visibility, group, world, rank):
    if visual_key.size(0) != local_key.size(0):
        raise ValueError("KV Exchange requires the same KV head count for visual and local rows.")
    if world > 1:
        visual_key, visual_value, positions = _exchange_visual_kv(
            visual_key, visual_value, positions, group, world, rank, (query, local_key, local_value),
        )
    mask = torch.cat((positions[None] < cutoffs[:, None], visibility), dim=-1)
    return F.scaled_dot_product_attention(
        query[None], torch.cat((visual_key, local_key), dim=1)[None],
        torch.cat((visual_value, local_value), dim=1)[None],
        attn_mask=mask[None, None], enable_gqa=query.size(0) != local_key.size(0),
    )[0]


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
    fused_visual=False,
    visual_query=None,
    visual_lse_bias=None,
    return_components=False,
    exchange="query",
):
    """Run exact attention while keeping visual K/V sharded and local state owned.

    A process group collaborates on one multimodal request. Queries [Hq,Q,D]
    and the corresponding private K/V [Hkv,L,D] belong to their current rank.
    Each rank owns a disjoint subset of [Hkv,V,D] visual rows, on the original
    token axis. Only positions strictly below each query's cutoff are visible.
    local_visibility [Q,L] binds the original text prefix and block-local noise.

    The reference exchanges queries and softmax statistics, and the backward
    exchanges their gradients. Local text/noise scoring runs while the queries
    and cutoffs are in flight. Its normalization and weighted value sum run
    while the visual score maxima are reduced. Text, noise, and visual K/V
    remain local to their owners.
    Every rank must participate in synchronized forward and backward calls.

    ``fused_visual=True`` streams the visual segment on NVIDIA CUDA and
    differentiates its output and softmax normalizer in a fused backward.
    Ampere and newer GPUs use BF16 Tensor Cores for BF16 visual K/V, with
    FP32 softmax, merged states, and gradient accumulation.
    Other devices and fp64 use the chunked PyTorch implementation.

    ``visual_query`` supplies separate, verifier-space queries for the shared
    visual segment. A per-query-head ``visual_lse_bias`` shifts the global visual
    log-normalizer before the two segments merge. ``return_components`` returns
    (local, visual) with a common softmax normalization for value bridging.

    ``exchange="kv"`` is the matched dense SDPA control. Each context rank
    gathers visual K/V and positions and uses its own queries, text and noise.
    """
    if query.ndim != 3 or not query.size(0) or not query.size(2) or chunk_rows < 1:
        raise ValueError("Expected [Hq,Q,D] with positive head dimensions and chunk_rows.")
    if visual_query is not None and (
        visual_query.shape != query.shape or visual_query.dtype != query.dtype or visual_query.device != query.device
    ):
        raise ValueError("The visual query must match the local query geometry, dtype and device.")
    if visual_lse_bias is not None and (
        visual_lse_bias.shape != (query.size(0),) or visual_lse_bias.device != query.device
        or not visual_lse_bias.is_floating_point()
    ):
        raise ValueError("The visual LSE bias must be floating point [Hq] on the query device.")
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
    if exchange == "kv":
        if fused_visual or visual_query is not None or visual_lse_bias is not None or return_components:
            raise ValueError("KV Exchange uses joint SDPA without visual segment options.")
        return _gathered_kv_attention(query, cutoffs, visual_key, visual_value, visual_positions,
                                      local_key, local_value, local_visibility, group, world, rank)
    if exchange != "query":
        raise ValueError("Visual attention exchange must be query or kv.")
    rows = query.size(1)
    needs_backward = False
    shared_query = query if visual_query is None else visual_query
    if world > 1:
        # 0 = grad mode with constant inputs, 1 = trainable, 2 = no-grad.
        grad_state = int(any(t.requires_grad for t in (
            query, shared_query, visual_key, visual_value, local_key, local_value
        )))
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
    shared_query = query if visual_query is None else shared_query.to(precision)
    scale = query.size(-1) ** -0.5
    private_query = query.unsqueeze(0)
    private_visibility = local_visibility.unsqueeze(0)
    if world > 1:
        padded = F.pad(shared_query, (0, 0, 0, width - rows))
        # Gradient requests that name only K/V can otherwise prune the
        # query collective on one rank. Link the collective with zero local
        # derivative to any trainable K/V, including an empty shard.
        if needs_backward:
            for values in (visual_key, visual_value, local_key, local_value):
                if values.requires_grad:
                    padded = padded + values[0, :1, 0].sum().to(precision) * 0
            if not padded.requires_grad:
                padded = padded.detach().requires_grad_(True)
        padded = padded.contiguous()
        cutoff = F.pad(cutoffs, (0, width - rows), value=-1).contiguous()
        all_queries = padded.new_empty((world, *padded.shape))
        all_cutoffs = cutoff.new_empty((world, width))
        # The packed collective inputs stay live, and neither output is read
        # before both Work handles have completed on the caller's stream.
        native = _uses_native_collectives(group)
        with ExitStack() as exchanges:
            if native:
                query_work = dist.all_gather_into_tensor(all_queries, padded.detach().contiguous(),
                                                         group=group, async_op=True)
            else:
                query_work = dist.all_gather(list(all_queries.unbind()), padded.detach(), group=group, async_op=True)
            exchanges.callback(query_work.wait)
            if native:
                cutoff_work = dist.all_gather_into_tensor(all_cutoffs, cutoff, group=group, async_op=True)
            else:
                cutoff_work = dist.all_gather(list(all_cutoffs.unbind()), cutoff, group=group, async_op=True)
            exchanges.callback(cutoff_work.wait)
            private_key = local_key.to(precision)
            private_scores = _attention_scores(private_query, private_key, private_visibility, scale)
        if needs_backward:
            all_queries = _GatheredShards.apply(padded, all_queries, group, rank, None)
    else:
        all_queries, all_cutoffs = shared_query.unsqueeze(0), cutoffs.unsqueeze(0)
    use_fused = (fused_visual and query.is_cuda and torch.version.hip is None and precision == torch.float32
                 and query.size(-1) <= 256 and visual_positions.numel() > 0)
    use_npu_fused = (fused_visual and query.device.type == "npu" and precision == torch.float32
                     and query.size(-1) <= 256 and visual_positions.numel() > 0)
    visual_out, visual_lse = None, None
    if use_fused:
        from ._visual_sharded_triton import cuda_visual_shard_state

        # Keep the gathered query and its gradient reduction in FP32. The
        # kernel uses the native visual K/V dtype for Tensor Core operands.
        visual_out, visual_lse = cuda_visual_shard_state(all_queries, visual_key, visual_value, all_cutoffs,
                                                       visual_positions, scale)
    elif use_npu_fused:
        try:
            from ._visual_sharded_npu import npu_visual_shard_state

            # The gathered queries stay FP32 for the merge; the Ascend kernel
            # only takes half precision, so hand it the K/V native dtype.
            kernel_queries = all_queries if all_queries.dtype == visual_key.dtype else all_queries.to(
                visual_key.dtype)
            visual_out, visual_lse = npu_visual_shard_state(
                kernel_queries, visual_key, visual_value, all_cutoffs, visual_positions, scale,
                chunk_rows=max(chunk_rows, NPU_VISUAL_CHUNK_ROWS),
            )
        except RuntimeError:
            # An unsupported shape/dtype or a torch_npu without the fused
            # operator falls back to the exact chunked PyTorch path below.
            visual_out = None
    if visual_out is None:
        for key, value, pos in zip(
            visual_key.split(chunk_rows, dim=1),
            visual_value.split(chunk_rows, dim=1),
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
    try:
        private_value = local_value.to(precision)
        if world > 1:
            private_out, private_lse = _attention_from_scores(private_query, private_key, private_value, private_scores)
        else:
            private_out, private_lse = _attention_state(
                private_query, local_key.to(precision), private_value, private_visibility, scale,
            )
    finally:
        if pending is not None:
            pending.wait()
    global_peak = global_peak.masked_fill(global_peak == -torch.inf, 0)
    weights = (visual_lse - global_peak).exp()
    state = torch.cat((visual_out * weights[..., None], weights[..., None]), dim=-1)
    if world > 1:
        owner = _reduce_scatter_owner(state, group, rank)
    else:
        owner = state[rank]
    normalizer = owner[:, :rows, -1]
    safe = normalizer.masked_fill(normalizer == 0, 1)
    result_visual = owner[:, :rows, :-1] / safe[..., None]
    lse_visual = (global_peak[rank, :, :rows] + safe.log()).masked_fill(normalizer == 0, -torch.inf)
    if visual_lse_bias is not None:
        lse_visual = lse_visual + visual_lse_bias.to(precision)[:, None]
    if return_components:
        a, b, safe, _ = _partition_weights(private_lse[0], lse_visual)
        local = (a / safe)[..., None] * private_out[0]
        visual = (b / safe)[..., None] * result_visual
        return local.to(local_value.dtype), visual.to(local_value.dtype)
    output, _ = _combine(private_out[0], private_lse[0], result_visual, lse_visual)
    return output.to(local_value.dtype)
