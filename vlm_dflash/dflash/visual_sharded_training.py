"""Fixed-anchor DFlash training with one visual shard per context rank."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor

from .chunked_ce import chunked_block_ce
from .decay_loss import DFlashDecayLoss
from .draft_model import Qwen3DFlashDraftModel
from .mask import VisualShardSpec
from .master_weights import copy_gradients_to_masters, copy_master_weights_to_model


@dataclass(frozen=True)
class VisualShardedBatch:
    """One rank's inputs for one unpadded, unpacked reference sequence.

    All ranks share the original [S] token IDs and loss mask, [T] text
    positions and [T, F] text features, and optional [3, S] multimodal
    positions. Visual positions [V] and features [V, F] are disjoint pieces
    of the original visual rows, with each row owned by exactly one rank.
    Both kinds of features concatenate the draft's selected target layers
    in model order. A loader may supply one packed [V+T,F] feature tensor
    in visual-then-text order with both separate feature fields set to None.
    Positions index the original sequence even when RoPE uses different
    coordinates. Anchors [A] own whole blocks and partition the reference's
    fixed anchor table across ranks. V and A may be zero.
    """

    input_ids: torch.Tensor
    loss_mask: torch.Tensor
    anchors: torch.Tensor
    visual_positions: torch.Tensor
    visual_hidden: torch.Tensor | None
    text_positions: torch.Tensor
    text_hidden: torch.Tensor | None
    multimodal_position_ids: torch.Tensor | None = None
    packed_hidden: torch.Tensor | None = None


@dataclass(frozen=True)
class GradientSync:
    calls: int
    input_bytes: int
    max_pack_bytes: int


@dataclass(frozen=True)
class VisualShardedStep:
    loss: torch.Tensor
    loss_weight: torch.Tensor
    gradient_sync: GradientSync = GradientSync(0, 0, 0)


def _gradient_buckets(gradients, limit):
    bucket, used = [], 0
    for grad in gradients:
        size = grad.nbytes
        packable = grad.is_contiguous() and 0 < size < limit
        if bucket and (not packable or used + size > limit
                       or grad.dtype != bucket[0].dtype or grad.device != bucket[0].device):
            yield bucket
            bucket, used = [], 0
        if packable:
            bucket.append(grad)
            used += size
        else:
            yield [grad]
    if bucket:
        yield bucket


@torch.no_grad()
def _sum_replicated_gradients(gradients, bucket_bytes):
    if any(grad is None for grad in gradients):
        raise RuntimeError("Every trainable replica parameter must receive a gradient on each rank.")
    calls = input_bytes = max_pack_bytes = 0
    for bucket in _gradient_buckets(gradients, bucket_bytes):
        calls += 1
        if len(bucket) == 1:
            grad = bucket[0]
            input_bytes += grad.nbytes
            dist.all_reduce(grad, op=dist.ReduceOp.SUM)
            continue
        packed = torch.cat([grad.view(-1) for grad in bucket])
        input_bytes += packed.nbytes
        max_pack_bytes = max(max_pack_bytes, packed.nbytes)
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        for dest, part in zip(bucket, packed.split([grad.numel() for grad in bucket]), strict=True):
            dest.copy_(part.view_as(dest))
        del part, packed
    return GradientSync(calls, input_bytes, max_pack_bytes)


def _validate_batch(draft: Qwen3DFlashDraftModel, batch: VisualShardedBatch) -> None:
    seq_len = batch.input_ids.numel()
    if batch.input_ids.ndim != 1 or batch.input_ids.dtype != torch.long or not seq_len:
        raise ValueError("A nonempty int64 input_ids vector is required.")
    if (
        batch.loss_mask.shape != (seq_len,)
        or batch.loss_mask.requires_grad
        or not torch.isfinite(batch.loss_mask).all()
        or (batch.loss_mask < 0).any()
    ):
        raise ValueError(
            "loss_mask must contain fixed nonnegative weights for each input token."
        )
    context_positions = (batch.visual_positions, batch.text_positions)
    for positions in (*context_positions, batch.anchors):
        if (
            positions.ndim != 1
            or positions.dtype != torch.long
            or ((positions < 0) | (positions >= seq_len)).any()
        ):
            raise ValueError(
                "Text rows, visual rows, and anchors must index the original sequence."
            )
    if batch.packed_hidden is None:
        features = (batch.visual_hidden, batch.text_hidden)
        row_counts = tuple(positions.numel() for positions in context_positions)
    else:
        if batch.visual_hidden is not None or batch.text_hidden is not None:
            raise ValueError("Use packed features or separate visual and text features.")
        features = (batch.packed_hidden,)
        row_counts = (batch.visual_positions.numel() + batch.text_positions.numel(),)
    for hidden, rows in zip(features, row_counts, strict=True):
        if (
            hidden is None
            or hidden.shape != (rows, draft.fc.in_features)
            or not hidden.is_floating_point()
        ):
            raise ValueError(
                "Each feature tensor must contain one concatenated target feature per position."
            )
    tensors = (
        batch.input_ids,
        batch.loss_mask,
        batch.anchors,
        *features,
        *context_positions,
    )
    mrope = batch.multimodal_position_ids
    if mrope is not None:
        if mrope.shape != (3, seq_len) or mrope.dtype != torch.long:
            raise ValueError(
                "multimodal_position_ids must have int64 shape [3, sequence]."
            )
        tensors += (mrope,)
    elif draft.spatial_rope_enabled:
        raise ValueError("Spatial RoPE requires multimodal_position_ids on each rank.")
    if any(t.device != draft.fc.weight.device for t in tensors):
        raise ValueError(
            "The rank-local batch and draft must reside on the same device."
        )


def _sharded_forward(draft, batch, embed_tokens, positions, visual_chunk_rows, context_group=None, *, fused_visual=False):
    context_positions = torch.cat((batch.visual_positions, batch.text_positions))
    context = batch.packed_hidden
    if context is None:
        context = torch.cat((batch.visual_hidden, batch.text_hidden))
    context = context.unsqueeze(0)
    noise_ids = torch.full_like(positions, draft.mask_token_id)
    noise_ids[:, 0] = batch.input_ids[batch.anchors]
    with torch.no_grad():
        noise = embed_tokens(noise_ids.reshape(1, -1))

    cutoffs = batch.anchors.repeat_interleave(draft.block_size)
    owners = torch.arange(
        batch.anchors.numel(), device=positions.device
    ).repeat_interleave(draft.block_size)
    text_visible = batch.text_positions[None, :] < cutoffs[:, None]
    noise_visible = owners[None, :] == owners[:, None]
    spec = VisualShardSpec(
        batch.visual_positions,
        cutoffs,
        torch.cat((text_visible, noise_visible), dim=-1),
        visual_chunk_rows,
        context_group,
        fused_visual,
    )

    mrope = None
    if draft.spatial_rope_enabled:
        source = batch.multimodal_position_ids
        assert source is not None
        offsets = positions - batch.anchors[:, None]
        context_mrope = source[:, context_positions]
        noise_mrope = source[:, batch.anchors, None] + offsets
        mrope = torch.cat((context_mrope, noise_mrope.flatten(1)), dim=-1).unsqueeze(1)
    return draft(
        position_ids=torch.cat((context_positions, positions.flatten())).unsqueeze(0),
        multimodal_position_ids=mrope,
        attention_mask=spec,
        noise_embedding=noise,
        target_hidden=context,
    )


def visual_sharded_train_step(
    draft: Qwen3DFlashDraftModel,
    batch: VisualShardedBatch,
    optimizer: torch.optim.Optimizer,
    *,
    embed_tokens: nn.Module,
    lm_head: nn.Module,
    loss_decay_gamma: float | None = 7.0,
    visual_chunk_rows: int = 256,
    ce_chunk_rows: int = 128,
    context_group: dist.ProcessGroup | None = None,
    grad_bucket_bytes: int = 0,
    master_parameters: tuple[nn.Parameter, ...] | None = None,
    fused_visual: bool = False,
) -> VisualShardedStep:
    """Run one globally normalized DFlash CE update across the default process group.

    Each context group processes one reference in lockstep. By default the
    context group is the whole training world. All ranks supply identical
    plain draft replicas, frozen target heads and optimizer states. After
    attention returns visual contributions to their owners within each group,
    the default process group sums parameter gradients once. All reference
    sequences use one global decay-weight denominator. Every rank participates
    even when it owns no supervised tokens or no query blocks. DDP, FSDP and
    gradient accumulation are outside this step's contract.
    """
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError(
            "Initialize torch.distributed before visual-sharded training."
        )
    if (
        type(draft) is not Qwen3DFlashDraftModel
        or not draft.training
        or not torch.is_grad_enabled()
        or draft.block_size < 2
        or draft.mask_token_id is None
        or draft.sample_from_anchor
        or draft.inference_in_block_causal
        or draft.projector_type is not None
        or draft.visual_conditioning_enabled
        or draft.config.attention_dropout
        or draft.is_gradient_checkpointing
    ):
        raise ValueError(
            "Use a plain fixed-anchor DFlash draft in train mode with grad enabled, zero attention "
            "dropout, and no decoder checkpointing."
        )
    if (
        "dynamic" in draft.rotary_emb.rope_type
        or draft.rotary_emb.rope_type == "longrope"
    ):
        raise ValueError(
            "Visual-sharded training requires sequence-length-independent RoPE frequencies."
        )
    if visual_chunk_rows < 1 or ce_chunk_rows < 1:
        raise ValueError("Visual and CE chunk sizes must be positive.")
    if type(grad_bucket_bytes) is not int or grad_bucket_bytes < 0:
        raise ValueError("The gradient bucket cap must be a nonnegative integer number of bytes.")
    if loss_decay_gamma is not None and (
        not math.isfinite(loss_decay_gamma) or loss_decay_gamma <= 0
    ):
        raise ValueError("Loss decay gamma must be positive and finite or None.")
    if any(
        p.requires_grad or isinstance(p, DTensor)
        for module in (embed_tokens, lm_head)
        for p in module.parameters()
    ):
        raise ValueError(
            "The target embedding and vocabulary head must be frozen and unsharded."
        )
    trainable = tuple(p for p in draft.parameters() if p.requires_grad)
    parameters = trainable if master_parameters is None else tuple(master_parameters)
    pairs = None
    if master_parameters is not None:
        if (len(parameters) != len(trainable) or len({id(p) for p in parameters}) != len(parameters)
                or {id(p) for p in trainable}.intersection(id(p) for p in parameters)
                or any(m.dtype != torch.float32 or m.shape != p.shape or m.device != p.device
                       or not m.requires_grad or not m.is_leaf
                       for p, m in zip(trainable, parameters, strict=True))):
            raise ValueError("Supply one distinct, trainable FP32 master per draft parameter in model order.")
        pairs = tuple(zip(trainable, parameters, strict=True))
    optimizer_params = {
        id(p)
        for group in optimizer.param_groups
        for p in group["params"]
        if p.requires_grad
    }
    if not trainable or optimizer_params != {id(p) for p in parameters}:
        raise ValueError(
            "The optimizer must cover exactly the trainable parameter set used for updates."
        )
    _validate_batch(draft, batch)

    positions = batch.anchors[:, None] + torch.arange(
        draft.block_size, device=batch.input_ids.device
    )
    label_positions = positions[:, 1:]
    safe_positions = label_positions.clamp(max=batch.input_ids.numel() - 1)
    targets = batch.input_ids[safe_positions].reshape(1, -1)
    mask = (
        batch.loss_mask[safe_positions].float()
        * (label_positions < batch.input_ids.numel())
    ).reshape(1, -1)
    loss_fn = DFlashDecayLoss(
        loss_gamma=loss_decay_gamma, normalize="tokens", weight_dtype="fp32"
    )
    weights = loss_fn._decay_weights(
        mask.size(1), draft.block_size, mask.device, mask.dtype
    )
    loss_weight = (mask * weights).sum()
    dist.all_reduce(loss_weight, op=dist.ReduceOp.SUM)
    if not loss_weight.item():
        raise ValueError(
            "A supervised draft slot is required somewhere in the context group."
        )
    denominator = loss_weight + 1e-6

    optimizer.zero_grad(set_to_none=True)
    if pairs is not None:
        for param in trainable:
            param.grad = None
    hidden = _sharded_forward(draft, batch, embed_tokens, positions, visual_chunk_rows, context_group,
                              fused_visual=fused_visual)
    hidden = hidden.view(
        batch.anchors.numel(), draft.block_size, draft.config.hidden_size
    )[:, 1:]
    hidden = hidden.reshape(1, -1, draft.config.hidden_size)
    local, _ = chunked_block_ce(
        hidden,
        lm_head,
        targets,
        mask,
        loss_fn=loss_fn,
        block_size=draft.block_size,
        chunk_size=ce_chunk_rows,
        counter=lambda **_: None,
        fp32_logits=pairs is not None and hidden.dtype in (torch.bfloat16, torch.float16),
    )
    (local.total_loss / denominator).backward()
    if pairs is not None:
        copy_gradients_to_masters(pairs, copy_foreach=False)
    gradient_sync = _sum_replicated_gradients(tuple(parameter.grad for parameter in parameters), grad_bucket_bytes)
    numerator = local.total_loss.detach().clone()
    dist.all_reduce(numerator, op=dist.ReduceOp.SUM)
    optimizer.step()
    if pairs is not None:
        optimizer.zero_grad(set_to_none=True)
        copy_master_weights_to_model(pairs, copy_foreach=False)
    return VisualShardedStep(loss=numerator / denominator, loss_weight=loss_weight, gradient_sync=gradient_sync)
