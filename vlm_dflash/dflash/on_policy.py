"""Draft states and bounded vocabulary objectives for branch-local training."""

from __future__ import annotations

import math

import torch
from torch.utils.checkpoint import checkpoint

from .draft_model import extract_context_feature
from .mask import create_dflash_block_mask, create_dflash_sdpa_mask
from .tri_attention import build_tri_attention_spec


def draft_anchor_states(draft, target, state, ids, anchors, *, horizon, backend, backward_mode="atomic",
                        contiguous_context=False, context_features=None):
    """Return fixed-anchor draft states from native or already-fused target features."""
    block = draft.block_size
    if ids.ndim != 2 or ids.shape[0] != 1 or anchors.ndim != 1 or not anchors.numel():
        raise ValueError("A nonempty anchor table and one reference sequence are required.")
    if not 1 <= horizon < block or (anchors < 0).any() or (anchors >= ids.shape[1]).any():
        raise ValueError("Draft horizon or reference anchor is out of bounds.")
    if draft.sample_from_anchor or draft.inference_in_block_causal or draft.visual_conditioning_enabled:
        raise ValueError("On-policy training here requires bidirectional, fixed-anchor DFlash.")
    anchors = anchors.unsqueeze(0)
    keep = torch.ones_like(anchors, dtype=torch.bool)
    seq = ids.shape[1]
    offsets = torch.arange(block, device=ids.device)
    noise = ids.new_full((anchors.numel(), block), draft.mask_token_id)
    noise[:, 0] = ids[0, anchors[0]]
    with torch.no_grad():
        embed = target.get_input_embeddings()(noise.reshape(1, -1))
    if context_features is None:
        # Concatenation lifts captured inference tensors into ordinary storage.
        context_features = extract_context_feature(state.hidden_states, draft.target_layer_ids)
    target_hidden = context_features.detach()
    image_mask = ids == target.config.image_token_id
    draft_positions = (anchors.unsqueeze(-1) + offsets).flatten(1)
    positions = torch.cat((torch.arange(seq, device=ids.device).view(1, -1), draft_positions), dim=-1)
    multimodal = None
    if draft.spatial_rope_enabled:
        draft_mrope = state.position_ids.index_select(-1, anchors[0]).unsqueeze(-1) + offsets
        multimodal = torch.cat((state.position_ids, draft_mrope.flatten(2)), dim=-1)
    if backend == "vela_attn":
        mask = build_tri_attention_spec(anchors, keep, image_mask, block, backward_mode=backward_mode,
                                        contiguous_context=contiguous_context)
    elif backend == "flex_attention":
        mask = create_dflash_block_mask(anchors, keep, seq, block, ids.device)
    elif backend == "sdpa":
        mask = create_dflash_sdpa_mask(anchors, keep, seq, block, ids.device, dtype=embed.dtype)
    else:
        raise ValueError(f"Unsupported branch training attention backend {backend!r}.")
    result = draft(
        position_ids=positions,
        multimodal_position_ids=multimodal,
        noise_embedding=embed,
        target_hidden=target_hidden,
        attention_mask=mask,
        image_mask=image_mask,
    )
    return result.reshape(anchors.numel(), block, -1)[:, 1 : horizon + 1]


def _probability_dtype(logits):
    return torch.float64 if logits.dtype == torch.float64 else torch.float32


def _logits_at_temperature(head, states, temperature):
    logits = head(states)
    return logits.to(_probability_dtype(logits)) / temperature


def _validate_projection(head, temperature, chunk_rows):
    if not math.isfinite(temperature) or temperature <= 0 or chunk_rows < 1:
        raise ValueError("Positive temperature and vocabulary chunk size are required.")
    if any(parameter.requires_grad for parameter in head.parameters()):
        raise ValueError("Branch distillation requires a frozen, shared target vocabulary head.")


@torch.no_grad()
def sample_proposals(head, draft_states, *, temperature, branches, chunk_rows, generator):
    """Draw fresh proposal histories from the current drafter independently."""
    _validate_projection(head, temperature, chunk_rows)
    if branches < 1:
        raise ValueError("At least one branch per anchor is required.")
    shape = draft_states.shape
    tokens = []
    for rows in draft_states.flatten(0, 1).split(chunk_rows):
        probs = _logits_at_temperature(head, rows, temperature).softmax(-1)
        tokens.append(torch.multinomial(probs, branches, replacement=True, generator=generator))
    return torch.cat(tokens).reshape(shape[0], shape[1], branches).transpose(1, 2).contiguous()


def prefix_overlap_loss(overlap):
    """Eq. (9) of SpecOPD for fixed-width draft-sampled histories."""
    if not overlap.numel() or overlap.ndim < 2:
        raise ValueError("At least one branch and proposal slot are required.")
    accepted = overlap.cumprod(-1).sum(-1).mean()
    return 1 - accepted / overlap.shape[-1], accepted.detach()


def _score_checkpoint(fn, student, *args):
    if torch.is_grad_enabled() and student.requires_grad:
        # The full-vocabulary temporaries are discarded after the forward.
        return checkpoint(fn, student, *args, use_reentrant=False)
    return fn(student, *args)


def branch_tv_objective(head, draft_states, teacher_states, *, temperature, chunk_rows):
    """Full-vocabulary E2E-TV with one shared draft projection per anchor/slot."""
    _validate_projection(head, temperature, chunk_rows)
    if (
        draft_states.ndim != 3
        or teacher_states.ndim != 4
        or not draft_states.numel()
        or teacher_states.size(0) != draft_states.size(0)
        or teacher_states.shape[2:] != draft_states.shape[1:]
        or not teacher_states.size(1)
    ):
        raise ValueError("Expected draft [A,W,H] and teacher [A,M,W,H] hidden states.")
    anchors, horizon, hidden = draft_states.shape
    branches = teacher_states.size(1)
    draft_flat = draft_states.flatten(0, 1)
    # Align slots across the branches without repeating the draft projection.
    teacher_flat = teacher_states.detach().transpose(1, 2).reshape(anchors * horizon, branches, hidden)
    # A row can have more branches than the logit buffer's row budget.
    # Bound both dimensions while reusing q for the selected slot rows.
    width = max(1, chunk_rows // branches)

    def score(student, teacher):
        q = _logits_at_temperature(head, student, temperature).softmax(-1)
        overlaps = []
        for paths in teacher.split(max(1, chunk_rows // student.size(0)), dim=1):
            with torch.no_grad():
                p = _logits_at_temperature(head, paths, temperature).softmax(-1)
            overlaps.append(torch.minimum(q[:, None], p).sum(-1).clamp(max=1))
        return torch.cat(overlaps, dim=1)

    overlap = torch.cat(
        [
            _score_checkpoint(score, student, teacher)
            for student, teacher in zip(draft_flat.split(width), teacher_flat.split(width), strict=True)
        ]
    )
    return prefix_overlap_loss(overlap.reshape(anchors, horizon, branches).transpose(1, 2))


def reference_distribution_stats(head, draft_states, teacher_states, tokens, chunk_rows, temperature):
    """Return EDR's reference-token acceptance ratio and full-vocab overlap."""
    _validate_projection(head, temperature, chunk_rows)
    if teacher_states.shape != draft_states.shape or tokens.shape != draft_states.shape[:-1] or not tokens.numel():
        raise ValueError("Reference teacher, student and labels must align.")

    def score(student, teacher, target_ids):
        q = _logits_at_temperature(head, student, temperature).log_softmax(-1)
        with torch.no_grad():
            p = _logits_at_temperature(head, teacher, temperature).log_softmax(-1)
        labels = target_ids.unsqueeze(-1)
        ratio = (q.gather(-1, labels) - p.gather(-1, labels)).squeeze(-1).clamp(max=0).exp()
        overlap = torch.minimum(q.exp(), p.exp()).sum(-1).clamp(max=1)
        return ratio, overlap

    scores = [
        _score_checkpoint(score, student, teacher, labels)
        for student, teacher, labels in zip(
            draft_states.flatten(0, 1).split(chunk_rows),
            teacher_states.detach().flatten(0, 1).split(chunk_rows),
            tokens.flatten().split(chunk_rows),
            strict=True,
        )
    ]
    return tuple(torch.cat(parts).reshape_as(tokens) for parts in zip(*scores, strict=True))
