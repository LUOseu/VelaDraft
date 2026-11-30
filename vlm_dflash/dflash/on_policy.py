"""Draft states and bounded vocabulary objectives for branch-local training."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.utils.checkpoint import checkpoint

from .draft_model import extract_context_feature
from .mask import create_dflash_block_mask, create_dflash_sdpa_mask
from .tri_attention import build_tri_attention_spec

if TYPE_CHECKING:
    from ..dflash2.selector import CandidateSelector


def draft_anchor_states(draft, target, state, ids, anchors, *, horizon, backend, backward_mode="atomic",
                        contiguous_context=False, context_features=None):
    """Return fixed-anchor draft states from native or already-fused target features."""
    block = draft.block_size
    first_slot = 0 if draft.sample_from_anchor else 1
    if ids.ndim != 2 or ids.shape[0] != 1 or anchors.ndim != 1 or not anchors.numel():
        raise ValueError("A nonempty anchor table and one reference sequence are required.")
    if not 1 <= horizon <= block - first_slot or (anchors < 0).any() or (anchors >= ids.shape[1]).any():
        raise ValueError("Draft horizon or reference anchor is out of bounds.")
    if draft.inference_in_block_causal or draft.visual_conditioning_enabled:
        raise ValueError("Branch training requires a bidirectional draft using the unpooled target context.")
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
    visual_mask = ids.eq(target.config.image_token_id)
    video_token_id = getattr(target.config, "video_token_id", None)
    if video_token_id is not None:
        visual_mask |= ids.eq(video_token_id)
    draft_positions = (anchors.unsqueeze(-1) + offsets).flatten(1)
    positions = torch.cat((torch.arange(seq, device=ids.device).view(1, -1), draft_positions), dim=-1)
    multimodal = None
    if draft.spatial_rope_enabled:
        draft_mrope = state.position_ids.index_select(-1, anchors[0]).unsqueeze(-1) + offsets
        multimodal = torch.cat((state.position_ids, draft_mrope.flatten(2)), dim=-1)
    if backend == "vela_attn":
        mask = build_tri_attention_spec(anchors, keep, visual_mask, block, backward_mode=backward_mode,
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
        image_mask=visual_mask,
    )
    return result.reshape(anchors.numel(), block, -1)[:, first_slot : first_slot + horizon]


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


@dataclass(frozen=True)
class SelectorDraftBlock:
    """One unary support and hidden projection shared by all paths from each anchor."""

    head: torch.nn.Module
    selector: CandidateSelector
    candidate_ids: torch.Tensor
    unary_scores: torch.Tensor
    projected_hidden: torch.Tensor
    temperature: float
    chunk_rows: int

    @classmethod
    def project(cls, head, selector, draft_states, *, temperature, chunk_rows):
        _validate_projection(head, temperature, chunk_rows)
        anchors, horizon, _ = draft_states.shape
        # Top-k retains only its indices for backward. Keep the compact scores
        # differentiable and project each frozen-head input row once.
        chunks = [head(rows).topk(selector.top_k, dim=-1)
                  for rows in draft_states.flatten(0, 1).split(chunk_rows)]
        values = torch.cat([chunk.values for chunk in chunks]).reshape(anchors, horizon, selector.top_k)
        ids = torch.cat([chunk.indices for chunk in chunks]).reshape_as(values)
        return cls(head, selector, ids, values, selector.hidden_projection(draft_states), temperature, chunk_rows)

    def _score(self, unary_scores, projected_hidden, predecessors, candidate_ids):
        scores = self.selector.score_projected_candidates(unary_scores, projected_hidden, predecessors, candidate_ids)
        return scores.to(_probability_dtype(scores)) / self.temperature

    @torch.no_grad()
    def sample(self, anchor_tokens, *, branches, generator):
        if branches < 1:
            raise ValueError("At least one branch per anchor is required.")
        previous = anchor_tokens[:, None].expand(-1, branches)
        proposals = []
        for slot in range(self.candidate_ids.size(1)):
            candidate_ids = self.candidate_ids[:, slot]
            logits = self._score(self.unary_scores[:, slot, None], self.projected_hidden[:, slot, None],
                                 previous, candidate_ids[:, None])
            indices = torch.multinomial(logits.softmax(-1).flatten(0, 1), 1, generator=generator)
            previous = candidate_ids.gather(-1, indices.reshape_as(previous))
            proposals.append(previous)
        return torch.stack(proposals, dim=-1)

    def _proposal_log_probs(self, anchor_tokens, paths):
        predecessors = torch.cat((anchor_tokens[:, None, None].expand(-1, paths.size(1), 1), paths[..., :-1]), dim=-1)
        # Score the sampled predecessors in one differentiable gather, avoiding
        # one full-vocabulary codebook gradient allocation per draft slot.
        logits = self._score(self.unary_scores[:, None], self.projected_hidden[:, None],
                             predecessors, self.candidate_ids[:, None])
        return logits.log_softmax(-1)

    @torch.no_grad()
    def _target_log_probs(self, teacher, tokens):
        # Normalize the target over all tokens, then read only the IDs that
        # can have nonzero overlap or are needed for the EDR acceptance ratio.
        scores = [
            _logits_at_temperature(self.head, rows, self.temperature).log_softmax(-1).gather(-1, ids)
            for rows, ids in zip(teacher.reshape(-1, teacher.size(-1)).split(self.chunk_rows),
                                 tokens.reshape(-1, tokens.size(-1)).split(self.chunk_rows), strict=True)
        ]
        return torch.cat(scores).reshape_as(tokens)

    def branch_objective(self, teacher, anchor_tokens, paths):
        if teacher.shape[:-1] != paths.shape or not paths.numel():
            raise ValueError("The teacher rows must align with the predecessor paths [anchors, branches, slots].")
        q = self._proposal_log_probs(anchor_tokens, paths).exp()
        p = self._target_log_probs(teacher, self.candidate_ids[:, None].expand_as(q)).exp()
        loss, accepted = prefix_overlap_loss(torch.minimum(q, p).sum(-1).clamp(max=1))
        saturated_rows, candidate_mass = torch.stack(
            ((q.detach() > p).all(-1).sum(dtype=p.dtype), p.sum(-1).mean())
        ).tolist()
        return loss, accepted, {
            "selector_rows": paths.numel(),
            "selector_saturated_rows": int(saturated_rows),
            "selector_mean_target_candidate_mass": candidate_mass,
        }

    def reference_stats(self, teacher, anchor_tokens, labels):
        if teacher.shape[:-1] != labels.shape or labels.shape != self.candidate_ids.shape[:-1]:
            raise ValueError("The teacher and reference labels must align with [anchors, slots].")
        log_q = self._proposal_log_probs(anchor_tokens, labels[:, None]).squeeze(1)
        tokens = torch.cat((self.candidate_ids, labels[..., None]), dim=-1)
        log_p = self._target_log_probs(teacher, tokens)
        chosen = self.candidate_ids == labels[..., None]
        log_q_token = log_q.masked_fill(~chosen, -torch.inf).amax(-1)
        ratio = (log_q_token - log_p[..., -1]).clamp(max=0).exp()
        overlap = torch.minimum(log_p[..., :-1].exp(), log_q.exp()).sum(-1).clamp(max=1)
        return ratio, overlap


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


def reference_ce_objective(head, draft_states, labels, *, chunk_rows, teacher_states=None, kl_weight=0.):
    """Supervise draft slots on reference tokens with bounded vocabulary activation storage."""
    _validate_projection(head, 1., chunk_rows)
    if draft_states.shape[:-1] != labels.shape or not labels.numel():
        raise ValueError("Reference CE requires nonempty matched draft rows and labels.")
    if kl_weight and (teacher_states is None or teacher_states.shape != draft_states.shape):
        raise ValueError("Reference KL requires matched draft and teacher rows.")

    def score(student, target_ids, teacher):
        logits = _logits_at_temperature(head, student, 1.)
        loss = torch.nn.functional.cross_entropy(logits, target_ids, reduction="sum")
        if teacher is not None:
            with torch.no_grad():
                target_logp = _logits_at_temperature(head, teacher, 1.).log_softmax(-1)
            loss = loss + kl_weight * torch.nn.functional.kl_div(
                logits.log_softmax(-1), target_logp, log_target=True, reduction="sum",
            )
        return loss

    label_chunks = labels.flatten().split(chunk_rows)
    teacher_chunks = (teacher_states.detach().reshape(-1, teacher_states.size(-1)).split(chunk_rows)
                      if kl_weight else (None,) * len(label_chunks))
    losses = [_score_checkpoint(score, student, targets, teacher) for student, targets, teacher in zip(
        draft_states.reshape(-1, draft_states.size(-1)).split(chunk_rows), label_chunks, teacher_chunks, strict=True,
    )]
    return torch.stack(losses).sum() / labels.numel()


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
