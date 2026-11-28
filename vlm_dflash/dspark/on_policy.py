"""Full-vocabulary DSpark branch scoring on the deployed conditional policy."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..dflash.on_policy import (
    _logits_at_temperature,
    _probability_dtype,
    _validate_projection,
    prefix_overlap_loss,
    sample_proposals,
)
from .heads import VanillaMarkov


def confidence_objective(logits, overlap, weights=None):
    """Fit the confidence head to detached overlap on the same path and slot."""
    target = overlap.detach()
    logits = logits.to(target.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pred = logits.detach().sigmoid()
    if weights is None:
        loss, predicted, observed = bce.mean(), pred.mean(), target.mean()
    else:
        weights = weights.to(target.dtype)
        normalizer = weights.sum().clamp_min(1e-6)
        loss = (bce * weights).sum() / normalizer
        predicted = (pred * weights).sum() / normalizer
        observed = (target * weights).sum() / normalizer
    values = torch.stack((loss.detach(), predicted, observed)).tolist()
    return loss, dict(zip(("confidence_bce", "confidence_pred_mean", "confidence_target_mean"), values, strict=True))


@dataclass(frozen=True)
class MarkovDraftBlock:
    head: torch.nn.Module
    markov: VanillaMarkov | None
    confidence_logits: Callable | None
    states: torch.Tensor
    temperature: float
    chunk_rows: int
    confidence_coef: float

    def __post_init__(self):
        _validate_projection(self.head, self.temperature, self.chunk_rows)
        if self.states.ndim != 3 or not self.states.numel():
            raise ValueError("DSpark requires nonempty draft states [anchors, slots, hidden].")
        if not math.isfinite(self.confidence_coef) or self.confidence_coef < 0:
            raise ValueError("The DSpark confidence coefficient must be finite and nonnegative.")

    def _proposal_logits(self, unary, features):
        logits = unary if features is None else unary + self.markov.project_bias(features)
        return logits.to(_probability_dtype(logits)) / self.temperature

    @torch.no_grad()
    def sample(self, anchor_tokens, *, branches, generator):
        if branches < 1 or anchor_tokens.shape != self.states.shape[:1]:
            raise ValueError("DSpark needs one token per anchor and at least one path per anchor.")
        if self.markov is None:
            return sample_proposals(self.head, self.states, temperature=self.temperature, branches=branches,
                                    chunk_rows=self.chunk_rows, generator=generator)
        groups = []
        anchors_per_group = max(1, self.chunk_rows // branches)
        for states, tokens in zip(self.states.split(anchors_per_group), anchor_tokens.split(anchors_per_group),
                                  strict=True):
            previous = tokens[:, None].expand(-1, branches)
            recurrent = None
            current = []
            branches_per_group = max(1, self.chunk_rows // states.size(0))
            for hidden in states.unbind(dim=1):
                unary = self.head(hidden)[:, None]
                prev_embeddings = self.markov.get_prev_embeddings(previous)
                features, recurrent = self.markov.condition_step(
                    prev_embeddings, hidden[:, None].expand(-1, branches, -1), recurrent,
                )
                picks = []
                for feature_rows in features.split(branches_per_group, dim=1):
                    probabilities = self._proposal_logits(unary, feature_rows).flatten(0, 1).softmax(-1)
                    sampled = torch.multinomial(probabilities, 1, generator=generator)
                    picks.append(sampled.reshape(feature_rows.shape[:2]))
                previous = torch.cat(picks, dim=1)
                current.append(previous)
            groups.append(torch.stack(current, dim=-1))
        return torch.cat(groups)

    def _score(self, student, teacher, features, labels):
        q = self._proposal_logits(self.head(student)[:, None], features).log_softmax(-1)
        with torch.no_grad():
            p = _logits_at_temperature(self.head, teacher, self.temperature).log_softmax(-1)
        overlap = torch.minimum(q.exp(), p.exp()).sum(-1).clamp(max=1)
        if labels is None:
            return overlap, None
        indices = labels[:, None, None]
        log_ratio = (q.gather(-1, indices) - p.gather(-1, indices)).squeeze(-1)
        return overlap, log_ratio.clamp(max=0).exp()

    def _statistics(self, teacher, anchor_tokens, paths, *, reference_labels=None, include_confidence):
        anchors, horizon, hidden = self.states.shape
        if (paths.ndim != 3 or paths.size(0) != anchors or paths.size(2) != horizon or not paths.size(1)
                or teacher.shape != (*paths.shape, hidden) or anchor_tokens.shape != (anchors,)):
            raise ValueError("Expected paths and aligned teacher states for every DSpark anchor, branch and slot.")
        branches = paths.size(1)
        predecessor = torch.cat((anchor_tokens[:, None, None].expand(-1, branches, 1), paths[..., :-1]), dim=-1)
        hidden_paths = self.states[:, None].expand(-1, branches, -1, -1)
        prev_embeddings = self.markov.get_prev_embeddings(predecessor) if self.markov is not None else None
        features = None
        if self.markov is not None:
            features = self.markov.conditional_block_features(prev_embeddings, hidden_paths)
            features = features.transpose(1, 2).reshape(anchors * horizon, branches, -1)
        confidence = None
        if include_confidence and self.confidence_coef and self.confidence_logits is not None:
            confidence = self.confidence_logits(hidden_paths, prev_embeddings)

        students = self.states.flatten(0, 1)
        teachers = teacher.detach().transpose(1, 2).reshape(anchors * horizon, branches, hidden)
        labels = None if reference_labels is None else reference_labels.flatten()
        row_group = max(1, self.chunk_rows // branches)
        overlaps, ratios = [], []
        for rows in range(0, students.size(0), row_group):
            stop = min(students.size(0), rows + row_group)
            branch_group = max(1, self.chunk_rows // (stop - rows))
            block_overlap = []
            for start in range(0, branches, branch_group):
                branch_slice = slice(start, start + branch_group)
                inputs = (students[rows:stop], teachers[rows:stop, branch_slice],
                          None if features is None else features[rows:stop, branch_slice],
                          None if labels is None else labels[rows:stop])
                if torch.is_grad_enabled():
                    overlap, ratio = checkpoint(self._score, *inputs, use_reentrant=False)
                else:
                    overlap, ratio = self._score(*inputs)
                block_overlap.append(overlap)
                if ratio is not None:
                    ratios.append(ratio)
            overlaps.append(torch.cat(block_overlap, dim=1))
        overlap = torch.cat(overlaps).reshape(anchors, horizon, branches).transpose(1, 2)
        ratio = torch.cat(ratios).reshape(anchors, horizon) if ratios else None
        return overlap, ratio, confidence

    def branch_objective(self, teacher, anchor_tokens, paths):
        overlap, _, confidence = self._statistics(teacher, anchor_tokens, paths, include_confidence=True)
        loss, accepted = prefix_overlap_loss(overlap)
        metrics = {}
        if confidence is not None:
            aux, metrics = confidence_objective(confidence, overlap)
            loss = loss + self.confidence_coef * aux
        return loss, accepted, metrics

    def reference_stats(self, teacher, anchor_tokens, labels, *, include_confidence=False):
        overlap, ratio, confidence = self._statistics(
            teacher[:, None], anchor_tokens, labels[:, None], reference_labels=labels,
            include_confidence=include_confidence,
        )
        return ratio, overlap[:, 0], None if confidence is None else confidence[:, 0]
