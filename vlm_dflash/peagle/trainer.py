"""Offline forward-KL training for parallel EAGLE on image-conditioned prefixes."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from ..dflash.trainer_core import (
    DFlashStepMetrics,
    DFlashTrainerModule,
    NoValidAnchorsError,
    _to_full_tensor,
    compute_acceptance_stats,
)
from ..jetspec.kd_loss import forward_kl_per_token


class PEagleTrainerModule(DFlashTrainerModule):
    """Reuse feature routing, frozen target tables and block metrics.

    A known token at index a supplies the last prefix embedding. Its paired
    target state is h[a-1]. The first supervised distribution is head(h[a]).
    Each sampled prefix occupies an independent causal sequence.
    """

    supports_chunked_ce = False
    uses_multimodal_position_ids = False

    def __init__(self, draft_model, embed_tokens, lm_head, *, num_anchors: int):
        if num_anchors < 1:
            raise ValueError("P-EAGLE needs at least one anchor per sample.")
        super().__init__(
            draft_model=draft_model,
            target_embed_tokens=embed_tokens.requires_grad_(False),
            target_lm_head=lm_head.requires_grad_(False),
            mask_token_id=draft_model.config.mask_token_id,
            block_size=draft_model.config.block_size,
            attention_backend="sdpa",
            num_anchors=num_anchors,
        )
        # The shared regroup optimization is specific to DFlash's hard-label CE.
        self.loss_type = "peagle"

    def _sample_anchors(self, mask, *, generator=None):
        # The earliest prefix pairs x[1] with h[0] and predicts x[2].
        # Allow a short last block, including a single remaining answer token.
        eligible = mask[:, 2:]
        n = min(self.num_anchors, int(eligible.sum(1).max()))
        if n == 0:
            raise NoValidAnchorsError("No supervised P-EAGLE continuation with a preceding target state.")
        scores = torch.rand(eligible.shape, device=mask.device, generator=generator)
        values, indices = scores.masked_fill(~eligible, 2.0).topk(n, largest=False)
        keep = values < 2.0
        return (indices + 1).masked_fill(~keep, 1), keep

    def _build_block_targets(self, input_ids, loss_mask, anchor_positions, block_keep_mask, seq_len):
        indices, tokens, mask = super()._build_block_targets(
            input_ids, loss_mask, anchor_positions, block_keep_mask, seq_len
        )
        # Do not resume supervision in a later answer after a masked gap.
        mask[..., 1:] = mask[..., 1:].bool().cumprod(-1)
        mask[..., 0] = 0
        return indices, tokens, mask

    def draft_logits(self, input_ids, hidden_states, anchors):
        """Return [batch, anchors, block_size - 1, vocab] for known token indices."""
        if input_ids.ndim != 2 or hidden_states.ndim != 3 or hidden_states.shape[:2] != input_ids.shape:
            raise ValueError("Expected aligned input IDs and captured features.")
        if anchors.ndim != 2 or anchors.size(0) != input_ids.size(0) or anchors.dtype != torch.long:
            raise ValueError("P-EAGLE anchors must be a [batch, anchors] table of long indices.")
        if not anchors.numel() or (anchors < 1).any() or (anchors >= input_ids.size(1)).any():
            raise ValueError("Each known anchor token needs a preceding target state.")
        context = self._select_context_layers(hidden_states)
        batch, count = anchors.shape
        rows = torch.arange(batch, device=input_ids.device)[:, None, None]
        # Pad with the last visible pair so no future IDs or states even enter
        # the model. The model replaces padding with its learned placeholders.
        offsets = torch.arange(int(anchors.max()), device=input_ids.device)
        preceding = torch.minimum(offsets, anchors[..., None] - 1)
        prefix = input_ids[rows, preceding + 1].flatten(0, 1)
        hidden = self.draft_model(
            _to_full_tensor(self.embed_tokens(prefix)),
            context[rows, preceding].flatten(0, 1),
            self.block_size - 1,
            prefix_lengths=anchors.flatten(),
        )
        return _to_full_tensor(self.lm_head(hidden)).unflatten(0, (batch, count))

    def visual_block_logits(self, input_ids, loss_mask, hidden, position3, *, seed):
        """Expose the same prefix path to the shared swap/perturbation diagnostic."""
        generator = torch.Generator(device=input_ids.device).manual_seed(seed)
        anchors, keep = self._sample_anchors(loss_mask > 0.5, generator=generator)
        logits = self.draft_logits(input_ids, hidden, anchors)
        # The diagnostic's layout includes an unsupervised anchor slot.
        padded = F.pad(logits, (0, 0, 1, 0)).flatten(1, 2)
        return padded, padded, anchors, keep

    def forward(
        self,
        input_ids,
        hidden_states,
        loss_mask,
        *,
        image_mask=None,
        multimodal_position_ids=None,
        teacher_hidden=None,
        anchor_table=None,
    ) -> DFlashStepMetrics:
        if teacher_hidden is None:
            raise ValueError("P-EAGLE requires final teacher states. Recapture with capture.store_final_hidden=true.")
        if teacher_hidden.shape != (*input_ids.shape, self.draft_model.config.hidden_size):
            raise ValueError("Expected one final teacher state per input token.")
        if loss_mask.shape != input_ids.shape or (image_mask is not None and image_mask.shape != input_ids.shape):
            raise ValueError("Answer and image masks must match input_ids.")
        mask = loss_mask > 0.5
        if image_mask is not None:
            mask &= ~image_mask.bool()
        if anchor_table is None:
            anchors, keep = self._sample_anchors(mask)
        else:
            anchors, keep = anchor_table
            if keep.shape != anchors.shape or keep.dtype != torch.bool:
                raise ValueError("Expected a matching boolean anchor keep mask.")
            anchors = anchors.masked_fill(~keep, 1)
        logits = self.draft_logits(input_ids, hidden_states, anchors)
        indices, _, block_mask = self._build_block_targets(input_ids, mask, anchors, keep, input_ids.size(1))
        valid = block_mask[..., 1:].bool()
        if not valid.any():
            raise NoValidAnchorsError("No supervised P-EAGLE continuation at the given anchors.")

        # For slot j (zero-based) gather h[a+j] only at supervised positions.
        # Full-vocabulary KL is normalized by valid slots, including short tails.
        with torch.no_grad():
            rows = torch.arange(input_ids.size(0), device=input_ids.device)[:, None, None].expand_as(valid)
            teacher = teacher_hidden[rows[valid], indices[..., :-1][valid]]
            teacher_logits = _to_full_tensor(self.lm_head(teacher)).float()
            teacher_ids = torch.zeros_like(indices[..., 1:])
            teacher_ids[valid] = teacher_logits.argmax(-1)
            draft_ids = logits.argmax(-1)
        loss = forward_kl_per_token(teacher_logits.log_softmax(-1), logits[valid].float().log_softmax(-1)).mean()
        al, al_sum, blocks = compute_acceptance_stats(draft_ids, teacher_ids, valid)
        correct = ((draft_ids == teacher_ids) & valid).sum((0, 1))
        count = valid.sum((0, 1))
        return DFlashStepMetrics(
            loss=loss,
            loss_weight=count.sum().float(),
            accuracy=correct.sum().float() / count.sum(),
            valid_tokens=count.sum(),
            correct_tokens=correct.sum(),
            accept_len=al,
            accept_len_sum=al_sum,
            valid_blocks=blocks,
            pos_correct=correct,
            pos_count=count,
            extra_metrics={
                f"slot{i}_{name}": value
                for name, values in (("correct", correct), ("count", count))
                for i, value in enumerate(values)
            },
        )
