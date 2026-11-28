"""Image loss from MMFlash (arXiv:2611.18482, equations 1–5)."""

from __future__ import annotations

import torch


def paired_kl_entropy(image_logits, text_logits):
    """Full-vocabulary KL(image || text) and with-image entropy, in nats."""
    if image_logits.shape != text_logits.shape or not image_logits.numel():
        raise ValueError("Paired verifier logits must have equal, nonempty shapes.")
    dtype = torch.float64 if torch.float64 in (image_logits.dtype, text_logits.dtype) else torch.float32
    image = image_logits.log_softmax(dim=-1, dtype=dtype)
    text = text_logits.log_softmax(dim=-1, dtype=dtype)
    p = image.exp()
    # Exact KL is nonnegative; roundoff can leave a small negative residual.
    return (p * (image - text)).sum(dim=-1).clamp_min(0), -(p * image).sum(dim=-1)


def visual_grounding(kl, image_entropy):
    """Evaluate the inclusive empirical CDF on every retained response token."""
    if kl.ndim != 1 or not kl.numel() or kl.shape != image_entropy.shape:
        raise ValueError("Pass one nonempty corpus vector each for KL and image entropy.")
    right_rank = torch.searchsorted(kl.sort().values, kl.contiguous(), right=True)
    return (right_rank.to(kl.dtype) / kl.numel()) * (-image_entropy).exp()


def block_loss(nll, grounding, *, alpha=1.0, smoothing=0.5):
    """Sum weighted masked-token CE per block and average across sampled blocks."""
    if nll.ndim != 2 or not nll.numel() or nll.shape != grounding.shape:
        raise ValueError("Expected matching [anchor, masked slot] NLL and grounding.")
    with torch.no_grad():
        q = (-nll).exp()
        chain = ((1 - smoothing) * q + smoothing).cumprod(dim=-1)
        weight = chain * (1 + alpha * grounding * (1 - q))
    return (weight * nll).sum(dim=-1).mean()


def paired_answer_positions(prepared, text_prompt_ids):
    """Append the retained image-conditioned answer IDs after the text-only prompt."""
    ids = prepared["full_ids"]
    meta = prepared["meta"]
    prompt_length = meta["prompt_len"]
    answer = ids[prompt_length:]
    mask = meta["loss_mask"]
    if (ids.ndim != 1 or not 1 <= prompt_length <= ids.numel() or answer.numel() != meta["answer_len"]
            or mask.shape != ids.shape or mask[:prompt_length].any() or not mask[prompt_length:].all()):
        raise ValueError("Expected one nonempty image prompt followed by a contiguous supervised answer.")
    if text_prompt_ids.ndim != 1 or not text_prompt_ids.numel():
        raise ValueError("Expected a nonempty text-only prompt.")
    text_prompt_length = text_prompt_ids.numel()
    text_ids = torch.cat((text_prompt_ids, answer.to(text_prompt_ids)))
    image_queries = torch.arange(answer.numel(), device=ids.device) + prompt_length - 1
    text_queries = torch.arange(answer.numel(), device=text_ids.device) + text_prompt_length - 1
    return text_ids, image_queries, text_queries


def masked_targets(ids, anchors, grounding, *, prompt_length, horizon):
    """Align label tokens and corpus weights only to the slots after each anchor."""
    positions = anchors[:, None] + torch.arange(1, horizon + 1, device=anchors.device)
    response_offsets = (positions - prompt_length).flatten()
    return ids[positions], grounding.index_select(0, response_offsets).reshape_as(positions)
