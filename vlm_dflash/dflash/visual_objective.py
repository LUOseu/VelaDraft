"""Controlled block CE weighted by a calibrated visual proxy and detached student error."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint


def validate_visual_objective(strength, quantiles):
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or strength < 0:
        raise ValueError("visual_loss_lambda must be a finite nonnegative number.")
    if not strength:
        return ()
    if not isinstance(quantiles, (tuple, list)) or not quantiles or any(
        isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(q) or not 0 <= q <= 1
        for q in quantiles
    ) or any(a >= b for a, b in zip(quantiles, quantiles[1:])):
        raise ValueError("visual_proxy_quantiles must contain fixed, strictly increasing calibration cutpoints in [0,1].")
    return tuple(quantiles)


@torch.no_grad()
def slot_visual_quantiles(probe, labels, mask, *, cutpoints, vocab_size):
    """Look up exactly p=t-1. Q(x) is the fraction of fixed cutpoints <= x."""
    active = mask.bool()
    if not active.any():
        return torch.zeros_like(labels, dtype=torch.float32)
    names = ("probe_positions", "visual_mass", "target_entropy")
    if probe is None or any(name not in probe for name in names):
        raise ValueError("Each supervised label needs predecessor probe_positions, visual_mass and target_entropy.")
    positions, mass, entropy = (probe[name].to(labels.device) for name in names)
    if (positions.ndim != 2 or positions.shape[0] != labels.shape[0] or positions.shape[1] == 0
            or mass.shape != positions.shape or entropy.shape != positions.shape):
        raise ValueError("Visual predecessor probe tensors must have aligned [batch, query] shapes.")
    previous = (labels - 1).reshape(labels.shape[0], -1)
    sentinel = torch.iinfo(torch.long).max
    ordered = positions.long().masked_fill(positions < 0, sentinel).contiguous()
    if ((ordered[:, 1:] <= ordered[:, :-1]) & (ordered[:, :-1] != sentinel)).any() or (
        (ordered[:, :-1] == sentinel) & (ordered[:, 1:] != sentinel)
    ).any():
        raise ValueError("Visual predecessor positions must be unique, increasing and right padded.")
    found = torch.searchsorted(ordered, previous.contiguous()).clamp_max(ordered.shape[1] - 1)
    matches = (ordered.gather(1, found) == previous).view_as(labels)
    if (active & ~matches).any():
        raise ValueError("A supervised label is missing its exact teacher predecessor visual probe.")
    m = mass.gather(1, found).reshape_as(labels).float().masked_fill(~active, 0)
    h = entropy.gather(1, found).reshape_as(labels).float().masked_fill(~active, 0)
    if not torch.isfinite(m).all() or not torch.isfinite(h).all():
        raise ValueError("A supervised visual mass or target entropy is non-finite.")
    proxy = m * h / math.log(vocab_size)
    normalized = torch.bucketize(proxy, cutpoints.to(device=labels.device, dtype=proxy.dtype), right=True).float()
    return normalized.div_(cutpoints.numel()).masked_fill_(~active, 0)


def _score_dtype(logits):
    return torch.float32 if logits.dtype in (torch.float16, torch.bfloat16) else logits.dtype


def _nll_and_predictions(logits, labels):
    if isinstance(logits, DTensor):
        logits = logits.full_tensor()
    return F.cross_entropy(logits.to(_score_dtype(logits)), labels, reduction="none"), logits.argmax(dim=-1)


class _FrozenRowNLL(torch.autograd.Function):
    """Save each independent CE row's hidden VJP. Backward supplies its final scalar weight."""

    @staticmethod
    def forward(ctx, rows, head, labels, inplace):
        need_grad = ctx.needs_input_grad[0]
        if inplace:
            from .inplace_ce import score_and_overwrite

            logits = head(rows)
            ones = torch.ones(len(rows), device=rows.device, dtype=logits.dtype) if need_grad else None
            nll, pred = score_and_overwrite(logits, labels, ones, fp32_nll=True)
            if need_grad:
                ctx.save_for_backward(logits @ head.weight)
        else:
            with torch.enable_grad():
                local = rows.detach().requires_grad_(need_grad)
                nll, pred = _nll_and_predictions(head(local), labels)
                if need_grad:
                    ctx.save_for_backward(torch.autograd.grad(nll.sum(), local)[0])
        ctx.mark_non_differentiable(pred)
        return nll.detach(), pred

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_nll, _):
        (hidden_vjp,) = ctx.saved_tensors
        return (hidden_vjp * grad_nll[:, None]).to(hidden_vjp.dtype), None, None, None


def visual_block_ce(hidden, head, targets, mask, *, strength, loss_fn, block_size, chunk_size, backward, counter):
    """Return CE, sum of effective weights and predictions for standard accuracy/AL.

    Strength is lambda times the calibrated visual quantile at each predecessor.
    The weight and its denominator are detached. Reduced-precision frozen-head
    VJPs scale after the head GEMM and can differ by rounding from dense gradients.
    """
    if backward in ("inplace", "precompute"):
        if type(head) is not torch.nn.Linear or any(p.requires_grad or isinstance(p, DTensor) for p in head.parameters()):
            raise ValueError("Visual precomputed CE requires a frozen, unsharded Linear output head.")
        if backward == "inplace" and (head._forward_hooks or head._forward_pre_hooks):
            raise ValueError("Visual in-place CE requires a frozen Linear head without forward hooks.")
    selected = mask.flatten().nonzero(as_tuple=True)[0]
    preds = torch.full(targets.shape, -1, dtype=targets.dtype, device=targets.device)
    counter(scored_rows=len(selected))
    if not len(selected):
        return hidden.sum() * 0, mask.new_zeros((), dtype=torch.float32), preds
    hidden = hidden.reshape(-1, hidden.shape[-1])
    width = chunk_size or len(selected)

    def score(rows, labels):
        counter(student_head_calls=1, student_head_rows=len(rows))
        return _nll_and_predictions(head(rows), labels)

    losses = []
    for indices in selected.split(width):
        rows = hidden.index_select(0, indices)
        labels = targets.flatten()[indices]
        if backward in ("inplace", "precompute"):
            counter(student_head_calls=1, student_head_rows=len(rows))
            nll, predicted = _FrozenRowNLL.apply(rows, head, labels, backward == "inplace")
        elif chunk_size and torch.is_grad_enabled() and rows.requires_grad:
            nll, predicted = checkpoint(score, rows, labels, use_reentrant=False)
        else:
            nll, predicted = score(rows, labels)
        losses.append(nll)
        preds.view(-1)[indices] = predicted
    nll = torch.cat(losses)
    with torch.no_grad():
        depth = loss_fn._decay_weights(targets.shape[-1], block_size, mask.device, nll.dtype)
        base = (mask.to(nll.dtype) * depth).flatten()[selected]
        error = -torch.expm1(-nll.detach())
        weights = base * (1 + strength.flatten()[selected] * error)
        denominator = weights.sum()
    loss = (nll * weights).sum() / denominator.clamp_min(torch.finfo(denominator.dtype).tiny)
    return loss, denominator, preds
