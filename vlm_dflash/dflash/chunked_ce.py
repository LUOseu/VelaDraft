"""Memory-bounded full-vocabulary CE over supervised block slots only.

This is a memory/time tradeoff, not a new objective or a fused kernel. Keep
the reference CE dtype and reduction order; either checkpoint each chunk or
precompute its hidden gradient when the output head is frozen.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint

from .decay_loss import DLLMLossOutput


def chunked_block_ce(hidden, head, targets, mask, *, loss_fn, block_size, chunk_size, counter, fp32_logits=False):
    """Return (DLLMLossOutput, prediction IDs) in the original [B, T] layout."""
    bsz, tokens = targets.shape
    flat_hidden = hidden.reshape(-1, hidden.shape[-1])
    flat_targets = targets.reshape(-1)
    selected = mask.reshape(-1).nonzero(as_tuple=True)[0]
    predictions = torch.full_like(flat_targets, -1)
    nll_parts, pred_parts = [], []

    def score(rows, labels):
        # Includes recomputation, matching the training loop's head counters.
        counter(student_head_calls=1, student_head_rows=rows.shape[0])
        logits = head(rows)
        if isinstance(logits, DTensor):
            logits = logits.full_tensor()
        return F.cross_entropy(logits.float() if fp32_logits else logits, labels, reduction="none"), logits.argmax(dim=-1)

    # Compact dense scoring uses one ordinary autograd projection. Explicit
    # positive chunks bound peak memory and trade it for recomputation.
    width = chunk_size or max(1, selected.numel())
    for start in range(0, selected.numel(), width):
        index = selected[start:start + width]
        rows, labels = flat_hidden[index], flat_targets[index]
        if chunk_size and torch.is_grad_enabled() and rows.requires_grad:
            nll, pred = checkpoint(score, rows, labels, use_reentrant=False)
        else:
            nll, pred = score(rows, labels)
        nll_parts.append(nll)
        pred_parts.append(pred)
    if nll_parts:
        nll_values = torch.cat(nll_parts)
        token_nll = nll_values.new_zeros(bsz * tokens).index_copy(0, selected, nll_values)
        predictions[selected] = torch.cat(pred_parts)
    else:
        # A zero-weight batch remains differentiable without projecting rows.
        token_nll = hidden.new_zeros(bsz * tokens) + hidden.sum() * 0
    predictions = predictions.view(bsz, tokens)
    correct, count = loss_fn._draft_acc_per_pos(predictions.eq(targets), mask, block_size)
    out = loss_fn._reduce(token_nll.view(bsz, tokens), mask, None, block_size, correct, count)
    counter(scored_rows=selected.numel())
    return out, predictions


class _FrozenHeadCE(torch.autograd.Function):
    """First-order scalar CE VJP; keep [B,T,H] gradients instead of [B,T,V].

    Derive each chunk's weighted VJP with ordinary autograd, including the
    reference reducer's dtype and denominator. The only backward operation
    left is multiplication by the upstream scalar (e.g. accumulation scale).
    Moving that scalar past the GEMM can change BF16 rounding; this is not a
    bitwise-equivalence guarantee. Head and supervision weights are frozen.
    """

    @staticmethod
    def forward(ctx, hidden, head, targets, mask, loss_fn, block_size, chunk_size, counter, inplace):
        flat = hidden.reshape(-1, hidden.shape[-1])
        labels = targets.reshape(-1)
        selected = mask.reshape(-1).nonzero(as_tuple=True)[0]
        grad_hidden = (torch.zeros_like(hidden, memory_format=torch.contiguous_format)
                       if ctx.needs_input_grad[0] else None)
        predictions = torch.full_like(labels, -1)
        token_nll = None
        coefficients = None
        for start in range(0, selected.numel(), chunk_size):
            index = selected[start:start + chunk_size]
            rows = flat[index].detach()
            track = grad_hidden is not None and not inplace
            with torch.set_grad_enabled(track):
                rows.requires_grad_(track)
                counter(student_head_calls=1, student_head_rows=rows.shape[0])
                logits = head(rows)
                if not inplace:
                    nll = F.cross_entropy(logits, labels[index], reduction="none")
            amp_fp32 = torch.is_autocast_enabled(logits.device.type) and logits.dtype in (torch.float16, torch.bfloat16)
            if token_nll is None:
                nll_dtype = (torch.float32 if amp_fp32 else logits.dtype) if inplace else nll.dtype
                token_nll = torch.zeros(targets.numel(), dtype=nll_dtype, device=hidden.device)
                if grad_hidden is not None:
                    with torch.enable_grad():
                        dummy = torch.zeros_like(targets, dtype=nll_dtype, requires_grad=True)
                        reduced = loss_fn._reduce(dummy, mask, None, block_size).total_loss
                        coefficients = torch.autograd.grad(reduced, dummy)[0].reshape(-1)
            if inplace:
                from .inplace_ce import score_and_overwrite

                nll, pred = score_and_overwrite(
                    logits, labels[index], coefficients[index] if coefficients is not None else None,
                    fp32_nll=amp_fp32,
                )
                if grad_hidden is not None:
                    grad_hidden.view_as(flat)[index] = (logits @ head.weight).to(hidden.dtype)
            else:
                pred = logits.detach().argmax(dim=-1)
                if grad_hidden is not None:
                    local_grad = torch.autograd.grad(nll, rows, grad_outputs=coefficients[index])[0]
                    grad_hidden.view_as(flat)[index] = local_grad
            token_nll[index] = nll.detach()
            predictions[index] = pred
            del rows, logits, nll
        if token_nll is None:
            token_nll = hidden.new_zeros(targets.numel())
        loss = loss_fn._reduce(token_nll.view_as(targets), mask, None, block_size).total_loss
        if grad_hidden is not None:
            ctx.save_for_backward(grad_hidden)
        predictions = predictions.view_as(targets)
        ctx.mark_non_differentiable(predictions)
        counter(scored_rows=selected.numel())
        return loss, predictions

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss, _grad_predictions):
        (grad_hidden,) = ctx.saved_tensors
        return grad_hidden * grad_loss, None, None, None, None, None, None, None, None


def precomputed_block_ce(hidden, head, targets, mask, *, loss_fn, block_size, chunk_size, counter, inplace=False):
    """Frozen unmodified Linear heads only; first-order training gradients."""
    if (type(head) is not torch.nn.Linear or mask.requires_grad
            or any(p.requires_grad or isinstance(p, DTensor) for p in head.parameters())):
        raise ValueError("precomputed CE requires a frozen unsharded Linear head and fixed supervision weights.")
    if inplace and (head._forward_hooks or head._forward_pre_hooks):
        raise ValueError("In-place CE requires a frozen Linear head without forward hooks.")
    if not torch.is_grad_enabled() and not inplace:
        return chunked_block_ce(hidden, head, targets, mask, loss_fn=loss_fn, block_size=block_size,
                                chunk_size=chunk_size, counter=counter)
    loss, predictions = _FrozenHeadCE.apply(hidden, head, targets, mask, loss_fn, block_size, chunk_size, counter, inplace)
    correct, count = loss_fn._draft_acc_per_pos(predictions.eq(targets), mask, block_size)
    return DLLMLossOutput(loss, loss.detach().clone(), correct, count), predictions


def inplace_block_ce(hidden, head, targets, mask, *, loss_fn, block_size, chunk_size, counter):
    """Score one supervised chunk and reuse its logits storage for the hidden VJP."""
    return precomputed_block_ce(hidden, head, targets, mask, loss_fn=loss_fn, block_size=block_size,
                                chunk_size=chunk_size, counter=counter, inplace=True)
