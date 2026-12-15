"""Compact saved state for the two vocabulary operations in distillation."""

import warnings
from functools import cache, wraps

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@cache
def compiled_chunk(eager):
    """Compile once per operator and reuse its eager implementation on failure."""

    @wraps(eager)
    def run(*args):
        if run._compiled is not None:
            try:
                return run._compiled(*args)
            except torch.OutOfMemoryError:
                raise
            except Exception as exc:  # backend failures may occur on the first call
                run._compiled = None
                warnings.warn(f"compiled {eager.__name__} failed ({exc!r}), using eager", RuntimeWarning, stacklevel=2)
        return eager(*args)

    try:
        run._compiled = torch.compile(eager, dynamic=True)
    except torch.OutOfMemoryError:
        raise
    except Exception as exc:
        warnings.warn(f"cannot compile {eager.__name__} ({exc!r}), using eager", RuntimeWarning, stacklevel=2)
        return eager
    return run


def _minimum_and_side(student, teacher):
    # Keep the winning side, including exact ties, instead of two FP32 distributions.
    return torch.minimum(student, teacher), torch.sign(teacher - student).to(torch.int8)


def _route(grad, side):
    return torch.where(side < 0, 0.0, torch.where(side == 0, grad * 0.5, grad))


class _Minimum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student, teacher):
        values, side = compiled_chunk(_minimum_and_side)(student, teacher)
        ctx.save_for_backward(side)
        return values

    @staticmethod
    def backward(ctx, grad):
        (side,) = ctx.saved_tensors
        route = compiled_chunk(_route)
        return route(grad, side), route(grad, -side) if ctx.needs_input_grad[1] else None


def _probabilities(logits):
    return torch.softmax(logits.float(), dim=-1)


def compact_overlap(student, teacher):
    t = _probabilities(teacher)
    s = checkpoint(_probabilities, student, use_reentrant=False)
    return _Minimum.apply(s, t).sum(dim=-1)


def _ce_grad(logits, maximum, log_peak, target, grad):
    # log_softmax(x) = (x - max(x)) + max(log_softmax(x)).
    # Keep the subtraction order and apply the actual upstream gradient in FP32.
    probability = ((logits.float() - maximum) + log_peak).exp()
    labels = torch.arange(logits.size(-1), device=logits.device) == target[:, None]
    scale = torch.where(target == -100, 0.0, grad)[:, None]
    return (probability * scale - torch.where(labels, scale, 0.0)).to(logits.dtype)


class TokenNLL(torch.autograd.Function):
    """Unweighted cross entropy with two normalization scalars saved per token."""

    @staticmethod
    def forward(ctx, logits, target):
        logp = F.log_softmax(logits.float(), dim=-1)
        ctx.save_for_backward(logits, logits.amax(-1, keepdim=True).float(), logp.amax(-1, keepdim=True), target)
        return F.nll_loss(logp, target, reduction="none")

    @staticmethod
    def backward(ctx, grad):
        logits, maximum, log_peak, target = ctx.saved_tensors
        if torch.is_grad_enabled():
            # A higher derivative also differentiates the normalizer.
            loss = F.cross_entropy(logits.float(), target, reduction="none")
            return torch.autograd.grad(loss, logits, grad, create_graph=True)[0], None
        return compiled_chunk(_ce_grad)(logits, maximum, log_peak, target, grad), None
