"""First-order full-vocabulary CE in a private chunk of logits."""

from __future__ import annotations

import torch


def score_and_overwrite(logits, labels, coefficients, *, fp32_nll=False):
    """Return row NLL/argmax and overwrite logits with dL/dlogits if needed."""
    if (
        logits.is_cuda
        and torch.version.hip is None
        and logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        from .inplace_ce_cuda import score_cuda

        return score_cuda(logits, labels, coefficients, fp32_nll=fp32_nll)
    pred = logits.argmax(dim=-1)
    work = logits.float() if fp32_nll and logits.dtype in (torch.float16, torch.bfloat16) else logits
    torch.log_softmax(work, dim=-1, out=work)
    nll = -work.gather(1, labels[:, None]).squeeze(1)
    if coefficients is not None:
        work.exp_()
        rows = torch.arange(labels.numel(), device=labels.device)
        work[rows, labels] -= 1
        work.mul_(coefficients[:, None])
        if work is not logits:
            logits.copy_(work)
    return nll, pred
