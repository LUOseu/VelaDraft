"""Copies between model compute parameters and FP32 optimizer parameters."""

import torch


@torch.no_grad()
def copy_gradients_to_masters(pairs, *, copy_foreach):
    sources, destinations = [], []
    for parameter, master in pairs:
        grad = None if parameter.grad is None else parameter.grad.detach()
        if copy_foreach and grad is not None and grad.dtype != master.dtype:
            master.grad = torch.empty_like(grad, dtype=master.dtype)
            sources.append(grad)
            destinations.append(master.grad)
        else:
            master.grad = None if grad is None else grad.float()
        parameter.grad = None
    if sources:
        torch._foreach_copy_(destinations, sources)


@torch.no_grad()
def copy_master_weights_to_model(pairs, *, copy_foreach):
    if copy_foreach:
        draft_weights, master_weights = zip(*pairs, strict=True)
        torch._foreach_copy_(draft_weights, master_weights)
    else:
        for parameter, master in pairs:
            parameter.copy_(master)
