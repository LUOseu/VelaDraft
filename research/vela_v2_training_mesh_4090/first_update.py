"""Run the authentic CPU mesh once with per-parameter temporary AdamW state."""

from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import train_visual_sharded

ADAMW = torch.optim.AdamW


class FirstAdamW(torch.optim.Optimizer):
    def __init__(self, params, **options):
        super().__init__(params, options)
        self.updated = False

    def step(self):
        if self.updated:
            raise RuntimeError("Temporary AdamW states support exactly one fresh update.")
        self.updated = True
        for group in self.param_groups:
            options = {key: value for key, value in group.items() if key != "params"}
            options.setdefault("foreach", False)
            for param in group["params"]:
                if param.grad is not None:
                    ADAMW([param], **options).step()


def verify():
    gen = torch.Generator().manual_seed(417)
    first = [torch.randn(shape, generator=gen).requires_grad_() for shape in ((3, 7), (9,))]
    second = [param.detach().clone().requires_grad_() for param in first]
    for a, b in zip(first, second, strict=True):
        a.grad = torch.randn(a.shape, generator=gen)
        b.grad = a.grad.clone()
    options = {"lr": 2e-5, "weight_decay": 0., "foreach": False}
    ADAMW(first, **options).step()
    FirstAdamW(second, **options).step()
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    verify()
    with patch.object(torch.optim, "AdamW", FirstAdamW):
        train_visual_sharded.main()
