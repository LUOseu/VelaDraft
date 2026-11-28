"""Check FP32 master updates with batched BF16 copies."""

import torch

from vlm_dflash.dflash.train import _make_optimizer_and_scheduler, _step_with_master_weights


def test_foreach_master_copies_preserve_updates_and_skip_unused_parameters():
    generator = torch.Generator().manual_seed(19)
    initial = [torch.randn(5, 4, generator=generator).bfloat16() for _ in range(3)]
    arms = []
    for use_foreach in (False, True):
        pairs = [
            (torch.nn.Parameter(weights.clone()), torch.nn.Parameter(weights.float()))
            for weights in initial
        ]
        optimizer, scheduler = _make_optimizer_and_scheduler(
            [master for _, master in pairs], {"lr": 0.02, "weight_decay": 0.1}, 3,
        )
        norms = []
        for step in range(3):
            for idx, (draft, _) in enumerate(pairs):
                if idx == 0 or idx == 1 and step == 1:
                    draft.grad = torch.full_like(draft, 0.2 * (idx + step + 1))
            norms.append(_step_with_master_weights(pairs, optimizer, scheduler, 0.7, copy_foreach=use_foreach))
            assert all(draft.grad is None and master.grad is None for draft, master in pairs)
        arms.append((pairs, optimizer, norms))

    for left, right in zip(arms[0][2], arms[1][2], strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    for (old_draft, old_master), (new_draft, new_master) in zip(arms[0][0], arms[1][0], strict=True):
        torch.testing.assert_close(new_draft, old_draft, rtol=0, atol=0)
        torch.testing.assert_close(new_master, old_master, rtol=0, atol=0)
        old_moments = arms[0][1].state.get(old_master, {})
        new_moments = arms[1][1].state.get(new_master, {})
        torch.testing.assert_close(new_moments, old_moments, rtol=0, atol=0)
    assert arms[1][0][-1][1] not in arms[1][1].state
    assert arms[1][1].state[arms[1][0][1][1]]["step"] == 1
