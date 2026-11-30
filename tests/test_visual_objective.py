import math

import pytest
import torch

from tests.test_trainer_smoke import _tiny_module
from vlm_dflash.dflash import visual_objective as objective
from vlm_dflash.dflash.trainer_core import DFlashTrainerModule


def test_proxy_exact_predecessor_quantile_ties_and_absent_supervision():
    probe = {
        "probe_positions": torch.tensor([[1, 3, 8, -1]]),
        "visual_mass": torch.tensor([[0.0, 0.5, 1.0, float("nan")]]),
        "target_entropy": torch.full((1, 4), math.log(4)),
    }
    labels = torch.tensor([[2, 4, 6, 9]])
    mask = torch.tensor([[True, True, False, True]])
    cuts = torch.tensor([0.25, 0.5, 0.75])
    got = objective.slot_visual_quantiles(probe, labels, mask, cutpoints=cuts, vocab_size=4)
    torch.testing.assert_close(got, torch.tensor([[0.0, 2/3, 0.0, 1.0]]))
    with pytest.raises(ValueError, match="predecessor"):
        objective.slot_visual_quantiles(probe, labels, torch.ones_like(mask), cutpoints=cuts, vocab_size=4)
    empty = objective.slot_visual_quantiles(None, labels, torch.zeros_like(mask), cutpoints=cuts, vocab_size=4)
    assert empty.count_nonzero() == 0


def _module(chunk, backward):
    base = _tiny_module(seed=7)
    base.lm_head.requires_grad_(False)
    with torch.no_grad():
        base.lm_head.weight.mul_(0.15)
    return DFlashTrainerModule(
        base.draft_model, base.lm_head, base.embed_tokens, 255, block_size=8, num_anchors=4,
        attention_backend="sdpa", loss_decay_gamma=4.0, ce_chunk_size=chunk, ce_backward=backward,
        visual_loss_lambda=2.3, visual_proxy_quantiles=[0.12, 0.35, 0.61],
    )


@pytest.mark.parametrize(("chunk", "backward"), [(0, "checkpoint"), (4, "checkpoint"), (4, "precompute"), (4, "inplace")])
def test_trainer_objective_matches_explicit_normalized_weights_and_all_parameter_gradients(chunk, backward):
    torch.manual_seed(13)
    ids = torch.randint(0, 256, (2, 23))
    hidden = torch.randn(2, 23, 128)
    loss_mask = torch.ones(2, 23)
    loss_mask[0, [3, 7]] = 0
    anchors = torch.tensor([[2, 11], [4, 9]])
    keep = torch.tensor([[True, True], [True, False]])
    probe = {"probe_positions": torch.arange(22).expand(2, -1),
             "visual_mass": torch.rand(2, 22, requires_grad=True),
             "target_entropy": (torch.rand(2, 22) * math.log(256)).requires_grad_()}
    sample_weights = torch.tensor([0.31, 1.7])
    kwargs = dict(input_ids=ids, hidden_states=hidden, loss_mask=loss_mask, anchor_table=(anchors, keep),
                  sample_weights=sample_weights)
    base = _tiny_module(seed=7)
    base.lm_head.requires_grad_(False)
    with torch.no_grad():
        base.lm_head.weight.mul_(0.15)
    projected = []
    hook = base.lm_head.register_forward_hook(lambda module, args, out: projected.append(out))
    try:
        original = base(**kwargs)
    finally:
        hook.remove()
    positions = anchors[:, :, None] + torch.arange(1, 8)
    row = torch.arange(2)[:, None, None]
    target = ids[row, positions]
    scores = projected[0].reshape(2, 2, 8, -1)[:, :, 1:]
    log_gold = scores.log_softmax(-1).gather(-1, target[..., None]).squeeze(-1)
    proxy = (probe["visual_mass"][row, positions-1] * probe["target_entropy"][row, positions-1] / math.log(256)).detach()
    norm = sum((proxy >= q).float() for q in (0.12, 0.35, 0.61)) / 3
    depth = torch.exp(-torch.arange(7) / 4.0)
    weights = (depth * keep[:, :, None] * loss_mask[row, positions] * sample_weights[:, None, None]
               * (1 + 2.3 * norm * (1 - log_gold.detach().exp())))
    expected = (-log_gold * weights).sum() / weights.sum()
    (expected * 0.37).backward()
    module = _module(chunk, backward)
    got = module(**kwargs, visual_probe=probe)
    torch.testing.assert_close(got.loss, expected)
    torch.testing.assert_close(got.loss_weight, weights.sum())
    for key in ("accuracy", "valid_tokens", "pos_count", "pos_correct", "accept_len"):
        torch.testing.assert_close(getattr(got, key), getattr(original, key))
    (got.loss * 0.37).backward()
    for (an, a), (bn, b) in zip(module.named_parameters(), base.named_parameters()):
        assert an == bn and (a.grad is None) == (b.grad is None)
        if b.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-4, atol=1e-6, msg=an)
    assert probe["visual_mass"].grad is None and probe["target_entropy"].grad is None


@pytest.mark.parametrize("cutpoints", [None, [], [0.5, 0.1], [0.25, 0.25], [float("nan")], [1.5]])
def test_visual_objective_requires_fixed_ordered_calibration(cutpoints):
    base = _tiny_module()
    with pytest.raises(ValueError, match="visual_proxy_quantiles"):
        DFlashTrainerModule(base.draft_model, base.lm_head, base.embed_tokens, 255,
                            visual_loss_lambda=1.0, visual_proxy_quantiles=cutpoints)


def test_disabled_visual_loss_needs_no_calibration():
    assert objective.validate_visual_objective(0.0, []) == ()


def test_bfloat16_inplace_preserves_fp32_gold_probabilities_and_empty_support():
    from vlm_dflash.dflash.decay_loss import DFlashDecayLoss

    torch.manual_seed(8)
    h = torch.randn(2, 6, 7, dtype=torch.bfloat16, requires_grad=True)
    head = torch.nn.Linear(7, 31).bfloat16().requires_grad_(False)
    target = torch.randint(0, 31, (6, 2)).T
    mask = torch.tensor([[1., 0., 0.4, 1., 0., 1.], [0., 1., 1., 0., 0., .7]])
    fn = DFlashDecayLoss(loss_gamma=3.0, normalize="mean")
    opts = dict(strength=torch.rand(2, 6), loss_fn=fn, block_size=4, counter=lambda **kw: None)
    ref, weight, ref_ids = objective.visual_block_ce(h, head, target, mask, **opts, chunk_size=0, backward="checkpoint")
    val, denom, pred = objective.visual_block_ce(h, head, target, mask, **opts, chunk_size=2, backward="inplace")
    torch.testing.assert_close(val, ref)
    torch.testing.assert_close(denom, weight)
    torch.testing.assert_close(pred, ref_ids)
    g = torch.autograd.grad(val, h)[0]
    g_ref = torch.autograd.grad(ref, h)[0]
    torch.testing.assert_close(g, g_ref, atol=5e-4, rtol=0.02)
    empty, total, missing = objective.visual_block_ce(h, head, target, mask*0, **opts, chunk_size=2, backward="inplace")
    assert empty.item() == total.item() == 0 and (missing == -1).all()
    assert torch.autograd.grad(empty, h)[0].count_nonzero() == 0
