"""Shared frozen-teacher backward, including tails and DSpark confidence targets."""

import pytest
import torch

from tests.test_recipe_row_compaction import _batch, _tiny_module
from vlm_dflash import objectives as obj
from vlm_dflash.dflash.trainer_core import DFlashTrainerModule


def test_precompute_rejects_variable_prefix_with_teacher_recipe():
    base = _tiny_module(module_class=DFlashTrainerModule)
    with pytest.raises(ValueError, match="recipe_precompute_grad.*dflash"):
        DFlashTrainerModule(
            base.draft_model, base.lm_head, base.embed_tokens, base.mask_token_id,
            block_size=8, loss_type="variable_prefix", train_recipe=base.train_recipe,
            recipe_precompute_grad=True,
        )


def test_positional_teacher_projection_dedup_keeps_its_meaning():
    base = _tiny_module(module_class=DFlashTrainerModule)
    # Existing callers pass row compaction, TV/KL compilation and deduplication in this order.
    module = DFlashTrainerModule(
        base.draft_model, base.lm_head, base.embed_tokens, base.mask_token_id,
        8, "sdpa", 16, 7.0, "dflash", 0.9, False, base.train_recipe,
        None, False, True,
    )
    assert module.teacher_projection_dedup
    assert not module.recipe_precompute_grad


@pytest.mark.parametrize("method,stage", [("dfly", 0), ("dflash", 1), ("dspark", 0)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_precompute_matches_checkpoint_without_replaying_teacher(monkeypatch, method, stage, dtype):
    monkeypatch.setattr(obj, "LK_CHUNK_ROWS", 7)
    monkeypatch.setattr(obj, "E2E_CHUNK_BLOCKS", 3)
    recipe = "upstream_dspark" if method == "dspark" else "upstream_two_stage"
    objective = obj.resolve_recipe({"algorithm": {"train_recipe": recipe}}, method).stages[stage]
    torch.manual_seed(42)
    shape = (2, 5, 4)
    student = torch.randn(2, 5, 5, 19, dtype=dtype, requires_grad=True)
    logits = student[:, :, 1:]  # the clean anchor is absent from scoring
    teacher = torch.randn_like(logits).reshape(-1, 19)
    teacher[:4] = logits[0, 0].detach()  # ties in the TV term
    mask = torch.ones(shape)
    mask[0, 2] = 0
    mask[1, 4, 2:] = 0
    targets = torch.randint(19, shape)
    confidence = torch.randn(shape, dtype=dtype, requires_grad=True)
    inputs = (student, confidence) if method == "dspark" else (student,)

    def run(precompute):
        calls = []

        def project(start, stop):
            calls.append((start, stop))
            return teacher[start:stop]

        loss, metrics = obj.recipe_loss(
            objective, student_logits=logits, teacher_logits=None, teacher_chunk_fn=project,
            target_ids=targets, block_mask=mask, loss_decay_gamma=7.0,
            confidence_logits=confidence, precompute=precompute,
        )
        forward_calls = len(calls)
        grads = [torch.autograd.grad(loss / k, inputs, retain_graph=True) for k in (1, 3, 8, -2.7)]
        if precompute:
            assert len(calls) == forward_calls > 1
        else:
            assert len(calls) > forward_calls
        return loss.detach(), metrics, grads

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


def test_chunked_nll_nonuniform_tail():
    logits = torch.randn(2, 4, 9, requires_grad=True)
    target = torch.randint(9, (2, 4))
    reference = obj.per_slot_nll(logits, target)
    chunked = obj.per_slot_nll(logits, target, chunk_rows=3)
    torch.testing.assert_close(chunked, reference)
    torch.testing.assert_close(torch.autograd.grad(chunked.sum(), logits), torch.autograd.grad(reference.sum(), logits))


def test_precompute_preserves_teacher_weight_and_second_derivatives():
    torch.manual_seed(7)
    student = torch.randn(4, 7, requires_grad=True)
    teacher = torch.randn_like(student, requires_grad=True)
    weights = torch.rand(4, requires_grad=True)
    inputs = student, teacher, weights

    def derivatives(enabled):
        loss = obj.lk_term(student, teacher, weights, loss_type="kl", eta=1.0, precompute=enabled)
        first = torch.autograd.grad(loss / 3, inputs, create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in first), inputs)
        return first, second

    torch.testing.assert_close(derivatives(True), derivatives(False), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA compact vocabulary state")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_block_terms_share_one_backward_with_arbitrary_scale(monkeypatch, dtype):
    torch.manual_seed(71)
    monkeypatch.setattr(obj, "E2E_CHUNK_BLOCKS", 3)
    stage = obj.resolve_recipe({"algorithm": {"train_recipe": "upstream_two_stage"}}, "dflash").stages[1]
    shape = (1, 7, 4)
    student = torch.randn(*shape, 257, device="cuda", dtype=dtype, requires_grad=True)
    teacher = torch.randn_like(student)
    teacher[:, 0] = student[:, 0].detach()
    teacher.requires_grad_()
    mask = torch.ones(shape, device="cuda")
    mask[:, 1] = 0
    targets = torch.randint(257, shape, device="cuda")
    targets[:, 1] = -100

    def run(precompute):
        loss, metrics = obj.recipe_loss(
            stage, student_logits=student, teacher_logits=teacher, target_ids=targets,
            block_mask=mask, loss_decay_gamma=7.0, precompute=precompute,
        )
        inputs = student, teacher
        grads = [torch.autograd.grad(loss / k, inputs, retain_graph=True) for k in (1, 3, -2.7)]
        first = torch.autograd.grad(loss, inputs, create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in first), inputs)
        return loss, metrics, grads, first, second

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)


@pytest.mark.parametrize("hooked", [False, True])
@pytest.mark.parametrize("compact", [False, True])
def test_student_projection_respects_the_head_layout(hooked, compact):
    module = _tiny_module(recipe_row_compaction=compact)
    ids, mask, hidden, teacher = _batch()
    if hooked:
        # A hook can make the output depend on the other rows in this call.
        module.lm_head.register_forward_hook(lambda _, args, y: y - y.mean(dim=-2, keepdim=True))

    def run(enabled):
        torch.manual_seed(75)
        module.recipe_precompute_grad = enabled
        out = module(input_ids=ids, loss_mask=mask, hidden_states=hidden, teacher_hidden=teacher)
        grads = torch.autograd.grad(out.loss / 3, tuple(module.draft_model.parameters()))
        return (out.loss, out.pos_correct, grads), module.last_workload["student_head_rows"]

    reference, original_rows = run(False)
    candidate, rows = run(True)
    torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
    assert rows == (original_rows if hooked else original_rows // 8 * 7)
