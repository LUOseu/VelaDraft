"""P-EAGLE prefix alignment, masked distillation and a tiny visual overfit."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers import LlamaConfig

from scripts.diag_peagle_slots import _measure, select_anchors
from vlm_dflash.dflash.trainer_core import NoValidAnchorsError
from vlm_dflash.peagle.model import PEagleDraftModel
from vlm_dflash.peagle.trainer import PEagleTrainerModule


def _trainer(num_anchors=8, layers=1):
    torch.manual_seed(17)
    config = LlamaConfig(
        vocab_size=32, hidden_size=32, intermediate_size=128, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=4, rms_norm_eps=1e-6,
        block_size=5, mask_token_id=31, target_layer_ids=[1, 17, 33],
    )
    embed = nn.Embedding.from_pretrained(2 * torch.eye(32))
    head = nn.Linear(32, 32, bias=False)
    head.weight = embed.weight
    return PEagleTrainerModule(PEagleDraftModel(config), embed, head, num_anchors=num_anchors)


def test_diagnostic_anchors_avoid_prompt_images_gaps_and_short_tails():
    record = {"loss_mask": torch.ones(18), "image_span": [6, 7]}
    record["loss_mask"][12] = 0
    assert select_anchors(record, 4) == [1, 7, 12, 13]
    assert select_anchors({**record, "loss_mask": torch.ones(3)}, 4) == []
    record["image_span"] = [-1, -1]
    record["loss_mask"][:] = 1
    assert select_anchors(record, 4) == [1, 5, 9, 13]


@torch.inference_mode()
def test_diagnostic_uses_the_same_teacher_positions_and_kl_as_training():
    module = _trainer().eval()
    row = dict(input_ids=torch.arange(12), hidden=torch.randn(12, 96), final_hidden=torch.randn(12, 32))
    anchors = torch.tensor([[3, 5, 7]])
    metrics = module(
        row["input_ids"][None], row["hidden"][None], torch.ones(1, 12),
        teacher_hidden=row["final_hidden"][None], anchor_table=(anchors, anchors.bool()),
    )
    result = _measure(module, {0: row}, [("sample", anchors[0].tolist())], 4, "cpu")
    assert result["mean_kl"] == pytest.approx(metrics.loss.item())
    assert [slot["correct"] for slot in result["slots"]] == metrics.pos_correct.tolist()
    # A teacher that produces non-finite logits must not yield a plausible report.
    row["final_hidden"][3, 0] = torch.nan
    with pytest.raises(ValueError, match="Non-finite KL"):
        _measure(module, {0: row}, [("sample", anchors[0].tolist())], 4, "cpu")


def test_partial_blocks_stop_at_gap_image_or_end():
    module = _trainer()
    module.configure_feature_layout([0, 1, 17, 33], 32)
    ids = torch.arange(10).repeat(2, 1)
    hidden = torch.randn(2, 10, 4 * 32)
    teacher = torch.randn(2, 10, 32, requires_grad=True)
    # Row 0 supervises tokens 3,4 then 6 and 8,9. Only the first two belong
    # to the block starting at 2. Row 1 marks token 5 as an image instead.
    mask = torch.tensor([[0, 0, 0, 1, 1, 0, 1, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1, 0, 0]])
    image = torch.zeros_like(mask)
    image[1, 5] = 1
    anchors = torch.tensor([[2, 8], [3, 0]])
    keep = torch.tensor([[True, True], [True, False]])
    metrics = module(ids, hidden, mask, image_mask=image, teacher_hidden=teacher, anchor_table=(anchors, keep))
    assert metrics.pos_count.tolist() == [3, 1, 0, 0]
    assert metrics.valid_blocks == 3
    assert metrics.valid_tokens == metrics.loss_weight == 4
    # Compute every valid prefix independently, without using the trainer's gathers.
    student, target = [], []
    for row, anchor, slots in [(0, 2, 2), (0, 8, 1), (1, 3, 1)]:
        embeddings = module.embed_tokens(ids[row:row + 1, 1:anchor + 1])
        hidden_prefix = hidden[row:row + 1, :anchor, 32:]
        student.append(module.lm_head(module.draft_model(embeddings, hidden_prefix, slots))[0])
        target.append(module.lm_head(teacher[row, anchor:anchor + slots]))
    expected = F.kl_div(torch.cat(student).log_softmax(-1), torch.cat(target).softmax(-1), reduction="batchmean")
    torch.testing.assert_close(metrics.loss, expected)
    metrics.loss.backward()
    assert teacher.grad is None and module.lm_head.weight.grad is None
    assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())


def test_multi_anchor_sampling_skips_padding_and_counts_short_tails():
    module = _trainer(num_anchors=8, layers=2)
    ids = torch.arange(16).repeat(3, 1)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[0, 4:] = True
    mask[1, 8:10] = True
    mask[2, :2] = True  # insufficient shifted prefix
    anchors, keep = module._sample_anchors(mask)
    assert keep.sum(1).tolist() == [8, 2, 0]
    assert len(anchors[0].unique()) == 8
    assert (anchors[0] >= 3).all() and (anchors[0] <= 14).all()
    assert sorted(anchors[1, keep[1]].tolist()) == [7, 8]
    metrics = module(
        ids, torch.randn(3, 16, 96), mask, teacher_hidden=torch.randn(3, 16, 32),
        anchor_table=(anchors, keep),
    )
    assert metrics.valid_blocks == metrics.pos_count[0] == 10
    assert metrics.valid_tokens == sum(min(15 - int(a), 4) for a in anchors[0]) + 3
    assert metrics.extra_metrics["slot3_count"] == metrics.pos_count[3]
    metrics.loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters())


def test_future_context_does_not_affect_loss():
    module = _trainer()
    ids, hidden = torch.arange(10).view(1, -1), torch.randn(1, 10, 96)
    teacher, mask = torch.randn(1, 10, 32), ids > 4
    anchors = torch.tensor([[4]])
    kwargs = dict(anchor_table=(anchors, anchors.bool()), teacher_hidden=teacher)
    original = module(ids, hidden, mask, **kwargs)
    ids[:, 5:] = 24
    hidden[:, 4:] = float("nan")
    changed = module(ids, hidden, mask, **kwargs)
    torch.testing.assert_close(original.loss, changed.loss, rtol=0, atol=0)
    with pytest.raises(ValueError, match="store_final_hidden"):
        module(ids, hidden, mask)
    with pytest.raises(NoValidAnchorsError):
        module(ids, hidden, torch.zeros_like(mask), teacher_hidden=teacher)


def test_shared_loop_and_visual_diagnostic(tmp_path):
    from vlm_dflash.dflash.train import run_training_loop
    from vlm_dflash.dflash.visual_check import check_drafter_visual_dependence

    module = _trainer()
    row = dict(
        input_ids=torch.arange(14), loss_mask=torch.arange(14) > 6, position3=torch.arange(14).repeat(3, 1),
        hidden=torch.randn(14, 96), final_hidden=torch.randn(14, 32),
    )
    cfg = {"train": {"draft_dtype": "float32", "micro_batch_size": 1}}
    contract = {"tokens": {"image_token_id": 3}}
    result = run_training_loop(
        module, [row], cfg, contract, torch.device("cpu"), total_steps=2, seed=17, shuffle=False,
    )
    assert result["summary"]["steps"] == 2
    assert result["summary"]["attention"]["requested_backend"] == "sdpa"
    assert result["gradient_coverage"]["fraction_with_grad"] == 1.0
    assert result["history"][-1]["slot3_count"] == 4
    swapped = row["hidden"].clone()
    swapped[3] *= -1
    pair = tmp_path / "pair.pt"
    torch.save({**row, "hidden_a": row["hidden"], "hidden_b": swapped, "image_span": [3, 3]}, pair)
    visual = check_drafter_visual_dependence(cfg, contract, tmp_path, "cpu", module, pair_path=pair)
    assert visual["passed"]


@pytest.mark.parametrize("layers", [1, 2])
def test_overfit_four_slots_with_identical_tokens_and_different_visual_features(layers):
    module = _trainer(num_anchors=1, layers=layers)
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.003)
    # Two rows have identical known tokens and differ only in the three visual states.
    prefix = torch.tensor([[1, 2, 3, 3, 3, 4, 5]]).repeat(2, 1)
    labels = torch.arange(7, 15).reshape(2, 4)
    ids = torch.cat((prefix, labels), dim=1)
    hidden = torch.randn(1, 11, 96).repeat(2, 1, 1)
    hidden[1, 2:5] = torch.randn(3, 96)
    teacher = torch.zeros(2, 11, 32)
    teacher[:, 6:10] = 5 * F.one_hot(labels, 32)
    mask = torch.arange(11).expand_as(ids) > 6
    anchors = torch.full((2, 1), 6)
    frozen = module.embed_tokens.weight.clone()

    def evaluate():
        return module(ids, hidden, mask, teacher_hidden=teacher, anchor_table=(anchors, anchors.bool()))

    initial = evaluate().loss.detach()
    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        evaluate().loss.backward()
        optimizer.step()
    final = evaluate()
    assert final.loss < initial * 0.01
    assert final.pos_correct.tolist() == [2, 2, 2, 2]
    assert final.accept_len == 5
    assert torch.equal(module.embed_tokens.weight, frozen)
    logits = module.draft_logits(ids, hidden, anchors)
    assert torch.equal(logits[:, 0].argmax(-1), labels)
    rebuilt = _trainer(layers=layers)
    rebuilt.draft_model.load_state_dict(module.draft_model.state_dict(), strict=True)
    assert torch.equal(rebuilt.draft_logits(ids, hidden, anchors), logits)
