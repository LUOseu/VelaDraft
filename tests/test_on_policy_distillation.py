from types import SimpleNamespace

import pytest
import torch


def test_prefix_overlap_product_has_correct_loss_and_early_gradient():
    from vlm_dflash.dflash.on_policy import prefix_overlap_loss

    alpha = torch.tensor([[[0.5, 0.8], [1.0, 0.25]]], dtype=torch.float64, requires_grad=True)
    loss, accepted = prefix_overlap_loss(alpha)
    torch.testing.assert_close(loss, torch.tensor(0.4625, dtype=alpha.dtype))
    torch.testing.assert_close(accepted, torch.tensor(1.075, dtype=alpha.dtype))
    loss.backward()
    expected = torch.tensor([[[-1.8, -0.5], [-1.25, -1.0]]], dtype=alpha.dtype) / 4
    torch.testing.assert_close(alpha.grad, expected)


def test_bounded_branch_head_matches_dense_loss_and_gradient():
    from vlm_dflash.dflash.on_policy import branch_tv_objective, prefix_overlap_loss

    g = torch.Generator().manual_seed(72)
    head = torch.nn.Linear(8, 11, bias=True).double().requires_grad_(False)
    student = torch.randn(3, 4, 8, generator=g, dtype=torch.float64).requires_grad_()
    teacher = torch.randn(3, 2, 4, 8, generator=g, dtype=torch.float64).requires_grad_()
    t = 0.8
    dense = torch.minimum((head(student) / t).softmax(-1)[:, None], (head(teacher.detach()) / t).softmax(-1)).sum(
        -1
    )
    ref, ref_accepted = prefix_overlap_loss(dense)
    out, accepted = branch_tv_objective(head, student, teacher, temperature=t, chunk_rows=5)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(accepted, ref_accepted)
    torch.testing.assert_close(torch.autograd.grad(out, student)[0], torch.autograd.grad(ref, student)[0])
    assert teacher.grad is None
    assert all(p.grad is None for p in head.parameters())


def test_fresh_policy_sampling_is_reproducible_independent_for_each_anchor():
    from vlm_dflash.dflash.on_policy import sample_proposals

    student = torch.arange(48.0).reshape(2, 3, 8) / 50
    head = torch.nn.Linear(8, 17, bias=False).requires_grad_(False)
    kw = dict(temperature=1.0, branches=4, chunk_rows=6)
    a = sample_proposals(head, student, generator=torch.Generator().manual_seed(81), **kw)
    b = sample_proposals(head, student, generator=torch.Generator().manual_seed(81), **kw)
    c = sample_proposals(head, student, generator=torch.Generator().manual_seed(82), **kw)
    assert a.shape == (2, 4, 3) and (a >= 0).all() and (a < 17).all()
    assert torch.equal(a, b) and not torch.equal(a, c)


@pytest.mark.parametrize("backend,contiguous_context", [("sdpa", False), ("vela_attn", False), ("vela_attn", True)])
def test_drafter_blocks_match_gaussian_reference_and_do_not_see_future(backend, contiguous_context):
    from vlm_dflash.dflash.on_policy import draft_anchor_states
    from tests.test_trainer_smoke import _tiny_module

    module = _tiny_module(seed=823)
    draft = module.draft_model
    # Reuse the actual drafter mask, model and positional embedding APIs.
    ids = torch.randint(1, 120, (1, 24))
    hidden_states = tuple(torch.randn(1, 24, 64) for _ in range(3))
    state = SimpleNamespace(
        hidden_states=hidden_states, position_ids=torch.arange(24)[None, None].expand(3, 1, -1)
    )
    target = SimpleNamespace(
        config=SimpleNamespace(image_token_id=253), get_input_embeddings=lambda: module.embed_tokens
    )
    anchors = torch.tensor([6, 13])
    options = {"contiguous_context": True} if contiguous_context else {}
    masks = []
    capture = draft.register_forward_pre_hook(lambda _, args, kwargs: masks.append(kwargs["attention_mask"]),
                                               with_kwargs=True)
    selected = draft_anchor_states(draft, target, state, ids, anchors, horizon=3, backend=backend, **options)
    capture.remove()
    if backend == "vela_attn":
        assert (masks[0].context_run_ends is not None) == contiguous_context
    reference = []
    for anchor in anchors:
        noise = ids.new_full((1, 8), draft.mask_token_id)
        noise[0, 0] = ids[0, anchor]
        context = torch.cat(tuple(x[:, :anchor] for x in hidden_states[1:3]), -1)
        linear = torch.arange(int(anchor) + 8)[None]
        draft.config._attn_implementation = "sdpa"
        reference.append(
            draft(position_ids=linear, noise_embedding=module.embed_tokens(noise), target_hidden=context)[0, 1:4]
        )
    torch.testing.assert_close(selected, torch.stack(reference), rtol=1e-5, atol=1e-5)
    with torch.no_grad():
        for layer in hidden_states:
            layer[:, 7:, :] += 100
    later = draft_anchor_states(draft, target, state, ids, anchors, horizon=3, backend=backend, **options)
    torch.testing.assert_close(later[0], selected[0])
    assert not torch.allclose(later[1], selected[1])


def test_reference_probability_path_keeps_token_ratio_and_overlap_distinct():
    from vlm_dflash.dflash.on_policy import reference_distribution_stats

    student = torch.tensor([[[2.0, -2.0]], [[0.2, -0.2]]], dtype=torch.float64, requires_grad=True)
    teacher = torch.tensor([[[-1.0, 1.0]], [[2.0, -2.0]]], dtype=torch.float64)
    tokens = torch.tensor([[0], [1]])
    ratio, overlap = reference_distribution_stats(torch.nn.Identity(), student, teacher, tokens, 1, 1.0)
    target = teacher.softmax(-1)
    proposal = student.softmax(-1)
    torch.testing.assert_close(ratio[:, 0], torch.tensor([1.0, 1.0], dtype=teacher.dtype))
    torch.testing.assert_close(overlap, torch.minimum(target, proposal).sum(-1))
    assert torch.autograd.grad(overlap.sum(), student)[0].abs().sum() > 0


def test_opd_cli_dispatch_and_fixed_reference_span_selection():
    from vlm_dflash.cli import build_parser
    from vlm_dflash.dflash.train_opd import eligible_anchors, next_training_row

    parser = build_parser()
    args = parser.parse_args(
        [
            "train-opd",
            "--config",
            "config.json",
            "--dataset-run",
            "source",
            "--checkpoint",
            "draft.pt",
            "--run-dir",
            "out",
            "--steps",
            "2",
        ]
    )
    assert args.teacher_mode == "tree"
    assert args.objective == "on_policy_tv"
    mask = torch.tensor([0, 1, 1, 1, 1, 0, 1, 1, 0, 1], dtype=torch.bool)
    assert eligible_anchors(mask, 2).tolist() == [1, 2]
    assert sorted(next_training_row(cursor, 4, 42) for cursor in range(4)) == list(range(4))
    assert next_training_row(7, 4, 42) == next_training_row(7, 4, 42)


def test_fixed_horizon_edr_skips_reference_with_no_trainable_transition():
    from vlm_dflash.dflash.train_opd import _select_anchors

    two_tokens = {"meta": {"loss_mask": torch.tensor([False, True, True])}}
    assert _select_anchors(two_tokens, "edr", 7).numel() == 0
    three_tokens = {"meta": {"loss_mask": torch.tensor([False, True, True, True])}}
    assert _select_anchors(three_tokens, "edr", 7).tolist() == [1, 2]


def test_skips_short_rows_even_when_window_crosses_shuffle_boundary():
    from vlm_dflash.dflash.train_opd import next_supervised_example

    masks = [
        torch.tensor([False, True, True, True]),
        torch.tensor([False, True, False, True]),
        torch.tensor([False, False, False, True]),
    ]
    rows = [{"id": i, "meta": {"loss_mask": mask}} for i, mask in enumerate(masks)]
    # For seed 42 the shuffled order starts [0, 2, 1] [1, 0, 2].
    # From cursor 1, a window of dataset length can miss row zero.
    cursor, row, prepared, anchors = next_supervised_example(rows, 1, 42, lambda r: r, "on_policy_tv", 2)
    assert cursor == 5 and row is rows[0] and prepared is row
    assert anchors.tolist() == [1]


def test_opd_saves_have_one_writer_per_directory(tmp_path):
    from vlm_dflash.dflash.train_opd import exclusive_run_directory

    with exclusive_run_directory(tmp_path):
        with pytest.raises(RuntimeError, match="already in use"):
            with exclusive_run_directory(tmp_path):
                pytest.fail("a second checkpoint writer was admitted")
    with exclusive_run_directory(tmp_path):
        pass


def test_cli_help_does_not_load_opd_model_code():
    import subprocess
    import sys

    command = (
        "import sys; from vlm_dflash.cli import build_parser; build_parser(); "
        "assert 'vlm_dflash.dflash.train_opd' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", command], check=True)


def test_opd_resolves_explicit_controlled_ce_and_disabled_regroup():
    from vlm_dflash.dflash.train_opd import validate_opd_config

    cfg = {
        "algorithm": {"name": "dflash", "train_recipe": {"name": "controlled_ce"}},
        "drafter": {"attention_backend": "sdpa"},
        "train": {"regroup": {"mode": "off"}},
    }
    assert validate_opd_config(cfg) == "sdpa"
    cfg["train"]["regroup"]["mode"] = "lpt"
    with pytest.raises(ValueError, match="anchor weights"):
        validate_opd_config(cfg)


def test_branch_teacher_parity_uses_the_same_greedy_tie_rule_for_both_arms(monkeypatch):
    from scripts.benchmark_branch_teacher import _parity

    native_topk = torch.Tensor.topk

    def unordered_ties(tensor, *args, **kwargs):
        result = native_topk(tensor, *args, **kwargs)
        # topk does not promise a stable index order for tied logits.
        return SimpleNamespace(values=result.values, indices=result.indices.flip(-1))

    monkeypatch.setattr(torch.Tensor, "topk", unordered_ties)
    logits = torch.tensor([[[4.0] * 8, [5.0] * 8]], dtype=torch.float32)
    info = _parity(torch.nn.Identity(), logits, logits)
    assert info["head_argmax_equal"] == info["head_slots"] == 2
    assert info["reference_margins_at_mismatch"] == []
