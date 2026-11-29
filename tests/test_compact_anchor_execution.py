"""Full trainer regressions for ragged block ownership and multimodal coordinates."""

import pytest
import torch

from tests.test_trainer_smoke import _tiny_module


def run(layout, backend, *, context_indices=None, perturb=False):
    module = _tiny_module(seed=5)
    module.anchor_layout = layout
    module.attention_backend = backend
    embedded_rows = []
    module.embed_tokens.register_forward_pre_hook(lambda _, args: embedded_rows.append(args[0].numel()))
    draft = module.draft_model
    draft.spatial_rope_enabled = True
    draft.spatial_rope_mode = "replace"
    draft.spatial_rope_sections = (3, 3, 2)
    draft.spatial_rope_interleaved = True
    draft.spatial_rope_gates = None
    b, s = 3, 24
    rng = torch.Generator().manual_seed(9)
    ids = torch.randint(1, 230, (b, s), generator=rng)
    hidden = torch.randn(b, s, 128, generator=rng)
    image = torch.zeros(b, s, dtype=torch.bool)
    image[:, 2:7] = True
    positions = torch.arange(s).repeat(3, b, 1)
    positions[1, :, 2:7] = torch.arange(5) + 20
    positions[2, :, 2:7] = torch.arange(5).flip(0)
    if perturb:
        hidden[2] += 1000  # sample 2 contributes no anchor or loss
    mask = (torch.arange(s)[None, :] >= 7).expand(b, -1).float()
    anchors = torch.tensor([[7, 12, 14], [9, 0, 0], [0, 0, 0]])
    keep = torch.tensor([[1, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
    kw = {} if context_indices is None else {"context_indices": context_indices}
    out = module(
        ids, hidden, mask, image_mask=image, multimodal_position_ids=positions, anchor_table=(anchors, keep), **kw
    )
    out.loss.backward()
    module.last_workload["observed_embed_rows"] = sum(embedded_rows)
    return (
        out,
        {k: p.grad.clone() for k, p in draft.named_parameters() if p.grad is not None},
        module.last_workload,
    )


@pytest.mark.parametrize("backend", ["sdpa", "vela_attn"])
def test_ragged_backbone_matches_dense_losses_every_gradient_and_work(backend):
    ref, grads, ref_counts = run("padded", "sdpa")
    obj, actual, counts = run("compact", backend, perturb=True)
    for key in ("loss", "accuracy", "valid_tokens", "accept_len", "pos_count", "pos_correct"):
        torch.testing.assert_close(getattr(obj, key), getattr(ref, key), rtol=1e-5, atol=1e-5)
    assert set(actual) == set(grads)
    for name in grads:
        torch.testing.assert_close(actual[name], grads[name], rtol=2e-4, atol=8e-6, msg=name)
    assert counts["backbone_rows"] == 4 * 8
    assert ref_counts["backbone_rows"] == 9 * 8


def test_context_subsetting_keeps_original_position_and_tail_labels():
    full, _, _ = run("padded", "sdpa")
    # Right context rows after the last anchor never contribute to attention.
    idx = torch.arange(15)[None].expand(3, -1)
    compact, _, counts = run("compact", "vela_attn", context_indices=idx)
    torch.testing.assert_close(compact.loss, full.loss, rtol=2e-5, atol=2e-5)
    assert counts["effective_positions"] == int(full.valid_tokens)


def test_owner_backward_dispatch_is_explicit_and_resume_compatible():
    from vlm_dflash.config import validate_runtime_config
    from vlm_dflash.training_plan import training_plan_digest

    cfg = {"drafter": {"attention_backend": "vela_attn", "vela_backward": "kv_owner"}}
    validate_runtime_config(cfg)
    assert training_plan_digest(cfg, "dflash") != training_plan_digest(
        {"drafter": {"attention_backend": "vela_attn"}}, "dflash"
    )
    routed = {"drafter": {**cfg["drafter"], "visual_top_k": 16}}
    validate_runtime_config(routed)
    assert training_plan_digest(routed, "dflash") != training_plan_digest(cfg, "dflash")
    exact_tiled = {"drafter": {**cfg["drafter"], "vela_grouped_forward": True, "vela_forward_tile": "auto"}}
    validate_runtime_config(exact_tiled)
    assert training_plan_digest(exact_tiled, "dflash") != training_plan_digest(cfg, "dflash")
    with pytest.raises(ValueError, match="vela_backward"):
        validate_runtime_config({"drafter": {"attention_backend": "flex_attention", "vela_backward": "kv_owner"}})


def test_packed_documents_in_compact_batch_preserve_causal_boundaries():
    torch.manual_seed(31)
    ids = torch.randint(0, 200, (2, 32))
    hidden = torch.randn(2, 32, 128)
    lm = torch.zeros(2, 32)
    lm[0, :9] = 1
    lm[0, 16:25] = 1
    lm[1, 16:19] = 1
    lengths = torch.tensor([[16, 16], [16, 16]])
    pos = torch.arange(16).repeat(2, 2)
    remaining = 15 - pos
    outputs = []
    for layout in ("padded", "compact"):
        module = _tiny_module(seed=12)
        module.anchor_layout = layout
        torch.manual_seed(44)
        out = module(ids, hidden, lm, seq_lens=lengths, doc_remaining=remaining, position_ids=pos)
        out.loss.backward()
        outputs.append((out.loss, [p.grad.clone() for p in module.parameters() if p.grad is not None]))
    torch.testing.assert_close(outputs[0][0], outputs[1][0])
    for ref, actual in zip(outputs[0][1], outputs[1][1], strict=True):
        torch.testing.assert_close(ref, actual, rtol=2e-4, atol=1e-5)


def test_compact_default_head_projects_only_live_supervised_slots_once():
    _, _, counts = run("compact", "sdpa")
    assert counts["student_head_rows"] == counts["effective_positions"]
    assert counts["student_head_calls"] == 1


def test_direct_constructor_fails_closed_for_recipe_specific_losses():
    from vlm_dflash.dflash.trainer_core import DFlashTrainerModule
    from vlm_dflash.objectives import resolve_recipe

    m = _tiny_module()
    recipe = resolve_recipe({"algorithm": {"train_recipe": "upstream_two_stage"}}, "dflash")
    with pytest.raises(ValueError, match="controlled CE"):
        DFlashTrainerModule(
            m.draft_model,
            m.lm_head,
            m.embed_tokens,
            255,
            train_recipe=recipe,
            anchor_layout="compact",
            attention_backend="sdpa",
        )


def test_compaction_avoids_embedding_invalid_blocks():
    _, _, counts = run("compact", "sdpa")
    assert counts["observed_embed_rows"] == counts["backbone_rows"] == counts["kept_rows"]


def test_grouped_forward_option_binds_training_geometry():
    from vlm_dflash.config import validate_runtime_config
    from vlm_dflash.training_plan import training_plan_digest

    base = {"drafter": {"attention_backend": "vela_attn"}}
    grouped = {"drafter": {**base["drafter"], "vela_grouped_forward": True}}
    validate_runtime_config(grouped)
    assert training_plan_digest(base, "dflash") != training_plan_digest(grouped, "dflash")
    with pytest.raises(ValueError, match="vela_grouped_forward"):
        validate_runtime_config({"drafter": {"attention_backend": "sdpa", "vela_grouped_forward": True}})
