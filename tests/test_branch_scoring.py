"""Compare cached teacher branches to literal Qwen3-VL multimodal forwards."""

import pytest
import torch

from tests.test_single_pass_visual_probe import _tiny_model


def _two_image_trunk():
    ids = torch.tensor([[5, 61, 60, 60, 60, 60, 62, 7, 8, 61, 60, 60, 60, 60, 62, 9, 10, 11]])
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "mm_token_type_ids": ids.eq(60).long(),
        "image_grid_thw": torch.tensor([[1, 4, 4], [1, 4, 4]]),
        "pixel_values": torch.linspace(-0.8, 1.1, 32 * 96).reshape(32, 96),
    }


@torch.no_grad()
def _literal(model, trunk, anchor, tokens):
    ids = torch.cat((trunk["input_ids"][:, :anchor + 1], tokens[None, :-1]), dim=-1)
    image_count = ids.eq(60).sum().item() // 4
    args = dict(input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=ids.eq(60).long())
    if image_count:
        args.update(image_grid_thw=trunk["image_grid_thw"][:image_count],
                    pixel_values=trunk["pixel_values"][:16 * image_count])
    output = model(**args, output_hidden_states=True, use_cache=False, logits_to_keep=1)
    return output.hidden_states[-1][0, anchor:]


def test_literal_benchmark_releases_each_trunk_before_the_next_branch(monkeypatch):
    from types import SimpleNamespace
    import weakref

    from scripts import benchmark_branch_teacher as benchmark

    references = []

    def prefill(_model, inputs):
        assert not references or references[-1]() is None
        hidden = torch.zeros((*inputs["input_ids"].shape, 10))
        references.append(weakref.ref(hidden))
        return SimpleNamespace(hidden_states=(hidden,))

    monkeypatch.setattr(benchmark, "prefill_branch_teacher", prefill)
    result = benchmark._literal_branches(
        None, {"input_ids": torch.arange(7)[None]}, torch.tensor([4, 5]),
        torch.tensor([[11, 12], [13, 14]]), [False, False],
    )
    assert result.shape == (2, 2, 10) and len(references) == 2
    assert all(ref() is None for ref in references)


@pytest.mark.parametrize("backend", ("sdpa", "eager"))
def test_shared_trunk_matches_literal_multimodal_teacher_and_reuses_kv(backend):
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher, score_teacher_branches

    model, trunk = _tiny_model(), _two_image_trunk()
    model.set_attn_implementation(backend)
    anchors = torch.tensor([8, 8, 16, 8])
    proposals = torch.tensor([[12, 13, 14, 15], [12, 13, 21, 22], [12, 14, 15, 16], [12, 13, 14, 40]])
    expected = torch.stack([_literal(model, trunk, a.item(), p) for a, p in zip(anchors, proposals)])
    with torch.no_grad():
        expected_trunk = model(**trunk, output_hidden_states=True, use_cache=False, logits_to_keep=1).hidden_states
    positions, _ = model.model.get_rope_index(trunk["input_ids"], trunk["mm_token_type_ids"], trunk["image_grid_thw"])
    assert (positions[1] != positions[2]).any()
    model.model.rope_deltas = torch.tensor([[111]])
    calls, vision_calls, head_calls = [], [], []
    text = model.model.language_model
    handle = text.register_forward_pre_hook(
        lambda mod, args, kw: calls.append(kw["input_ids"] if kw.get("input_ids") is not None else kw["inputs_embeds"]),
        with_kwargs=True,
    )
    vision = model.model.visual.register_forward_pre_hook(lambda mod, args: vision_calls.append(1))
    head = model.lm_head.register_forward_pre_hook(lambda mod, args: head_calls.append(1))
    try:
        state = prefill_branch_teacher(model, trunk)
        assert len(calls) == len(vision_calls) == 1
        torch.testing.assert_close(state.position_ids, positions)
        assert len(state.hidden_states) == len(expected_trunk)
        for got, ref in zip(state.hidden_states, expected_trunk):
            torch.testing.assert_close(got, ref)
            assert not got.requires_grad
        snapshot = [(k.data_ptr(), v.data_ptr(), k.clone(), v.clone()) for k, v, _ in state.past_key_values]
        for mode in ("tree", "serial", "tree"):
            calls.clear()
            result = score_teacher_branches(model, state, anchors, proposals, mode=mode)
            torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-6)
            if mode == "tree":
                # Four distinct nodes at anchor 8 and three at 16.
                assert [t.shape[1] for t in calls] == [7]
            else:
                assert [t.shape[1] for t in calls] == [3] * 4
            assert not result.requires_grad and model.model.rope_deltas.item() == 111
            for (keys, values, _), (kptr, vptr, k, v) in zip(state.past_key_values, snapshot):
                assert keys.data_ptr() == kptr and values.data_ptr() == vptr
                torch.testing.assert_close(keys, k, rtol=0, atol=0)
                torch.testing.assert_close(values, v, rtol=0, atol=0)
        assert len(vision_calls) == 1 and head_calls == []
        calls.clear()
        slot_zero = score_teacher_branches(model, state, anchors, proposals[:, :1], mode="tree")
        torch.testing.assert_close(slot_zero[:, 0], state.hidden_states[-1][0, anchors])
        assert calls == []
    finally:
        handle.remove()
        vision.remove()
        head.remove()


def test_earlier_anchor_cannot_see_a_future_image_text_or_sibling():
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher, score_teacher_branches

    model, trunk = _tiny_model(), _two_image_trunk()
    anchors = torch.tensor([8, 16])
    proposals = torch.tensor([[11, 12, 13], [14, 15, 16]])
    first = score_teacher_branches(model, prefill_branch_teacher(model, trunk), anchors, proposals)
    changed = {name: value.clone() for name, value in trunk.items()}
    changed["pixel_values"][16:] *= -10
    changed["input_ids"][0, 15:] = torch.tensor([35, 19, 22])
    other = proposals.clone()
    other[1] = torch.tensor([23, 24, 25])
    second = score_teacher_branches(model, prefill_branch_teacher(model, changed), anchors, other)
    torch.testing.assert_close(first[0], second[0], rtol=2e-5, atol=2e-6)
    assert not torch.allclose(first[1], second[1])


@pytest.mark.parametrize("backend", ("sdpa", "eager"))
def test_tree_reuses_reserved_tail_without_changing_trunk(backend):
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher, score_teacher_branches

    model, trunk = _tiny_model(), _two_image_trunk()
    model.set_attn_implementation(backend)
    anchors = torch.tensor([8, 8, 13 + 2])
    paths = torch.tensor([[11, 14, 17], [11, 16, 17], [21, 22, 23]])
    plain = prefill_branch_teacher(model, trunk)
    reserved = prefill_branch_teacher(model, trunk, branch_tail_rows=6)
    expected = score_teacher_branches(model, plain, anchors, paths)
    for _ in range(2):
        torch.testing.assert_close(score_teacher_branches(model, reserved, anchors, paths), expected,
                                   rtol=2e-5, atol=2e-6)
    for actual, original in zip(reserved.past_key_values.layers, plain.past_key_values.layers, strict=True):
        assert actual.tail_writes == 2
        assert actual.keys.untyped_storage().nbytes() > actual.keys.numel() * actual.keys.element_size()
        torch.testing.assert_close(actual.keys, original.keys, rtol=0, atol=0)
        torch.testing.assert_close(actual.values, original.values, rtol=0, atol=0)


@torch.no_grad()
def test_prompt_route_and_compact_cache_preserve_native_rows(tmp_path):
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher, prefill_prompt_route
    from vlm_dflash.target.teacher_prefill_cache import ReferencePrefillCache

    model, trunk = _tiny_model(), _two_image_trunk()
    query = 15
    state = prefill_prompt_route(model, trunk, query, (0, 1), hidden_layer_ids=(0,))
    assert sorted(state.visual_ranking.tolist()) == [2, 3, 4, 5, 10, 11, 12, 13]
    changed = dict(trunk, input_ids=trunk["input_ids"].clone())
    changed["input_ids"][0, query + 1:] = torch.tensor([21, 22])
    second = prefill_prompt_route(model, changed, query, (0, 1), hidden_layer_ids=(0,))
    torch.testing.assert_close(state.visual_ranking, second.visual_ranking)
    route_only = prefill_prompt_route(model, trunk, query, (0, 1), hidden_layer_ids=())
    torch.testing.assert_close(route_only.visual_ranking, state.visual_ranking)
    assert all(tensor is None for tensor in route_only.hidden_states[:-1])
    prepared = {"full_ids": trunk["input_ids"][0], "meta": {"loss_mask": torch.arange(18) > query}}
    identity = {"source": "test"}
    cache = ReferencePrefillCache(tmp_path, identity, create=True)
    cache.save("reference", prepared, state, (1,), hidden_layer_ids=(0,))
    cache.commit(1.0)
    saved = ReferencePrefillCache(tmp_path, identity).get("reference")
    restored, _ = saved.restore(model, torch.device("cpu"))
    native = prefill_branch_teacher(model, trunk).past_key_values.layers[1]
    positions = (~state.text_mask).nonzero().flatten()
    keys, values = restored.native_visual_kv[1]
    torch.testing.assert_close(keys, native.keys.index_select(2, positions).transpose(1, 2))
    torch.testing.assert_close(values, native.values.index_select(2, positions).transpose(1, 2))
    torch.testing.assert_close(restored.hidden_states[1], state.hidden_states[1])
    assert restored.past_key_values is None and restored.hidden_states[-1] is None


@pytest.mark.parametrize("include_images", (False, True))
@torch.no_grad()
def test_native_video_branches_match_independent_prefixes(include_images):
    from tests.test_shared_visual_proposer import tiny_draft
    from tests.test_video_feature_capture import _video_row
    from vlm_dflash.dflash.on_policy import draft_anchor_states
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher, score_teacher_branches
    from vlm_dflash.target.sample_capture import extend_mm_token_type_ids

    model = _tiny_model()
    video = _video_row(2, answer=(8, 9, 10, 11, 12))
    trunk = dict(video["inputs"], input_ids=video["full_ids"].unsqueeze(0))
    trunk["mm_token_type_ids"] = extend_mm_token_type_ids(trunk["mm_token_type_ids"], trunk["input_ids"].size(1))
    if include_images:
        images = _two_image_trunk()
        for key in ("input_ids", "mm_token_type_ids"):
            trunk[key] = torch.cat((images[key], trunk[key]), dim=1)
        for key in ("pixel_values", "image_grid_thw"):
            trunk[key] = images[key]

    ids, types = trunk["input_ids"], trunk["mm_token_type_ids"]
    positions, _ = model.model.get_rope_index(
        ids, types, image_grid_thw=trunk.get("image_grid_thw"), video_grid_thw=trunk["video_grid_thw"]
    )
    anchors = torch.tensor([ids.size(1) - 5, ids.size(1) - 5, ids.size(1) - 3])
    proposals = torch.tensor([[13, 14, 15], [13, 14, 16], [17, 18, 19]])
    reference = []
    for anchor, branch in zip(anchors.tolist(), proposals, strict=True):
        literal = dict(trunk, input_ids=torch.cat((ids[:, :anchor + 1], branch[None, :-1]), dim=1),
                       mm_token_type_ids=extend_mm_token_type_ids(types[:, :anchor + 1], anchor + 3))
        result = model(**literal, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        reference.append(result.hidden_states[-1][0, anchor:])
    state = prefill_branch_teacher(model, {**trunk, "position_ids": positions})
    torch.testing.assert_close(state.position_ids, positions)
    assert torch.equal(state.text_mask, types[0].eq(0))
    for mode in ("serial", "tree"):
        scores = score_teacher_branches(model, state, anchors, proposals, mode=mode)
        torch.testing.assert_close(scores, torch.stack(reference), rtol=2e-5, atol=2e-6)
    draft = tiny_draft()
    with draft.register_forward_pre_hook(
        lambda _, args, kwargs: torch.testing.assert_close(kwargs["image_mask"], types.ne(0)),
        with_kwargs=True,
    ):
        packed = draft_anchor_states(draft, model, state, ids, anchors.unique(), horizon=3, backend="vela_attn")
    dense = draft_anchor_states(draft, model, state, ids, anchors.unique(), horizon=3, backend="sdpa")
    torch.testing.assert_close(packed, dense, rtol=3e-5, atol=3e-5)
    with pytest.raises(ValueError, match="text anchor"):
        score_teacher_branches(model, state, types[0].eq(2).nonzero().flatten()[:1], proposals[:1])
    missing_grid = {key: value for key, value in trunk.items() if key != "video_grid_thw"}
    with pytest.raises(ValueError, match="video"):
        prefill_branch_teacher(model, missing_grid)
    with pytest.raises(ValueError, match="mm_token_type_ids"):
        prefill_branch_teacher(model, {**trunk, "mm_token_type_ids": types.clamp(max=1)})


@torch.no_grad()
def test_selected_video_teacher_keeps_only_draft_taps_and_matches_branch_scores():
    from tests.test_video_feature_capture import _video_row
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher, score_teacher_branches

    model = _tiny_model()
    trunk = _video_row(2)["inputs"]
    full = prefill_branch_teacher(model, trunk)
    selected = prefill_branch_teacher(model, trunk, hidden_layer_ids=(1,))
    assert selected.hidden_states[0] is None and selected.hidden_states[1] is None
    torch.testing.assert_close(selected.hidden_states[2], full.hidden_states[2], rtol=0, atol=0)
    torch.testing.assert_close(selected.hidden_states[-1], full.hidden_states[-1], rtol=0, atol=0)
    torch.testing.assert_close(selected.position_ids, full.position_ids, rtol=0, atol=0)
    assert torch.equal(selected.text_mask, full.text_mask)
    for actual, expected in zip(selected.past_key_values.layers, full.past_key_values.layers, strict=True):
        assert torch.equal(actual.keys, expected.keys) and torch.equal(actual.values, expected.values)
    anchors = torch.tensor([trunk["input_ids"].size(1) - 1] * 2)
    paths = torch.tensor([[11, 12, 13], [11, 14, 15]])
    for mode in ("tree", "serial"):
        assert torch.equal(
            score_teacher_branches(model, selected, anchors, paths, mode=mode),
            score_teacher_branches(model, full, anchors, paths, mode=mode),
        )


@torch.no_grad()
def test_chunked_teacher_mlp_preserves_native_video_prefill_and_handles_tail():
    from tests.test_video_feature_capture import _video_row
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher

    model = _tiny_model()
    request = _video_row(2)["inputs"]
    reference = prefill_branch_teacher(model, request, hidden_layer_ids=(1,))
    mlp = model.model.language_model.layers[0].mlp
    lengths = []
    with mlp.gate_proj.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1))):
        actual = prefill_branch_teacher(model, request, hidden_layer_ids=(1,), mlp_chunk_rows=5)
        tokens = request["input_ids"].size(1)
        assert lengths == [5] * (tokens // 5) + [tokens % 5]
        prefill_branch_teacher(model, request, hidden_layer_ids=(1,))
        assert lengths[-1] == tokens
    for got, expected in zip(actual.hidden_states, reference.hidden_states, strict=True):
        if expected is not None:
            torch.testing.assert_close(got, expected, atol=2e-6, rtol=2e-5)
    for got, expected in zip(actual.past_key_values.layers, reference.past_key_values.layers, strict=True):
        torch.testing.assert_close(got.keys, expected.keys, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(got.values, expected.values, atol=2e-6, rtol=2e-5)


@torch.no_grad()
def test_full_vocabulary_proposals_match_native_cached_generation():
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher, score_teacher_branches

    model, trunk = _tiny_model(), _two_image_trunk()
    state = prefill_branch_teacher(model, trunk)
    # A sampled control-token ID is an ordinary generated embedding when no
    # new media is attached to the decode. It must stay in the proposal law.
    proposals = torch.tensor([[60, 63, 17, 60]])
    prefix = model(**trunk, use_cache=True, output_hidden_states=True, logits_to_keep=1)
    native = [prefix.hidden_states[-1][0, -1]]
    cache = prefix.past_key_values
    for token in proposals[0, :-1]:
        output = model(input_ids=token.view(1, 1), past_key_values=cache, use_cache=True,
                       output_hidden_states=True, logits_to_keep=1)
        native.append(output.hidden_states[-1][0, -1])
        cache = output.past_key_values
    for mode in ("tree", "serial"):
        actual = score_teacher_branches(model, state, torch.tensor([17]), proposals, mode=mode)
        torch.testing.assert_close(actual[0], torch.stack(native), rtol=2e-5, atol=2e-6)


def test_branch_input_contract_rejects_packing_hybrid_layers_and_visual_anchors():
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher, score_teacher_branches

    model, trunk = _tiny_model(), _two_image_trunk()
    invalid = trunk["attention_mask"].clone()
    invalid[0, 5] = 0
    with pytest.raises(ValueError, match="unpadded|padding"):
        prefill_branch_teacher(model, {**trunk, "attention_mask": invalid})
    with pytest.raises(ValueError, match="packed|unpadded"):
        prefill_branch_teacher(model, {**trunk, "attention_mask": invalid[:, None, None]})
    state = prefill_branch_teacher(model, trunk)
    with pytest.raises(ValueError, match="text"):
        score_teacher_branches(model, state, torch.tensor([3]), torch.tensor([[1, 2]]))
    with pytest.raises(ValueError, match="anchor"):
        score_teacher_branches(model, state, torch.tensor([19]), torch.tensor([[1, 2]]))
    model.config.text_config.layer_types = ["full_attention", "sliding_attention", "full_attention"]
    with pytest.raises(ValueError, match="full|hybrid|sliding"):
        prefill_branch_teacher(model, trunk)
