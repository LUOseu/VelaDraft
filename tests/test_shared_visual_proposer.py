"""One HF DFlash round using the verifier's native post-MRoPE image KV."""
import pytest
import torch

from tests.test_branch_scoring import _tiny_model, _two_image_trunk
from vlm_dflash.target.branch_scoring import prefill_branch_teacher


def tiny_draft():
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
    torch.manual_seed(431)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=1, head_dim=8, max_position_embeddings=256,
                      rope_parameters={"rope_type": "default", "rope_theta": 10000.0}, block_size=4, num_target_layers=3,
                      dflash_config={"mask_token_id": 59, "target_layer_ids": [0, 1], "spatial_rope_enabled": True,
                                     "spatial_rope_mode": "replace", "spatial_rope_sections": [2, 1, 1],
                                     "spatial_rope_interleaved": True})
    cfg._attn_implementation = "sdpa"
    return Qwen3DFlashDraftModel(cfg).eval()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("branch_tail_rows", [0, 6])
def test_hf_round_borrows_native_kv_without_projecting_visual_hidden(monkeypatch, device, branch_tail_rows):
    from vlm_dflash.serving import shared_visual_proposer as impl
    target, draft = _tiny_model().to(device), tiny_draft().to(device)
    req = _two_image_trunk()
    state = prefill_branch_teacher(target, req, branch_tail_rows=branch_tail_rows)
    assert (state.position_ids[1] != state.position_ids[2]).any()
    ids, mapping = req["input_ids"].to(device), (2, 0)
    calls, projection_lengths, positions, mm_positions = [], [], [], []
    native = impl._resolved_visual_kv_attention
    def traced(q, kp, vp, slots, lk, lv, **kwargs):
        calls.append((kp.data_ptr(), vp.data_ptr(), slots.cpu().tolist(), lk.size(2), lv.size(2)))
        return native(q, kp, vp, slots, lk, lv, **kwargs)
    monkeypatch.setattr(impl, "_resolved_visual_kv_attention", traced)
    handle = draft.fc.register_forward_pre_hook(lambda m, args: projection_lengths.append(args[0].size(1)))
    def capture(m, args, kw):
        positions.append(kw["position_ids"].clone())
        mm_positions.append(kw["multimodal_position_ids"].clone())
    hp = draft.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        actual = impl.draft_with_borrowed_visual_kv(draft, target, state, ids, 8, mapping)
    finally:
        handle.remove()
        hp.remove()
    ref = impl.draft_with_borrowed_visual_kv(draft, target, state, ids, 8, mapping, materialize_reference=True)
    assert actual.shape == (1, draft.block_size, 32) and not actual.requires_grad
    torch.testing.assert_close(actual, ref, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(target.lm_head(actual), target.lm_head(ref), atol=3e-5, rtol=3e-5)
    assert projection_lengths == [4]
    assert positions[0].tolist() == [[0, 1, 6, 7, 8, 9, 10, 11]]
    torch.testing.assert_close(mm_positions[0][..., :4], state.position_ids[..., [0, 1, 6, 7]])
    torch.testing.assert_close(mm_positions[0][..., 4:], state.position_ids[..., 8:9] + torch.arange(4, device=device))
    for (kptr, vptr, slots, nk, nv), source in zip(calls, mapping, strict=True):
        layer = state.past_key_values.layers[source]
        assert (kptr, vptr) == (layer.keys.data_ptr(), layer.values.data_ptr())
        assert slots == [[2, 3, 4, 5]] and nk == nv == 4 + draft.block_size


def test_hf_round_future_image_and_text_are_invisible_but_live_selected_values_matter():
    from vlm_dflash.serving.shared_visual_proposer import draft_with_borrowed_visual_kv as propose
    target, draft, req = _tiny_model(), tiny_draft(), _two_image_trunk()
    state = prefill_branch_teacher(target, req)
    mapping, ids, slots = (0, 2), req["input_ids"], torch.tensor([4, -1, 2])
    initial = propose(draft, target, state, ids, 8, mapping, visual_slots=slots)
    changed = {k: v.clone() for k, v in req.items()}
    changed["pixel_values"][16:] *= -11
    changed["input_ids"][0, 15:] = torch.tensor([13, 14, 15])
    future = propose(draft, target, prefill_branch_teacher(target, changed), changed["input_ids"], 8, mapping, visual_slots=slots)
    torch.testing.assert_close(initial, future)
    state.past_key_values.layers[2].values[:, :, 4].add_(4.)
    reread = propose(draft, target, state, ids, 8, mapping, visual_slots=slots)
    assert not torch.allclose(initial, reread)
    torch.testing.assert_close(reread, propose(draft, target, state, ids, 8, mapping, visual_slots=slots,
                                               materialize_reference=True), atol=3e-5, rtol=3e-5)


def test_hf_round_rejects_foreign_owner_anchor_and_physical_slots():
    from vlm_dflash.serving.shared_visual_proposer import draft_with_borrowed_visual_kv as propose
    target, draft, req = _tiny_model(), tiny_draft(), _two_image_trunk()
    state, ids = prefill_branch_teacher(target, req), req["input_ids"]
    with pytest.raises(ValueError, match="owner|original verifier"):
        propose(draft, _tiny_model(), state, ids, 8, (0, 1))
    wrong_ids = ids.clone()
    wrong_ids[0, 8] = 15
    with pytest.raises(ValueError, match="anchor"):
        propose(draft, target, state, wrong_ids, 8, (0, 1))
    wrong_prefix = ids.clone()
    wrong_prefix[0, 1] = 15
    with pytest.raises(ValueError, match="prefix token IDs"):
        propose(draft, target, state, wrong_prefix, 8, (0, 1))
    for bad in ([10], [0], [2, 2], [100], [-2]):
        with pytest.raises(ValueError, match="visual slot"):
            propose(draft, target, state, ids, 8, (0, 1), visual_slots=torch.tensor(bad))
    with pytest.raises(ValueError, match="layer"):
        propose(draft, target, state, ids, 8, (0, 3))
    with pytest.raises(ValueError, match="anchor"):
        propose(draft, target, state, ids, 4, (0, 1))


def test_real_round_measurement_compares_hidden_logits_and_proposals():
    from vlm_dflash.serving.shared_visual_proposer import _measure_round
    target, draft, req = _tiny_model(), tiny_draft(), _two_image_trunk()
    state = prefill_branch_teacher(target, req)
    record = _measure_round(draft, target, state, req["input_ids"], 8, (2, 0), None, warmup=1, repeats=2)
    assert record["parity"]["passed"] and record["parity"]["compared_proposal_slots"] == 3
    assert record["target_cache_pointers_preserved"]
    assert record["selected_visual_rows"] == 4 and record["projected_text_rows"] == 4
    for pair in record["pairs"]:
        assert pair["borrowed"]["wall_ms"] > 0 and pair["gathered_sdpa"]["wall_ms"] > 0


def test_text_only_round_matches_standard_draft_without_borrowed_image_slots():
    from vlm_dflash.serving.shared_visual_proposer import draft_with_borrowed_visual_kv as propose
    target, draft = _tiny_model(), tiny_draft()
    ids = torch.tensor([[5, 7, 8, 9, 10]])
    state = prefill_branch_teacher(target, {"input_ids": ids, "attention_mask": torch.ones_like(ids)})
    anchor = 3
    with torch.inference_mode():
        noise = torch.tensor([[9, 59, 59, 59]])
        text = torch.cat([state.hidden_states[i + 1][:, :anchor] for i in draft.target_layer_ids], -1)
        pos = torch.arange(anchor + draft.block_size)[None]
        regular = draft(noise_embedding=target.get_input_embeddings()(noise), target_hidden=text, position_ids=pos,
                        multimodal_position_ids=pos[None].expand(3, -1, -1))
        actual = propose(draft, target, state, ids, anchor, (2, 0), visual_slots=[])
    torch.testing.assert_close(actual, regular, atol=3e-5, rtol=3e-5)
    layer = state.past_key_values.layers[0]
    layer.keys = layer.keys[..., :-1]
    with pytest.raises(ValueError, match="head dimension"):
        propose(draft, target, state, ids, anchor, (2, 0))


def test_representation_probe_compares_published_and_borrowed_at_fixed_budget():
    from vlm_dflash.serving.shared_visual_proposer import _representation_readout

    target, draft, req = _tiny_model(), tiny_draft(), _two_image_trunk()
    state = prefill_branch_teacher(target, req)
    record = _representation_readout(draft, target, state, req["input_ids"], 8, (2, 0), torch.tensor([4, 2]))
    assert len(record["teacher_ids"]) == draft.block_size - 1
    assert record["visible_visual_rows"] == 4
    assert record["selected_visual_rows"] == 2
    for arm in ("published_full", "published_matched", "borrowed_matched"):
        result = record["arms"][arm]
        hit = [x == y for x, y in zip(result["draft_ids"], record["teacher_ids"], strict=True)]
        prefix = next((i for i, equal in enumerate(hit) if not equal), len(hit))
        assert result["matched_prefix"] == prefix
        assert result["slot0_hit"] == hit[0]


def test_multiround_borrowing_keeps_greedy_output_and_draft_cache_text_only(monkeypatch):
    from vlm_dflash.serving import shared_visual_proposer as impl

    target, draft, req = _tiny_model(), tiny_draft(), _two_image_trunk()
    prompt = req.pop("input_ids")
    visual_count = int(prompt.eq(target.config.image_token_id).sum())
    params = dict(
        target=target, input_ids=prompt, target_kwargs=req, max_new_tokens=8, stop_token_ids=None,
        temperature=0., sequential_target_verification=True, return_stats=True,
    )
    with torch.inference_mode():
        expected, _ = draft.spec_generate(**params)
    observed = []
    reference = impl._resolved_visual_kv_attention

    def track(q, key, value, slots, local_k, local_v, **kwargs):
        observed.append((key.size(1), local_k.size(2), slots.tolist()))
        return reference(q, key, value, slots, local_k, local_v, **kwargs)

    monkeypatch.setattr(impl, "_resolved_visual_kv_attention", track)
    with torch.inference_mode():
        actual, stats = draft.spec_generate(**params, borrowed_visual_layers=(2, 0))
    assert torch.equal(expected, actual)
    assert stats["verify_steps"] > 1
    assert len(observed) == len(draft.layers) * stats["verify_steps"]
    for native_length, text_and_noise_length, slots in observed:
        assert text_and_noise_length == native_length - visual_count + draft.block_size
        assert len(slots[0]) == visual_count
