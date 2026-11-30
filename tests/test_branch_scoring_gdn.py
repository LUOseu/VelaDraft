"""Literal HF Qwen3.5 hybrid verifier oracles for indexed recurrent state replay."""

import pytest
import torch

from tests.test_branch_scoring import _literal, _two_image_trunk


def _hybrid_model(moe=False, *, layer_types=None, partial_rotary_factor=1.0, vocab_size=64):
    from importlib import import_module

    import transformers as hf

    name = "Qwen3_5Moe" if moe else "Qwen3_5"
    layer_types = layer_types or ["linear_attention", "full_attention", "linear_attention"]
    text = dict(vocab_size=vocab_size, hidden_size=32, num_hidden_layers=len(layer_types), layer_types=layer_types,
                num_attention_heads=4, num_key_value_heads=2, head_dim=int(8 / partial_rotary_factor),
                linear_conv_kernel_dim=4, linear_key_head_dim=4, linear_value_head_dim=4,
                linear_num_key_heads=2, linear_num_value_heads=4,
                rope_parameters=dict(rope_type="default", rope_theta=10000., partial_rotary_factor=partial_rotary_factor,
                                     mrope_section=[2, 1, 1], mrope_interleaved=True))
    if moe:
        text.update(moe_intermediate_size=16, shared_expert_intermediate_size=16, num_experts=4, num_experts_per_tok=2)
    else:
        text["intermediate_size"] = 48
    vision = dict(depth=1, hidden_size=16, intermediate_size=24, num_heads=2, patch_size=4,
                  spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=32, num_position_embeddings=16)
    torch.manual_seed(57)
    config = getattr(hf, name + "Config")(text_config=text, vision_config=vision, image_token_id=60,
                                          video_token_id=63, vision_start_token_id=61, vision_end_token_id=62)
    config._attn_implementation = "sdpa"
    if moe:
        # The CPU oracle also runs on GPU hosts. Automatic grouped_mm in
        # CUDA-built Torch 2.8 uses a CUDA-only operator on CPU weights.
        config._experts_implementation = "eager"
    # Wheels with FLA installed may otherwise bind CUDA kernels at model
    # construction even for this CPU oracle. Keep the native HF torch kernels.
    family = "qwen3_5_moe" if moe else "qwen3_5"
    module = import_module(f"transformers.models.{family}.modeling_{family}")
    with pytest.MonkeyPatch.context() as patch:
        for key in ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule",
                    "fused_recurrent_gated_delta_rule", "FusedRMSNormGated"):
            patch.setattr(module, key, None)
        patch.setattr(module, "is_fast_path_available", False)
        return getattr(hf, name + "ForConditionalGeneration")(config).eval().requires_grad_(False)


@pytest.mark.parametrize("moe", [False, True])
def test_hybrid_snapshots_preserve_visual_reference_recurrence_and_argmax(moe):
    from vlm_dflash.target.branch_scoring_gdn import prefill_gdn_branch_teacher, score_gdn_teacher_branches

    model, trunk = _hybrid_model(moe), _two_image_trunk()
    # The earlier checkpoint precedes the second image, with a one-token
    # continuation to the next checkpoint exercising both HF GDN cache modes.
    anchors = torch.tensor([16, 7, 8, 7])
    proposals = torch.tensor([[13, 11, 9, 8], [1, 3, 5, 7], [1, 3, 51, 7], [15, 2, 3, 7]])
    expected = torch.stack([_literal(model, trunk, a.item(), t) for a, t in zip(anchors, proposals)])
    with torch.no_grad():
        trunk_reference = model(**trunk, use_cache=False, output_hidden_states=True, logits_to_keep=1).hidden_states
    model.model.rope_deltas = torch.tensor([[888]])
    vision_calls, text_calls = [], []
    vision = model.model.visual.register_forward_pre_hook(lambda m, args: vision_calls.append(1))
    def record(module, args, kw):
        value = kw.get("inputs_embeds")
        if value is None:
            value = kw["input_ids"]
        text_calls.append(tuple(value.shape[:2]))
    text = model.model.language_model.register_forward_pre_hook(record, with_kwargs=True)
    try:
        state = prefill_gdn_branch_teacher(model, trunk, anchors)
        assert tuple(state.anchor_positions) == (7, 8, 16)
        assert text_calls == [(1, 8), (1, 1), (1, 8), (1, 1)]
        assert len(vision_calls) == 1 and (state.position_ids[1] != state.position_ids[2]).any()
        assert state.provenance["linear_layer_ids"] == [0, 2]
        assert state.provenance["full_attention_layer_ids"] == [1]
        assert state.provenance["snapshot_bytes"] > 0
        assert state.provenance["recurrent_state_dtype"] == str(state.snapshots[7][0][1].dtype)
        for hidden, ref in zip(state.hidden_states, trunk_reference, strict=True):
            torch.testing.assert_close(hidden, ref, rtol=2e-4, atol=2e-5)
        copies = {a: {i: (c.clone(), r.clone()) for i, (c, r) in by_layer.items()}
                  for a, by_layer in state.snapshots.items()}
        kv = {i: (k.data_ptr(), v.data_ptr(), k.clone(), v.clone()) for i, (k, v) in state.full_kv.items()}
        for mode in ("indexed", "serial", "indexed"):
            text_calls.clear()
            got = score_gdn_teacher_branches(model, state, anchors, proposals, mode=mode)
            torch.testing.assert_close(got, expected, rtol=2e-4, atol=2e-5)
            assert torch.equal(model.lm_head(got).argmax(-1), model.lm_head(expected).argmax(-1))
            assert sorted(text_calls) == ([(1, 3), (1, 3), (2, 3)] if mode == "indexed" else [(1, 3)] * 4)
        # Single-token cached continuation updates the convolution state in place.
        short = score_gdn_teacher_branches(model, state, anchors, proposals[:, :2])
        torch.testing.assert_close(short, expected[:, :2], rtol=2e-4, atol=2e-5)
        for a, by_layer in state.snapshots.items():
            for i, tensors in by_layer.items():
                for got, ref in zip(tensors, copies[a][i]):
                    torch.testing.assert_close(got, ref, rtol=0, atol=0)
        for i, (k, v) in state.full_kv.items():
            kp, vp, kref, vref = kv[i]
            assert k.data_ptr() == kp and v.data_ptr() == vp
            torch.testing.assert_close(k, kref, rtol=0, atol=0)
            torch.testing.assert_close(v, vref, rtol=0, atol=0)
        assert len(vision_calls) == 1 and model.model.rope_deltas.item() == 888
    finally:
        vision.remove()
        text.remove()


def test_replay_requires_an_exact_saved_text_anchor_and_unpacked_request():
    from vlm_dflash.target.branch_scoring_gdn import prefill_gdn_branch_teacher, score_gdn_teacher_branches

    model = _hybrid_model()
    ids = torch.tensor([[4, 5, 6, 7, 8]])
    anchors = torch.tensor([2, 4])
    state = prefill_gdn_branch_teacher(model, {"input_ids": ids}, anchors)
    proposal = torch.tensor([[3, 2]])
    with pytest.raises(ValueError, match="checkpoint|snapshot"):
        score_gdn_teacher_branches(model, state, torch.tensor([3]), proposal)
    with pytest.raises(ValueError, match="unpadded|packed"):
        prefill_gdn_branch_teacher(model, {"input_ids": ids, "attention_mask": torch.tensor([[1, 1, 0, 1, 1]])}, anchors)
    with pytest.raises(ValueError, match="text anchor"):
        prefill_gdn_branch_teacher(model, _two_image_trunk(), torch.tensor([3]))
    with pytest.raises(ValueError, match="indexed|serial"):
        score_gdn_teacher_branches(model, state, torch.tensor([2]), proposal, mode="tree")


def test_records_identity_of_wrapped_native_kernel():
    from functools import partial

    from vlm_dflash.target.branch_scoring_gdn import prefill_gdn_branch_teacher

    model = _hybrid_model()
    gd = model.model.language_model.layers[0].linear_attn
    gd.chunk_gated_delta_rule = partial(gd.chunk_gated_delta_rule)
    state = prefill_gdn_branch_teacher(model, {"input_ids": torch.tensor([[3, 4]])}, torch.tensor([1]))
    assert state.provenance["gdn_chunk"].endswith(".torch_chunk_gated_delta_rule")
