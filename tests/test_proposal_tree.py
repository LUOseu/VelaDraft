"""Exercise the light-load verifier against native Qwen3-VL forwards."""

import pytest
import torch
from transformers import DynamicCache, Qwen3Config

from tests.test_branch_scoring import _two_image_trunk
from tests.test_single_pass_visual_probe import _tiny_model
from vlm_dflash.dflash.draft_model import (
    Qwen3DFlashDraftModel,
    verify_sdpa_backend_parity,
)
from vlm_dflash.dflash2.selector import CandidateSelector


def _tiny_draft(*, mask_token_id=59):
    torch.manual_seed(1)
    config = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        block_size=4, num_target_layers=3,
        dflash_config={
            "target_layer_ids": [1], "mask_token_id": mask_token_id,
            "spatial_rope_enabled": True, "spatial_rope_mode": "replace",
            "spatial_rope_interleaved": True, "spatial_rope_sections": [2, 1, 1],
        },
    )
    config._attn_implementation = "sdpa"
    return Qwen3DFlashDraftModel(config).eval()


def _unary_logits():
    logits = torch.full((2, 64), -4.0)
    logits[0, [2, 4]] = 3.0  # Torch argmax keeps token 2 on the main path.
    logits[1, [3, 5]] = torch.tensor([4.0, 3.0])
    return logits


def test_proposals_preserve_greedy_spine_and_continue_an_alternative():
    from vlm_dflash.serving.proposal_tree import ProposalTreeConfig, build_proposal_tree

    logits = _unary_logits()
    tree = build_proposal_tree(torch.tensor(7), logits, ProposalTreeConfig(max_nodes=6))
    assert tree.parents == (-1, 0, 1, 0, 3, 1)
    assert tree.depths == (0, 1, 2, 1, 2, 2)
    assert tree.token_ids.tolist() == [[7, 2, 3, 4, 3, 5]]
    limited = build_proposal_tree(torch.tensor(7), logits, ProposalTreeConfig(max_nodes=2))
    assert limited.token_ids.tolist() == [[7, 2]]


@torch.inference_mode()
def test_dflash2_uses_the_actual_parent_for_each_branch():
    from vlm_dflash.serving.proposal_tree import ProposalTreeConfig, build_proposal_tree

    selector = CandidateSelector(vocab_size=64, hidden_size=1, rank=1, top_k=3)
    selector.hidden_projection.weight.fill_(1)
    selector.predecessor_codebook.zero_()
    selector.predecessor_codebook[2] = 1
    selector.predecessor_codebook[4] = -1
    selector.successor_codebook.zero_()
    selector.successor_codebook[3] = 2
    selector.successor_codebook[5] = -2
    logits = _unary_logits()
    logits[0, 2] = 4
    tree = build_proposal_tree(torch.tensor(7), logits, ProposalTreeConfig(max_nodes=5),
                               draft_hidden=torch.ones(2, 1), selector=selector)
    assert tree.parents == (-1, 0, 1, 0, 3)
    assert tree.token_ids.tolist() == [[7, 2, 3, 4, 5]]


@torch.inference_mode()
@pytest.mark.parametrize("backend", ("sdpa", "eager"))
def test_packed_tree_logits_and_noncontiguous_commit_match_literal_qwen(backend):
    from vlm_dflash.serving.proposal_tree import ProposalTreeConfig, build_proposal_tree
    from vlm_dflash.target.proposal_tree import (
        compact_tree_cache,
        packed_tree_inputs,
        tree_prompt_positions,
    )

    model, prompt = _tiny_model(), _two_image_trunk()
    model.set_attn_implementation(backend)
    model.model.rope_deltas = torch.tensor([[123]])
    prompt_ids = prompt["input_ids"]
    prompt_len = prompt_ids.shape[1]
    positions = tree_prompt_positions(model, prompt_ids, prompt)
    assert (positions[0] != positions[1]).any()
    cache = DynamicCache()
    model(**prompt, position_ids=positions, past_key_values=cache, use_cache=True, logits_to_keep=1)
    tree = build_proposal_tree(torch.tensor(7), _unary_logits(), ProposalTreeConfig(max_nodes=6))
    inputs = packed_tree_inputs(tree, root_position=positions[..., -1:] + 1,
                                prefix_length=prompt_len, dtype=model.dtype)
    assert inputs["position_ids"][0, 0].tolist() == [18, 19, 20, 19, 20, 20]
    assert inputs["position_ids"][1, 0].tolist() == [14, 15, 16, 15, 16, 16]
    assert inputs["attention_mask"][0, 0, 4, prompt_len:].eq(0).tolist() == [True, False, False, True, True, False]
    packed = model(**inputs, past_key_values=cache, use_cache=True, output_hidden_states=True)
    assert cache.get_seq_length() == prompt_len + len(tree.parents)
    assert model.model.rope_deltas.item() == 123
    compact_tree_cache(cache, prefix_length=prompt_len, path=(0, 3, 4))
    expected_ids = torch.cat((prompt_ids, torch.tensor([[7, 4, 3]])), dim=-1)
    expected = model(
        **{**prompt, "input_ids": expected_ids, "attention_mask": torch.ones_like(expected_ids),
           "mm_token_type_ids": expected_ids.eq(60).long()},
        use_cache=True, output_hidden_states=True, logits_to_keep=3,
    )
    assert cache.get_seq_length() == expected_ids.shape[1]
    torch.testing.assert_close(packed.logits[:, (0, 3, 4)], expected.logits, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(packed.hidden_states[-1][:, (0, 3, 4)], expected.hidden_states[-1][:, -3:],
                               rtol=2e-5, atol=2e-6)
    for actual_layer, expected_layer in zip(cache.layers, expected.past_key_values.layers, strict=True):
        torch.testing.assert_close(actual_layer.keys, expected_layer.keys, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(actual_layer.values, expected_layer.values, rtol=2e-5, atol=2e-6)


@torch.inference_mode()
def test_real_tree_spec_generate_matches_ar_and_records_actual_packed_calls():
    from vlm_dflash.serving.proposal_tree import ProposalTreeConfig

    model, prompt = _tiny_model(), _two_image_trunk()
    draft = _tiny_draft()
    kwargs = {key: value for key, value in prompt.items() if key != "input_ids"}
    with verify_sdpa_backend_parity():
        expected = model.generate(**prompt, max_new_tokens=16, do_sample=False)
        calls = []
        handle = model.register_forward_pre_hook(
            lambda mod, args, kw: calls.append((args[0].shape[1], kw["attention_mask"].ndim)), with_kwargs=True,
        )
        try:
            actual, stats = draft.spec_generate(model, prompt["input_ids"], 16, None, 0.0, target_kwargs=kwargs,
                                                return_stats=True, proposal_tree=ProposalTreeConfig(15, 8))
        finally:
            handle.remove()
    assert torch.equal(actual, expected)
    assert stats["target_forward_calls"] == len(calls) == 1 + stats["verify_steps"]
    assert calls[0] == (18, 2) and all(ndim == 4 for _, ndim in calls[1:])
    assert any(event["tree_nodes"] > event["tree_depth"] + 1 for event in stats["acceptance_events"])
    assert sum(event["tree_accepted_non_spine"] for event in stats["acceptance_events"]) > 0
    assert len(calls) < actual.shape[1] - prompt["input_ids"].shape[1]


@torch.inference_mode()
def test_dflash2_model_uses_packed_tree_with_the_native_selector():
    from vlm_dflash.dflash2.model import Qwen3DFlash2DraftModel
    from vlm_dflash.serving.proposal_tree import ProposalTreeConfig

    model, prompt = _tiny_model(), _two_image_trunk()
    draft = Qwen3DFlash2DraftModel(_tiny_draft().config).eval()
    expected = model.generate(**prompt, max_new_tokens=8, do_sample=False)
    actual, stats = draft.spec_generate(
        model, prompt["input_ids"], 8, None, 0.0,
        target_kwargs={key: value for key, value in prompt.items() if key != "input_ids"},
        return_stats=True, proposal_tree=ProposalTreeConfig(8, 2),
    )
    assert torch.equal(actual, expected)
    assert any(event["tree_nodes"] > event["tree_depth"] + 1 for event in stats["acceptance_events"])


@torch.inference_mode()
def test_tree_margin_guard_and_sequential_tree_match_native_eos():
    from vlm_dflash.serving.proposal_tree import ProposalTreeConfig

    model, prompt = _tiny_model(), _two_image_trunk()
    reference = model.generate(**prompt, max_new_tokens=8, do_sample=False)
    prompt_len = prompt["input_ids"].shape[1]
    stop_token = int(reference[0, prompt_len + 1])
    expected = model.generate(**prompt, max_new_tokens=8, do_sample=False, eos_token_id=stop_token)
    # The draft mask token is still a legal target EOS and must appear in output.
    draft = _tiny_draft(mask_token_id=stop_token)
    common = {
        "target_kwargs": {key: value for key, value in prompt.items() if key != "input_ids"},
        "return_stats": True,
        "proposal_tree": ProposalTreeConfig(8, 3),
    }
    with verify_sdpa_backend_parity():
        sequential, serial_stats = draft.spec_generate(model, prompt["input_ids"], 8, [stop_token], 0.0,
                                                           sequential_target_verification=True, **common)
        guarded, guarded_stats = draft.spec_generate(model, prompt["input_ids"], 8, [stop_token], 0.0,
                                                     strict_parallel_margin=100.0, **common)
    assert torch.equal(sequential, expected)
    assert torch.equal(guarded, expected)
    assert guarded_stats["strict_fallback_rounds"] == guarded_stats["verify_steps"]
    assert (guarded_stats["target_forward_calls"]
            == serial_stats["target_forward_calls"] + guarded_stats["strict_fallback_rounds"])


@torch.inference_mode()
@pytest.mark.parametrize("strict_margin", (None, 1e6))
def test_tree_visual_signal_matches_serial_readout_after_an_accepted_sibling(strict_margin):
    from vlm_dflash.serving.proposal_tree import ProposalTreeConfig
    from vlm_dflash.serving.visual_round import VisualRoundConfig

    model, prompt = _tiny_model(), _two_image_trunk()
    draft = _tiny_draft()
    expected = model.generate(**prompt, max_new_tokens=16, do_sample=False)
    kwargs = {
        "target_kwargs": {key: value for key, value in prompt.items() if key != "input_ids"},
        "return_stats": True,
        "proposal_tree": ProposalTreeConfig(15, 8),
        "visual_round_config": VisualRoundConfig((0, 2), top_k=3, sink_tokens=1, key_chunk_size=4),
    }
    with verify_sdpa_backend_parity():
        sequential, serial_stats = draft.spec_generate(
            model, prompt["input_ids"], 16, None, 0.0, sequential_target_verification=True, **kwargs,
        )
        packed, packed_stats = draft.spec_generate(
            model, prompt["input_ids"], 16, None, 0.0, strict_parallel_margin=strict_margin, **kwargs,
        )
    assert torch.equal(packed, sequential) and torch.equal(packed, expected)
    if strict_margin is None:
        assert packed_stats["target_forward_calls"] == 1 + packed_stats["verify_steps"]
    else:
        assert packed_stats["strict_fallback_rounds"] == packed_stats["verify_steps"]
    events = packed_stats["acceptance_events"]
    assert any(event["tree_accepted_non_spine"] for event in events[:-1])
    for actual, reference in zip(events, serial_stats["acceptance_events"], strict=True):
        assert actual["generated_position"] == reference["generated_position"]
        assert actual["visual_query_position"] == reference["visual_query_position"]
        assert actual["visual_slots"] == reference["visual_slots"]
        assert actual["prior_visual_mass"] == pytest.approx(reference["prior_visual_mass"], rel=2e-5, abs=2e-6)


@torch.inference_mode()
def test_packed_tree_can_feed_the_borrowed_visual_route_for_the_next_round():
    from vlm_dflash.serving.proposal_tree import ProposalTreeConfig
    from vlm_dflash.serving.visual_round import VisualRoundConfig

    model, prompt = _tiny_model(), _two_image_trunk()
    draft = _tiny_draft()
    expected = model.generate(**prompt, max_new_tokens=8, do_sample=False)
    slots_used = []
    handle = draft.register_forward_pre_hook(
        lambda _, args, kwargs: slots_used.append(kwargs["borrowed_visual_kv"].slots[0].tolist()), with_kwargs=True,
    )
    try:
        packed, stats = draft.spec_generate(
            model, prompt["input_ids"], 8, None, 0.0,
            target_kwargs={key: value for key, value in prompt.items() if key != "input_ids"},
            return_stats=True, proposal_tree=ProposalTreeConfig(8, 3), borrowed_visual_layers=(1,),
            visual_round_config=VisualRoundConfig((0, 2), top_k=3, key_chunk_size=4),
        )
    finally:
        handle.remove()
    assert torch.equal(packed, expected)
    assert len(slots_used) > 1
    assert slots_used == [event["visual_slots"] for event in stats["acceptance_events"]]


def test_tree_rejects_sampling_padding_and_nonfull_attention():
    from vlm_dflash.serving.proposal_tree import ProposalTreeConfig

    model, draft = _tiny_model(), _tiny_draft()
    ids = torch.tensor([[7, 8, 9]])
    config = ProposalTreeConfig(8)
    with pytest.raises(ValueError, match="greedy"):
        draft.spec_generate(model, ids, 4, None, 0.3, proposal_tree=config)
    with pytest.raises(ValueError, match="unpadded"):
        draft.spec_generate(model, ids, 4, None, 0.0, target_kwargs={"attention_mask": torch.tensor([[0, 1, 1]])},
                            proposal_tree=config)
    model.config.text_config.layer_types = ["full_attention", "sliding_attention", "full_attention"]
    with pytest.raises(ValueError, match="full attention"):
        draft.spec_generate(model, ids, 4, None, 0.0, proposal_tree=config)
