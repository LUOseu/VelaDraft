"""Exercise the diagnostic against real tiny Qwen3-VL image inputs and checkpoints."""

import pytest
import torch
from torch import nn
from transformers import Qwen3VLForConditionalGeneration

from tests.test_branch_scoring import _two_image_trunk
from tests.test_proposal_tree import _tiny_draft
from tests.test_single_pass_visual_probe import _tiny_model
from tests.test_train_opd_gdn import _write_opd_inputs


def test_overlap_uses_the_full_vocabulary():
    from vlm_dflash.eval.slot_oracle import full_vocab_overlap, selector_overlap

    p = torch.tensor([[0.4, 0.35, 0.25], [0.34, 0.33, 0.33]], dtype=torch.float64)
    q = torch.tensor([[0.1, 0.55, 0.35], [0.32, 0.33, 0.35]], dtype=torch.float64)
    torch.testing.assert_close(full_vocab_overlap(q.log(), p.log(), temperature=1.0),
                               1 - 0.5 * (p - q).abs().sum(-1))
    support = torch.tensor([[2, 0], [1, 2]])
    scores = torch.tensor([[0.2, 0.8], [0.95, 0.05]], dtype=torch.float64)
    expected = 1 - 0.5 * (p - torch.zeros_like(p).scatter(-1, support, scores)).abs().sum(-1)
    overlap, mass = selector_overlap(scores.log(), support, p.log(), temperature=1.0)
    torch.testing.assert_close(overlap, expected)
    torch.testing.assert_close(mass, p.gather(-1, support).sum(-1))


@torch.inference_mode()
def test_selector_uses_the_actual_predecessor_and_never_injects_a_candidate():
    from vlm_dflash.dflash2.model import Qwen3DFlash2DraftModel
    from vlm_dflash.dflash2.selector import CandidateSelector
    from vlm_dflash.eval.slot_oracle import proposal_choices

    draft = Qwen3DFlash2DraftModel(_tiny_draft().config).eval()
    selector = CandidateSelector(vocab_size=64, hidden_size=32, rank=1, top_k=2)
    draft.candidate_selector = selector
    selector.hidden_projection.weight.fill_(1 / 32)
    selector.predecessor_codebook.zero_()
    selector.predecessor_codebook[2] = 1
    selector.predecessor_codebook[4] = -1
    selector.successor_codebook.zero_()
    selector.successor_codebook[3] = 2
    selector.successor_codebook[5] = -2
    unary = torch.full((1, 3, 64), -4.0)
    unary[0, 0, [2, 4]] = torch.tensor([4.0, 3.0])
    unary[0, 1, [3, 5]] = torch.tensor([4.0, 3.0])
    unary[0, 2, [6, 7]] = torch.tensor([4.0, 3.0])
    hidden = torch.ones(1, 3, 32)
    anchor = torch.tensor([10])
    reference = torch.tensor([[4, 5, 11]])
    candidates, forced, proposed = proposal_choices(draft, unary, hidden, anchor, reference, top_k=2)
    assert forced.tolist() == [[2, 5, 6]]
    assert proposed.tolist() == [[2, 3, 6]]
    assert candidates.tolist() == [[[2, 4], [3, 5], [6, 7]]]
    target = nn.Module()
    target.lm_head = lambda states: unary
    block = anchor.new_tensor([[10, 59, 59, 59]])
    expected = draft._sample_draft_tokens(target, torch.cat((hidden[:, :1], hidden), dim=1), block)
    torch.testing.assert_close(proposed, expected)


@pytest.mark.parametrize("head_type", ["vanilla", "gated", "rnn"])
@torch.inference_mode()
def test_dspark_proposal_choices_use_serving_logits_on_both_histories(head_type):
    from vlm_dflash.dspark.model import Qwen3DSparkDraftModel
    from vlm_dflash.eval.slot_oracle import proposal_choices

    config = _tiny_draft().config
    config.dflash_config.update(markov_rank=1, markov_head_type=head_type)
    draft = Qwen3DSparkDraftModel(config).eval()
    head = draft.markov_head
    head.markov_w1.weight.zero_()
    head.markov_w1.weight[torch.tensor([10, 3, 4]), 0] = torch.tensor([1.0, 1.0, -1.0])
    head.markov_w2.weight.zero_()
    head.markov_w2.weight[3, 0] = 20
    head.markov_w2.weight[5, 0] = -20
    if head_type == "gated":
        head.gate_proj.weight.zero_()
        head.gate_proj.bias.zero_()
    elif head_type == "rnn":
        head.joint_proj.weight.zero_()
        head.joint_proj.bias.zero_()
        head.joint_proj.weight[1, 1] = 2
        head.joint_proj.weight[2, 0] = 0.2  # Output also depends on the running state.
        head.joint_proj.weight[2, 1] = 1

    unary = torch.full((1, 3, 64), -4.0)
    unary[0, 0, [2, 4]] = torch.tensor([4.0, 3.0])
    unary[0, 1, [3, 5]] = torch.tensor([4.0, 3.0])
    unary[0, 2, [6, 7]] = torch.tensor([4.0, 3.0])
    hidden = torch.ones(1, 3, 32)
    anchor = torch.tensor([10])
    reference = torch.tensor([[4, 5, 11]])
    candidates, forced, proposed, forced_logits, self_logits = proposal_choices(
        draft, unary, hidden, anchor, reference, top_k=2, include_scores=True,
    )
    assert candidates.tolist() == [[[2, 4], [3, 5], [6, 7]]]
    assert proposed.tolist() == [[3, 3, 3]]
    assert forced.tolist() == [[3, 5, 6]]
    expected, expected_logits = head.sample_block_tokens(unary, first_prev_token_ids=anchor, hidden_states=hidden)
    torch.testing.assert_close(proposed, expected)
    torch.testing.assert_close(self_logits, expected_logits)
    # Force the sampler to walk the reference by boosting each required token.
    # Removing the boost leaves the original unary and the serving Markov bias.
    boost = torch.zeros_like(unary).scatter_(-1, reference.unsqueeze(-1), 48.0)
    forced_path, boosted_logits = head.sample_block_tokens(
        unary + boost, first_prev_token_ids=anchor, hidden_states=hidden,
    )
    torch.testing.assert_close(forced_path, reference)
    torch.testing.assert_close(forced_logits, boosted_logits - boost)


@pytest.mark.parametrize("algorithm", ["dflash", "dflare", "dflash2"])
@torch.inference_mode()
def test_real_multimodal_oracle_separates_rejection_and_deployment(algorithm):
    from vlm_dflash.algorithms import get_algorithm
    from vlm_dflash.eval.slot_oracle import diagnose_prompt

    target = _tiny_model()
    inputs = _two_image_trunk()
    config = _tiny_draft().config
    draft = get_algorithm(algorithm).build_inference_module(config.to_dict(), "sdpa").eval()
    reference = target.generate(**inputs, max_new_tokens=9, do_sample=False)[0, inputs["input_ids"].size(1):].tolist()
    entry = {"id": "two-images", "inputs": inputs, "tokens": reference, "prompt_len": inputs["input_ids"].size(1)}
    sample = diagnose_prompt(target, draft, entry, max_new_tokens=9, max_anchors=4, top_k=16,
                             temperature=1.0, teacher_mode="serial", stop_ids=set())
    assert sample["deployed_greedy"]["token_exact"]
    assert sample["deployed_greedy"]["verify_steps"] > 0
    assert len(sample["anchors"]) == 4
    assert sample["anchors"][0]["generated_anchor_index"] == 0
    assert sample["anchors"][-1]["generated_anchor_index"] == 7
    assert len(sample["anchors"][-1]["teacher_forced"]) == 1
    for anchor in sample["anchors"]:
        forced, self_draft = anchor["teacher_forced"], anchor["self_draft"]
        assert forced[0]["one_minus_tv"] == pytest.approx(self_draft[0]["one_minus_tv"])
        assert forced[0]["target_token_id"] == self_draft[0]["target_token_id"]
        for slot in forced + self_draft:
            assert 0 <= slot["one_minus_tv"] <= 1
            assert slot["trunk_topK_hit"] == (slot["target_token_id"] in slot["trunk_topK_ids"])
            assert (slot["selector_hit"] is None) == (algorithm != "dflash2")
            if algorithm == "dflash2":
                assert 0 <= slot["selector_one_minus_tv"] <= slot["target_candidate_mass"] <= 1.000001
            else:
                assert "selector_one_minus_tv" not in slot
        first = anchor["first_rejection_slot"]
        if first is not None:
            assert anchor["accepted_prefix"] == first
            assert self_draft[first]["proposal_hit"] is False
            assert all(slot["after_first_rejection"] for slot in self_draft[first + 1:])
    assert any(slot["after_first_rejection"] for anchor in sample["anchors"] for slot in anchor["self_draft"])
    # Independently walk the actual Qwen3-VL verifier from the image prefill.
    # This checks that slots after a rejection use the drafted text as history.
    anchor = sample["anchors"][0]
    native = target(**inputs, use_cache=True, logits_to_keep=1)
    predecessor = anchor["anchor_token_id"]
    for slot in anchor["self_draft"]:
        native = target(input_ids=inputs["input_ids"].new_tensor([[predecessor]]),
                        past_key_values=native.past_key_values, use_cache=True, logits_to_keep=1)
        assert int(native.logits[0, -1].argmax()) == slot["target_token_id"]
        predecessor = slot["draft_token_id"]


@pytest.mark.parametrize("sample_from_anchor", [False, True])
@torch.inference_mode()
def test_dspark_multimodal_oracle_reports_served_width_and_conditional_metrics(sample_from_anchor):
    from vlm_dflash.dspark.model import Qwen3DSparkDraftModel
    from vlm_dflash.eval.slot_oracle import diagnose_prompt, summarize_oracle

    target = _tiny_model()
    inputs = _two_image_trunk()
    config = _tiny_draft().config
    config.dflash_config.update(markov_rank=1, sample_from_anchor=sample_from_anchor)
    draft = Qwen3DSparkDraftModel(config).eval()
    draft.markov_head.markov_w1.weight.copy_(torch.arange(64, dtype=torch.float32).unsqueeze(1) / 64)
    draft.markov_head.markov_w2.weight.fill_(-2)
    draft.markov_head.markov_w2.weight[3] = 2
    draft.confidence_head.proj.weight.zero_()
    draft.confidence_head.proj.weight[0, -1] = 1
    draft.confidence_head.proj.bias.zero_()

    prompt_len = inputs["input_ids"].size(1)
    reference = target.generate(**inputs, max_new_tokens=9, do_sample=False)[0, prompt_len:].tolist()
    entry = {"id": "two-images-dspark", "inputs": inputs, "tokens": reference, "prompt_len": prompt_len}
    sample = diagnose_prompt(target, draft, entry, max_new_tokens=9, max_anchors=4, top_k=2,
                             temperature=1.3, teacher_mode="serial", stop_ids=set())
    width = draft.block_size - int(not sample_from_anchor)
    oracle, deployed = summarize_oracle([sample], block_size=draft.block_size)
    assert deployed["token_exact"]
    assert len(deployed["per_slot_acceptance"]) == width
    assert len(deployed["first_rejection_slot_counts"]) == width
    events = sample["deployed_greedy"]["acceptance_events"]
    assert max(event["draft_tokens"] for event in events) == width
    for index, rate in enumerate(deployed["per_slot_acceptance"]):
        eligible = [event for event in events if event["draft_tokens"] > index]
        assert rate == sum(event["accepted_tokens"] > index for event in eligible) / len(eligible)
    assert len(oracle["teacher_forced"]) == width
    assert len(sample["anchors"][0]["self_draft"]) == width
    assert len(sample["anchors"][-1]["self_draft"]) == 1
    assert any(row["markov_one_minus_tv"] != row["one_minus_tv"]
               for row in sample["anchors"][0]["self_draft"])
    for anchor in sample["anchors"]:
        forced, proposed = anchor["teacher_forced"], anchor["self_draft"]
        assert forced[0]["reference_token_id"] == reference[anchor["generated_anchor_index"] + 1]
        assert forced[0]["markov_one_minus_tv"] == pytest.approx(proposed[0]["markov_one_minus_tv"])
        for history, key in ((forced, "reference_token_id"), (proposed, "draft_token_id")):
            predecessor = anchor["anchor_token_id"]
            for row in history:
                assert row["selector_hit"] is None and "selector_one_minus_tv" not in row
                assert 0 <= row["markov_one_minus_tv"] <= 1
                expected = torch.sigmoid(torch.tensor(predecessor / 64)).item()
                assert row["confidence_probability"] == pytest.approx(expected)
                predecessor = row[key]


@pytest.mark.parametrize("algorithm", ["dflash", "dspark"])
def test_cli_records_a_held_out_panel_and_two_real_checkpoint_stages(tmp_path, algorithm):
    from scripts.diagnose_slot_oracle import main
    from vlm_dflash.algorithms import get_algorithm
    from vlm_dflash.utils import read_json, sha256_file, write_json

    config = _tiny_model().config
    config.text_config.num_hidden_layers = 4
    config.text_config.vocab_size = 65
    target = Qwen3VLForConditionalGeneration(config).eval()
    target.generation_config.eos_token_id = 58
    with torch.no_grad():
        target.lm_head.weight[64].zero_()
    _write_opd_inputs(tmp_path, target)
    data = tmp_path / "source" / "data"
    validation = data / "val.jsonl"
    validation.write_bytes((tmp_path / "source" / "regen" / "target_data.jsonl").read_bytes())
    base = tmp_path / "base.pt"
    tuned = tmp_path / "second.pt"
    checkpoint = torch.load(base, weights_only=True)
    config_path = tmp_path / "config.json"
    if algorithm == "dspark":
        cfg = read_json(config_path)
        cfg["algorithm"] = {"name": algorithm}
        write_json(config_path, cfg)
        checkpoint["draft_config"]["dflash_config"].update(markov_rank=2, sample_from_anchor=True)
        draft = get_algorithm(algorithm).build_inference_module(checkpoint["draft_config"], "sdpa")
        draft.load_state_dict(checkpoint["model"], strict=False)
        checkpoint.update(algorithm=algorithm, model=draft.state_dict())
    checkpoint.update(step=11, head="target_lm_head")
    torch.save(checkpoint, base)
    checkpoint.update(step=12)
    torch.save(checkpoint, tuned)
    out = tmp_path / "oracle.json"
    assert main(["--config", str(config_path), "--dataset-run", str(data.parent),
                 "--checkpoint", f"stage1={base}", "--checkpoint", f"stage2={tuned}", "--device", "cpu",
                 "--new-tokens", "8", "--anchors", "3", "--limit", "2", "--teacher-mode", "tree",
                 "--output", str(out)]) == 0
    result = read_json(out)
    assert result["panel"]["rows_sha256"] == sha256_file(validation)
    assert result["panel"]["media"][0]["sha256"] == sha256_file(data.parent / "media" / "test.png")
    first, second = result["checkpoints"]["stage1"], result["checkpoints"]["stage2"]
    assert first["sha256"] == sha256_file(base) and second["sha256"] == sha256_file(tuned)
    assert [first["step"], second["step"]] == [11, 12]
    assert first["oracle_summary"] == second["oracle_summary"]
    assert first["oracle_summary"]["paired_history_deltas"][0]["diverged_histories"] == 0
    assert first["oracle_summary"]["paired_history_deltas"][0]["one_minus_tv_self_minus_forced"] == 0
    assert first["deployed_greedy"]["token_exact"] and second["deployed_greedy"]["token_exact"]
    assert first["deployed_greedy"]["al_progress_tokens_per_round"] > 0
    if algorithm == "dspark":
        assert first["proposal_width"] == result["block_size"]
        assert first["proposal_rule"] == "predecessor_conditioned_full_vocab_markov"
        assert first["oracle_summary"]["paired_history_deltas"][0]["markov_one_minus_tv_self_minus_forced"] == 0
