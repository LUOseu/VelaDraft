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


def test_cli_records_a_held_out_panel_and_two_real_checkpoint_stages(tmp_path):
    from scripts.diagnose_slot_oracle import main
    from vlm_dflash.utils import read_json, sha256_file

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
    checkpoint.update(step=11, head="target_lm_head")
    torch.save(checkpoint, base)
    checkpoint.update(step=12)
    torch.save(checkpoint, tuned)
    out = tmp_path / "oracle.json"
    assert main(["--config", str(tmp_path / "config.json"), "--dataset-run", str(data.parent),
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
