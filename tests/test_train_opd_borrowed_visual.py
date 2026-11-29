"""Adapt fixed-anchor TV on the same native visual KV used during serving."""

from types import SimpleNamespace
from copy import deepcopy

import pytest
import torch

from tests.test_branch_scoring import _tiny_model, _two_image_trunk
from tests.test_shared_visual_proposer import tiny_draft
from tests.test_train_opd_gdn import _write_opd_inputs
from vlm_dflash.target.branch_scoring import prefill_branch_teacher


def test_p0_projected_budget_matches_serial_rows_before_each_anchor():
    from vlm_dflash.dflash.train_opd import _projected_anchor_states
    from vlm_dflash.serving.shared_visual_proposer import _draft_round

    model, draft, request = _tiny_model(), tiny_draft().train(), _two_image_trunk()
    state = prefill_branch_teacher(model, request)
    ids, anchors = request["input_ids"], torch.tensor([16, 8, 1])
    actual = _projected_anchor_states(draft, model, state, ids, anchors, horizon=3, budget=5)
    expected = []
    for anchor in anchors.tolist():
        text = state.text_mask[:anchor].nonzero().flatten()
        visual = (~state.text_mask[:anchor]).nonzero().flatten()[:5]
        rows = torch.cat((text, visual)).sort().values
        expected.append(_draft_round(draft, model, state, ids, anchor, rows)[:, 1:])
    torch.testing.assert_close(actual, torch.cat(expected), rtol=3e-5, atol=3e-5)


def test_p0_topk_projection_can_run_routed_atomic_attention_without_changing_masks():
    from dataclasses import replace
    from vlm_dflash.dflash.train_opd import _projected_anchor_states

    model, draft, request = _tiny_model(), tiny_draft().train(), _two_image_trunk()
    state = replace(prefill_branch_teacher(model, request), visual_ranking=torch.tensor([10, 3, 4]))
    ids, anchors = request["input_ids"], torch.tensor([16, 8, 1])
    expected = _projected_anchor_states(draft, model, state, ids, anchors, horizon=3, budget=2, selection="topk_attn")
    actual = _projected_anchor_states(draft, model, state, ids, anchors, horizon=3, budget=2,
                                      selection="topk_attn", routed_attention=True)
    assert draft.layers[0].self_attn.last_attention_backend_info["requested_backend"] == "vela_attn"
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)


def test_p0_reference_ce_keeps_single_token_answers_and_masks_turn_gaps():
    from vlm_dflash.dflash.train_opd import _reference_ce_rows, _select_anchors

    mask = torch.tensor([False, False, True, False, True, True])
    anchors = _select_anchors({"meta": {"loss_mask": mask}}, "reference_ce", 7)
    assert anchors.tolist() == [1, 3, 4]
    labels, valid = _reference_ce_rows(torch.arange(6).view(1, -1), anchors, mask, 7)
    assert labels[valid].tolist() == [2, 4, 5, 5]


def test_p0_visual_arms_start_at_same_seeded_weights_and_record_budget(tmp_path):
    from transformers import Qwen3VLForConditionalGeneration

    from scripts.init_dflash_reference import initialize
    from vlm_dflash.cli import main
    from vlm_dflash.utils import sha256_file

    config = _tiny_model().config
    config.text_config.num_hidden_layers = 5
    config.text_config.vocab_size = 65
    config.text_config.rope_parameters["mrope_interleaved"] = True
    target = Qwen3VLForConditionalGeneration(config).eval()
    argv = _write_opd_inputs(tmp_path, target, dtype="bfloat16", draft_layers=2)
    initial = tmp_path / "p0-init.pt"
    initialize(tmp_path / "config.json", initial, seed=42)
    payload = torch.load(initial, weights_only=True)
    assert payload["step"] == 0 and payload["initialization"] == {"mode": "random", "seed": 42}
    argv[argv.index("--checkpoint") + 1] = str(initial)
    base = argv + ["--objective", "reference_ce", "--teacher-hidden-capture", "selected",
                   "--set", "drafter.attention_backend=sdpa", "--save-weights-only"]
    arms = {
        "projected": ["--projected-visual-budget", "2"],
        "borrowed": ["--borrowed-visual-layers", "2", "4", "--borrowed-visual-budget", "2",
                     "--borrowed-anchor-execution", "packed"],
    }
    for name, flags in arms.items():
        out = tmp_path / name
        assert main(base + flags + ["--run-dir", str(out)]) == 0
        assert (out / "train" / "ckpt_init.pt").samefile(initial)
        cp = torch.load(out / "train" / "ckpt_final.pt", weights_only=True)
        assert cp["base_checkpoint"]["sha256"] == sha256_file(initial)
        assert cp["step"] == 2 and cp["objective_profile"] == "reference_ce"
        options = cp["on_policy_training"]
        assert (options["projected_visual_budget"] if name == "projected" else options["borrowed_visual_kv"]["visual_budget"]) == 2
        assert any(not torch.equal(value, payload["model"][key].to(value.dtype)) for key, value in cp["model"].items())


def test_stage_one_cache_is_shared_by_routed_and_full_training(tmp_path):
    from transformers import Qwen3VLForConditionalGeneration

    from vlm_dflash.cli import main
    from vlm_dflash.utils import read_json, read_jsonl, sha256_file

    config = _tiny_model().config
    config.text_config.num_hidden_layers = 5
    config.text_config.vocab_size = 65
    config.text_config.rope_parameters["mrope_interleaved"] = True
    argv = _write_opd_inputs(tmp_path, Qwen3VLForConditionalGeneration(config).eval(), dtype="bfloat16", draft_layers=2)
    cache = tmp_path / "cache"
    base = argv + ["--objective", "reference_ce", "--teacher-hidden-capture", "selected",
                   "--set", "drafter.attention_backend=sdpa", "--set", "train.grad_accumulation_steps=2",
                   "--save-weights-only", "--reference-prefill-cache", str(cache), "--visual-route-layers", "2", "4"]
    borrowed = ["--borrowed-visual-layers", "2", "4", "--borrowed-anchor-execution", "packed"]
    assert main(base + borrowed + ["--visual-selection", "full", "--borrowed-visual-budget", "0",
                                   "--prepare-reference-prefill-cache", "--run-dir", str(tmp_path / "extract")]) == 0
    manifest = cache / "manifest.json"
    assert read_json(manifest)["committed"]
    for name, flags in (
        ("full", ["--visual-selection", "full"]),
        ("projected", ["--visual-selection", "topk_attn", "--projected-visual-budget", "2"]),
        ("borrowed", borrowed + ["--visual-selection", "topk_attn", "--borrowed-visual-budget", "2"]),
    ):
        run = tmp_path / name / "train"
        assert main(base + flags + ["--run-dir", str(run.parent), "--checkpoint-milestone-steps", "1", "2"]) == 0
        journal = read_jsonl(run / "train_log.jsonl")
        assert len(journal) == 2
        assert all(batch["teacher_prefill_cache"] == "hit" for update in journal for batch in update["micro_batches"])
        assert (run / "ckpt_step0000001.pt").is_file()
        summary = read_json(run / "train_summary.json")
        assert summary["run"]["options"]["reference_prefill_cache_sha256"] == sha256_file(manifest)


def test_packed_borrowed_anchors_match_serial_outputs_and_gradients():
    from vlm_dflash.dflash.train_opd import _borrowed_anchor_states

    model, serial, request = _tiny_model(), tiny_draft().train(), _two_image_trunk()
    packed = deepcopy(serial)
    state = prefill_branch_teacher(model, request)
    ids, anchors = request["input_ids"], torch.tensor([16, 8, 1])
    options = {"target_layer_ids": [2, 0], "visual_budget": 5}
    counts = []
    with packed.fc.register_forward_pre_hook(lambda *args: counts.append(1)):
        actual = _borrowed_anchor_states(packed, model, state, ids, anchors, horizon=3,
                                         options={**options, "anchor_execution": "packed"})
    expected = _borrowed_anchor_states(serial, model, state, ids, anchors, horizon=3, options=options)
    assert counts == [1]
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)
    weights = torch.linspace(-1., 1., actual.numel()).reshape_as(actual)
    (actual * weights).square().sum().backward()
    (expected * weights).square().sum().backward()
    for (name, actual_param), (other, expected_param) in zip(packed.named_parameters(), serial.named_parameters(), strict=True):
        assert name == other
        torch.testing.assert_close(actual_param.grad, expected_param.grad, rtol=2e-4, atol=2e-4, msg=name)
    assert all(parameter.grad is None for parameter in model.parameters())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_frozen_native_visual_backward_preserves_draft_gradients(device):
    from vlm_dflash.dflash.train_opd import _borrowed_anchor_states

    model, reference = _tiny_model().to(device), tiny_draft().to(device).train()
    fused = deepcopy(reference)
    trunk = {name: tensor.to(device) for name, tensor in _two_image_trunk().items()}
    state = prefill_branch_teacher(model, trunk)
    anchors = torch.tensor([8, 16], device=device)
    options = {"target_layer_ids": [2, 0], "visual_budget": 5, "anchor_execution": "packed"}
    wanted = _borrowed_anchor_states(reference, model, state, trunk["input_ids"], anchors, horizon=3, options=options)
    got = _borrowed_anchor_states(fused, model, state, trunk["input_ids"], anchors, horizon=3,
                                  options={**options, "frozen_visual_backward": True})
    torch.testing.assert_close(got, wanted, rtol=3e-5, atol=3e-5)
    assert fused.layers[0].self_attn.last_attention_backend_info["effective_backend"] == "frozen_visual_shard"
    wanted.square().sum().backward()
    got.square().sum().backward()
    for actual, expected in zip(fused.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=4e-4, atol=4e-4)


def test_materialized_training_round_matches_the_borrowed_serving_round_and_backpropagates():
    from vlm_dflash.dflash.train_opd import _borrowed_anchor_states
    from vlm_dflash.serving.shared_visual_proposer import draft_with_borrowed_visual_kv

    model, draft, request = _tiny_model(), tiny_draft(), _two_image_trunk()
    state = prefill_branch_teacher(model, request)
    ids, anchors = request["input_ids"], torch.tensor([8, 16])
    layers = [2, 0]
    options = {"target_layer_ids": layers, "visual_budget": 5}
    expected = torch.cat([
        draft_with_borrowed_visual_kv(draft, model, state, ids, anchor, layers, visual_slots=slots)[:, 1:]
        for anchor, slots in [(8, [2, 3, 4, 5]), (16, [2, 3, 4, 5, 10])]
    ])
    cache = [(layer.keys.clone(), layer.values.clone()) for layer in state.past_key_values.layers]
    got = _borrowed_anchor_states(draft.train(), model, state, ids, anchors, horizon=3, options=options)
    torch.testing.assert_close(got, expected, rtol=3e-5, atol=3e-5)
    got[:, :, 0].square().sum().backward()
    assert draft.fc.weight.grad.norm() > 0
    for layer in draft.layers:
        for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
            assert proj.weight.grad.norm() > 0
    assert all(param.grad is None for param in model.parameters())
    for layer, (key, value) in zip(state.past_key_values.layers, cache, strict=True):
        torch.testing.assert_close(layer.keys, key, rtol=0, atol=0)
        torch.testing.assert_close(layer.values, value, rtol=0, atol=0)


def test_borrowed_on_policy_tv_reuses_the_vision_prefill_and_cached_branch_teacher():
    from vlm_dflash.dflash.train_opd import _objective

    model, draft, request = _tiny_model(), tiny_draft().train(), _two_image_trunk()
    vision_calls, target_calls = [], []

    def target_forward(module, args, kw):
        target_calls.append((kw.get("input_ids") is not None, kw["past_key_values"]))

    vision = model.model.visual.register_forward_pre_hook(lambda *args: vision_calls.append(1))
    target = model.model.language_model.register_forward_pre_hook(target_forward, with_kwargs=True)
    args = SimpleNamespace(objective="on_policy_tv", anchors=1, horizon=3, edr_visual_priority=0,
                           temperature=1., branches=2, chunk_rows=2)
    rng = torch.Generator().manual_seed(5)
    try:
        loss, counts = _objective(
            model, draft, request, torch.tensor([8]), args, rng, None, "tree", "sdpa", "atomic",
            borrowed_visual={"target_layer_ids": [2, 0], "visual_budget": 2},
        )
    finally:
        target.remove()
        vision.remove()
    assert len(vision_calls) == 1 and len(target_calls) == 2
    assert target_calls[0][0] is False and target_calls[1][0] is True
    assert target_calls[1][1] is not None
    assert counts["branch_rows"] == 2
    loss.backward()
    assert draft.fc.weight.grad.norm() > 0
    assert all(param.grad is None for param in model.parameters())


@pytest.mark.parametrize("execution", ("serial", "packed"))
def test_borrowed_bf16_continuation_binds_resume_and_preserves_float32_masters(tmp_path, execution):
    from transformers import Qwen3VLForConditionalGeneration

    from vlm_dflash.cli import main
    from vlm_dflash.utils import read_json

    config = _tiny_model().config
    config.text_config.num_hidden_layers = 5
    config.text_config.vocab_size = 65
    config.text_config.rope_parameters["mrope_interleaved"] = True
    model = Qwen3VLForConditionalGeneration(config).eval()
    argv = _write_opd_inputs(tmp_path, model, dtype="bfloat16", draft_layers=2)
    common = argv + ["--objective", "off_policy_tv", "--borrowed-visual-layers", "2", "0",
                     "--borrowed-visual-budget", "2", "--borrowed-anchor-execution", execution,
                     "--set", "drafter.attention_backend=vela_attn"]
    run = tmp_path / "resumed"
    split = common + ["--run-dir", str(run)]
    assert main(split + ["--stop-after", "1"]) == 0
    other_execution = "packed" if execution == "serial" else "serial"
    for changed in (["--borrowed-visual-budget", "3"], ["--borrowed-visual-layers", "0", "2"],
                    ["--borrowed-anchor-execution", other_execution]):
        with pytest.raises(ValueError, match="OPD resume requires"):
            main(split + ["--resume", *changed])
    assert main(split + ["--resume"]) == 0
    continuous = tmp_path / "continuous"
    assert main(common + ["--run-dir", str(continuous)]) == 0
    final, other = [torch.load(folder / "train" / "ckpt_final.pt", weights_only=True) for folder in (run, continuous)]
    assert all(torch.equal(weight, other["model"][name]) for name, weight in final["model"].items())
    expected = {"target_layer_ids": [2, 0], "visual_budget": 2, "selection": "first_prefix_image_rows"}
    if execution == "packed":
        expected["anchor_execution"] = "packed"
    assert final["on_policy_training"]["borrowed_visual_kv"] == expected
    assert final["training_attention_backend"] == "gathered_sdpa" and final["attention_backend"] == "sdpa"
    progress = torch.load(run / "train" / "opd_last.pt", weights_only=True)
    assert all(weight.dtype == torch.float32 for weight in progress["master"].values())
    assert all(weight.dtype == torch.bfloat16 for weight in progress["model"].values())
    summary = read_json(run / "train" / "train_summary.json")
    assert summary["backend"] == "gathered_sdpa" and summary["run"]["options"]["borrowed_visual_kv"] == expected
    assert summary["end"]["grad_norm"] > 0


@pytest.mark.parametrize("objective", ("on_policy_tv", "edr"))
def test_selected_teacher_cli_matches_full_bf16_adamw_and_binds_resume(tmp_path, objective):
    from transformers import Qwen3VLForConditionalGeneration

    from tests.test_visual_sharded_resume import _assert_exact
    from vlm_dflash.cli import main
    from vlm_dflash.utils import read_json

    config = _tiny_model().config
    config.text_config.num_hidden_layers = 5
    config.text_config.vocab_size = 65
    config.text_config.rope_parameters["mrope_interleaved"] = True
    model = Qwen3VLForConditionalGeneration(config).eval()
    argv = _write_opd_inputs(tmp_path, model, dtype="bfloat16", draft_layers=2) + ["--objective", objective]
    if objective == "edr":
        argv += ["--edr-visual-priority", "1", "--set", "capture.visual_probe.layer_ids=[1]",
                 "--set", "capture.visual_probe.top_k=2"]
    baseline = argv + ["--run-dir", str(tmp_path / "all")]
    selected = argv + ["--run-dir", str(tmp_path / "selected")]
    capture = ["--teacher-hidden-capture", "selected"]
    assert main(baseline) == 0
    assert main(selected + capture + ["--stop-after", "1"]) == 0
    with pytest.raises(ValueError, match="OPD resume requires"):
        main(selected + ["--resume"])
    assert main(selected + capture + ["--resume"]) == 0
    outputs = [tmp_path / mode / "train" for mode in ("all", "selected")]
    full, kept = [torch.load(path / "ckpt_final.pt", weights_only=True) for path in outputs]
    assert full["step"] == kept["step"] > 1
    _assert_exact(full["model"], kept["model"])
    full_state, kept_state = [torch.load(path / "opd_last.pt", weights_only=True) for path in outputs]
    for key in ("master", "optimizer"):
        _assert_exact(full_state[key], kept_state[key])
    notes = [read_json(path / "train_summary.json") for path in outputs]
    assert "teacher_hidden_capture" not in notes[0]["run"]["options"]
    assert notes[1]["run"]["options"]["teacher_hidden_capture"] == "selected"
