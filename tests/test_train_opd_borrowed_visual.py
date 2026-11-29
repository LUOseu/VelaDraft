"""Adapt fixed-anchor TV on the same native visual KV used during serving."""

from types import SimpleNamespace
from copy import deepcopy

import pytest
import torch

from tests.test_branch_scoring import _tiny_model, _two_image_trunk
from tests.test_shared_visual_proposer import tiny_draft
from tests.test_train_opd_gdn import _write_opd_inputs
from vlm_dflash.target.branch_scoring import prefill_branch_teacher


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
