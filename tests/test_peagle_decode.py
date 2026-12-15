"""Sequential reference against real tiny Qwen2.5-VL and Qwen3-VL image prefills and KV caches."""

import pytest
import torch
from PIL import Image
from transformers import LlamaConfig

from tests.test_online_mode import _FakeVLProcessor, _tiny_contract, _tiny_qwen25_vl_model
from tests.test_single_pass_visual_probe import _tiny_model as _tiny_qwen3vl_model
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.benchmark import harness
from vlm_dflash.eval import run
from vlm_dflash.peagle import decode
from vlm_dflash.peagle.model import PEagleDraftModel


@pytest.mark.parametrize("options", [
    {"verification": "parallel"},
    {"verification": "strict_parallel"},
    {"sequential_target_verification": False},
    {"verification": "sequential", "parallel_diagnostic_prompts": 1},
])
def test_eval_rejects_parallel_options_before_loading_inputs(monkeypatch, tmp_path, options):
    def unexpected(*args, **kwargs):
        pytest.fail("Incompatible verification must fail before reading data or loading weights")

    monkeypatch.setattr(run, "load_eval_rows", unexpected)
    monkeypatch.setattr(run, "load_target", unexpected)
    cfg = {"algorithm": {"name": "peagle"}, "eval": options}
    with pytest.raises(ValueError, match="--verification sequential --parallel-diagnostic 0"):
        run.evaluate(cfg, tmp_path, contract={})


@pytest.mark.parametrize("verification", ["parallel", "strict_parallel"])
def test_benchmark_rejects_parallel_before_loading_inputs(monkeypatch, tmp_path, verification):
    def unexpected(*args, **kwargs):
        pytest.fail("Benchmark must reject unsupported verification before loading prompts or weights")

    monkeypatch.setattr(run, "load_eval_rows", unexpected)
    monkeypatch.setattr(harness, "load_target", unexpected)
    with pytest.raises(ValueError, match="--verification sequential") as error:
        harness.run_benchmark({"algorithm": "peagle"}, tmp_path, _tiny_contract(), [{"status": "validated"}],
                              out_dir=tmp_path, verification=verification)
    assert "--parallel-diagnostic" not in str(error.value)


@pytest.mark.parametrize("placement", [
    {"target": {"device": "npu:0"}},
    {"train": {"device": " NPU:1 "}},
    {"target": {"device_map": {"": "npu:0"}}},
])
def test_eval_and_benchmark_reject_npu_before_loading_inputs(monkeypatch, tmp_path, placement):
    def unexpected(*args, **kwargs):
        pytest.fail("Unsupported devices must fail before loading prompts or weights")

    monkeypatch.setattr(run, "load_eval_rows", unexpected)
    monkeypatch.setattr(run, "load_target", unexpected)
    monkeypatch.setattr(harness, "load_target", unexpected)
    cfg = {"algorithm": "peagle", **placement}
    with pytest.raises(ValueError, match="NPU"):
        run.evaluate(cfg, tmp_path, _tiny_contract())
    with pytest.raises(ValueError, match="NPU"):
        harness.run_benchmark(cfg, tmp_path, _tiny_contract(), [{"status": "validated", "num_prompts": 1}],
                              out_dir=tmp_path)


@pytest.mark.parametrize(("image_count", "turns", "message"), [
    (2, 1, "exactly one image"),
    (1, 2, "single-turn"),
])
def test_eval_and_benchmark_check_selected_layouts_before_loading_model(
    monkeypatch, tmp_path, image_count, turns, message
):
    def unexpected(*args, **kwargs):
        pytest.fail("Unsupported prompt layouts must fail before loading weights")

    pair = [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]
    valid = {"id": "ok", "images": ["a.jpg"], "conversations": pair}
    invalid = {"id": "bad", "images": ["a.jpg", "b.jpg"][:image_count], "conversations": pair * turns}
    monkeypatch.setattr(run, "load_eval_rows", lambda *_: ([valid, invalid], tmp_path))
    monkeypatch.setattr(run, "load_target", unexpected)
    monkeypatch.setattr(harness, "load_target", unexpected)
    cfg = {"algorithm": "peagle"}
    assert run.select_eval_rows(get_algorithm("peagle"), None, tmp_path, 1)[0] == [valid]
    assert run.select_eval_rows(get_algorithm("dflash"), None, tmp_path, 2)[0] == [valid, invalid]
    with pytest.raises(ValueError, match=f"{message}.*bad"):
        run.evaluate(cfg, tmp_path, _tiny_contract(), num_prompts=2)
    workloads = [{"status": "planned"}, {"status": "validated", "num_prompts": 1},
                 {"status": "validated", "num_prompts": 2}]
    with pytest.raises(ValueError, match=f"{message}.*bad"):
        harness.run_benchmark(cfg, tmp_path, _tiny_contract(), workloads, out_dir=tmp_path)


@pytest.mark.parametrize("count", [0, -1, 1])
def test_empty_or_invalid_prompt_selection_cannot_pass_parity(monkeypatch, tmp_path, count):
    # A negative slice silently drops the last prompt. An empty one can pass all([]).
    pair = [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]
    rows = [] if count == 1 else [{"id": str(i), "images": ["a.jpg"], "conversations": pair} for i in range(2)]
    monkeypatch.setattr(run, "load_eval_rows", lambda *_: (rows, tmp_path))
    monkeypatch.setattr(run, "load_target", lambda *_: pytest.fail("unexpected model load"))
    monkeypatch.setattr(harness, "load_target", lambda *_: pytest.fail("unexpected model load"))
    cfg = {"algorithm": "peagle"}
    with pytest.raises(ValueError, match="prompt"):
        run.evaluate(cfg, tmp_path, _tiny_contract(), num_prompts=count)
    with pytest.raises(ValueError, match="prompt"):
        harness.run_benchmark(cfg, tmp_path, _tiny_contract(), [{"status": "validated", "num_prompts": 2}],
                              out_dir=tmp_path, num_prompts=count)


@pytest.fixture(params=["qwen2_5_vl", "qwen3_vl"])
def case(request):
    if request.param == "qwen2_5_vl":
        target, processor = _tiny_qwen25_vl_model(seed=17)
        # Avoid a degenerate identity prediction from the random tied head.
        target.lm_head = torch.nn.Linear(32, 512, bias=False).requires_grad_(False)
    else:
        # This model has an untied head, interleaved M-RoPE and DeepStack.
        target = _tiny_qwen3vl_model()
        cfg = target.config
        vision = cfg.vision_config
        processor = _FakeVLProcessor(
            image_token_id=cfg.image_token_id, vision_start_token_id=cfg.vision_start_token_id,
            vision_end_token_id=cfg.vision_end_token_id, patch_size=vision.patch_size,
            temporal_patch_size=vision.temporal_patch_size, merge_size=vision.spatial_merge_size,
        )
    side = 4 * target.config.vision_config.patch_size
    inputs = processor(text=["describe"], images=[Image.new("RGB", (side, side), "teal")])
    reference = target.generate(**inputs, max_new_tokens=13, do_sample=False, eos_token_id=None, pad_token_id=0)
    draft = PEagleDraftModel(LlamaConfig(
        hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=4,
        num_hidden_layers=1, target_layer_ids=[2, 0, 1], mask_token_id=target.config.image_token_id - 1, block_size=5,
    )).eval()
    args = dict(target=target, input_ids=inputs.pop("input_ids"), target_kwargs=inputs, max_new_tokens=13,
                stop_token_ids=[], temperature=0, sequential_target_verification=True, return_stats=True)
    return draft, args, reference


def test_real_proposals_use_only_shifted_committed_prefixes(case):
    draft, args, reference = case
    target = args["target"]
    inputs = args["target_kwargs"]
    prompt = args["input_ids"]
    native = target.generate(
        input_ids=prompt, **inputs, max_new_tokens=13, do_sample=False, eos_token_id=None, pad_token_id=0,
        return_dict_in_generate=True, output_hidden_states=True,
    )
    # Include the cached decode steps so a drift in multimodal positions
    # cannot pass unnoticed merely because the greedy token IDs still match.
    expected = torch.cat([
        torch.cat([step[i + 1] for i in [2, 0, 1]], dim=-1) for step in native.hidden_states
    ], dim=1)
    lengths = []

    def check_inputs(module, values):
        embedding, features, depth = values
        n = features.size(1)
        lengths.append(n)
        assert 1 <= depth <= 4
        torch.testing.assert_close(embedding, target.get_input_embeddings()(reference[:, 1:n + 1]))
        torch.testing.assert_close(features, expected[:, :n])

    with draft.register_forward_pre_hook(check_inputs):
        result, stats = draft.spec_generate(**args)
    assert lengths[0] == prompt.size(1)
    assert torch.equal(result, reference)
    assert stats["target_forward_calls"] == 13
    assert stats["verify_steps"] == len(stats["acceptance_events"])
    assert all(stats[f"{phase}_seconds"] > 0 for phase in ("target_prefill", "target_verify", "draft"))
    assert torch.equal(draft.spec_generate(**{**args, "return_stats": False}), result)


@pytest.mark.parametrize("accepted", [0, 2, 4])
@pytest.mark.parametrize("budget", [0, 1, 3, 6, 13])
def test_sequential_commits_and_budget(monkeypatch, case, accepted, budget):
    draft, args, reference = case
    prompt = args["input_ids"].size(1)

    def propose(model, target, tokens, features, depth):
        n = tokens.size(1)
        assert torch.equal(tokens, reference[:, :n])
        assert features.size(1) == n - 1
        proposals = reference[0, n:n + depth].tolist()
        if accepted < depth:
            proposals[accepted] = (proposals[accepted] + 1) % target.config.text_config.vocab_size
        return proposals

    monkeypatch.setattr(decode, "_propose", propose)
    widths = []

    def record_width(module, values, kwargs):
        widths.append(kwargs["input_ids"].size(1))

    with args["target"].register_forward_pre_hook(record_width, with_kwargs=True):
        result, stats = draft.spec_generate(**{**args, "max_new_tokens": budget})
    assert widths == ([prompt] + [1] * (budget - 1) if budget else [])
    assert torch.equal(result, reference[:, :prompt + budget])
    assert stats["target_forward_calls"] == budget
    rounds = list(range(1, budget + 1, accepted + 1))
    assert stats["verify_steps"] == len(rounds)
    assert stats["acceptance_events"] == [
        {"generated_position": position, "draft_tokens": min(budget - position, 4),
         "accepted_tokens": min(budget - position, accepted)} for position in rounds
    ]
    assert stats["accepted_tokens"] == budget - len(rounds)
    assert stats["draft_tokens"] == sum(min(4, budget - position) for position in rounds)


@pytest.mark.parametrize(("eos_index", "reject"), [(0, False), (2, False), (2, True)])
def test_first_or_accepted_or_corrected_stop(monkeypatch, case, eos_index, reject):
    draft, args, reference = case
    prompt = args["input_ids"].size(1)
    generated = reference[0, prompt:].tolist()
    stop = generated[eos_index]
    assert generated.index(stop) == eos_index

    def propose(model, target, tokens, features, depth):
        proposals = generated[1:depth + 1]
        if reject:
            proposals[eos_index - 1] = (stop + 1) % target.config.text_config.vocab_size
        return proposals

    monkeypatch.setattr(decode, "_propose", propose)
    result, stats = draft.spec_generate(**{**args, "stop_token_ids": [stop]})
    assert torch.equal(result, reference[:, :prompt + eos_index + 1])
    assert stats["target_forward_calls"] == eos_index + 1
    assert stats["draft_tokens"] == eos_index
    assert stats["accepted_tokens"] == eos_index - int(reject)


def test_unsupported_requests_fail_before_prefill(case, monkeypatch):
    draft, args, _ = case
    inputs = args["target_kwargs"]
    for overrides in (
        {"sequential_target_verification": False},
        {"strict_parallel_margin": 2.0},
        {"temperature": 0.2},
        {"input_ids": args["input_ids"].expand(2, -1)},
        {"target_kwargs": {}},
        {"target_kwargs": {**inputs, "mm_token_type_ids": None}},
        {"target_kwargs": {**inputs, "image_grid_thw": inputs["image_grid_thw"].expand(2, -1)}},
        {"target_kwargs": {**inputs, "attention_mask": torch.zeros_like(args["input_ids"])}},
    ):
        with pytest.raises(ValueError, match="P-EAGLE"):
            draft.spec_generate(**{**args, **overrides})
    monkeypatch.setattr(args["target"].config, "model_type", "qwen3_vl_moe")
    with pytest.raises(ValueError, match="dense Qwen3-VL"):
        draft.spec_generate(**args)
