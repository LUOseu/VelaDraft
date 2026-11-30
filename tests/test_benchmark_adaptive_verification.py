"""Exercise the live-width benchmark against the real tiny HF target."""

import json
from types import SimpleNamespace

import pytest
import torch

from tests.test_branch_scoring import _tiny_model, _two_image_trunk
from tests.test_shared_visual_proposer import tiny_draft
from vlm_dflash.adapters import adapter_for_model
from vlm_dflash.serving.visual_round import VisualRoundConfig


@torch.inference_mode()
def test_live_verifier_profile_measures_the_first_real_forward_for_each_fixed_width():
    from scripts.benchmark_adaptive_verification import _profile_live_verifier

    model, draft, inputs = _tiny_model(), tiny_draft(), _two_image_trunk()
    prefix = inputs["input_ids"].size(1)
    prompt = {"id": "fixture", "inputs": inputs, "prompt_len": prefix}
    observed = _profile_live_verifier(
        model, draft, adapter_for_model(model), prompt, device=torch.device("cpu"), max_width=2, repeats=2,
        verification={"sequential_target_verification": False},
        live_options={"borrowed_visual_layers": (2, 0), "visual_round_config": VisualRoundConfig((0, 2), 3, 1)},
    )
    assert sorted(observed) == [0, 1, 2]
    for width, repeats in observed.items():
        assert len(repeats) == 2
        for calls in repeats:
            call, = calls
            assert call["prefix_tokens"] == prefix and call["query_tokens"] == width + 1
            assert call["seconds"] > 0


@torch.inference_mode()
@pytest.mark.parametrize("compare_round_overhead", [False, True])
def test_live_benchmark_serializes_disjoint_calibration_and_all_exact_rollout_arms(
    tmp_path, monkeypatch, compare_round_overhead,
):
    from scripts import benchmark_adaptive_verification as bench
    from vlm_dflash.utils import write_json, write_jsonl

    data = tmp_path / "data"
    data.mkdir()
    (data / "cal.png").write_bytes(b"calibration media bytes")
    (data / "eval.png").write_bytes(b"held-out media bytes")
    write_json(data / "meta.json", {"media_dir": "."})
    write_jsonl(data / "data.jsonl", [{"id": "cal", "images": ["cal.png"]}])
    write_jsonl(data / "val.jsonl", [{"id": "eval", "images": ["eval.png"]}])

    model, draft = _tiny_model(), tiny_draft()

    def prepare(target, processor, rows, media, *, max_new_tokens, device, label):
        prompts = []
        for row in rows:
            inputs = _two_image_trunk()
            if row["id"] == "eval":
                inputs["input_ids"][0, 0] = 6
            prefix = inputs["input_ids"].size(1)
            exact = target.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    eos_token_id=None, pad_token_id=0)
            prompts.append({"id": row["id"], "inputs": inputs, "prompt_len": prefix,
                            "tokens": exact[0, prefix:].tolist(), "wall_seconds": 0.01})
        return prompts

    monkeypatch.setattr(bench, "prepare_prompts", prepare)
    args = SimpleNamespace(
        dataset_run=tmp_path, calibration=1, profile_images=1, limit=1, profile_repeats=1,
        repeats=1, warmup=0, context_bucket_size=64, verification_mode="parallel", new_tokens=4,
        target_layer_ids=[2, 0], visual_layer_ids=[0, 2], visual_top_k=3, visual_sinks=1, visual_key_chunk=4,
        min_at_risk=1, config=tmp_path / "fixture.yml", output=tmp_path / "result.json", set=[],
        compare_round_overhead=compare_round_overhead,
    )
    assert bench._run_live_visual(args, model, draft, None, torch.device("cpu"), "fixture", None) == 0
    report = json.loads(args.output.read_text())
    assert report["complete"] and report["passed"] and report["data"]["train_validation_image_overlap"] == 0
    assert report["calibration"][0]["id"] == report["raw_verifier_profiles"][0]["id"] == "cal"
    heldout, = report["heldout"]
    pair, = heldout["pairs"]
    assert heldout["id"] == "eval"
    adaptive = ["borrowed_live_adaptive"]
    if compare_round_overhead:
        adaptive.append("borrowed_live_adaptive_round")
        assert report["round_cost_profiles"]
    arms = set(bench.LIVE_ARMS) | set(adaptive)
    assert set(pair["order"]) == arms
    assert all(pair[arm]["tokens"] == heldout["target_tokens"] for arm in arms)
    for arm in adaptive:
        schedule = pair[arm]["schedule"]
        events = pair[arm]["acceptance_events"]
        assert schedule
        assert all(row["selected_width"] == ev["draft_tokens"] for row, ev in zip(schedule, events, strict=True))
