"""Regression tests for the eval checkpoint selection / gate wiring.

A previous edit left the checkpoint loop body unreachable, so the eval wrote an
empty ``runs`` mapping and reported ``token_exact: True`` vacuously. These tests
pin the guards that make that impossible to miss: an empty checkpoint list is
rejected up front, and a result that does not cover every requested checkpoint
is never written.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_dflash.eval.run import assert_all_checkpoints_evaluated, checkpoint_names_from_config


def test_checkpoint_names_rejects_empty_list():
    with pytest.raises(ValueError, match="checkpoints is empty"):
        checkpoint_names_from_config({"checkpoints": []})


def test_checkpoint_names_defaults_and_coerces():
    assert checkpoint_names_from_config({}) == ["ckpt_final.pt", "ckpt_init.pt"]
    assert checkpoint_names_from_config({"checkpoints": ["ckpt_final.pt"]}) == ["ckpt_final.pt"]


def test_partial_eval_is_rejected():
    names = ["ckpt_final.pt", "ckpt_init.pt"]
    with pytest.raises(RuntimeError, match="refusing to write a partial eval result"):
        assert_all_checkpoints_evaluated({"ckpt_final.pt": {"token_exact": True}}, names)
    with pytest.raises(RuntimeError, match="refusing to write a partial eval result"):
        assert_all_checkpoints_evaluated({}, names)
    assert_all_checkpoints_evaluated({name: {"token_exact": True} for name in names}, names)


def test_target_wall_timer_synchronizes_before_and_after_generation(monkeypatch, tmp_path):
    import torch
    from PIL import Image
    from vlm_dflash import runtime
    from vlm_dflash.eval import run

    Image.new("RGB", (4, 4)).save(tmp_path / "image.png")
    events = []
    monkeypatch.setattr(run, "encode_prompt", lambda *a: {"input_ids": torch.tensor([[1]])})
    monkeypatch.setattr(runtime, "synchronize", lambda device: events.append("sync"))

    def clock():
        events.append("clock")
        return float(len(events))

    monkeypatch.setattr(run.time, "perf_counter", clock)

    class Model:
        def generate(self, **kwargs):
            events.append("generate")
            return torch.tensor([[1, 2]])

    result = run.prepare_prompts(
        Model(), None, [{"images": ["image.png"], "conversations": [{"from": "human", "value": "describe"}]}], tmp_path,
        max_new_tokens=1, device=torch.device("cpu"),
    )
    assert result[0]["tokens"] == [2]
    assert events == ["sync", "clock", "generate", "sync", "clock"]


def test_multiturn_eval_encodes_one_bos_and_ends_at_last_user(tmp_path):
    from types import SimpleNamespace

    import torch
    from PIL import Image
    from vlm_dflash.eval.run import prepare_prompts

    class Processor:
        tokenizer = SimpleNamespace(bos_token="<bos>")

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert [m["role"] for m in messages] == ["user", "assistant", "user"]
            assert messages[1]["content"] == "A truck."
            assert messages[-1]["content"] == [{"type": "text", "text": "Which color?"}]
            assert add_generation_prompt and not tokenize
            return "<bos>chat"

        def __call__(self, *, text, images, add_special_tokens, return_tensors):
            assert text == ["<bos>chat"] and not add_special_tokens
            assert len(images) == 1 and images[0].size == (4, 4)
            return {"input_ids": torch.tensor([[1, 2]])}

    Image.new("RGB", (4, 4)).save(tmp_path / "image.png")
    row = {"images": ["image.png"], "conversations": [
        {"from": "human", "value": "<image> What is shown?"}, {"from": "gpt", "value": "A truck."},
        {"from": "human", "value": "Which color?"}, {"from": "gpt", "value": "Red."},
    ]}
    model = SimpleNamespace(generate=lambda **kwargs: torch.tensor([[1, 2, 3]]))
    prompt, = prepare_prompts(model, Processor(), [row], tmp_path, max_new_tokens=1, device=torch.device("cpu"))
    assert prompt["prompt_len"] == 2 and prompt["tokens"] == [3]


@pytest.mark.parametrize("sample_from_anchor", [False, True])
def test_warm_start_eval_baseline_reports_checkpoint_provenance(monkeypatch, tmp_path, sample_from_anchor):
    from types import SimpleNamespace

    import torch

    from vlm_dflash.eval import run

    model = torch.nn.Linear(1, 1)
    draft = torch.nn.Linear(1, 1)
    draft.sample_from_anchor = sample_from_anchor
    monkeypatch.setattr(run, "adapter_for_model", lambda model: object())
    algorithm = SimpleNamespace(
        configure_verify_backend=lambda enabled: None,
        load_decoder=lambda path: (draft, {"step": 75000}),
    )
    results, _, _, _ = run.run_checkpoints(
        model, tmp_path, {}, {}, [],
        algorithm=algorithm, checkpoint_names=["ckpt_init.pt"], verification="sequential",
        strict_parallel_margin=None, verify_backend="parity", block_size=8,
        draft_dtype=torch.float32, max_new_tokens=1, stop_ids=set(),
    )
    initial = results["ckpt_init.pt"]
    assert initial["role"] == "acceptance baseline (initial checkpoint)"
    assert initial["checkpoint_step"] == 75000
    assert len(initial["per_slot_acceptance"]) == (8 if sample_from_anchor else 7)


def test_target_only_summary_reports_per_sample_rates():
    from vlm_dflash.eval.run import target_only_summary

    prompts = [
        {"id": "a", "prompt_len": 5, "tokens": [1, 2, 3], "wall_seconds": 1.5},
        {"id": "b", "prompt_len": 7, "tokens": [4, 5], "wall_seconds": 0.5},
        {"id": "c", "prompt_len": 9, "tokens": [], "wall_seconds": 0.0},
    ]
    summary = target_only_summary(prompts)
    assert summary["mean_new_tokens"] == pytest.approx(5 / 3)
    assert summary["wall_seconds_per_sample"] == pytest.approx(2 / 3)
    assert summary["decode_tokens_per_second"] == pytest.approx(5 / 2)
    assert [row["decode_tokens_per_second"] for row in summary["per_sample"]] == [2.0, 4.0, None]
    assert summary["per_sample"][0] == {
        "id": "a", "prompt_len": 5, "new_tokens": 3, "wall_seconds": 1.5, "decode_tokens_per_second": 2.0,
    }
    assert target_only_summary([]) == {
        "mean_new_tokens": None,
        "wall_seconds_per_sample": None,
        "decode_tokens_per_second": None,
        "per_sample": [],
    }
