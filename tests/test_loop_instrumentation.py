"""Training-loop measurement and control: stop_at_step, forks, timing windows, validation hook."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_resume import _CONTRACT, _tiny_module, _TinyDataset
from vlm_dflash.dflash.train import run_training_loop


def _cfg(**train):
    cfg = {
        "train": {
            "micro_batch_size": 2,
            "grad_accumulation_steps": 2,
            "num_epochs": 1,
            "lr": 1e-3,
            "log_every_steps": 0,
            "max_grad_norm": 1.0,
            "warmup_ratio": 0.1,
            "min_lr_ratio": 0.1,
            "draft_dtype": "float32",
        }
    }
    cfg["train"].update(train)
    return cfg


def _run(cfg, *, resume_state=None, sink=None, log_path=None, hook=None, save_every=2):
    return run_training_loop(
        _tiny_module(),
        _TinyDataset(n=24),
        cfg,
        _CONTRACT,
        torch.device("cpu"),
        total_steps=6,
        seed=11,
        shuffle=True,
        log_path=log_path,
        resume_state=resume_state,
        on_checkpoint=sink,
        save_every=save_every,
        validation_hook=hook,
    )


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_stop_at_step_writes_state_and_measurement_fields(tmp_path):
    saved = []
    log_path = tmp_path / "train_log.jsonl"
    out = _run(_cfg(stop_at_step=3), sink=saved.append, log_path=log_path)
    assert out["summary"]["completed_step"] == 3
    assert out["summary"]["stopped_at_step"] == 3
    assert saved[-1]["step"] == 3 and saved[-1]["consumed_samples"] == 3 * 4
    rows = _rows(log_path)
    assert [row["step"] for row in rows] == [1, 2, 3]
    for row in rows:
        assert row["update_s"] > 0 and row["samples"] == 4
        assert row["w_microbatches"] == 2
        assert row["w_allocated_rows"] >= row["w_kept_rows"] >= row["w_effective_positions"] > 0
        assert row["w_student_head_rows"] == row["w_allocated_rows"]
    # The checkpoint written after update 2 is aux time inside update 3's interval.
    assert rows[2]["aux_s"] > 0 and rows[0]["aux_s"] == rows[1]["aux_s"] == 0
    assert out["summary"]["instrument"]["checkpoint_s"] > 0


def test_stop_at_zero_writes_the_initial_state():
    saved = []
    out = _run(_cfg(stop_at_step=0), sink=saved.append)
    assert out["summary"]["completed_step"] == 0
    assert [state["step"] for state in saved] == [0]


def test_fork_reproduces_the_uninterrupted_continuation():
    states = {}
    full = _run(_cfg(), sink=lambda state: states.setdefault(state["step"], state))
    fork = copy.deepcopy(states[2])
    fork["fork"] = True
    forked = _run(_cfg(), resume_state=fork)
    assert [row["step"] for row in forked["history"]] == [3, 4, 5, 6]
    for mine, ref in zip(forked["history"], full["history"][2:]):
        assert mine["loss"] == pytest.approx(ref["loss"], abs=1e-9)


def test_fork_into_another_micro_batch_keeps_the_data_position(tmp_path):
    states = {}
    _run(_cfg(), sink=lambda state: states.setdefault(state["step"], state))
    fork = copy.deepcopy(states[2])
    fork["fork"] = True
    log_path = tmp_path / "train_log.jsonl"
    out = _run(_cfg(micro_batch_size=4, grad_accumulation_steps=1), resume_state=fork, log_path=log_path)
    rows = _rows(log_path)
    # 8 consumed samples = 2 micro-batches of 4; every later update adds one.
    assert [row["consumed_microbatches"] for row in rows] == [3, 4, 5, 6]
    assert out["summary"]["completed_step"] == 6
    bad = copy.deepcopy(states[2])
    bad["fork"] = True
    bad["consumed_samples"] = 6
    with pytest.raises(ValueError, match="whole number"):
        _run(_cfg(micro_batch_size=4, grad_accumulation_steps=1), resume_state=bad)


def test_timing_windows_and_segments(tmp_path):
    log_path = tmp_path / "train_log.jsonl"
    _run(_cfg(timing_windows=[[1, 4]], timing_segment_every=2), log_path=log_path, save_every=0)
    windows = _rows(tmp_path / "timing_windows.jsonl")
    assert len(windows) == 1
    window = windows[0]
    assert (window["start_step"], window["stop_step"], window["updates"], window["samples"]) == (1, 4, 3, 12)
    assert window["wall_s"] > 0 and window["synchronized"]
    assert window["workload"]["microbatches"] == 6
    segments = _rows(tmp_path / "timing_segments.jsonl")
    assert [(s["start_step"], s["stop_step"]) for s in segments] == [(0, 2), (2, 4), (4, 6)]


def test_validation_hook_boundaries():
    calls = []
    _run(_cfg(), hook=lambda step, epoch_end, final: calls.append((step, epoch_end, final)), save_every=0)
    assert calls[0] == (0, False, False)
    assert [call[0] for call in calls if not call[1]] == [0, 1, 2, 3, 4, 5, 6]
    assert calls[-1] == (6, False, True)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
))])
def test_deferred_step_metrics_overlap_fetch_and_keep_timing_and_checkpoint_rows(tmp_path, device):
    def run(defer):
        path = tmp_path / str(defer) / "train_log.jsonl"
        path.parent.mkdir()
        before_fetch = {}
        saves = {}

        class TracedDataset(_TinyDataset):
            def __getitem__(self, index):
                before_fetch[index] = [row["step"] for row in _rows(path)] if path.exists() else []
                return super().__getitem__(index)

        result = run_training_loop(
            _tiny_module(), TracedDataset(n=10),
            _cfg(grad_accumulation_steps=1, defer_step_metrics=defer, offline_anchor_counts=True,
                 timing_windows=[[0, 3]]),
            _CONTRACT, torch.device(device), total_steps=4, seed=11, shuffle=False, log_path=path,
            on_checkpoint=lambda state: saves.setdefault(state["step"], state), save_every=2,
        )
        return result, before_fetch, saves, _rows(path)

    eager, eager_fetches, _, eager_rows = run(False)
    delayed, delayed_fetches, saves, delayed_rows = run(True)
    assert eager_fetches[2] == [1] and delayed_fetches[2] == []
    assert delayed_fetches[4] == [1, 2]  # Checkpoint boundary.
    assert delayed_fetches[6] == [1, 2, 3]  # Timing window boundary.
    rtol = 4 * torch.finfo(torch.float32).eps if device == "cuda" else 0
    for expected, actual in zip(eager["history"], delayed["history"], strict=True):
        assert actual == pytest.approx(expected, rel=rtol, abs=0)
    assert [row["step"] for row in delayed_rows] == [1, 2, 3, 4]
    assert [row["w_effective_positions"] for row in delayed_rows] == [
        row["w_effective_positions"] for row in eager_rows
    ]
    eager_window, = eager["summary"]["instrument"]["windows"]
    delayed_window, = delayed["summary"]["instrument"]["windows"]
    assert delayed_window["workload"] == eager_window["workload"]
    assert saves[2]["history"] == delayed["history"][:2]
    assert saves[4]["history"] == delayed["history"]
    for name, expected in eager["final_state"]["master"].items():
        torch.testing.assert_close(delayed["final_state"]["master"][name], expected, rtol=0, atol=rtol)


def test_deferred_step_metrics_preserve_completed_update_when_next_fetch_fails(tmp_path):
    class BrokenDataset(_TinyDataset):
        def __getitem__(self, index):
            if index == 2:
                raise OSError("next feature shard is unavailable")
            return super().__getitem__(index)

    path = tmp_path / "train_log.jsonl"
    with pytest.raises(OSError, match="next feature shard"):
        run_training_loop(
            _tiny_module(), BrokenDataset(n=4), _cfg(grad_accumulation_steps=1, defer_step_metrics=True),
            _CONTRACT, torch.device("cpu"), total_steps=2, seed=11, shuffle=False, log_path=path,
        )
    completed, = _rows(path)
    assert completed["step"] == 1 and completed["consumed_microbatches"] == 1


@pytest.mark.parametrize("stop_at_step", [None, 1])
def test_deferred_step_metrics_include_final_read_in_training_time(monkeypatch, stop_at_step):
    from vlm_dflash.dflash import instrument, train

    now = 0.0
    clock = SimpleNamespace(time=lambda: now, perf_counter=lambda: now)
    monkeypatch.setattr(train, "time", clock)
    monkeypatch.setattr(instrument, "time", clock)
    original_step = train._step_with_master_weights

    class TimedNorm:
        def __init__(self, norm):
            self.norm = norm

        def __float__(self):
            nonlocal now
            now += 0.12
            return float(self.norm)

    def step(*args, **kwargs):
        return TimedNorm(original_step(*args, **kwargs))

    monkeypatch.setattr(train, "_step_with_master_weights", step)
    result = run_training_loop(
        _tiny_module(), _TinyDataset(n=6),
        _cfg(grad_accumulation_steps=1, defer_step_metrics=True, stop_at_step=stop_at_step),
        _CONTRACT, torch.device("cpu"), total_steps=2 if stop_at_step else 1, seed=11, shuffle=False,
    )
    assert result["summary"]["epoch_wall_seconds"] == [0.12]
    assert result["summary"]["instrument"]["training_s"] == 0.12


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
))])
def test_offline_anchor_counts_preserve_ragged_updates_and_window_counts(tmp_path, device):
    def run(use_counts):
        module = _tiny_module()
        module.anchor_layout = "compact"
        module.ce_chunk_size = 32
        data = _TinyDataset(n=5)
        data.items[1]["loss_mask"].zero_()[9:12] = 0.75
        data.items[2]["loss_mask"].zero_()
        data.items[4]["loss_mask"].zero_()
        seen = []
        module.register_forward_pre_hook(lambda _, _args, kwargs: seen.append(kwargs.get("anchor_counts")),
                                         with_kwargs=True)
        log_path = tmp_path / str(use_counts) / "train_log.jsonl"
        log_path.parent.mkdir()
        out = run_training_loop(
            module, data, _cfg(offline_anchor_counts=use_counts, feature_mode="Offline", timing_windows=[[0, 2]]),
            _CONTRACT, torch.device(device), total_steps=2, seed=11, shuffle=False, log_path=log_path,
        )
        return out, seen, [{k: v for k, v in row.items() if k.startswith("w_")} for row in _rows(log_path)]

    reference, _, ref_work = run(False)
    planned, counts, plan_work = run(True)
    assert counts[:3] == [(33, 3), (0, 33), (0,)]
    assert planned["history"] == reference["history"]
    assert planned["skipped_batches"] == reference["skipped_batches"] == 1
    assert plan_work == ref_work
    assert planned["summary"]["instrument"]["windows"][0]["workload"] == (
        reference["summary"]["instrument"]["windows"][0]["workload"]
    )
    # On CUDA the reference training path itself can vary at FP32 roundoff.
    # RNG and logs must still match.
    torch.testing.assert_close(planned["final_state"]["torch_rng_state"], reference["final_state"]["torch_rng_state"])
    for actual, expected in zip(planned["final_state"]["cuda_rng_states"] or [],
                                reference["final_state"]["cuda_rng_states"] or [], strict=True):
        assert torch.equal(actual, expected)
    atol = 4 * torch.finfo(torch.float32).eps if device == "cuda" else 0
    for name, expected in reference["final_state"]["master"].items():
        torch.testing.assert_close(planned["final_state"]["master"][name], expected, rtol=0, atol=atol)


def test_update_boundary_loss_check_refuses_nonfinite_microbatch():
    module = _tiny_module()
    forwards = []

    def poison_first_loss(_module, _args, output):
        forwards.append(1)
        if len(forwards) == 1:
            output.loss = output.loss * float("nan")

    module.register_forward_hook(poison_first_loss)
    before = {name: parameter.detach().clone() for name, parameter in module.draft_model.named_parameters()}
    saves = []
    with pytest.raises(RuntimeError, match="Non-finite training loss at step 0"):
        run_training_loop(
            module, _TinyDataset(n=4), _cfg(check_loss_at_update=True), _CONTRACT,
            torch.device("cpu"), total_steps=1, seed=11, shuffle=False, on_checkpoint=saves.append,
        )
    assert len(forwards) == 2
    assert not saves
    for name, parameter in module.draft_model.named_parameters():
        assert parameter.grad is None
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    retried = run_training_loop(
        module, _TinyDataset(n=4), _cfg(check_loss_at_update=True), _CONTRACT,
        torch.device("cpu"), total_steps=1, seed=11, shuffle=False,
    )
    assert all(parameter.isfinite().all() for parameter in retried["final_state"]["master"].values())


def test_default_forward_preserves_existing_anchor_overrides(monkeypatch):
    module = _tiny_module()
    prepare = module._prepare_block_inputs
    sample = module._sample_anchor_positions

    def old_prepare(input_ids, loss_mask, *, position_ids, seq_lens, doc_remaining, causal, anchor_table, defer_mask):
        return prepare(input_ids, loss_mask, position_ids=position_ids, seq_lens=seq_lens,
                       doc_remaining=doc_remaining, causal=causal, anchor_table=anchor_table, defer_mask=defer_mask)

    def old_sample(seq_len, loss_mask, device, doc_remaining=None):
        return sample(seq_len, loss_mask, device, doc_remaining=doc_remaining)

    monkeypatch.setattr(module, "_prepare_block_inputs", old_prepare)
    monkeypatch.setattr(module, "_sample_anchor_positions", old_sample)
    out = run_training_loop(module, _TinyDataset(n=4), _cfg(), _CONTRACT,
                            torch.device("cpu"), total_steps=1, seed=11, shuffle=False)
    assert len(out["history"]) == 1


def test_cuda_layer_compile_keeps_checkpoint_names_and_statistics(monkeypatch):
    from vlm_dflash.dflash.chunked_attention import AttentionRuntimeStats
    from vlm_dflash.dflash.factory import build_trainer_module
    from vlm_dflash.training_plan import training_plan_digest

    tiny = _tiny_module()
    calls, disabled = [], []
    monkeypatch.setattr(torch.nn.Module, "compile", lambda layer, **kwargs: calls.append((layer, kwargs)))

    def outside_graph(fn):
        disabled.append(fn)

        def wrapped(*args, **kwargs):
            return fn(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(torch.compiler, "disable", outside_graph)
    cfg = {"drafter": {"mask_token_id": 255, "block_size": 8}, "train": {"device": "cuda:0"}}
    config = tiny.draft_model.config
    config._attn_implementation = "flex_attention"
    eager = build_trainer_module(config, _CONTRACT, cfg, tiny.embed_tokens.weight)
    assert not calls and not disabled
    baseline_plan = training_plan_digest(cfg, "dflash")
    cfg["train"]["compile_draft_layers"] = True
    compiled = build_trainer_module(config, _CONTRACT, cfg, tiny.embed_tokens.weight)
    assert calls == [(layer, {"dynamic": True}) for layer in compiled.draft_model.layers]
    assert disabled == [AttentionRuntimeStats.record]
    wrappers = set()
    for layer in compiled.draft_model.layers:
        stats = layer.self_attn.attention_runtime_stats
        wrappers.add(stats.record.__func__)
        stats.record({"effective_backend": "flex_attention"})
        assert stats.snapshot()["completed_attention_calls"] == 1
    assert len(wrappers) == 1
    assert list(compiled.draft_model.state_dict()) == list(eager.draft_model.state_dict())
    assert training_plan_digest(cfg, "dflash") != baseline_plan


def test_feature_replay_reproduces_the_recorded_updates(tmp_path):
    states = {}
    _run(_cfg(), sink=lambda state: states.setdefault(state["step"], state))
    record = copy.deepcopy(states[2])
    record["fork"] = True
    replay_dir = tmp_path / "replay"
    recorded = _run(_cfg(feature_replay={"mode": "record", "dir": str(replay_dir), "microbatches": 8}),
                    resume_state=record)
    assert len(list(replay_dir.glob("mb*.pt"))) == 8
    replay = copy.deepcopy(states[2])
    replay["fork"] = True
    replayed = _run(_cfg(feature_replay={"mode": "replay", "dir": str(replay_dir)}), resume_state=replay)
    for mine, ref in zip(replayed["history"], recorded["history"]):
        assert mine["loss"] == pytest.approx(ref["loss"], abs=1e-9)


def test_resume_trims_timing_records_past_the_checkpoint(tmp_path):
    from vlm_dflash.dflash.train import _reconcile_train_log

    path = tmp_path / "timing_segments.jsonl"
    rows = [{"start_step": 0, "stop_step": 250}, {"start_step": 250, "stop_step": 500},
            {"start_step": 500, "stop_step": 750}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    _reconcile_train_log(path, 500, step_key="stop_step")
    assert [json.loads(line)["stop_step"] for line in path.read_text().splitlines()] == [250, 500]
    assert json.loads((tmp_path / "timing_segments.uncommitted.jsonl").read_text())["stop_step"] == 750
