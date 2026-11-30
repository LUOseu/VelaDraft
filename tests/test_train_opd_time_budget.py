"""Time-budgeted training through the OPD CLI with a real CPU decoder."""

from types import SimpleNamespace

import pytest
import torch

from tests.test_train_opd_gdn import hybrid_inputs
from vlm_dflash.cli import main
from vlm_dflash.dflash import train_opd
from vlm_dflash.utils import read_json, read_jsonl, write_jsonl


def _set_update_clock(monkeypatch, *durations):
    # Gaps between updates represent writing/logging overhead outside the timer.
    ticks = iter(tick for start, duration in enumerate(durations, 1) for tick in (100 * start, 100 * start + duration))
    monkeypatch.setattr(train_opd, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))


@pytest.mark.parametrize("moe", [False])
def test_time_budget_stops_after_the_crossing_update_and_exports_shared_weights(hybrid_inputs, tmp_path, monkeypatch):
    _set_update_clock(monkeypatch, 2.0, 3.5)
    run_dir = tmp_path / "timed"
    args = hybrid_inputs + ["--run-dir", str(run_dir), "--steps", "4", "--save-every", "1", "--time-budget-seconds", "5",
                            "--time-milestones-seconds", "5", "1", "4", "9", "5"]
    assert main(args) == 0

    output = run_dir / "train"
    records = read_jsonl(output / "train_log.jsonl")
    assert [record["wall_seconds"] for record in records] == [2, 3.5]
    assert [record["completed_update_wall_seconds"] for record in records] == [2, 5.5]
    assert [record["cursor"] for record in records] == [2, 4]
    assert all(micro["branch_rows"] == 4 for record in records for micro in record["micro_batches"])
    summary = read_json(output / "train_summary.json")
    assert summary["run"]["options"]["steps"] == 4
    assert summary["stop_reason"] == "time_budget"
    assert (summary["stopped_at"], summary["completed_update_wall_seconds"]) == (2, 5.5)
    assert (summary["time_budget_seconds"], summary["time_budget_overshoot_seconds"]) == (5, 0.5)

    milestones = summary["time_milestones"]
    assert milestones == [item for record in records for item in record["time_milestones"]]
    assert [(item["target_seconds"], item["step"], item["overshoot_seconds"]) for item in milestones] == [
        (1, 1, 1), (4, 2, 1.5), (5, 2, 0.5),
    ]
    first, second = [output / name for name in ("ckpt_step0000001.pt", "ckpt_step0000002.pt")]
    assert sorted(output.glob("ckpt_step*.pt")) == [first, second]
    assert [item["checkpoint"] for item in milestones] == [first.name, second.name, second.name]
    assert (output / "ckpt_final.pt").samefile(second)
    assert torch.load(first, weights_only=True)["step"] == 1
    assert torch.load(second, weights_only=True)["time_milestones"] == milestones[1:]

    _set_update_clock(monkeypatch)
    assert main(args + ["--resume"]) == 0
    assert read_jsonl(output / "train_log.jsonl") == records
    assert read_json(output / "train_summary.json") == summary


@pytest.mark.parametrize("moe", [False])
def test_timed_resume_trims_rolled_back_time_and_preserves_the_update_trajectory(hybrid_inputs, tmp_path, monkeypatch):
    common = hybrid_inputs + ["--steps", "4"]
    baseline = tmp_path / "baseline"
    _set_update_clock(monkeypatch, 1, 1, 1)
    assert main(common + ["--run-dir", str(baseline), "--stop-after", "3"]) == 0

    run_dir = tmp_path / "resumed"
    output = run_dir / "train"
    base_args = common + ["--run-dir", str(run_dir)]
    _set_update_clock(monkeypatch, 2)
    assert main(base_args + ["--stop-after", "1"]) == 0
    state_file = output / "opd_last.pt"
    state = torch.load(state_file, weights_only=True)
    del state["completed_update_wall_seconds"]
    torch.save(state, state_file)
    log_file = output / "train_log.jsonl"
    records = read_jsonl(log_file)
    del records[0]["completed_update_wall_seconds"]
    write_jsonl(log_file, records)

    resumed = base_args + ["--resume", "--time-budget-seconds", "8", "--time-milestones-seconds", "4", "8"]
    save = train_opd._atomic_save
    rolled_back = output / "ckpt_step0000002.pt"

    def interrupt_after_export(payload, path):
        save(payload, path)
        if path == rolled_back:
            raise RuntimeError("interrupted after exporting step 2")

    with monkeypatch.context() as patch:
        _set_update_clock(patch, 3)
        patch.setattr(train_opd, "_atomic_save", interrupt_after_export)
        with pytest.raises(RuntimeError, match="interrupted after exporting step 2"):
            main(resumed)
    assert rolled_back.is_file()
    assert torch.load(state_file, weights_only=True)["step"] == 1

    _set_update_clock(monkeypatch, 1, 5)
    assert main(resumed) == 0
    final = torch.load(output / "ckpt_final.pt", weights_only=True)
    reference = torch.load(baseline / "train" / "ckpt_final.pt", weights_only=True)
    assert final["step"] == reference["step"] == 3
    assert final["on_policy_training"] == reference["on_policy_training"]
    assert all(torch.equal(value, reference["model"][name]) for name, value in final["model"].items())
    records = read_jsonl(log_file)
    reference_records = read_jsonl(baseline / "train" / "train_log.jsonl")
    for key in ("step", "cursor", "lr", "grad_norm", "micro_batches"):
        assert [r[key] for r in records] == [r[key] for r in reference_records]
    assert [r["completed_update_wall_seconds"] for r in records[1:]] == [3, 8]
    assert read_jsonl(output / "train_log.uncommitted.jsonl")[0]["completed_update_wall_seconds"] == 5
    assert not rolled_back.exists()
    summary = read_json(output / "train_summary.json")
    assert summary["stop_reason"] == "time_budget"
    assert summary["time_budget_overshoot_seconds"] == 0
    assert [item["checkpoint"] for item in summary["time_milestones"]] == ["ckpt_step0000003.pt"] * 2


@pytest.mark.parametrize("moe", [False])
def test_weights_only_matches_complete_update_trajectory_and_milestones(hybrid_inputs, tmp_path, monkeypatch):
    common = hybrid_inputs + ["--steps", "4", "--time-budget-seconds", "3", "--time-milestones-seconds", "1", "3"]
    complete, light = tmp_path / "complete", tmp_path / "light"
    for destination, extra in ((complete, []), (light, ["--save-weights-only"])):
        _set_update_clock(monkeypatch, 1, 2)
        assert main(common + ["--run-dir", str(destination)] + extra) == 0
    saved, weights_only = complete / "train", light / "train"
    assert read_jsonl(saved / "train_log.jsonl") == read_jsonl(weights_only / "train_log.jsonl")
    a, b = [torch.load(path / "ckpt_final.pt", weights_only=True) for path in (saved, weights_only)]
    assert a["step"] == b["step"] == 2
    assert a["training_plan_digest"] == b["training_plan_digest"]
    assert all(torch.equal(tensor, b["model"][name]) for name, tensor in a["model"].items())
    assert b["on_policy_training"]["checkpoint_policy"] == "weights_only"
    assert (weights_only / "ckpt_init.pt").is_file()
    assert (weights_only / "ckpt_final.pt").samefile(weights_only / "ckpt_step0000002.pt")
    assert not (weights_only / "opd_last.pt").exists()
    full_note, light_note = [read_json(path / "train_summary.json") for path in (saved, weights_only)]
    assert full_note["checkpoint_bytes"]["resume_state"] == (saved / "opd_last.pt").stat().st_size
    assert light_note["checkpoint_bytes"]["resume_state"] == 0
    assert light_note["checkpoint_bytes"]["final_weights"] == (weights_only / "ckpt_final.pt").stat().st_size
    with pytest.raises(FileNotFoundError, match="OPD resume state"):
        main(common + ["--run-dir", str(light), "--resume"])


@pytest.mark.parametrize("other", [["--resume"], ["--save-every", "1"]])
def test_weights_only_rejects_resume_state_options_before_loading(tmp_path, other):
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="--save-weights-only"):
        main(["train-opd", "--config", "unused", "--dataset-run", "unused", "--checkpoint", "unused",
              "--run-dir", str(output), "--steps", "2", "--save-weights-only", *other])
    assert not output.exists()


@pytest.mark.parametrize("flag,value", [
    ("--time-budget-seconds", "0"), ("--time-budget-seconds", "inf"),
    ("--time-milestones-seconds", "-1"), ("--time-milestones-seconds", "nan"),
])
def test_opd_time_options_require_positive_finite_seconds(tmp_path, flag, value):
    run_dir = tmp_path / "invalid"
    with pytest.raises(ValueError, match=flag):
        main(["train-opd", "--config", "unused", "--dataset-run", "unused", "--checkpoint", "unused",
              "--run-dir", str(run_dir), "--steps", "2", flag, value])
    assert not run_dir.exists()
