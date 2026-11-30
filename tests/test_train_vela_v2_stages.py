"""Exercise staged OPD boundary and restart behavior."""

from pathlib import Path
import subprocess
import sys

import pytest
import torch

from vlm_dflash.utils import read_json, sha256_file, write_json


@pytest.fixture
def stage_args(tmp_path):
    config = tmp_path / "config.json"
    write_json(config, {"target": {"model": "local"}, "drafter": {"block_size": 4}})
    checkpoint = tmp_path / "base.pt"
    checkpoint.write_bytes(b"original draft")
    dataset = tmp_path / "dataset"
    write_json(dataset / "data" / "meta.json", {"media_dir": "media"})
    (dataset / "data" / "media").mkdir()
    (dataset / "data" / "media" / "image.jpg").write_bytes(b"original media")
    (dataset / "regen").mkdir()
    (dataset / "regen" / "target_data.jsonl").write_text('{"images":["image.jpg"]}\n')
    run = tmp_path / "stages"
    argv = ["--config", str(config), "--dataset-run", str(dataset), "--checkpoint", str(checkpoint),
            "--run-dir", str(run), "--edr-steps", "2", "--tv-steps", "1"]
    return argv, run, dataset / "data" / "media" / "image.jpg"


def _option(command, flag):
    return command[command.index(flag) + 1]


@pytest.mark.parametrize("has_state", [False, True])
def test_stage_resume_uses_only_a_completed_first_checkpoint(stage_args, monkeypatch, has_state):
    from scripts import train_vela_v2_stages as staged

    argv, run, _ = stage_args
    calls = []

    def child(command, **kwargs):
        assert command[:4] == [sys.executable, "-m", "vlm_dflash", "train-opd"]
        assert kwargs["check"] and len(kwargs["pass_fds"]) == 1
        calls.append(command)
        directory = Path(_option(command, "--run-dir"))
        train = directory / "train"
        train.mkdir(parents=True, exist_ok=True)
        objective, steps = _option(command, "--objective"), int(_option(command, "--steps"))
        complete = len(calls) > 1
        if complete or has_state:
            (train / "opd_last.pt").write_bytes(b"resume state")
            (train / "ckpt_final.pt").write_bytes(f"{objective}:{steps if complete else 1}".encode())
            plan = read_json(run / "stage_plan.json")
            write_json(train / "train_summary.json", {
                "run": {"dataset_sha256": plan["dataset_sha256"], "config_sha256": plan["config_sha256"],
                        "draft_checkpoint_sha256": sha256_file(_option(command, "--checkpoint")),
                        "options": {"objective": objective, "steps": steps}},
                "stopped_at": steps if complete else 1,
            })
        else:
            (train / "interrupted.log").write_text("before first save")
        if not complete:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(staged.subprocess, "run", child)
    with pytest.raises(subprocess.CalledProcessError):
        staged.main(argv)
    assert len(calls) == 1
    assert staged.main([*argv, "--resume"]) == 0
    assert len(calls) == 3
    assert ("--resume" in calls[1]) == has_state
    assert "--resume" not in calls[2]
    second_input = Path(_option(calls[2], "--checkpoint"))
    assert second_input == run / "stage1_edr" / "train" / "ckpt_final.pt"
    assert second_input.read_bytes() == b"edr:2"
    if not has_state:
        assert (run / "stage1_edr.uncommitted-1" / "train" / "interrupted.log").is_file()
    journal = run / "stage_results.json"
    before = journal.read_bytes()
    assert staged.main([*argv, "--resume"]) == 0
    assert len(calls) == 3 and journal.read_bytes() == before
    second_input.write_bytes(b"different checkpoint")
    with pytest.raises(ValueError, match="completed stage.*changed"):
        staged.main([*argv, "--resume"])
    assert len(calls) == 3


def test_resume_rejects_changes_to_steps_or_media(stage_args, monkeypatch):
    from scripts import train_vela_v2_stages as staged

    argv, _, image = stage_args

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(staged.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        staged.main(argv)
    with pytest.raises(ValueError, match="same stage plan"):
        staged.main([*argv, "--resume", "--tv-steps", "2"])
    image.write_bytes(b"different media")
    with pytest.raises(ValueError, match="same stage plan"):
        staged.main([*argv, "--resume"])


def test_staged_cli_runs_real_local_edr_then_borrowed_tv(tmp_path):
    from transformers import Qwen3VLForConditionalGeneration

    from tests.test_single_pass_visual_probe import _tiny_model
    from tests.test_train_opd_gdn import _write_opd_inputs

    config = _tiny_model().config
    config.text_config.num_hidden_layers = 4
    config.text_config.vocab_size = 65
    model = Qwen3VLForConditionalGeneration(config).eval()
    argv = _write_opd_inputs(tmp_path, model)
    run = tmp_path / "output"
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_vela_v2_stages.py"
    command = [sys.executable, str(script), *argv[1:argv.index("--steps")], "--run-dir", str(run),
               "--edr-steps", "1", "--tv-steps", "1", "--edr-visual-priority", "0.5",
               "--borrowed-visual-layers", "2", "--borrowed-visual-budget", "2",
               "--borrowed-anchor-execution", "packed",
               "--set", "capture.visual_probe.layer_ids=[1,2]"]
    subprocess.run(command, check=True, cwd=tmp_path)
    results = read_json(run / "stage_results.json")
    first = run / "stage1_edr" / "train" / "ckpt_final.pt"
    final = run / results["final_checkpoint"]
    assert final == run / "stage2_on_policy_tv" / "train" / "ckpt_final.pt"
    edr, tv = [torch.load(path, weights_only=True) for path in (first, final)]
    assert edr["on_policy_training"]["edr_visual_priority"] == 0.5
    assert tv["base_checkpoint"]["sha256"] == sha256_file(first)
    assert tv["on_policy_training"]["initial_step"] == edr["step"] == tv["step"] == 1
    assert tv["objective_profile"] == "on_policy_tv" and tv["training_attention_backend"] == "gathered_sdpa"
    assert tv["on_policy_training"]["borrowed_visual_kv"]["target_layer_ids"] == [2]
    assert tv["on_policy_training"]["borrowed_visual_kv"]["anchor_execution"] == "packed"
