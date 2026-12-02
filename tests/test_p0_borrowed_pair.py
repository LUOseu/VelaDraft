from types import SimpleNamespace
from pathlib import Path

import pytest

from vlm_dflash.utils import read_json, sha256_file, write_json, write_jsonl


def test_plan_pairs_random_seed_and_rejects_training_image_overlap(tmp_path, monkeypatch):
    from scripts import run_p0_borrowed_pair as campaign

    monkeypatch.setattr(campaign, "MIN_TRAIN", 2)
    root = tmp_path / "training"
    (root / "data").mkdir(parents=True)
    (root / "regen").mkdir()
    write_json(root / "data/meta.json", {"media_dir": "."})
    (root / "data/sample.png").write_bytes(b"training bytes")
    write_jsonl(root / "regen/target_data.jsonl", [
        {"id": name, "images": ["sample.png"], "regen": {"prompt_ids": [1, 2], "answer_ids": [3]}}
        for name in ("ocr-1", "chartqa-1")
    ])
    cfg = tmp_path / "config.json"
    write_json(cfg, {"drafter": {"num_hidden_layers": 3}})
    args = SimpleNamespace(config=cfg, train=root, work=tmp_path / "p0", visual_budget=128, steps=None, panel_size=1,
                           seed=42, **{name: tmp_path / name for name in campaign.PANELS})
    monkeypatch.setattr(campaign, "heldout_panel", lambda *args: (
        [({"id": "eval"}, [{"sha256": campaign.sha256_file(root / "data/sample.png")}])], None, {},
    ))
    with pytest.raises(ValueError, match="share image bytes"):
        campaign.prepare(args)
    monkeypatch.setattr(campaign, "heldout_panel", lambda *args: (
        [({"id": "eval"}, [{"sha256": "a" * 64}])], None, {},
    ))
    campaign.prepare(args)
    plan = read_json(args.work / "plan.json")
    assert plan["eligible_train_count"] == plan["steps"] == 2
    projected, borrowed = (plan["commands"][f"train-{arm}"] for arm in campaign.ARMS)
    assert projected[projected.index("--checkpoint") + 1] == borrowed[borrowed.index("--checkpoint") + 1]
    assert borrowed[borrowed.index("--borrowed-visual-layers") + 1:][:3] == ["24", "28", "33"]
    assert projected[projected.index("--projected-visual-budget") + 1] == borrowed[borrowed.index("--borrowed-visual-budget") + 1]
    assert plan["commands"]["eval-borrowed-ocrbench"][-1] == "borrowed_sdpa"


@pytest.mark.parametrize("layers", [None, [17, 25, 33]])
def test_scaled_plan_covers_multiple_epochs_and_freezes_milestones(tmp_path, monkeypatch, layers):
    from scripts import run_p0_borrowed_pair as campaign

    monkeypatch.setattr(campaign, "MIN_TRAIN", 2)
    root = tmp_path / "training"
    (root / "data").mkdir(parents=True)
    (root / "regen").mkdir()
    write_json(root / "data/meta.json", {"media_dir": "."})
    (root / "data/sample.png").write_bytes(b"training bytes")
    write_jsonl(root / "regen/target_data.jsonl", [
        {"id": name, "images": ["sample.png"], "regen": {"prompt_ids": [1, 2], "answer_ids": [3]}}
        for name in ("ocr-1", "chartqa-1", "ocr-2")
    ])
    cfg = tmp_path / "config.json"
    write_json(cfg, {"drafter": {"num_hidden_layers": 3}})
    args = SimpleNamespace(config=cfg, train=root, work=tmp_path / "p0", visual_budget=128, steps=None, panel_size=1,
                           grad_accumulation_steps=8, anchors=64, epochs=3, gpu_hour_budget=2, routed_topk=True,
                           reference_prefill_cache=tmp_path / "cache", seed=42, layers=layers,
                           **{name: tmp_path / name for name in campaign.PANELS})
    monkeypatch.setattr(campaign, "heldout_panel", lambda *args: (
        [({"id": "eval"}, [{"sha256": "a" * 64}])], None, {},
    ))
    campaign.prepare(args)
    plan = read_json(args.work / "plan.json")
    assert plan["steps"] == 2
    assert plan["planned_training_references"] == 9
    assert plan["milestones"] == {"25": 0.5, "50": 1.0, "75": 1.5, "100": 2.0}
    commands = plan["commands"]
    assert "--prepare-reference-prefill-cache" in commands["prepare-reference-cache"]
    full = commands["train-projected_full"]
    assert "train.grad_accumulation_steps=8" in full
    assert full[full.index("--anchors") + 1] == "64"
    assert full[full.index("--visual-selection") + 1] == "full"
    assert "--projected-visual-budget" not in full
    topk = commands["train-projected_topk"]
    assert topk[topk.index("--visual-selection") + 1] == "topk_attn"
    assert topk[topk.index("--projected-visual-budget") + 1] == "128"
    assert "--projected-topk-vela-attn" in topk
    assert "--borrowed-frozen-visual-backward" in commands["train-borrowed_topk"]
    deep = commands["train-borrowed_full"]
    assert "--borrowed-frozen-visual-backward" not in deep
    expected_layers = list(map(str, layers or [24, 28, 33]))
    assert deep[deep.index("--borrowed-visual-layers") + 1:][:3] == expected_layers
    for stage in ("prepare-reference-cache", "train-projected_topk", "train-borrowed_topk",
                  "eval-projected_topk-ocrbench", "eval-borrowed_topk-ocrbench"):
        command = commands[stage]
        assert command[command.index("--visual-route-layers") + 1:][:3] == expected_layers
    assert plan["target_layer_ids"] == list(map(int, expected_layers))
    eval_stage = plan["evaluation_stages"]["eval-borrowed_full-ocrbench-25"]
    assert eval_stage == {"arm": "borrowed_full", "panel": "ocrbench", "milestone": "25"}
    assert "--visual-limit" not in commands["eval-borrowed_full-ocrbench-25"]


def test_coverage_counts_full_passes_over_the_actual_supervised_ids():
    from scripts import run_p0_borrowed_pair as campaign

    eligible = ["a", "b", "c"]
    coverage = campaign._coverage_summary(["b", "a", "c", "c", "b", "a", "b"], eligible)
    assert coverage == {"references": 7, "distinct_references": 3, "complete_epochs": 2,
                        "next_epoch_references": 1}
    with pytest.raises(ValueError, match="duplicate"):
        campaign._coverage_summary(["b", "b", "c"], eligible)


def test_scaled_pavb_uses_matched_ce_kl_and_the_shared_cache(tmp_path):
    from scripts import run_p0_borrowed_pair as campaign

    args = SimpleNamespace(
        scaled=True, steps=None, seed=42, visual_budget=128, panel_size=160,
        reference_prefill_cache=tmp_path / "cache", routed_topk=True,
        pavb_mode="cross_head", pavb_init="target", reference_kl_weight=0.3,
    )
    options = campaign._scaled_options(args, 12000)
    commands, _ = campaign._scaled_commands(
        tmp_path / "config.json", tmp_path / "train", tmp_path, args, options, {},
    )
    for arm in campaign.SCALED_ARMS:
        command = commands[f"train-{arm}"]
        assert command[command.index("--reference-kl-weight") + 1] == "0.3"
        assert "--reference-cache-final-hidden" in command
        assert ("--pavb-mode" in command) == arm.startswith("borrowed")
        if arm.startswith("borrowed"):
            assert "--borrowed-frozen-visual-backward" in command
            assert command[command.index("--pavb-init") + 1] == "target"
    assert "--reference-cache-final-hidden" in commands["prepare-reference-cache"]


def test_training_command_charges_shared_cache_to_every_arm(tmp_path):
    from scripts import run_p0_borrowed_pair as campaign

    cache_dir = tmp_path / "cache"
    manifest = cache_dir / "manifest.json"
    write_json(manifest, {"committed": True, "wall_seconds": 100})
    write_json(tmp_path / "allocations/prepare-reference-cache.json", {"attempts": [
        {"returncode": 0, "gpu_count": 1, "wall_seconds": 180, "artifacts": {
            manifest.name: {"mtime_ns": manifest.stat().st_mtime_ns, "size": manifest.stat().st_size,
                            "wall_seconds": 175},
        }},
    ]})
    plan = {"reference_prefill_cache": str(cache_dir), "milestones": {"25": 0.25, "50": 0.5, "75": 0.75, "100": 1.0}}
    assert campaign._shared_preparation(tmp_path, plan) == {"wall_seconds": 100, "gpu_seconds": 180}
    assert campaign._time_flags(tmp_path, plan) == ["--time-budget-seconds", "3420.0",
        "--time-milestones-seconds", "720.0", "1620.0", "2520.0", "3420.0"]


def test_parallel_dispatch_isolates_devices_and_resumes_only_incomplete_arms(tmp_path, monkeypatch):
    from threading import Barrier, Lock
    from scripts import run_p0_borrowed_pair as campaign

    arms = tuple(campaign.SCALED_ARMS)
    completed = arms[0]
    paused = arms[1]
    for name in (completed, paused):
        (tmp_path / name / "train").mkdir(parents=True)
    (tmp_path / completed / "train/train_summary.json").touch()
    (tmp_path / completed / "train/ckpt_final.pt").touch()
    (tmp_path / paused / "train/opd_last.pt").touch()
    plan = {"commands": {"init": [], "prepare-reference-cache": []}, "evaluation_stages": {},
            "config_path": "ignored"}
    write_json(tmp_path / "plan.json", plan)
    monkeypatch.setattr(campaign, "_assert_plan_inputs", lambda _: None)
    monkeypatch.setattr(campaign, "_parallel_devices", lambda devices, _: devices)
    monkeypatch.setattr(campaign, "_check_completed_training", lambda *args: None)
    observed = []
    lock = Lock()
    concurrent = Barrier(3, timeout=5)

    def stage(work, name, *, resume=False, env=None):
        with lock:
            observed.append((name, resume, env["CUDA_VISIBLE_DEVICES"]))
        if name.startswith("train-"):
            concurrent.wait()

    monkeypatch.setattr(campaign, "run_stage", stage)
    campaign.run_all(tmp_path, ["0", "1", "2", "3"])
    assert observed[:2] == [("init", False, "0"), ("prepare-reference-cache", False, "0")]
    assert set(observed[2:]) == {(f"train-{arm}", arm == paused, str(index))
                                 for index, arm in enumerate(arms) if arm != completed}


def test_dispatch_can_select_only_the_paper_pair(tmp_path, monkeypatch):
    from scripts import run_p0_borrowed_pair as campaign

    write_json(tmp_path / "plan.json", {"commands": {}, "evaluation_stages": {}})
    monkeypatch.setattr(campaign, "_assert_plan_inputs", lambda _: None)
    monkeypatch.setattr(campaign, "_parallel_devices", lambda devices, _: devices)
    calls = []
    monkeypatch.setattr(campaign, "run_stage", lambda work, stage, **kwargs: calls.append(stage))

    campaign.run_all(tmp_path, ["0"], arms=("projected_topk", "borrowed_topk"))

    assert calls == ["init", "train-projected_topk", "train-borrowed_topk"]


def test_device_tokens_must_respect_inherited_allocation(monkeypatch):
    from scripts import run_p0_borrowed_pair as campaign

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,7")
    assert campaign._parallel_devices(["7"], visible_count=1) == ["7"]
    with pytest.raises(ValueError, match="allocation"):
        campaign._parallel_devices(["0"], visible_count=1)
    with pytest.raises(ValueError, match="unique"):
        campaign._parallel_devices(["5", "5"], visible_count=2)


def test_scaled_summary_uses_observed_checkpoint_hours_and_actual_coverage(tmp_path, monkeypatch):
    import torch
    from scripts import run_p0_borrowed_pair as campaign
    from scripts.p0_time_to_quality import artifact_stamp

    monkeypatch.setattr(campaign, "PANELS", ("ocrbench",))
    monkeypatch.setattr(campaign, "SCALED_ARMS", {"projected_full": ("projected_kv", "full", False)})
    monkeypatch.setattr(campaign, "_assert_plan_inputs", lambda plan: None)
    images = [{"sha256": "a" * 64}]
    provenance = {"heldout_rows": 1}
    identity = {"target": "fixture"}
    initialization = {"mode": "random", "seed": 42}
    sample = {"id": "holdout", "images": images, "target_tokens": [1, 2, 3], "prompt_tokens": 10,
              "prompt_token_ids_sha256": "b" * 64, "pairs": [{"projected_kv": {
                  "tokens": [1, 2, 3], "new_tokens": 3, "verify_steps": 1, "cache_geometry_verified": True,
                  "draft_attention_backends": ["sdpa"] * 3,
              }}]}
    plan = {"epochs": 2, "planned_training_references": 4, "quality_target": 2.5, "reference_prefill_cache": None,
            "milestones": {str(pct): pct / 100 for pct in campaign.MILESTONES}, "steps": 2, "anchors": 32,
            "grad_accumulation_steps": 2, "eligible_train_ids": ["ocr-1", "chartqa-1"], "initialization": initialization,
            "panel_size": 1, "visual_budget": 128, "validation": {"ocrbench": {
                "provenance": provenance, "fingerprint": campaign._panel_fingerprint([(sample, images)]),
            }}}
    initial = tmp_path / "random-init.pt"
    initial.write_bytes(b"immutable seed")
    directory = tmp_path / "projected_full/train"
    directory.mkdir(parents=True)
    first = directory / "ckpt_step0000001.pt"
    final = directory / "ckpt_final.pt"
    for step, path in enumerate((first, final), start=1):
        torch.save({"base_checkpoint": {"initialization": initialization, "sha256": sha256_file(initial)},
                    "identity": identity, "feature_source_digest": "fixture-features", "step": step,
                    "objective_profile": "reference_ce", "on_policy_training": {
                        "initial_step": 0, "steps": 2, "anchors": 32, "references_per_update": 2,
                        "visual_selection": "full", "config_sha256": "fixture-config",
                    }}, path)
    batches = [{"id": label, "anchor_count": 1, "supervised_reference_slots": 1} for label in plan["eligible_train_ids"]]
    write_jsonl(directory / "train_log.jsonl", [
        {"step": 1, "completed_update_wall_seconds": 925.0, "micro_batches": batches, "time_milestones": [
            {"step": 1, "target_seconds": 900.0, "checkpoint": first.name, "completed_update_wall_seconds": 925.0},
        ]},
        {"step": 2, "completed_update_wall_seconds": 1400.0, "micro_batches": batches[::-1]},
    ])
    write_json(directory / "train_summary.json", {"stopped_at": 2, "stop_reason": "steps"})

    def allocation(stage, seconds, observations: dict[Path, float]):
        write_json(campaign._allocation_path(tmp_path, stage), {"attempts": [{
            "returncode": 0, "gpu_count": 1, "wall_seconds": seconds,
            "artifacts": {path.name: {**artifact_stamp(path), "wall_seconds": time} for path, time in observations.items()},
        }]})

    allocation("train-projected_full", 1530.0, {first: 990.0, final: 1510.0})
    evaluation_path = tmp_path / "projected_full-ocrbench-25.json"
    write_json(evaluation_path, {"complete": True, "passed": True, "identity": identity, "dataset": provenance,
                                 "max_new_tokens": 128, "measured_pairs_per_prompt": 1, "visual_selection": "full",
                                 "borrowed_visual_limit": None, "native_kv_target_layer_ids": [24, 28, 33],
                                 "arms": ["projected_kv"], "samples": [sample],
                                 "checkpoint": {"step": 1, "sha256": sha256_file(first)}})
    allocation("eval-projected_full-ocrbench-25", 60.0, {evaluation_path: 59.0})
    report = campaign._summarize_scaled(tmp_path, plan)["arms"]["projected_full"]
    point = report["points"]["25"]
    assert point["macro_mean_al"] == 3
    assert point["allocated_gpu_hours_to_checkpoint"] == 990 / 3600
    assert point["gpu_hours_through_evaluation"] == pytest.approx(1050 / 3600)
    assert point["coverage"]["complete_epochs"] == 1
    assert report["points"]["50"]["status"] == "budget_checkpoint_not_reached"
    assert report["points"]["final"]["coverage"]["complete_epochs"] == 2
    assert report["first_measured_quality_target"]["milestone"] == "25"
