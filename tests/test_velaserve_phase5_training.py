"""CPU contracts for the guarded Phase 5 training and acceptance audit."""

import errno
import json
from pathlib import Path

import pytest

from scripts.velaserve_suite import phase5_training as phase5


def training_fixture(run, *, steps=20):
    path = run / "train"
    path.mkdir(parents=True)
    (path / "ckpt_final.pt").write_bytes(b"weights")
    rows = [
        {"step": i, "wall_seconds": i / 10, "peak_allocated_bytes": 1024, "grad_norm": 0.2,
         "lr": 3e-5, "micro_batches": [{"loss": 4 - i / 10, "reference_modality":
                                         "video" if i % 2 == 0 else "image"}]}
        for i in range(1, steps + 1)
    ]
    summary = {
        "stopped_at": steps, "stop_reason": "steps", "checkpoint_policy": "weights_only",
        "target_device": "cuda:0", "draft_device": "cuda:0",
        "run": {"draft_checkpoint_sha256": "parent", "options": {
            "video_mix_ratio": 0.5, "steps": steps, "objective": "reference_ce",
            "reference_source": "mixed_image_video", "reference_kl_weight": 0.3,
        }},
        "updates_by_modality": {"image": steps // 2, "video": steps // 2},
    }
    (path / "train_summary.json").write_text(json.dumps(summary))
    (path / "train_log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path, rows, summary


def test_validate_smoke_checks_loss_resources_and_modality(tmp_path):
    run = tmp_path / "smoke"
    path, rows, summary = training_fixture(run)
    result = phase5.validate_training(run, steps=20, parent_sha256="parent",
                                      max_peak_bytes=2048, max_step_seconds=60)
    assert result["updates_by_modality"] == {"image": 10, "video": 10}
    assert result["median_step_seconds"] == pytest.approx(1.05)
    assert result["peak_allocated_bytes"] == 1024
    assert result["loss_by_modality"]["image"]["last"] == pytest.approx(2.1)
    (run / "config.json").write_text(json.dumps({"train": {"lr": 3e-5}}))
    with pytest.raises(ValueError, match="decayed learning rate"):
        phase5.validate_training(run, steps=20, parent_sha256="parent", max_peak_bytes=2048,
                                 max_step_seconds=60, expected_max_lr=3e-5)
    rows[-1]["lr"] = 3e-6
    (path / "train_log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (run / "config.json").write_text(json.dumps({"train": {"lr": "3e-5"}}))
    assert phase5.validate_training(run, steps=20, parent_sha256="parent", max_peak_bytes=2048,
                                    max_step_seconds=60, expected_max_lr=3e-5)["learning_rate"]["last"] == 3e-6
    with pytest.raises(ValueError, match="checkpoint"):
        phase5.validate_training(run, steps=20, parent_sha256="wrong",
                                 max_peak_bytes=2048, max_step_seconds=60)
    with pytest.raises(ValueError, match="peak"):
        phase5.validate_training(run, steps=20, parent_sha256="parent",
                                 max_peak_bytes=1000, max_step_seconds=60)
    with pytest.raises(ValueError, match="step time"):
        phase5.validate_training(run, steps=20, parent_sha256="parent",
                                 max_peak_bytes=2048, max_step_seconds=1)
    rows[0]["micro_batches"][0]["loss"] = float("nan")
    (path / "train_log.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="loss"):
        phase5.validate_training(run, steps=20, parent_sha256="parent",
                                 max_peak_bytes=2048, max_step_seconds=60)


def test_seed_link_falls_back_to_symlink_without_copy(tmp_path, monkeypatch):
    from vlm_dflash.dflash.train_opd import _link_training_seed

    source = tmp_path / "base.pt"
    source.write_bytes(b"base")
    destination = tmp_path / "ckpt_init.pt"

    def cross_device(*args):
        raise OSError(errno.EXDEV, "Different filesystems")

    monkeypatch.setattr(Path, "hardlink_to", cross_device)
    assert _link_training_seed(source, destination) == "symlink"
    assert destination.is_symlink()
    assert source.samefile(destination)
    assert source.read_bytes() == b"base"


def test_image_manifest_is_deterministic_and_reuses_original_media(tmp_path):
    for label in phase5.IMAGE_PANELS:
        data = tmp_path / label / "data"
        media = data / "media"
        media.mkdir(parents=True)
        rows = [{"id": str(index), "images": [f"{index}.jpg"],
                 "conversations": [{"from": "human", "value": "<image>\nExplain the figure."}]}
                for index in range(4)]
        for row in rows:
            (media / row["images"][0]).write_bytes(b"jpeg")
        (data / "val.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    first = phase5.image_rows(tmp_path, 2)
    assert first == phase5.image_rows(tmp_path, 2)
    assert len(first) == len({row["id"] for row in first}) == 6
    assert all(Path(row["images"][0]).is_file() for row in first)
    assert all(row["conversations"][0]["value"] == "<image>\nExplain the figure." for row in first)


def test_paired_al_excludes_unverified_requests_and_checks_media_identity(tmp_path):
    request = {"session_id": "chartqa/1", "status": "completed", "tokens": [1, 2, 3],
               "native_meta": {"spec_verify_ct": 2, "spec_num_correct_drafts": 1, "spec_num_proposed_drafts": 14}}
    early_stop = {"session_id": "chartqa/2", "status": "completed", "tokens": [], "native_meta": {}}
    report = {key: "same" for key in ("source_sha256", "target_config_sha256", "target_processor_files_sha256",
                                      "session_prompts_sha256", "sampling", "engine_options_sha256",
                                      "session_images")}
    report.update(status="complete", cases=[{"requests": [request, early_stop], "summary": {"completed": 2}}])
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    before.write_text(json.dumps(report))
    request["native_meta"]["spec_verify_ct"] = 1
    after.write_text(json.dumps(report))
    result = phase5.pair_acceptance(before, after, expected_count=2, selected_panels=("chartqa",))["chartqa"]
    assert result["token_exact_pairs"] == 2
    assert result["starting"]["zero_verify_requests"] == 1
    assert result["starting"]["native_al"] == 1.5
    assert result["unified"]["native_al"] == 3
    report["session_images"] = "changed"
    after.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="session_images"):
        phase5.pair_acceptance(before, after, expected_count=2, selected_panels=("chartqa",))


def test_launcher_train_flags_match_real_cli(tmp_path):
    from vlm_dflash.cli import build_parser
    from vlm_dflash.dflash.train_opd import _validate_args

    assets = phase5.Assets(tmp_path / "ssd", tmp_path / "experiment", tmp_path / "panel.jsonl")
    args = build_parser().parse_args(list(map(str, phase5.train_command(assets, tmp_path / "run", 500)[3:])))
    _validate_args(args)
    assert args.steps == 500 and args.video_mix_ratio == 0.5 and args.save_weights_only
    assert "train.lr=3e-5" in args.set and args.link_initial_checkpoint


@pytest.mark.parametrize(("mode", "expected_status", "expected_stages"), [
    ("full", "complete", [20, 414, "export", "paired"]),
    ("export", "export_complete", [20, 414, "export"]),
    ("smoke", "smoke_complete", [20]),
    ("fail", "failed", [20]),
])
def test_launcher_runs_stages_in_order_and_fails_closed(tmp_path, monkeypatch, mode, expected_status, expected_stages):
    work = tmp_path / "job"
    asset = phase5.Assets(tmp_path / "ssd", tmp_path / "campaign", tmp_path / "panel.jsonl")
    (asset.reference_cache).mkdir(parents=True)
    (asset.reference_cache / "manifest.json").write_text("{}")
    asset.checkpoint.parent.mkdir(parents=True)
    asset.checkpoint.write_bytes(b"seed")
    base_digest = phase5.sha256_file(asset.checkpoint)
    steps_seen = []

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(phase5.Assets, "preflight", lambda self: None)
    monkeypatch.setattr(phase5, "validate_baseline", lambda *args: {"checkpoint_sha256": base_digest})

    def training(run, *, steps, **kwargs):
        steps_seen.append(steps)
        if mode == "fail":
            raise ValueError("smoke gate failed")
        if steps == 20:
            return {"checkpoint_sha256": "smoke", "updates": 20, "completed_update_wall_seconds": 130}
        assert run == work / "mixed_414" and kwargs["continuation"]
        return {"checkpoint_sha256": "train"}

    monkeypatch.setattr(phase5, "make_training", training)
    monkeypatch.setattr(phase5, "publish_export", lambda *args, **kwargs: steps_seen.append("export"))
    monkeypatch.setattr(phase5, "run_acceptance", lambda *args, **kwargs: steps_seen.append("paired"))
    args = ["--asset-root", str(asset.ssd), "--experiment-root", str(asset.experiment), "--work-dir", str(work),
            "--export-dir", str(tmp_path / "native"), "--video-panel", str(asset.video_panel)]
    if mode == "export":
        args.append("--export-only")
    if mode == "smoke":
        args.append("--smoke-only")
    if mode != "fail":
        phase5.main(args)
    else:
        with pytest.raises(ValueError, match="smoke gate"):
            phase5.main(args)
    assert steps_seen == expected_stages
    record = json.loads((work / "phase5_status.json").read_text())
    assert record["status"] == expected_status
    if mode in ("full", "export"):
        assert record["training_plan"]["selected_updates"] == 414
        assert record["training_plan"] == json.loads((work / "training-plan.json").read_text())


def test_weights_only_cli_preserves_seed_inode_and_writes_updated_weights(tmp_path):
    from transformers import Qwen3VLForConditionalGeneration

    from tests.test_single_pass_visual_probe import _tiny_model
    from tests.test_train_opd_gdn import _write_opd_inputs
    from vlm_dflash.cli import main
    from vlm_dflash.utils import sha256_file

    base = tmp_path / "base.pt"
    run = tmp_path / "run"
    config = _tiny_model().config
    config.text_config.num_hidden_layers = 5
    config.text_config.vocab_size = 65
    config.text_config.rope_parameters["mrope_interleaved"] = True
    target = Qwen3VLForConditionalGeneration(config).eval()
    target.generation_config.eos_token_id = 64
    target.generation_config.pad_token_id = 0
    args = _write_opd_inputs(tmp_path, target)
    digest = sha256_file(base)
    assert main([*args, "--steps", "1", "--run-dir", str(run), "--save-weights-only",
                 "--link-initial-checkpoint", "--objective", "reference_ce"]) == 0
    train = run / "train"
    assert base.samefile(train / "ckpt_init.pt")
    assert not base.samefile(train / "ckpt_final.pt")
    assert sha256_file(base) == digest
    assert json.loads((train / "train_summary.json").read_text())["initial_checkpoint_link"] == "hardlink"
    assert not (train / "opd_last.pt").exists()


def test_audit_commands_use_native_eos_and_both_exact_video_clips(tmp_path):
    from scripts.benchmark_native_visual_sglang import parse_args

    assets = phase5.Assets(tmp_path / "ssd", tmp_path / "experiment", tmp_path / "panel.jsonl")
    options = tmp_path / "options.json"
    for panel in ("images", "video"):
        cmd = phase5.audit_command(assets, tmp_path / "output.json", tmp_path / "draft", tmp_path / "images.jsonl",
                                   24, panel, options)
        args = parse_args(list(map(str, cmd[2:])))
        assert not args.ignore_eos and args.speculative_tokens == 7
        assert args.concurrency == [1] and args.arm == "borrowed"
        if panel == "video":
            assert args.video_id == ["316", "555"] and args.requests == 2
        else:
            assert args.requests == 24 and args.source == tmp_path / "images.jsonl"


@pytest.mark.parametrize(("seconds_per_update", "selected"), [(6, 500), (6.5, 414), (100, 26)])
def test_training_horizon_uses_all_smoke_updates_and_preserves_video_balance(seconds_per_update, selected):
    smoke = {"updates": 20, "completed_update_wall_seconds": seconds_per_update * 20,
             "checkpoint_sha256": "seed"}
    plan = phase5.training_plan(smoke)
    assert plan["selected_updates"] == selected
    assert plan["smoke_mean_seconds_per_update"] == seconds_per_update
    assert plan["projected_500_update_seconds"] == 500 * seconds_per_update
    assert plan["projected_selected_update_seconds"] == selected * seconds_per_update
    assert plan["projected_selected_update_seconds"] <= (3000 if selected == 500 else 2700)


def test_training_horizon_rejects_budget_shorter_than_smoke():
    with pytest.raises(ValueError, match="20 balanced updates"):
        phase5.training_plan({"updates": 20, "completed_update_wall_seconds": 3000, "checkpoint_sha256": "seed"})


def test_disk_floor_is_strict_and_preserves_per_stage_reserve(tmp_path, monkeypatch):
    monkeypatch.setattr(phase5, "free_bytes", lambda path: 10_000_000_000)
    with pytest.raises(RuntimeError, match="10000000000"):
        phase5.check_disk(tmp_path)
    monkeypatch.setattr(phase5, "free_bytes", lambda path: 10_000_000_001)
    phase5.check_disk(tmp_path, exporting=True)
    with pytest.raises(RuntimeError, match="10000000001"):
        phase5.check_disk(tmp_path, reserve=1)


@pytest.mark.parametrize(("visual_tokens", "frames"), [(16384, 256), (32768, 512)])
def test_phase5_video_audit_commands_request_exact_qwen_geometry(tmp_path, visual_tokens, frames):
    from scripts.benchmark_native_visual_sglang import parse_args

    assets = phase5.Assets(tmp_path / "ssd", tmp_path / "experiment", tmp_path / "panel.jsonl")
    argv = phase5.audit_command(assets, tmp_path / "out.json", tmp_path / "draft", tmp_path / "images.jsonl",
                               24, "video", tmp_path / "options.json", video_tokens=visual_tokens)
    args = parse_args(list(map(str, argv[2:])))
    assert args.video_id == ["316", "555"] and args.requests == 2
    assert (args.video_frames, args.video_height, args.video_width) == (frames, 256, 512)
    assert args.video_resize_alignment_32 is True


def test_paired_video_audit_validates_observed_geometry_and_reports_each_clip(tmp_path):
    rows = [
        {"session_id": f"{clip}-description", "status": "completed", "tokens": [1, 2, 3],
         "video_geometry_matches": True, "native_video": {"video_tokens": 16384},
         "native_meta": {"spec_verify_ct": rounds, "spec_num_correct_drafts": 1, "spec_num_proposed_drafts": rounds * 7}}
        for clip, rounds in (("316", 1), ("555", 2))
    ]
    report = {
        key: "same" for key in ("source_sha256", "target_config_sha256", "target_processor_files_sha256",
                               "session_prompts_sha256", "sampling", "engine_options_sha256", "video_assets")
    }
    report.update(status="complete", cases=[{"requests": rows, "summary": {"completed": 2}}])
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    for output in (before, after):
        output.write_text(json.dumps(report))
    result = phase5.pair_acceptance(before, after, expected_count=2, selected_panels=("video",),
                                    expected_visual_tokens=16384)
    assert result["video"]["unified"]["native_al"] == 2
    assert result["316"]["unified"]["native_al"] == 3
    assert result["555"]["unified"]["native_al"] == 1.5
    rows[1]["native_video"]["video_tokens"] = 16352
    after.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="16384 actual visual tokens for 555"):
        phase5.pair_acceptance(before, after, expected_count=2, selected_panels=("video",),
                               expected_visual_tokens=16384)


def test_exact_video_alignment_patches_native_preprocessor_and_restores_it(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    from scripts import benchmark_native_visual_sglang as bench

    def preprocess(_, image_factor=28):
        return image_factor

    qwen_vl = SimpleNamespace(preprocess_video=preprocess)
    decoder = SimpleNamespace(_BACKEND="other")
    for name, field, value in (
        ("sglang.srt.multimodal.processors", "qwen_vl", qwen_vl),
        ("sglang.srt.utils", "video_decoder", decoder),
    ):
        module = ModuleType(name)
        setattr(module, field, value)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(bench.metadata, "version", lambda backend: "1")
    report = {}
    args = SimpleNamespace(video_mme=Path("annotations.parquet"), video_decoder="decord",
                           video_resize_alignment_32=True)
    with bench.video_decoder_context(args, report):
        assert qwen_vl.preprocess_video(None) == 32
        assert decoder._BACKEND == "decord"
    assert report["video_decoder"]["raw_resize_alignment"] == 32
    assert qwen_vl.preprocess_video is preprocess and decoder._BACKEND == "other"
