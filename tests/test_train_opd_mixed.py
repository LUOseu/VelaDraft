"""Exercise deterministic mixed-modality OPD through the real continuation CLI."""

from fractions import Fraction
from hashlib import sha256
import gzip

import pytest
import torch

from tests.test_capture_video_features_cli import write_frames
from tests.test_single_pass_visual_probe import _tiny_model
from tests.test_train_opd_gdn import _write_opd_inputs
from tests.test_video_feature_capture import _video_row
from vlm_dflash.cli import build_parser, main
from vlm_dflash.utils import read_json, read_jsonl, sha256_json, write_json, write_jsonl


def test_mixed_schedule_distributes_video_updates_without_rounding_drift():
    from vlm_dflash.dflash.train_opd import _mixed_video_updates

    ratio = Fraction("0.3")
    actual = [_mixed_video_updates(i + 1, ratio) - _mixed_video_updates(i, ratio) for i in range(10)]
    assert actual == [0, 0, 0, 1, 0, 0, 1, 0, 0, 1]
    assert _mixed_video_updates(1000, ratio) == 300
    assert _mixed_video_updates(0, ratio) == 0


@pytest.mark.parametrize("sources", [
    [],
    ["--dataset-run", "images", "--video-panel", "videos"],
    ["--dataset-run", "images", "--video-mix-ratio", "0.5"],
    ["--video-panel", "videos", "--video-mix-ratio", "0.5"],
    ["--dataset-run", "images", "--video-panel", "videos", "--video-mix-ratio", "nan"],
    ["--dataset-run", "images", "--video-panel", "videos", "--video-mix-ratio", "1"],
    ["--dataset-run", "images", "--video-panel", "videos", "--video-mix-ratio", "0"],
])
def test_mixed_source_flags_reject_invalid_combinations(sources):
    from vlm_dflash.dflash.train_opd import _validate_reference_sources

    args = build_parser().parse_args([
        "train-opd", "--config", "config", "--checkpoint", "base", "--run-dir", "run", "--steps", "1",
        *sources,
    ])
    with pytest.raises(ValueError, match="--dataset-run|--video-mix-ratio"):
        _validate_reference_sources(args)


def test_gzip_video_is_verified_against_uncompressed_frame_hash(tmp_path):
    from vlm_dflash.target.video_inputs import read_sampled_video

    original, metadata = write_frames(tmp_path, [0.1, 0.7, 1.7, 2.4])
    compressed = tmp_path / "video.npy.gz"
    compressed.write_bytes(gzip.compress(original.read_bytes()))
    original_frames, _, original_source = read_sampled_video(original, metadata)
    actual_frames, _, source = read_sampled_video(compressed, metadata)
    assert source == original_source and torch.equal(actual_frames, original_frames)
    write_json(metadata, {**read_json(metadata), "frames_sha256": sha256(compressed.read_bytes()).hexdigest()})
    with pytest.raises(ValueError, match="do not match the SHA"):
        read_sampled_video(compressed, metadata)


def test_mixed_opd_uses_image_cache_and_video_prefill_and_resumes_exactly(tmp_path, monkeypatch):
    from transformers import Qwen3VLForConditionalGeneration

    from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
    from vlm_dflash.provenance import identity_from_contract
    from vlm_dflash.target import video_inputs

    config = _tiny_model().config
    config.text_config.num_hidden_layers = 5
    config.text_config.vocab_size = 65
    config.text_config.rope_parameters["mrope_interleaved"] = True
    target = Qwen3VLForConditionalGeneration(config).eval()
    target.generation_config.eos_token_id = 64
    target.generation_config.pad_token_id = 0
    args = _write_opd_inputs(tmp_path, target, dtype="float32", draft_layers=2)
    cfg = read_json(tmp_path / "config.json")
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    frames, media = write_frames(tmp_path, [0.1, 0.7, 1.7, 2.4])
    compressed = tmp_path / "frames.npy.gz"
    compressed.write_bytes(gzip.compress(frames.read_bytes()))
    video = _video_row(2, answer=(8, 9, 10, 11, 12, 13))
    prompt = video["inputs"]["input_ids"][0]
    capture = tmp_path / "capture.json"
    ref = {
        "model_fingerprint": identity_from_contract(contract)["model_fingerprint"],
        "question": "Describe the video",
        "source": {**read_json(media), "frames_sha256": sha256(frames.read_bytes()).hexdigest(), "selected_frames": 4},
        "prompt_ids_sha256": sha256_json(prompt.tolist()),
        "prompt_tokens": prompt.numel(),
        "video_tokens": 8,
        "video_grid_thw": [[2, 4, 4]],
        "sequence_tokens": video["full_ids"].numel(),
        "answer_ids": video["full_ids"][prompt.numel():].tolist(),
    }
    write_json(capture, ref)
    panel = tmp_path / "video.jsonl"
    # The video deliberately shares an identifier with an image cache row.
    write_jsonl(panel, [{"id": "reference-0", "frames": compressed.name, "media_metadata": media.name,
                        "capture_summary": capture.name}])
    monkeypatch.setattr(video_inputs, "encode_video", lambda *args: video["inputs"])

    cache = tmp_path / "reference-cache"
    cached = args + ["--objective", "reference_ce", "--reference-prefill-cache", str(cache),
                     "--reference-cache-final-hidden", "--reference-cache-compact-topk",
                     "--visual-route-layers", "2", "4", "--visual-selection", "topk_attn",
                     "--borrowed-visual-layers", "2", "4", "--borrowed-visual-budget", "2",
                     "--borrowed-anchor-execution", "packed", "--teacher-hidden-capture", "selected"]
    assert main(cached + ["--prepare-reference-prefill-cache", "--run-dir", str(tmp_path / "prep")]) == 0
    base = cached + ["--video-panel", str(panel), "--video-mix-ratio", "0.5",
                     "--video-rope-chunk-rows", "4", "--teacher-mlp-chunk-rows", "4",
                     "--teacher-prefill-cache-mib", "1", "--steps", "4",
                     "--set", "train.grad_accumulation_steps=1"]
    resumed = tmp_path / "resumed"
    assert main(base + ["--run-dir", str(resumed), "--stop-after", "2"]) == 0
    with pytest.raises(ValueError, match="OPD resume requires"):
        main(base + ["--run-dir", str(resumed), "--video-mix-ratio", "0.25", "--resume"])
    assert main(base + ["--run-dir", str(resumed), "--resume"]) == 0
    full = tmp_path / "full"
    assert main(base + ["--run-dir", str(full)]) == 0
    resumed_train = resumed / "train"
    summary = read_json(resumed_train / "train_summary.json")
    assert summary["run"]["options"]["reference_source"] == "mixed_image_video"
    assert summary["run"]["options"]["video_mix_ratio"] == 0.5
    assert summary["updates_by_modality"] == {"image": 2, "video": 2}
    assert summary["teacher_prefill_cache"]["actions"] == {"stored": 2}
    steps = read_jsonl(resumed_train / "train_log.jsonl")
    batches = [step["micro_batches"][0] for step in steps]
    assert [batch["reference_modality"] for batch in batches] == ["image", "video", "image", "video"]
    assert [batch["teacher_prefill_cache"] for batch in batches] == ["hit", "stored", "hit", "stored"]
    assert [batch.get("video_tokens", 0) for batch in batches] == [0, 8, 0, 8]
    first, second = [torch.load(directory / "ckpt_final.pt", weights_only=True)["model"]
                     for directory in (resumed_train, full / "train")]
    assert all(torch.equal(first[name], second[name]) for name in first)
