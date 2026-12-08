import json
from contextlib import contextmanager
from shutil import which
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch


def write_frames(tmp_path, timestamps):
    frames = np.zeros((4, 32, 64, 3), dtype=np.uint8)
    frames[:, 0, 0, 0] = [17, 56, 98, 133]
    frame_path = tmp_path / "frames.npy"
    np.save(frame_path, frames)
    meta_path = tmp_path / "media.json"
    meta_path.write_text(json.dumps({
        "sample_id": "timing-test",
        "video_sha256": "1" * 64,
        "duration_seconds": 3.0,
        "source_frame_indices": [1, 7, 18, 24],
        "timestamps_seconds": timestamps,
    }))
    return frame_path, meta_path


def test_select_video_frames_preserves_decoded_timestamps(tmp_path):
    from scripts.capture_video_features import read_sampled_video

    frames, meta = write_frames(tmp_path, [0.11, 0.73, 1.7, 2.43])
    pixels, video_meta, source = read_sampled_video(frames, meta, frame_count=2)
    assert pixels.dtype == torch.uint8 and tuple(pixels.shape) == (2, 3, 32, 64)
    assert pixels[:, 0, 0, 0].tolist() == [17, 133]
    assert video_meta.timestamps == [0.11, 2.43]
    assert source["source_frame_indices"] == [1, 24]


def test_select_video_frames_rejects_invalid_clock(tmp_path):
    from scripts.capture_video_features import read_sampled_video

    frames, meta = write_frames(tmp_path, [0.11, 1.1, 0.8, 2.43])
    with pytest.raises(ValueError, match="increasing"):
        read_sampled_video(frames, meta, frame_count=2)


def test_capture_output_does_not_publish_an_interrupted_write(tmp_path):
    from scripts.capture_video_features import staged_capture_output

    output = tmp_path / "capture"
    with pytest.raises(OSError, match="write interrupted"):
        with staged_capture_output(output) as stage:
            (stage / "capture_summary.json").write_text("{")
            raise OSError("write interrupted")
    assert not output.exists()
    with staged_capture_output(output) as stage:
        (stage / "capture_summary.json").write_text("{}")
    assert (output / "capture_summary.json").read_text() == "{}"


def test_vision_rope_chunks_match_native_strided_bf16_with_tail():
    from scripts.capture_video_features import chunked_vision_rope
    from transformers.models.qwen3_vl import modeling_qwen3_vl as hf

    source = torch.randn(11, 3, 2, 8, dtype=torch.bfloat16)
    q, k, _ = source.unbind(dim=1)
    angles = torch.randn(11, 8)
    cos, sin = angles.cos(), angles.sin()
    original = hf.apply_rotary_pos_emb_vision
    expected = original(q, k, cos, sin)
    lengths = []

    def observed(q, k, cos, sin):
        lengths.append(len(q))
        return original(q, k, cos, sin)

    with patch.object(hf, "apply_rotary_pos_emb_vision", observed):
        with chunked_vision_rope(4):
            result = hf.apply_rotary_pos_emb_vision(q, k, cos, sin)
        assert hf.apply_rotary_pos_emb_vision is observed
    assert lengths == [4, 4, 3]
    for actual, native in zip(result, expected, strict=True):
        torch.testing.assert_close(actual, native, rtol=0, atol=0)


def test_capture_applies_chunked_vision_rope_during_generate_reference(tmp_path):
    from scripts import capture_video_features as cli

    frames, meta = write_frames(tmp_path, [0.11, 0.73, 1.7, 2.43])
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("capture:\n  dtype: bfloat16\n")
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(json.dumps({
        "target": {"model_fingerprint": "f" * 64},
        "tokens": {"image_token_id": 151655},
        "text": {"vocab_size": 152000, "hidden_size": 4},
        "capture": {"layer_ids": [0]},
    }))
    out_dir = tmp_path / "capture_out"

    active_chunks = []
    observed = {}

    @contextmanager
    def record_chunked_rope(chunk_rows):
        active_chunks.append(chunk_rows)
        try:
            yield
        finally:
            active_chunks.pop()

    class FakeModel:
        config = SimpleNamespace(
            model_type="qwen3_vl",
            video_token_id=151656,
            text_config=SimpleNamespace(max_position_embeddings=1024),
        )

        def generate(self, **kwargs):
            observed["generate_reference"] = list(active_chunks)
            return torch.cat((kwargs["input_ids"], torch.tensor([[11, 12]], dtype=torch.long)), dim=1)

    fake_processor = SimpleNamespace(video_processor=SimpleNamespace(merge_size=2), tokenizer=object())

    def fake_encode_video(processor, pixels, media, question):
        return {
            "input_ids": torch.tensor([[1, 151656, 151656, 2]], dtype=torch.long),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
            "pixel_values_videos": torch.zeros((8, 4), dtype=torch.bfloat16),
            "video_grid_thw": torch.tensor([[2, 2, 2]], dtype=torch.long),
            "mm_token_type_ids": torch.tensor([[0, 2, 2, 0]], dtype=torch.long),
        }

    def fake_forward_and_capture(model, inputs, full_ids, layers, image_id, dtype, **kwargs):
        observed["capture_features"] = list(active_chunks)
        seq = full_ids.numel()
        return {
            "input_ids": full_ids,
            "hidden": torch.ones((seq, 4), dtype=torch.bfloat16),
            "position3": torch.arange(seq, dtype=torch.int32).repeat(3, 1),
            "n_video_tokens": 2,
            "video_spans": [[1, 2]],
            "image_span": [1, 2],
        }

    args = SimpleNamespace(
        config=cfg_path, contract=contract_path, frames=frames, media_metadata=meta, frame_count=2,
        question="Describe the clip.", new_tokens=8, reference=None, target_head=None,
        store_final_hidden=False, hidden_capture="selected", borrowed_visual_layers=None,
        borrowed_visual_shards=4, summary_only=True, vision_rope_chunk_rows=4096,
        device="cpu", out=out_dir,
    )
    with (
        patch.object(cli, "load_target", return_value=(FakeModel(), fake_processor)),
        patch.object(cli, "encode_video", side_effect=fake_encode_video),
        patch.object(cli, "forward_and_capture", side_effect=fake_forward_and_capture),
        patch.object(cli, "chunked_vision_rope", side_effect=record_chunked_rope),
        patch.object(cli, "contract_capture_layer_ids", return_value=[0]),
    ):
        cli.capture(args)

    assert observed == {"generate_reference": [4096], "capture_features": [4096]}
    summary = json.loads((out_dir / "capture_summary.json").read_text())
    assert summary["vision_rope_chunk_rows"] == 4096


@pytest.mark.skipif(not which("ffmpeg") or not which("ffprobe"), reason="requires FFmpeg")
def test_ffmpeg_samples_256_frames_with_exact_presentation_times(tmp_path):
    from scripts.sample_video_frames import main

    mp4 = tmp_path / "input.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=64x32:rate=100:duration=4", "-c:v", "mpeg4", str(mp4),
    ], check=True)
    frames = tmp_path / "frames.npy"
    meta = tmp_path / "media.json"
    main([
        "--video", str(mp4), "--sample-id", "many-frames", "--count", "256", "--height", "32", "--width", "64",
        "--frames-out", str(frames), "--metadata-out", str(meta),
    ])
    result = json.loads(meta.read_text())
    assert tuple(np.load(frames, mmap_mode="r").shape) == (256, 32, 64, 3)
    assert result["source_frame_indices"][0] == 0 and result["source_frame_indices"][-1] == 399
    assert result["timestamps_seconds"] == [index / 100 for index in result["source_frame_indices"]]
    replay = tmp_path / "replay.npy"
    replay_meta = tmp_path / "replay.json"
    main([
        "--video", str(mp4), "--sample-id", "many-frames", "--count", "256", "--height", "32", "--width", "64",
        "--frames-out", str(replay), "--metadata-out", str(replay_meta), "--source-info", str(meta), "--reuse-probe",
    ])
    replay_result = json.loads(replay_meta.read_text())
    assert replay_result["reused_probe"]
    assert replay_result["frames_sha256"] == result["frames_sha256"]
