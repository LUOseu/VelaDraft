def _argv(tmp_path, *extra):
    return [
        "--config", str(tmp_path / "config.yaml"), "--contract", str(tmp_path / "contract.json"),
        "--checkpoint", str(tmp_path / "ckpt.pt"), "--frames", str(tmp_path / "frames.npy"),
        "--media-metadata", str(tmp_path / "media.json"), "--question", "Describe the video.",
        "--output", str(tmp_path / "out.json"), *extra,
    ]


def test_video_benchmark_forwards_draft_attention_backend(monkeypatch, tmp_path):
    import scripts.benchmark_shared_visual_video as video

    seen = {}
    monkeypatch.setattr(video, "benchmark", lambda args: seen.update(backend=args.draft_attention_backend) or True)
    video.main(_argv(tmp_path, "--draft-attention-backend", "sdpa"))
    assert seen["backend"] == "sdpa"


def test_video_benchmark_defaults_to_checkpoint_attention(monkeypatch, tmp_path):
    import scripts.benchmark_shared_visual_video as video

    seen = {}
    monkeypatch.setattr(video, "benchmark", lambda args: seen.update(backend=args.draft_attention_backend) or True)
    video.main(_argv(tmp_path))
    assert seen["backend"] is None
