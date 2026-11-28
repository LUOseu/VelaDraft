import pytest

from vlm_dflash.utils import write_json, write_jsonl


@pytest.mark.parametrize("shared", ("video_sha256", "frames_sha256"))
def test_native_acceptance_rejects_source_or_frame_overlap(tmp_path, shared):
    from scripts.benchmark_native_video_acceptance import heldout_rows

    train = {"video_sha256": "a" * 64, "frames_sha256": "b" * 64}
    heldout = {"video_sha256": "c" * 64, "frames_sha256": "d" * 64}
    rows = [{"reference": {"source": train}}]
    meta = tmp_path / "meta.json"
    panel = tmp_path / "panel.jsonl"
    write_jsonl(panel, [{"id": "val", "frames": "frame.npy", "media_metadata": meta.name,
                        "frame_count": 128, "question": "Describe the video."}])
    write_json(meta, {**heldout, shared: train[shared]})
    with pytest.raises(ValueError, match="overlap"):
        heldout_rows(panel, rows)
    write_json(meta, heldout)
    result = heldout_rows(panel, rows)
    assert result[0]["id"] == "val"
    assert result[0]["frames"] == tmp_path / "frame.npy"


def test_native_acceptance_counts_first_rejections_with_budget_clipping():
    from scripts.benchmark_native_video_acceptance import aggregate

    result = aggregate([
        {"verify_steps": 2, "new_tokens": 5, "accepted_tokens": 3, "draft_tokens": 4, "token_exact": True,
         "acceptance_events": [{"accepted_tokens": 2, "draft_tokens": 3}, {"accepted_tokens": 1, "draft_tokens": 1}]},
        {"verify_steps": 2, "new_tokens": 2, "accepted_tokens": 0, "draft_tokens": 1, "token_exact": False,
         "acceptance_events": [{"accepted_tokens": 0, "draft_tokens": 1}, {"accepted_tokens": 0, "draft_tokens": 0}]},
    ], 4)
    assert result["al_progress_tokens_per_round"] == 7 / 4
    assert result["al_draft_tokens_per_round"] == 3 / 4
    assert result["first_rejections_per_slot"] == [1, 0, 1]
    assert result["token_exact_samples"] == 1
