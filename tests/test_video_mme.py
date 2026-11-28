"""CPU regressions for the Video-MME v1 input and answer format."""

from hashlib import sha256

import pytest

from vlm_dflash.eval import video_mme


def _question(video_id, youtube_id, turn):
    return {
        "video_id": video_id,
        "videoID": youtube_id,
        "duration": "long",
        "domain": "Knowledge",
        "sub_category": "Biology & Medicine",
        "question_id": f"{video_id}-{turn}",
        "task_type": "Object Recognition",
        "question": "Which shape appears?",
        "options": ["A. Circle", "B. Square", "C. Triangle", "D. Star"],
        "answer": "D",
    }


def _write_annotations(path, rows):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    parquet.write_table(arrow.Table.from_pylist(rows), path, row_group_size=2)


def test_load_selected_questions_in_annotation_order_with_both_video_names(tmp_path):
    rows = [
        _question("002", "youtube_002", 2),
        _question("003", "youtube_003", 1),
        _question("001", "youtube_001", 1),
        _question("002", "youtube_002", 1),
    ]
    annotations = tmp_path / "annotations.parquet"
    _write_annotations(annotations, rows)
    numbered_video = tmp_path / "001.mp4"
    numbered_video.write_bytes(b"numbered video")
    youtube_video = tmp_path / "youtube_002.mp4"
    youtube_video.write_bytes(b"youtube video")

    sessions = video_mme.load_video_mme(annotations, tmp_path, ["001", "002"])

    assert [session["id"] for session in sessions] == ["002-2", "001-1", "002-1"]
    assert sessions[0] == {
        "id": "002-2",
        "video_id": "002",
        "video_path": youtube_video,
        "video_sha256": sha256(b"youtube video").hexdigest(),
        "duration": "long",
        "task_type": "Object Recognition",
        "question": rows[0]["question"],
        "options": rows[0]["options"],
        "answer": "D",
    }
    assert sessions[1]["video_path"] == numbered_video
    assert sessions[1]["video_sha256"] == sha256(b"numbered video").hexdigest()
    assert sessions[2]["video_sha256"] == sessions[0]["video_sha256"]


def test_load_rejects_a_requested_video_absent_from_annotations(tmp_path):
    annotations = tmp_path / "annotations.parquet"
    _write_annotations(annotations, [_question("001", "youtube_001", 1)])
    (tmp_path / "001.mp4").write_bytes(b"first video")

    with pytest.raises(ValueError, match="999"):
        video_mme.load_video_mme(annotations, tmp_path, ["001", "999"])


@pytest.mark.parametrize("selection", [None, ["001", "002"]])
def test_load_rejects_a_selected_annotation_without_its_mp4(tmp_path, selection):
    annotations = tmp_path / "annotations.parquet"
    _write_annotations(
        annotations, [_question("001", "youtube_001", 1), _question("002", "youtube_002", 1)]
    )
    (tmp_path / "001.mp4").write_bytes(b"first video")

    with pytest.raises(FileNotFoundError, match="002"):
        video_mme.load_video_mme(annotations, tmp_path, selection)


def test_limit_resolves_only_the_offered_questions_media(tmp_path):
    annotations = tmp_path / "annotations.parquet"
    _write_annotations(
        annotations, [_question("001", "youtube_001", 1), _question("002", "youtube_002", 1)]
    )
    (tmp_path / "001.mp4").write_bytes(b"first video")
    sessions = video_mme.load_video_mme(annotations, tmp_path, limit=1)
    assert [session["id"] for session in sessions] == ["001-1"]


def test_load_rejects_two_candidate_files_for_one_clip(tmp_path):
    annotations = tmp_path / "annotations.parquet"
    _write_annotations(annotations, [_question("001", "youtube_001", 1)])
    (tmp_path / "001.mp4").write_bytes(b"numbered video")
    (tmp_path / "youtube_001.mp4").write_bytes(b"different youtube video")

    with pytest.raises(ValueError, match=r"001\.mp4.*youtube_001\.mp4"):
        video_mme.load_video_mme(annotations, tmp_path)


def test_load_names_missing_annotation_columns(tmp_path):
    annotations = tmp_path / "annotations.parquet"
    row = _question("001", "youtube_001", 1)
    del row["options"]
    _write_annotations(annotations, [row])

    with pytest.raises(ValueError, match="options"):
        video_mme.load_video_mme(annotations, tmp_path)


def test_render_uses_the_official_prompt_without_subtitles():
    prompt = video_mme.render_question(_question("001", "youtube_001", 1))

    assert prompt == (
        "Select the best answer to the following multiple-choice question based on the video. "
        "Respond with only the letter (A, B, C, or D) of the correct option.\n"
        "Which shape appears?\n"
        "A. Circle\n"
        "B. Square\n"
        "C. Triangle\n"
        "D. Star\n"
        "The best answer is:"
    )


@pytest.mark.parametrize(
    ("response", "letter"),
    [
        (" \n(D). ", "D"),
        ("The correct answer is: C.", "C"),
        ("Answer: D", "D"),
        ("Because of the video, the correct answer is D.", "B"),
        ("Best answer: D", "B"),  # Upstream joins this prefix to the next literal.
        ("Best option: D", "B"),
        ("Best answer:Best option: D", "D"),
        ("one two three four five six seven eight nine ten eleven A", "A"),
        ("b", ""),
        ("Ｄ", ""),
        ("", ""),
    ],
)
def test_extract_choice_matches_official_v1_parser(response, letter):
    assert video_mme.extract_choice(response) == letter
