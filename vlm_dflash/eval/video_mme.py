"""Local annotations, subtitle-free prompts and answer extraction for Video-MME v1.

The official prompt is documented in the benchmark README.
https://github.com/MME-Benchmarks/Video-MME/blob/06c2315b892f88578f81d73205d07cf576f292b9/README.md#-evaluation-pipeline

The README links to this answer evaluator.
https://github.com/thanku-all/parse_answer/blob/afd52cfe3dde5b3685e0d4f760c10c756860c758/eval_your_results.py
"""

from __future__ import annotations

import re
from pathlib import Path

from ..utils import sha256_file

_ANNOTATION_COLUMNS = (
    "video_id", "videoID", "question_id", "duration", "task_type", "question", "options", "answer",
)
_PROMPT_INSTRUCTION = (
    "Select the best answer to the following multiple-choice question based on the video. "
    "Respond with only the letter (A, B, C, or D) of the correct option."
)
_ANSWER_PREFIXES = (
    "The best answer is",
    "The correct answer is",
    "The answer is",
    "The answer",
    # Missing commas in the upstream Python list concatenate these pairs.
    "The best option isThe correct option is",
    "Best answer:Best option:",
    "Answer:",
    "Option:",
    "The correct answer",
    "The correct option",
)


def _resolve_video(video_dir: Path, video_id: str, youtube_id: str) -> Path:
    candidates = [video_dir / f"{name}.mp4" for name in dict.fromkeys((video_id, youtube_id))]
    matches = [path for path in candidates if path.is_file()]
    if not matches:
        expected = " or ".join(str(path) for path in candidates)
        raise FileNotFoundError(f"Missing Video-MME MP4 for video {video_id}: expected {expected}")
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous Video-MME MP4 for video {video_id}: found {matches[0]} and {matches[1]}"
        )
    return matches[0]


def load_video_mme(
    annotation_path: Path, video_dir: Path, video_ids: list[str] | None = None, *, limit: int | None = None,
) -> list[dict]:
    """Load one session per question in annotation order.

    ``video_ids`` selects official ``video_id`` values, including any leading zeros.
    With ``None``, every annotated clip is selected. Each selected clip must have
    one MP4 named with its ``video_id`` or its YouTube ``videoID``.
    A question limit is applied before resolving media.
    """
    from pyarrow.parquet import ParquetFile

    with ParquetFile(annotation_path) as annotations:
        missing_columns = set(_ANNOTATION_COLUMNS).difference(annotations.schema_arrow.names)
        if missing_columns:
            names = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing Video-MME annotation columns: {names}")
        rows = annotations.read(columns=_ANNOTATION_COLUMNS).to_pylist()

    if video_ids is not None:
        requested = set(video_ids)
        rows = [row for row in rows if row["video_id"] in requested]
        missing_ids = requested.difference(row["video_id"] for row in rows)
        if missing_ids:
            raise ValueError(f"Unknown Video-MME video IDs: {', '.join(sorted(missing_ids))}")
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError("The Video-MME question limit must be a positive integer.")
        rows = rows[:limit]

    video_dir = Path(video_dir).resolve()
    media: dict[str, tuple[Path, str]] = {}
    sessions = []
    for row in rows:
        video_id = row["video_id"]
        if video_id not in media:
            path = _resolve_video(video_dir, video_id, row["videoID"])
            media[video_id] = (path, sha256_file(path))
        video_path, video_sha256 = media[video_id]
        sessions.append({
            "id": row["question_id"],
            "video_id": video_id,
            "video_path": video_path,
            "video_sha256": video_sha256,
            "duration": row["duration"],
            "task_type": row["task_type"],
            "question": row["question"],
            "options": row["options"],
            "answer": row["answer"],
        })
    return sessions


def render_question(session: dict) -> str:
    """Format a question and its labeled options for video without subtitles."""
    return "\n".join((_PROMPT_INSTRUCTION, session["question"], *session["options"], "The best answer is:"))


def extract_choice(text: str) -> str:
    """Match the first uppercase A–D anywhere after case-sensitive replacements.

    Capital letters inside words count, so ``Best answer: D`` is scored as B.
    The official evaluator excludes empty extractions from its accuracy denominator.
    """
    text = text.strip()
    for prefix in _ANSWER_PREFIXES:
        text = text.replace(prefix, "")
    choice = re.search(r"[A-D]", text)
    return choice.group() if choice else ""
