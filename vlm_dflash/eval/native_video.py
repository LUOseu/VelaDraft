"""Native video workload rendering, input auditing and Video-MME result grading."""

from contextlib import contextmanager
import hashlib
import json
import math
import time
from unittest.mock import patch

from .video_mme import extract_choice, render_question


_DESCRIPTION_PROMPT = (
    "Describe the events shown in this video in a detailed paragraph. Start directly with the description."
)


def prepare_video_requests(target, sessions, *, description=False):
    from transformers import AutoProcessor

    from ..target.prompts import render_conversation

    processor = AutoProcessor.from_pretrained(target, local_files_only=True)
    return [
        {
            "prompt": render_conversation(processor, [{
                "role": "user",
                "content": [{"type": "video"}, {
                    "type": "text", "text": _DESCRIPTION_PROMPT if description else render_question(session),
                }],
            }], add_generation_prompt=True),
            "multi_modal_data": {"video": str(session["video_path"])},
        }
        for session in sessions
    ]


def expected_video_geometry(target, frames, height, width):
    vision = json.loads((target / "config.json").read_text())["vision_config"]
    patch_size = vision["patch_size"]
    temporal_size = vision["temporal_patch_size"]
    merge_size = vision["spatial_merge_size"]
    spatial_unit = patch_size * merge_size
    if frames % temporal_size or height % spatial_unit or width % spatial_unit:
        raise ValueError("Video controls must align to the target's temporal and spatial patch sizes.")
    grid = [frames // temporal_size, height // patch_size, width // patch_size]
    return {"video_grid_thw": [grid], "video_tokens": math.prod(grid) // merge_size**2}


def observe_tokenized_video(tokenized, elapsed):
    """Copy video spans from the native processor result before scheduler padding."""
    ids = list(tokenized.input_ids)
    spans, grids = [], []
    for item in tokenized.mm_inputs.mm_items:
        if not item.is_video():
            raise ValueError("Expected a video-only multimodal request.")
        spans.extend(item.offsets or ())
        grid = getattr(item, "video_grid_thw", None)
        if grid is not None:
            if hasattr(grid, "tolist"):
                grid = grid.tolist()
            grids.extend(grid if grid and isinstance(grid[0], (list, tuple)) else [grid])
    if not spans:
        raise ValueError("The native processor did not expose video token offsets.")
    spans.sort()
    previous = -1
    for start, end in spans:
        if not previous < start <= end < len(ids):
            raise ValueError("Native video spans overlap or fall outside the tokenized prompt.")
        previous = end
    video_id = tokenized.mm_inputs.video_token_id
    if type(video_id) is not int:
        raise ValueError("The native processor did not expose a video placeholder token ID.")
    runs = []
    for position, token in enumerate(ids):
        if token == video_id:
            if runs and runs[-1][1] == position - 1:
                runs[-1][1] = position
            else:
                runs.append([position, position])
    if runs != [list(span) for span in spans]:
        raise ValueError("The native video spans do not match the video placeholders.")
    return {
        "video_tokens": sum(end + 1 - start for start, end in spans),
        "prompt_tokens": len(ids),
        "video_grid_thw": grids,
        "video_token_id": video_id,
        "spans": [list(span) for span in spans],
        "native_prompt_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        "tokenization_seconds": elapsed,
    }


@contextmanager
def audit_video_tokenization(manager):
    """Observe one benchmark engine's pinned local tokenizer before dispatch."""
    original = manager._tokenize_one_request
    observed = {}

    async def tokenize(request):
        started = time.perf_counter()
        tokenized = await original(request)
        elapsed = time.perf_counter() - started
        try:
            observed[request.rid] = observe_tokenized_video(tokenized, elapsed)
        except (AttributeError, TypeError, ValueError) as error:
            # Preserve inference outcomes and explicitly identify missing input evidence.
            observed[request.rid] = {"error": str(error), "tokenization_seconds": elapsed}
        return tokenized

    with patch.object(manager, "_tokenize_one_request", tokenize):
        yield observed


def grade_video_case(result, session_answers, tokenizer, observed, geometry, *, geometry_by_session=None):
    rows = result["requests"]
    for row in rows:
        expected = geometry if geometry_by_session is None else geometry_by_session[row["session_id"]]
        count = expected["video_grid_thw"][0][0]
        group_width = expected["video_tokens"] // count
        native = observed.pop(row["id"], None)
        parts = row.pop("native_text_parts", [])
        text = "".join(parts) if parts else (
            tokenizer.decode(row["tokens"], skip_special_tokens=True) if row["tokens"] else ""
        )
        spans = native.get("spans", ()) if native else ()
        groups_match = len(spans) == count and all(end + 1 - start == group_width for start, end in spans)
        row.update(
            native_video=native, answer_text=text,
            answer_text_source="native_stream" if parts else "tokenizer_decode",
            video_geometry_matches=bool(native) and all(native.get(key) == value for key, value in expected.items())
            and native.get("prompt_tokens") == row["prompt_token_count"] and groups_match
            and row["native_meta"].get("video_tokens") == expected["video_tokens"],
        )
        if session_answers is not None:
            choice = extract_choice(text) if row["status"] == "completed" else ""
            answer = session_answers[row["session_id"]]
            row.update(answer_choice=choice, official_answer=answer, answer_correct=bool(choice) and choice == answer)
    matching_geometry = sum(row["video_geometry_matches"] for row in rows)
    if session_answers is None:
        result["summary"]["video_geometry"] = {"matching_native_video_geometry": matching_geometry}
        return
    offered = len(rows)
    answered = sum(bool(row["answer_choice"]) for row in rows)
    correct = sum(row["answer_correct"] for row in rows)
    result["summary"]["video_mme"] = {
        "offered": offered,
        "unique_questions": len({row["session_id"] for row in rows}),
        "official_answered": answered,
        "correct": correct,
        "official_answered_only_accuracy": correct / answered if answered else 0.0,
        "offered_accuracy": correct / offered if offered else 0.0,
        "matching_native_video_geometry": matching_geometry,
    }
