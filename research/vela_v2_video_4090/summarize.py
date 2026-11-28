"""Rebuild the native video pilot summary from archived JSON records."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median


GIB = 1 << 30


def load(raw, name):
    return gzip.decompress((raw / f"{name}.json.gz").read_bytes())


def capture_row(report):
    grid, = report["video_grid_thw"]
    tokens = report["video_tokens"]
    if tokens != math.prod(grid) // 4 or report["video_span_count"] != grid[0]:
        raise ValueError("Native video placeholder geometry does not reconcile with its grid")
    phase = report["timing"]["capture_features"]
    return {
        "source_id": report["source"]["sample_id"], "decoded_frame_count": report["source"]["selected_frames"],
        "video_tokens": tokens, "sequence_tokens": report["sequence_tokens"], "video_grid_thw": grid,
        "capture_seconds": phase["seconds"], "capture_peak_allocated_gib": phase["peak_allocated_bytes"] / GIB,
        "reference_generation_seconds": report["timing"].get("generate_reference", {}).get("seconds"),
        "shard_size_bytes": report["shard_size_bytes"], "mrope_axis_ranges": report["mrope_axis_ranges"],
    }


def train_row(report, capture, chunk_rows):
    profile = report["profile"]["updates"]
    if not report["updated_draft"] or len(profile) != 4:
        raise ValueError("Expected four actual, measured AdamW updates")
    for row in profile:
        if (row["visual_rows"] != capture["video_tokens"] or row["sequence_tokens"] != capture["sequence_tokens"]
                or row["anchor_blocks"] != 16 or row["supervised_slots"] < 1
                or row["sample_id"] != capture["source_id"]):
            raise ValueError("Native video training consumed a different workload than the capture")
    if report["visual_rows_per_rank"] != [capture["video_tokens"]]:
        raise ValueError("Expected one NCCL rank to own every native video row")
    execution = report["profile"].get("execution")
    if execution is not None and execution["visual_chunk_rows"] != chunk_rows:
        raise ValueError("The reported training chunk size disagrees with its run label")
    measured = profile[1:]
    return {
        "feature_digest": report["feature_digest"], "initial_checkpoint_sha256": report["initial_checkpoint_sha256"],
        "measured_updates": len(measured), "losses": report["losses"],
        "execution": execution,
        "supervised_slots": [row["supervised_slots"] for row in measured],
        "median_input_seconds": median(row["input_seconds"] for row in measured),
        "median_training_seconds": median(row["train_step_seconds"] for row in measured),
        "median_update_seconds": median(row["update_seconds"] for row in measured),
        "peak_allocated_gib": max(row["peak_allocated_bytes_per_rank"][0] for row in measured) / GIB,
        "peak_reserved_gib": max(row["peak_reserved_bytes_per_rank"][0] for row in measured) / GIB,
    }


def summarize_clip(raw, clip):
    initial = load(raw, f"{clip}-capture-16k")
    first = json.loads(initial)
    second = json.loads(load(raw, f"{clip}-capture-32k"))
    for key in ("model_fingerprint", "answer_ids", "question", "target_head_sha256"):
        if first[key] != second[key]:
            raise ValueError(f"Video capture controls differ at {key}")
    if (second["teacher_answer_source"] != hashlib.sha256(initial).hexdigest()
            or first["source"]["video_sha256"] != second["source"]["video_sha256"]):
        raise ValueError("The 32K run needs the exact 16K reference and original video bytes")
    captures = {"16k": capture_row(first), "32k": capture_row(second)}
    trains = {}
    for size, chunk in (("16k", 256), ("32k", 256), ("32k", 1024)):
        label = f"{size}-chunk{chunk}"
        trains[label] = train_row(json.loads(load(raw, f"{clip}-train-{label}")), captures[size], chunk)
    baseline, changed = (trains[f"32k-chunk{size}"] for size in (256, 1024))
    for key in ("feature_digest", "initial_checkpoint_sha256", "supervised_slots"):
        if baseline[key] != changed[key]:
            raise ValueError(f"The exact chunk-size arms disagree at {key}")
    left, right = baseline["execution"], changed["execution"]
    if (left is None) != (right is None):
        raise ValueError("Training chunk arms use different metadata coverage")
    if left is not None and ({k: v for k, v in left.items() if k != "visual_chunk_rows"}
                             != {k: v for k, v in right.items() if k != "visual_chunk_rows"}):
        raise ValueError("Execution settings changed beyond the training chunk size")
    if len({run["initial_checkpoint_sha256"] for run in trains.values()}) != 1:
        raise ValueError("Capture lengths used different initial draft weights")
    serving = json.loads(load(raw, f"{clip}-serving-16k"))
    if (not serving["complete"] or serving["video_tokens"] != first["video_tokens"]
            or serving["draft_checkpoint_sha256"] != baseline["initial_checkpoint_sha256"]
            or serving["prompt_ids_sha256"] != first["prompt_ids_sha256"]
            or serving["target_checkpoint"]["model_fingerprint"] != first["model_fingerprint"]
            or serving["question"] != first["question"] or "verification" not in serving):
        raise ValueError("Serving uses a different native video input or published draft")
    for key in ("sample_id", "video_sha256", "frames_sha256", "source_frame_indices", "timestamps_seconds"):
        if serving["media"][key] != first["source"][key]:
            raise ValueError(f"Serving media differs at {key}")
    first_cache_rows = {}
    for arm, reading in serving["summary"].items():
        trials = [pair[arm] for pair in serving["pairs"]]
        matches = sum(trial["tokens"] == serving["target_only_tokens"] for trial in trials)
        if (len(trials) != serving["repeats"] or reading["strict_token_matches"] != matches
                or reading["median_wall_seconds"] != median(trial["wall_seconds"] for trial in trials)):
            raise ValueError(f"Serving readout does not reconcile for {arm}")
        first_cache_rows[arm] = [trial["first_draft_cache_rows"] for trial in trials]
    return {
        "source": first["source"], "captures": captures, "training": trains, "serving": serving["summary"],
        "serving_passed": serving["passed"],
        "serving_first_draft_cache_rows": first_cache_rows,
        "serving_visual_budget": serving["max_visual_rows_per_borrowed_round"],
        "training_chunk_seconds_change_percent": 100 * (changed["median_update_seconds"] / baseline["median_update_seconds"] - 1),
        "training_chunk_loss_max_abs_diff": max(abs(a - b) for a, b in zip(
            baseline["losses"], changed["losses"], strict=True,
        )),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {clip: summarize_clip(args.raw, clip) for clip in args.clips}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
