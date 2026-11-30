"""Recompute the paired and long-video capture readouts from archived runs."""

import argparse
import gzip
import json
import math
import statistics
from pathlib import Path


PAIRED = ("capture32-all-a", "capture32-selected-a", "capture32-selected-b", "capture32-all-b")
SOURCE_KEYS = ("sample_id", "video_sha256", "frames_sha256", "source_frame_indices", "timestamps_seconds")
CONTROLS = (
    "model_fingerprint", "question", "capture_layers", "hidden_shape", "hidden_dtype", "answer_ids",
    "video_tokens", "sequence_tokens", "video_grid_thw", "teacher_answer_source", "prompt_ids_sha256",
)
GIB = 1 << 30


def read_json(raw, name):
    return json.loads(gzip.decompress((raw / f"{name}.json.gz").read_bytes()))


def read_status(raw, name):
    code = int(gzip.decompress((raw / f"{name}.exit.gz").read_bytes()).decode().strip())
    if code == 0:
        return {"status": "complete", "exit": code}
    log = gzip.decompress((raw / f"{name}.log.gz").read_bytes()).decode(errors="replace")
    oom = next((line.strip() for line in log.splitlines() if line.startswith("torch.OutOfMemoryError:")), None)
    lines = log.strip().splitlines()
    return {"status": "cuda_oom" if oom else "error", "exit": code,
            "last_error": oom if oom else lines[-1] if lines else None}


def same_capture(left, right):
    return all(left[key] == right[key] for key in CONTROLS) and all(
        left["source"][key] == right["source"][key] for key in SOURCE_KEYS
    )


def capture_metrics(run, expected):
    tokens = run["video_tokens"]
    if tokens != expected or tokens != math.prod(run["video_grid_thw"][0]) // 4:
        raise ValueError("Native video token count disagrees with the selected geometry")
    if run["video_span_count"] != run["video_grid_thw"][0][0] or run["hidden_shape"][0] != run["sequence_tokens"]:
        raise ValueError("Capture has an inconsistent temporal or sequence axis")
    phase = run["timing"]["capture_features"]
    return {
        "hidden_capture": run["hidden_capture"], "input_frames": run["source"]["selected_frames"],
        "vision_rope_chunk_rows": run.get("vision_rope_chunk_rows", 0),
        "video_tokens": tokens, "sequence_tokens": run["sequence_tokens"], "hidden_shape": run["hidden_shape"],
        "video_grid_thw": run["video_grid_thw"], "seconds": phase["seconds"],
        "peak_allocated_gib": phase["peak_allocated_bytes"] / GIB, "peak_reserved_gib": phase["peak_reserved_bytes"] / GIB,
        "hidden_sha256": run["hidden_sha256"], "position3_sha256": run["position3_sha256"],
    }


def training_metrics(train, capture, sample_id):
    updates = train["profile"]["updates"]
    measured = updates[1:]
    video_tokens = capture["video_tokens"]
    if (train["backend"] != "nccl" or not train["updated_draft"] or len(measured) != 3
            or len(train["losses"]) != 4 or train["visual_rows_per_rank"] != [video_tokens]
            or not all(math.isfinite(loss) for loss in train["losses"])):
        raise ValueError("The pilot needs four finite actual single-rank NCCL updates")
    if any(row["sequence_tokens"] != capture["sequence_tokens"] or row["visual_rows"] != video_tokens
           or row["sample_id"] != sample_id or row["supervised_slots"] != 112 for row in updates):
        raise ValueError("Training consumed a different video sequence or supervision")
    return {
        "feature_digest": train["feature_digest"], "initial_checkpoint_sha256": train["initial_checkpoint_sha256"],
        "execution": train["profile"]["execution"], "losses": train["losses"], "supervised_slots_per_update": 112,
        "median_update_seconds": statistics.median(row["update_seconds"] for row in measured),
        "peak_allocated_gib": max(row["peak_allocated_bytes_per_rank"][0] for row in measured) / GIB,
        "peak_reserved_gib": max(row["peak_reserved_bytes_per_rank"][0] for row in measured) / GIB,
    }


def summarize(raw):
    slow = read_json(raw, PAIRED[0])
    work = {}
    for case in PAIRED:
        run = read_json(raw, case)
        if read_status(raw, case)["status"] != "complete" or not same_capture(run, slow):
            raise ValueError(f"Missing matched 32K capture at {case}")
        if run["hidden_sha256"] != slow["hidden_sha256"] or run["position3_sha256"] != slow["position3_sha256"]:
            raise ValueError(f"Expected byte-identical features and positions at {case}")
        work[case] = capture_metrics(run, 33792)
    median_summaries = {
        preset: {metric: statistics.median(
            c[metric] for c in work.values() if c["hidden_capture"] == preset
        ) for metric in ("seconds", "peak_allocated_gib", "peak_reserved_gib")}
        for preset in ("all", "selected")
    }
    rope32 = read_json(raw, "capture32-selected-rope")
    if (not same_capture(rope32, slow) or rope32["hidden_capture"] != "selected"
            or rope32["vision_rope_chunk_rows"] <= 0
            or any(rope32[key] != slow[key] for key in ("hidden_sha256", "position3_sha256"))):
        raise ValueError("Tiled vision RoPE must reproduce the 32K features and positions exactly")
    runs = {}
    for case, tokens in (
        ("capture64-selected", 67584), ("capture64-all", 67584), ("capture128-selected", 135168),
        ("capture128-selected-rope", 135168),
        ("capture128-expandable-rope-chunked", 135168), ("capture128-expandable-rope-native", 135168),
        ("capture128-stored", 135168),
    ):
        status = read_status(raw, case)
        if status["status"] == "complete":
            run = read_json(raw, case)
            if (run["source"]["video_sha256"] != slow["source"]["video_sha256"]
                    or run["model_fingerprint"] != slow["model_fingerprint"] or run["answer_ids"] != slow["answer_ids"]):
                raise ValueError(f"Long capture switched source video, target or reference at {case}")
            status.update(capture_metrics(run, tokens))
        runs[case] = status
    if runs["capture64-selected"]["status"] != "complete":
        raise ValueError("Expected a complete 64K production FeatureStore")
    stored64 = read_json(raw, "capture64-selected")
    replay64 = read_json(raw, "capture64-selected-verified")
    if not same_capture(stored64, replay64) or any(stored64[key] != replay64[key]
                                                  for key in ("hidden_sha256", "position3_sha256")):
        raise ValueError("The released capture path does not reproduce the 64K training store")
    if runs["capture64-all"]["status"] == "complete":
        left = read_json(raw, "capture64-all")
        right = read_json(raw, "capture64-selected")
        if not same_capture(left, right) or any(left[key] != right[key] for key in ("hidden_sha256", "position3_sha256")):
            raise ValueError("Completed 64K arms did not match exactly")
    chunked128 = "capture128-expandable-rope-chunked"
    native128 = "capture128-expandable-rope-native"
    if all(runs[case]["status"] == "complete" for case in (chunked128, native128)):
        left, right = (read_json(raw, name) for name in (chunked128, native128))
        if not same_capture(left, right) or any(left[key] != right[key] for key in ("hidden_sha256", "position3_sha256")):
            raise ValueError("Completed 128K arms did not match exactly")
    sample_id = slow["source"]["sample_id"]
    training64 = training_metrics(read_json(raw, "train64"), runs["capture64-selected"], sample_id)
    training128 = read_status(raw, "train128") if (raw / "train128.exit.gz").is_file() else {"status": "not_started"}
    if runs["capture128-stored"]["status"] == "complete":
        stored128 = read_json(raw, "capture128-stored")
        replay128 = read_json(raw, chunked128)
        if (not same_capture(stored128, replay128) or stored128["target_head_sha256"] != stored64["target_head_sha256"]
                or any(stored128[key] != replay128[key] for key in ("hidden_sha256", "position3_sha256"))):
            raise ValueError("128K FeatureStore differs from the independently measured capture or frozen head")
        if training128["status"] == "complete":
            training128.update(training_metrics(read_json(raw, "train128"), runs["capture128-stored"], sample_id))
            if training128["initial_checkpoint_sha256"] != training64["initial_checkpoint_sha256"]:
                raise ValueError("128K training used a different initial draft")
    before = median_summaries["all"]["peak_allocated_gib"]
    after = median_summaries["selected"]["peak_allocated_gib"]
    return {
        "video_sha256": slow["source"]["video_sha256"], "sample_id": slow["source"]["sample_id"],
        "duration_seconds": slow["source"]["duration_seconds"], "paired_capture32": work,
        "paired_medians": median_summaries, "paired_peak_reduction_percent": 100 * (before - after) / before,
        "vision_rope_check32": capture_metrics(rope32, 33792),
        "released_capture64_check": capture_metrics(replay64, 67584),
        "long_captures": runs,
        "training64": training64, "training128": training128,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
