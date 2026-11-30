#!/usr/bin/env python3
"""Summarize completed G1 pairs and retain their native execution evidence."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash.utils import read_json, sha256_file, write_json


def pair(root, left_name, right_name, *, video):
    paths = [root / f"{name}.json" for name in (left_name, right_name)]
    if not all(path.is_file() for path in paths):
        return None
    left, right = map(read_json, paths)
    if any(report["status"] != "complete" for report in (left, right)):
        return None
    identity = ("device", "source_sha256", "sampling", "session_prompts_sha256", "target_config_sha256",
                "video_assets" if video else "session_images")
    if any(left[key] != right[key] for key in identity):
        raise ValueError(f"Unmatched model, input or sampling for {left_name} and {right_name}.")
    if video and left["draft_checkpoint_sha256"] != right["draft_checkpoint_sha256"]:
        raise ValueError("Video routing comparisons require identical adapted or legacy draft weights.")
    result = {"report_sha256": [sha256_file(path) for path in paths], "cases": {}}
    for a, b in zip(left["cases"], right["cases"], strict=True):
        if (a["workload"], a["repeat"]) != (b["workload"], b["repeat"]):
            raise ValueError("Unmatched native workloads.")
        pairs = list(zip(a["requests"], b["requests"], strict=True))
        for x, y in pairs:
            if any(x[key] != y[key] for key in ("id", "session_id", "prompt_token_count")):
                raise ValueError("Unmatched native requests.")
            if video and not (x["video_geometry_matches"] and y["video_geometry_matches"]
                              and x["native_video"]["video_tokens"] == y["native_video"]["video_tokens"] == 37_632
                              and x["native_video"]["native_prompt_ids_sha256"] ==
                              y["native_video"]["native_prompt_ids_sha256"]):
                raise ValueError("Native video tokenization or geometry differs.")
        x, y = a["summary"], b["summary"]
        left_pool = a["server_info_after"]["max_total_num_tokens"]
        right_snapshot = b["server_info_after"]
        worker = right_snapshot["scheduler_states"][0].get("velaserve")
        left_worker = a["server_info_after"]["scheduler_states"][0].get("velaserve")
        counts = {
            "exact_requests": sum(u["status"] == v["status"] == "completed" and u["tokens"] == v["tokens"]
                                  for u, v in pairs),
            "paired_requests": len(pairs), "all_completed": x["completed"] == y["completed"] == len(pairs),
            "throughput_tok_s": [x["output_tokens_per_second"], y["output_tokens_per_second"]],
            "throughput_ratio": y["output_tokens_per_second"] / x["output_tokens_per_second"]
            if x["output_tokens_per_second"] else None,
            "p50_tpot_ms": [x["tpot_ms"]["p50"], y["tpot_ms"]["p50"]],
            "target_pool_slots": [left_pool, right_snapshot["max_total_num_tokens"]],
            "visual_worker": worker,
        }
        if video:
            counts["target_pool_matched"] = left_pool == right_snapshot["max_total_num_tokens"]
            counts["al"] = [s["completed_output_tokens"] / s["speculative"]["rounds"] if s["speculative"].get("rounds") else None
                            for s in (x, y)]
            counts["delta_p50_tpot_ms"] = (y["tpot_ms"]["p50"] - x["tpot_ms"]["p50"]
                                           if None not in counts["p50_tpot_ms"] else None)
            counts["proposal_graph_replays"] = [entry["proposal_graph"]["replays"]
                                                for entry in (left_worker, worker)]
        result["cases"][a["workload"]["id"]] = counts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    groups = {
        "video_legacy": ("video-legacy-stride", "video-legacy-interval", True),
        "video_adapted": ("video-stride", "video-interval", True),
        "video_adapted_matched_pool": ("video-stride-matched-pool", "video-interval", True),
        "image_full_projected": ("image-ar", "image-projected", False),
        "image_roofline": ("image-ar", "image-roofline", False),
    }
    result = {key: pair(args.directory, left, right, video=video) for key, (left, right, video) in groups.items()}
    write_json(args.directory / "matched-summary.json", result)


if __name__ == "__main__":
    main()
