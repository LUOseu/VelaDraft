"""Recompute the matched native long-video visual-route trials."""

import argparse
import gzip
import json
from pathlib import Path


MODES = ("full", "stride", "attention")
CONTROLS = (
    "configuration", "arm", "torch", "target_config_sha256", "draft_checkpoint_sha256", "video_sha256",
    "prompt_sha256", "video_decoder", "sampling", "expected_native_video",
)


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as file:
        return file.read()


def load(raw, label):
    report = json.loads(read(raw, f"{label}.json"))
    if int(read(raw, f"{label}.exit")) or report["status"] != "complete":
        raise ValueError(f"Missing complete native run {label}.")
    return report


def state(report):
    return report["server_info_after"]["scheduler_states"][0]["velaserve"]


def summarize_clip(raw, clip):
    reports = {mode: load(raw, f"{clip}-{mode}") for mode in MODES}
    full = reports["full"]
    expected_tokens = full["expected_native_video"]["video_tokens"]
    rows_full = {row["id"]: row for row in full["case"]["requests"]}
    route_controls = {"full": None, "stride": "stride:32", "attention": "attention:32:33"}
    paths = {}
    for mode, report in reports.items():
        if any(report[key] != full[key] for key in CONTROLS):
            raise ValueError(f"Nonmatching controls for {clip}/{mode}.")
        if report["environment"] != {**full["environment"], "VELA_SGLANG_VISUAL_ROUTE": route_controls[mode]}:
            raise ValueError(f"Unexpected routing for {clip}/{mode}.")
        case = report["case"]
        rows = {row["id"]: row for row in case["requests"]}
        if (len(rows) != 2 or rows.keys() != rows_full.keys()
                or any(row["status"] != "completed" or len(row["tokens"]) != 32
                       or not row["video_geometry_matches"]
                       or row["native_meta"]["video_tokens"] != expected_tokens
                       or row["native_video"]["native_prompt_ids_sha256"]
                       != rows_full[row_id]["native_video"]["native_prompt_ids_sha256"] for row_id, row in rows.items())):
            raise ValueError(f"Missing native input or terminal match for {clip}/{mode}.")
        worker = state(report)
        visual_rows = expected_tokens if mode == "full" else (expected_tokens + 31) // 32
        if (worker["max_proposal_batch"] != 2 or not worker["borrowed_pages_alias_target_storage"]
                or worker["stock_draft_kv_pool_allocated"]
                or worker["peak_proposal_borrowed_visual_tokens"] != visual_rows * 2):
            raise ValueError(f"Unexpected proposal budget or native backing for {clip}/{mode}.")
        summary = case["summary"]
        spec = summary["speculative"]
        if spec["status"] != "complete" or not spec["rounds"]:
            raise ValueError(f"Missing native acceptance counters for {clip}/{mode}.")
        route = worker["visual_route"]
        scored = route["scored_requests"] if route is not None else 0
        if scored != (spec["rounds"] if mode == "attention" else 0):
            raise ValueError(f"Router did not score each executed request round for {clip}/{mode}.")
        paths[mode] = {
            "completed": len(rows), "same_output_ids_as_full": sum(row["tokens"] == rows_full[k]["tokens"] for k, row in rows.items()),
            "ttft_p50_ms": summary["ttft_ms"]["p50"], "tpot_p50_ms": summary["tpot_ms"]["p50"],
            "e2e_p50_ms": summary["e2e_ms"]["p50"], "peak_borrowed_visual_rows": worker["peak_proposal_borrowed_visual_tokens"],
            "verified_request_rounds": spec["rounds"], "accepted_draft_tokens": spec["accepted"],
            "accept_length": 1 + spec["accepted"] / spec["rounds"],
            "scored_request_rounds": scored,
            "target_token_capacity": report["server_info_after"]["max_total_num_tokens"],
        }
    return {"video_sha256": full["video_sha256"], "native_visual_tokens_per_request": expected_tokens, "arms": paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"clips": {clip: summarize_clip(args.raw, clip) for clip in ("625", "355")}}
    profile = load(args.raw, "profile")
    baseline = load(args.raw, "625-attention")
    if any(profile[key] != baseline[key] for key in (*CONTROLS, "environment")):
        raise ValueError("The CUDA selection profile changed the 625 attention controls.")
    worker = state(profile)
    timings = worker["visual_route_cuda_profile"]
    if not (profile["case"]["summary"]["completed"] == 2
            and timings["complete_calls"] == timings["recorded_calls"] == worker["visual_route"]["scored_requests"]
            == profile["case"]["summary"]["speculative"]["rounds"]):
        raise ValueError("Expected one completed event pair per scored native request round.")
    result["attention_profile_625"] = timings
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
