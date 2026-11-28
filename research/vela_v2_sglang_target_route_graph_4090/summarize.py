"""Recompute native SGLang target-graph routing checks from archived traces."""

import argparse
import gzip
import json
from pathlib import Path


MODES = ("eager", "target", "dual")
CONTROLS = (
    "arm", "torch", "target_config_sha256", "draft_checkpoint_sha256", "video_sha256",
    "prompt_sha256", "video_decoder", "sampling", "expected_native_video",
)


def load(raw, label):
    with gzip.open(raw / f"{label}.json.gz", "rt") as source:
        result = json.load(source)
    with gzip.open(raw / f"{label}.exit.gz", "rt") as source:
        if int(source.read()) or result["status"] != "complete":
            raise ValueError(f"Expected a successful native run for {label}.")
    return result


def state(snapshot):
    return snapshot["scheduler_states"][0]["velaserve"]


def summarize(raw):
    reports = {mode: load(raw, mode) for mode in MODES}
    eager = reports["eager"]
    expected = eager["expected_native_video"]["video_tokens"]
    ref = {row["id"]: row for row in eager["case"]["requests"]}
    results = {}
    for mode, report in reports.items():
        if any(report[key] != eager[key] for key in CONTROLS):
            raise ValueError(f"Matched video controls changed in {mode}.")
        config = {**eager["configuration"], "disable_decode_cuda_graph": mode == "eager"}
        env = eager["environment"].copy()
        if mode == "dual":
            env.update(VELA_SGLANG_PROPOSAL_GRAPH_BATCHES="1,2",
                       VELA_SGLANG_PROPOSAL_GRAPH_TEXT="2048",
                       VELA_SGLANG_PROPOSAL_GRAPH_VISUAL="2048")
        if report["configuration"] != config or report["environment"] != env:
            raise ValueError(f"Only the declared target and draft graph switches may vary in {mode}.")
        case = report["case"]
        rows = {row["id"]: row for row in case["requests"]}
        if (len(rows) != 2 or rows.keys() != ref.keys()
                or any(row["status"] != "completed" or len(row["tokens"]) != 32
                       or not row["video_geometry_matches"] or row["native_meta"]["video_tokens"] != expected
                       or row["native_video"]["native_prompt_ids_sha256"]
                       != ref[row_id]["native_video"]["native_prompt_ids_sha256"] for row_id, row in rows.items())):
            raise ValueError(f"Different native input or incomplete response in {mode}.")
        worker = state(report["server_info_after"])
        route = worker["visual_route"]
        proposal = worker["proposal_graph"]
        summary = case["summary"]
        spec = summary["speculative"]
        calls = worker["proposal_calls"]
        visual_rows = worker["peak_proposal_borrowed_visual_tokens"]
        if (not calls or route["scored_requests"] != spec["rounds"]
                or route["target_query_graph_forwards"] != (0 if mode == "eager" else calls)
                or proposal["replays"] != (calls if mode == "dual" else 0)
                or visual_rows != 2 * ((expected + 31) // 32)
                or not worker["borrowed_pages_alias_target_storage"] or worker["stock_draft_kv_pool_allocated"]):
            raise ValueError(f"Missing native execution, target backing or routing evidence in {mode}.")
        results[mode] = {
            "ttft_p50_ms": summary["ttft_ms"]["p50"], "tpot_p50_ms": summary["tpot_ms"]["p50"],
            "e2e_p50_ms": summary["e2e_ms"]["p50"],
            "accepted_draft_tokens": spec["accepted"], "request_verification_rounds": spec["rounds"],
            "accept_length": 1 + spec["accepted"] / spec["rounds"],
            "same_output_ids_as_eager": sum(row["tokens"] == ref[key]["tokens"] for key, row in rows.items()),
            "peak_borrowed_visual_rows": visual_rows, "target_queries": route, "proposal_graph": proposal,
        }

    padded = load(raw, "padded")
    case, = padded["cases"]
    worker = state(case["server_info_after"])
    route = worker["visual_route"]
    if (case["summary"]["completed"] != 6 or worker["max_proposal_batch"] != 3
            or route["target_query_captured_rows"] != [32] or not route["target_query_padded_graph_forwards"]
            or route["target_query_padded_graph_forwards"] != route["target_query_graph_forwards"]
            or route["scored_requests"] != case["summary"]["speculative"]["rounds"]):
        raise ValueError("Expected live padded target graph queries with all requests completed.")
    return {
        "video": {"sha256": eager["video_sha256"], "native_visual_tokens_per_request": expected, "arms": results},
        "padded_images": {"completed": case["summary"]["completed"], "max_proposal_batch": worker["max_proposal_batch"],
                          "target_queries": route},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, sort_keys=True, allow_nan=False) + "\n")
