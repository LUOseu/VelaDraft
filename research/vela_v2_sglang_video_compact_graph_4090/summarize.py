"""Reconcile native long-video target rows, timing, outputs and graph KV."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_compact_graph_4090.summarize import GRAPH_ENV, WIDTH_ENV, graph_stats
from research.vela_v2_sglang_compact_verify_4090.summarize import actual_compact_rows, load, read
from research.vela_v2_sglang_video_budget_4090.video_qa import PROTOCOL, extract_leading_choice


FRAMES = {128: 18816, 256: 37632}
ARMS = ("dense", "eager", "graph")
CONTROLS = (
    "configuration", "effective_configuration", "sampling", "workload_seed", "workloads", "requests_per_case",
    "warmup_requests", "repeats", "target_config_sha256", "draft_config_sha256", "draft_checkpoint_sha256",
    "source_sha256", "session_prompts_sha256", "video_mme_questions", "engine_options_sha256", "torch", "cuda",
    "device", "sglang_source_sha256", "borrowed_runtime_sources_sha256", "target_processor_files_sha256",
)
VIDEO_IDENTITY = ("video_tokens", "prompt_tokens", "video_grid_thw", "video_token_id", "spans",
                  "native_prompt_ids_sha256")


def check_input(report, frames, clips, count):
    expected = FRAMES[frames]
    case, = report["cases"]
    questions = report["video_mme_questions"]
    if (report["prompt_protocol"] != PROTOCOL or report["expected_native_video"]["video_tokens"] != expected
            or {q["video_id"] for q in questions.values()} != set(clips)
            or report["requests_per_case"] != count or case["workload"]["concurrency"] != 2
            or case["summary"]["completed"] != count or len(case["requests"]) != count
            or report["configuration"]["attention_backend"] != "triton"):
        raise ValueError("The native video control changed protocol or geometry.")
    rows = {r["id"]: r for r in case["requests"]}
    if len(rows) != count:
        raise ValueError("Duplicate native request records.")
    for row in rows.values():
        choice = extract_leading_choice(row["answer_text"])
        answer = questions[row["session_id"]]["answer"]
        if (row["status"] != "completed" or not row["video_geometry_matches"]
                or row["native_meta"]["video_tokens"] != expected
                or not row["native_video"]["native_prompt_ids_sha256"]
                or (row["official_answer"], row["answer_choice"], row["answer_correct"])
                != (answer, choice, answer == choice)):
            raise ValueError(f"Native input or Video-MME grade failed for {row['id']}.")
    return case, rows


def check_policy(report, dense, arm):
    environment = dict(dense["environment"])
    if arm != "dense":
        environment[WIDTH_ENV] = "256:5:2"
    if arm == "graph":
        environment[GRAPH_ENV] = "2"
    if report["environment"] != environment or dense["environment"][WIDTH_ENV] or dense["environment"][GRAPH_ENV]:
        raise ValueError(f"Unexpected execution policy for {arm}.")


def record(case, arm, requests):
    summary = case["summary"]
    spec = summary["speculative"]
    if spec["status"] != "complete" or spec["rounds"] != sum(r["native_meta"]["spec_verify_ct"] for r in requests.values()):
        raise ValueError("Speculation counters do not reconcile.")
    target_rows = spec["rounds"] * 8
    result = {
        "tokens_per_second": summary["output_tokens_per_second"],
        "e2e_p50_ms": summary["e2e_ms"]["p50"], "ttft_p50_ms": summary["ttft_ms"]["p50"],
        "tpot_p50_ms": summary["tpot_ms"]["p50"], "tpot_p99_ms": summary["tpot_ms"]["p99"],
        "rounds": spec["rounds"], "accepted_draft_tokens": spec["accepted"],
        "output_tokens": summary["completed_output_tokens"], "completed_requests": summary["completed"],
        "correct_options": sum(r["answer_correct"] for r in requests.values()),
        "extracted_options": sum(bool(r["answer_choice"]) for r in requests.values()),
    }
    if arm != "dense":
        compact = actual_compact_rows(case, visual_token_key="video_tokens")
        if compact["verified_width_histogram"] != {3: spec["rounds"]} or compact["rectangular_rows"] != target_rows:
            raise ValueError("Native target width histogram does not match the static long-video policy.")
        result["compact"] = compact
        target_rows = compact["target_rows"]
        if arm == "graph":
            graph = graph_stats(case)
            if (not graph["replays"] or graph["replays"] + graph["eager_fallbacks"] != compact["compacted_batches"]
                    or graph["shapes"] != {"2:8": graph["replays"]} or graph["padded_rows"] != 2 * graph["replays"]):
                raise ValueError("Compact graph telemetry does not match the physical B2 packs.")
            result["graph"] = graph
            target_rows += graph["padded_rows"]
    return {**result, "target_physical_rows": target_rows}


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError("Matched evaluation changed request IDs.")
    for rid, row in a.items():
        other = b[rid]
        if (row["session_id"] != other["session_id"]
                or any(row["native_video"][key] != other["native_video"][key] for key in VIDEO_IDENTITY)):
            raise ValueError("Matched evaluation changed tokenized native video inputs.")
    return {"exact_token_outputs": sum(row["tokens"] == b[rid]["tokens"] for rid, row in a.items()),
            "same_option": sum(row["answer_choice"] == b[rid]["answer_choice"] for rid, row in a.items())}


def summarize_load(raw):
    result = {}
    for frames, video_tokens in FRAMES.items():
        reports = {arm: load(raw, f"{frames}-{arm}") for arm in ARMS}
        stats, inputs = {}, {}
        for arm, report in reports.items():
            if any(report[field] != reports["dense"][field] for field in CONTROLS):
                raise ValueError(f"Paired control drifted for {frames}-{arm}.")
            check_policy(report, reports["dense"], arm)
            case, inputs[arm] = check_input(report, frames, {"355", "625"}, 6)
            stats[arm] = record(case, arm, inputs[arm])
        comparisons = {f"{a}_vs_{b}": compare(inputs[a], inputs[b])
                       for a, b in (("eager", "dense"), ("graph", "dense"), ("graph", "eager"))}
        result[frames] = {"video_tokens_per_request": video_tokens, "arms": stats, "comparisons": comparisons}
    return result


def summarize_audit(raw):
    report = load(raw, "256-audit")
    case, requests = check_input(report, 256, {"625"}, 2)
    stats = record(case, "graph", requests)
    marker = "VELA_COMPACT_GRAPH_AUDIT "
    rows = [json.loads(line.split(marker, 1)[1]) for line in read(raw, "256-audit.log").splitlines() if marker in line]
    reused = [r for r in rows if r["reused_graph"]]
    graph = stats["graph"]
    if (not reused or len(rows) != graph["replays"] or len(rows) - len(reused) != graph["captures"]
            or any(r["widths"] != [3, 3] or r["bucket"] != 8 or r["evaluated_rows"] != 6
                   or r["kv_layers"] != 36 or r["native_timer_intervals"] != 1 for r in rows)
            or not all(r["protected_slots_equal"] for r in rows)):
        raise ValueError("The device timer, KV audit and graph dispatch did not reconcile.")
    times = {}
    for name in ("eager_target_ms", "padded_eager_target_ms", "graph_target_ms"):
        values = [r[name] for r in reused]
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("Invalid device timer measurement.")
        times[name] = median(values)
    return {
        "requests": len(requests), "audited_replays": len(rows), "warmed_replays": len(reused),
        "valid_rows": sum(r["evaluated_rows"] for r in rows),
        "eager_top1_matches": sum(r["same_top1_rows"] for r in rows),
        "same_shape_rows": sum(r["evaluated_rows"] for r in reused),
        "same_shape_top1_matches": sum(r["same_padded_top1_rows"] for r in reused),
        "same_shape_kv_byte_equal_batches": sum(r["padded_live_slots_equal"] for r in reused),
        "warmed_batches_with_live_writes": sum(r["live_slots_changed"] for r in reused),
        "untouched_reserved_slots": sum(r["protected_real_slots"] for r in rows),
        "timed_native_intervals": sum(r["native_timer_intervals"] for r in rows),
        "timing_p50_ms": times,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"load": summarize_load(args.raw), "same_input_audit": summarize_audit(args.raw)}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
