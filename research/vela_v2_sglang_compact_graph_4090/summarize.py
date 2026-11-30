"""Audit native compact target graph workloads against the eager Triton control."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_compact_verify_4090.summarize import (
    actual_compact_rows, budget, load, matched_tokens, read,
)


RUNS = ("graph-a", "eager-a", "eager-b", "graph-b", "dense")
GRAPH_ENV = "VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES"
WIDTH_ENV = "VELA_SGLANG_VERIFY_WIDTH_BY_VISUAL"
GRAPH_COUNTERS = ("captures", "replays", "layout_changes", "eager_fallbacks", "padded_rows", "padded_replays")


def graph_stats(case):
    before, after = (budget(case[key])["compact_target_graph"] for key in ("server_info_before", "server_info_after"))
    delta = {key: after[key] - before[key] for key in GRAPH_COUNTERS}
    shapes = {key: count - before["shape_replays"].get(key, 0) for key, count in after["shape_replays"].items()}
    if sum(shapes.values()) != delta["replays"] or min(delta.values()) < 0 or any(count < 0 for count in shapes.values()):
        raise ValueError("Graph replay counters and the physical bucket histogram disagree.")
    return {**delta, "shapes": {key: count for key, count in shapes.items() if count}}


def summarize_load(raw):
    reports = {name: load(raw, name) for name in RUNS}
    control = reports["dense"]
    cases = {}
    for name, report in reports.items():
        for field in ("target_config_sha256", "draft_config_sha256", "draft_checkpoint_sha256", "source_sha256",
                      "session_prompts_sha256", "engine_options_sha256", "configuration", "sampling", "workload_seed",
                      "workloads", "requests_per_case", "warmup_requests", "repeats", "torch", "cuda", "device",
                      "sglang_source_sha256", "borrowed_runtime_sources_sha256"):
            if report[field] != control[field]:
                raise ValueError(f"Paired native runs differ at {field} for {name}.")
        environment = {**control["environment"], GRAPH_ENV: "2,4,8,16" if name.startswith("graph") else None,
                       WIDTH_ENV: None if name == "dense" else "256:5:2"}
        if environment != report["environment"]:
            raise ValueError(f"Unexpected target execution policy for {name}.")
        cases[name] = {(row["workload"]["concurrency"], row["repeat"]): row for row in report["cases"]}
        if len(cases[name]) != len(report["workloads"]) * report["repeats"]:
            raise ValueError(f"Missing windows in {name}.")

    windows = []
    for key in sorted(cases["dense"]):
        arms = {}
        for name, by_case in cases.items():
            case = by_case[key]
            summary = case["summary"]
            if summary["completed"] != control["requests_per_case"]:
                raise ValueError(f"Unexpected incomplete requests in {name}.")
            spec = summary["speculative"]
            rows = spec["rounds"] * 8
            readings = {"requests": summary["completed"], "tokens": summary["completed_output_tokens"],
                        "seconds": summary["seconds"],
                        "tpot_p50_ms": summary["tpot_ms"]["p50"], "tpot_p99_ms": summary["tpot_ms"]["p99"],
                        "rounds": spec["rounds"], "accepted": spec["accepted"]}
            if name != "dense":
                compact = actual_compact_rows(case)
                if compact["rectangular_rows"] != rows:
                    raise ValueError("Native round count and width histogram disagree.")
                readings.update(compact)
                rows = compact["target_rows"]
                if name.startswith("graph"):
                    readings["eager_output_matches"] = matched_tokens(case, cases[f"eager-{name[-1]}"][key])
                    graph = graph_stats(case)
                    if graph["replays"] + graph["eager_fallbacks"] != compact["compacted_batches"]:
                        raise ValueError("A compact batch was executed outside the recorded Triton dispatch.")
                    readings["graph"] = graph
                    rows += graph["padded_rows"]
            readings["physical_rows"] = rows
            arms[name] = readings
        windows.append({"concurrency": key[0], "repeat": key[1], "arms": arms,
                        "eager_repeat_output_matches": matched_tokens(cases["eager-a"][key], cases["eager-b"][key])})
    steady = {}
    for concurrency in sorted({w["concurrency"] for w in windows}):
        measured = [w["arms"] for w in windows if w["concurrency"] == concurrency and w["repeat"] > 0]
        steady[concurrency] = {}
        for mode in ("graph", "eager", "dense"):
            rows = [row for arms in measured for name, row in arms.items() if name.startswith(mode)]
            pooled = {"tokens_per_second": sum(r["tokens"] for r in rows) / sum(r["seconds"] for r in rows),
                      "tpot_p50_ms": median(r["tpot_p50_ms"] for r in rows),
                      "tpot_p99_ms": median(r["tpot_p99_ms"] for r in rows)}
            for field in ("requests", "physical_rows", "rounds", "accepted"):
                pooled[field] = sum(r[field] for r in rows)
            pooled["physical_rows_per_request"] = pooled["physical_rows"] / pooled["requests"]
            if mode == "graph":
                pooled["eager_output_matches"] = sum(r["eager_output_matches"] for r in rows)
                for field in GRAPH_COUNTERS:
                    pooled[field] = sum(r["graph"][field] for r in rows)
            steady[concurrency][mode] = pooled
    return {"windows": windows, "steady": steady}


def summarize_audit(raw):
    report = load(raw, "audit-matched")
    marker = "VELA_COMPACT_GRAPH_AUDIT "
    rows = [json.loads(line.split(marker, 1)[1]) for line in read(raw, "audit-matched.log").splitlines() if marker in line]
    stats = budget(report["cases"][-1]["server_info_after"])["compact_target_graph"]
    reused = [row for row in rows if row["reused_graph"]]
    if (not reused or len(rows) != stats["replays"] or len(reused) != stats["replays"] - stats["captures"]
            or len({row["kv_layers"] for row in rows}) != 1
            or any(sum(row["widths"]) != row["evaluated_rows"] for row in rows)):
        raise ValueError("Live CUDA graph audit coverage disagrees with scheduler counters.")
    return {"audited_batches": len(rows), "mixed_batches": sum(len(set(row["widths"])) > 1 for row in rows),
            "layout_changes": stats["layout_changes"],
            "sampled_kv_layers": rows[0]["kv_layers"],
            "live_rows": sum(row["evaluated_rows"] for row in rows),
            "same_top1_rows": sum(row["same_top1_rows"] for row in rows),
            "protected_slots": sum(row["protected_real_slots"] for row in rows),
            "all_omitted_slots_unchanged": all(row["protected_slots_equal"] for row in rows),
            "live_kv_byte_equal_batches": sum(row["live_slots_equal"] for row in rows),
            "live_kv_close_batches": sum(row["live_slots_close"] for row in rows),
            "reused_graph_batches_with_live_writes": sum(row["live_slots_changed"] for row in reused),
            "reused_graph_batches": len(reused),
            "same_shape_live_rows": sum(row["evaluated_rows"] for row in reused),
            "same_shape_top1_rows": sum(row["same_padded_top1_rows"] for row in reused),
            "same_shape_kv_byte_equal_batches": sum(row["padded_live_slots_equal"] for row in reused)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"load": summarize_load(args.raw), "live_audit": summarize_audit(args.raw)}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
