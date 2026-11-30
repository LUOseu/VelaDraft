"""Recompute native video routing latency and image load comparisons."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median


IMAGE_RUNS = ("images-torch-a", "images-triton-a", "images-triton-b", "images-torch-b")
BACKEND = "VELA_SGLANG_VISUAL_ROUTE_BACKEND"
COMMON_CONTROLS = (
    "configuration", "arm", "torch", "target_config_sha256", "draft_checkpoint_sha256", "sampling",
)


def load(raw, label):
    with gzip.open(raw / f"{label}.json.gz", "rt") as source:
        result = json.load(source)
    with gzip.open(raw / f"{label}.exit.gz", "rt") as source:
        if int(source.read()) or result["status"] != "complete":
            raise ValueError(f"Expected complete native run {label}.")
    return result


def compare_controls(report, baseline, keys, backend):
    if any(report[key] != baseline[key] for key in (*COMMON_CONTROLS, *keys)):
        raise ValueError(f"Mismatched {backend} inputs or runtime controls.")
    if report["environment"] != {**baseline["environment"], BACKEND: backend}:
        raise ValueError(f"Unexpected environment for {backend}.")


def route_worker(snapshot, backend):
    worker = snapshot["scheduler_states"][0]["velaserve"]
    route = worker["visual_route"]
    if (route["score_backend"] != backend or worker["stock_draft_kv_pool_allocated"]
            or not worker["borrowed_pages_alias_target_storage"]):
        raise ValueError(f"Unverified native borrowed scorer {backend}.")
    return worker


def matched_tokens(case, reference):
    rows = {row["id"]: row for row in case["requests"]}
    expected = {row["id"]: row for row in reference["requests"]}
    if rows.keys() != expected.keys() or any(rows[key]["session_id"] != expected[key]["session_id"] for key in rows):
        raise ValueError("Mismatched request order or prompts between load cases.")
    pairs = [(row, expected[key]) for key, row in rows.items()
             if row["status"] == expected[key]["status"] == "completed"]
    return {"compared": len(pairs), "exact_token_outputs": sum(a["tokens"] == b["tokens"] for a, b in pairs)}


def summarize_video(raw):
    reports = {backend: load(raw, f"long-{backend}") for backend in ("torch", "triton")}
    baseline = reports["torch"]
    expected = baseline["expected_native_video"]["video_tokens"]
    results = {}
    for backend, report in reports.items():
        compare_controls(report, baseline, ("video_sha256", "prompt_sha256", "expected_native_video", "video_decoder"), backend)
        case = report["case"]
        if (len(case["requests"]) != 2
                or any(not row["video_geometry_matches"] or row["native_meta"]["video_tokens"] != expected
                       or row["status"] != "completed" or len(row["tokens"]) != 32 for row in case["requests"])):
            raise ValueError(f"Different native video for {backend}.")
        for row, ref in zip(case["requests"], baseline["case"]["requests"], strict=True):
            if row["native_video"]["native_prompt_ids_sha256"] != ref["native_video"]["native_prompt_ids_sha256"]:
                raise ValueError("Different native token IDs for matched video requests.")
        worker = route_worker(report["server_info_after"], backend)
        summary = case["summary"]
        profile = worker["visual_route_batch_profile"]["2"]
        if (profile["completed"] != profile["recorded"] or profile["completed"] != worker["proposal_calls"]
                or worker["visual_route"]["target_query_graph_forwards"] != worker["proposal_calls"]
                or worker["peak_proposal_borrowed_visual_tokens"] != 2 * ((expected + 31) // 32)):
            raise ValueError(f"Unverified native batch profiling in {backend}.")
        results[backend] = {
            "route_timing_batch2": profile, "tpot_p50_ms": summary["tpot_ms"]["p50"],
            "e2e_p50_ms": summary["e2e_ms"]["p50"], "speculative": summary["speculative"],
            "paired_outputs": matched_tokens(case, baseline["case"]),
        }
    return {"input_video_tokens": expected, "arms": results}


def summarize_images(raw):
    reports = {name: load(raw, name) for name in IMAGE_RUNS}
    base = reports["images-torch-a"]
    by_run = {}
    for name, report in reports.items():
        backend = name.split("-")[1]
        compare_controls(report, base, (
            "repeats", "warmup_requests", "requests_per_case", "workloads", "session_images", "session_prompts_sha256",
            "harness_sha256", "plugin_source_sha256", "borrowed_runtime_sources_sha256",
            "timeout_seconds", "workload_seed", "source_sha256", "engine_options_sha256", "sglang_source_sha256",
            "target_processor_files_sha256", "draft_config_sha256", "effective_configuration", "cuda", "device",
        ), backend)
        cases = {(c["workload"]["concurrency"], c["repeat"]): c for c in report["cases"]}
        if len(cases) != len(report["workloads"]) * report["repeats"]:
            raise ValueError(f"Missing native load windows in {name}.")
        by_run[name] = cases

    windows = []
    for key in sorted(by_run["images-torch-a"]):
        arms = {}
        for name, cases in by_run.items():
            case = cases[key]
            summary = case["summary"]
            worker = route_worker(case["server_info_after"], name.split("-")[1])
            if (summary["completed"] != base["requests_per_case"]
                    or worker["visual_route"]["target_query_graph_forwards"] <= 0):
                raise ValueError(f"Incomplete image execution in {name}/{key}.")
            arms[name] = {
                "completed": summary["completed"], "output_tokens": summary["completed_output_tokens"],
                "seconds": summary["seconds"], "tpot_p50_ms": summary["tpot_ms"]["p50"],
                "tpot_p99_ms": summary["tpot_ms"]["p99"], "ttft_p99_ms": summary["ttft_ms"]["p99"],
                "max_proposal_batch_so_far": worker["max_proposal_batch"],
                "paired_outputs": matched_tokens(case, by_run[f"images-torch-{name[-1]}"][key]),
            }
        windows.append({"concurrency": key[0], "repeat": key[1], "arms": arms,
                        "torch_repeat_outputs": matched_tokens(by_run["images-torch-b"][key], by_run["images-torch-a"][key])})

    steady = {}
    for concurrency in sorted({c for c, _ in by_run["images-torch-a"]}):
        selected = [w["arms"] for w in windows if w["repeat"] > 0 and w["concurrency"] == concurrency]
        steady[concurrency] = {}
        for backend in ("torch", "triton"):
            runs = [arm for arms in selected for label, arm in arms.items() if label.startswith(f"images-{backend}")]
            steady[concurrency][backend] = {
                "tokens_per_sec": sum(r["output_tokens"] for r in runs) / sum(r["seconds"] for r in runs),
                "tpot_p50_window_median_ms": median(r["tpot_p50_ms"] for r in runs),
                "tpot_p99_window_median_ms": median(r["tpot_p99_ms"] for r in runs),
                "matches": sum(r["paired_outputs"]["exact_token_outputs"] for r in runs),
                "compared": sum(r["paired_outputs"]["compared"] for r in runs),
            }
    return {"steady": steady, "windows": windows}


def summarize_audit(raw):
    report = load(raw, "audit")
    marker = "VELA_PAGED_ROUTE_AUDIT "
    with gzip.open(raw / "audit.log.gz", "rt") as source:
        rows = [json.loads(line.split(marker, 1)[1]) for line in source if marker in line]
    if not rows or any(case["summary"]["completed"] != report["requests_per_case"] for case in report["cases"]):
        raise ValueError("Missing same-input native route audit.")
    summary = {
        "proposal_batches": len(rows), "max_batch": max(row["batch"] for row in rows),
        "compared_requests": sum(row["batch"] for row in rows),
        "requests_with_equal_positions": sum(row["positions_equal"] for row in rows),
    }
    worker = route_worker(report["cases"][-1]["server_info_after"], "triton")
    if worker["proposal_calls"] != len(rows) or worker["max_proposal_batch"] != summary["max_batch"]:
        raise ValueError("Audit records do not reconcile with the native worker.")
    return summary


def summarize_mixed(raw):
    with gzip.open(raw / "mixed-shape.exit.gz", "rt") as source:
        if int(source.read()):
            raise ValueError("Expected the mixed-shape allocation benchmark to finish.")
    with gzip.open(raw / "mixed-shape.json.gz", "rt") as source:
        result = json.load(source)
    if result["visual_lengths"] != [37632, *([256] * 8), *([0] * 55)]:
        raise ValueError("Unexpected mixed-shape benchmark.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"images": summarize_images(args.raw), "video": summarize_video(args.raw),
              "same_input_audit": summarize_audit(args.raw), "mixed_shape": summarize_mixed(args.raw)}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
