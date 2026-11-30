"""Recompute the SGLang draft graph measurements from archived engine traces."""

import argparse
import csv
import gzip
import json
from pathlib import Path


IMAGE_ARMS = ("eager-a", "graph-a", "graph-b", "eager-b")
GRAPH_ENV = "VELA_SGLANG_PROPOSAL_GRAPH_"
IMAGE_CONTROLS = (
    "arm", "format", "configuration", "effective_configuration", "sampling", "workload_seed", "timeout_seconds",
    "repeats", "requests_per_case", "warmup_requests", "workloads", "harness_sha256", "shared_load_harness_sha256",
    "source_sha256", "target_config_sha256", "target_generation_config_sha256", "target_processor_files_sha256",
    "draft_config_sha256", "draft_checkpoint_sha256", "engine_options_sha256", "session_images",
    "session_prompts_sha256", "borrowed_runtime_sources_sha256", "plugin_source_sha256", "torch", "cuda", "sglang",
    "sglang_source_sha256", "device",
)


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as source:
        return source.read()


def matched_reports(raw, labels, controls):
    reports = {}
    reference = graph_reference = None
    for label in labels:
        report = json.loads(read(raw, f"{label}.json"))
        if int(read(raw, f"{label}.exit")) or report["status"] != "complete":
            raise ValueError(f"Expected a complete process for {label}.")
        signature = {key: report[key] for key in controls}
        env = report["environment"]
        signature["environment"] = {key: value for key, value in env.items() if not key.startswith(GRAPH_ENV)}
        if reference is None:
            reference = signature
        graph_config = {key: value for key, value in env.items() if key.startswith(GRAPH_ENV)}
        enabled = "graph" in label
        if (signature != reference or len(graph_config) != 3
                or any((value is not None) != enabled for value in graph_config.values())):
            raise ValueError(f"Mismatched controls or graph mode for {label}.")
        if enabled:
            if graph_reference is None:
                graph_reference = graph_config
            if graph_config != graph_reference:
                raise ValueError(f"Mismatched graph capture dimensions for {label}.")
        reports[label] = report
    return reports


def worker(snapshot):
    return snapshot["scheduler_states"][0]["velaserve"]


def case_readings(case, before, after, graph):
    summary = case["summary"]
    start, end = worker(before), worker(after)
    if not end["borrowed_pages_alias_target_storage"] or end["stock_draft_kv_pool_allocated"]:
        raise ValueError("Expected live borrowed target pages and no native draft pool.")
    prior, current = start["proposal_graph"], end["proposal_graph"]
    delta = {key: current[key] - prior[key] for key in ("captures", "replays", "eager_fallbacks")}
    by_batch = {batch: count - prior["replays_by_batch"].get(batch, 0)
                for batch, count in current["replays_by_batch"].items()
                if count > prior["replays_by_batch"].get(batch, 0)}
    calls = end["proposal_calls"] - start["proposal_calls"]
    if (min(delta.values()) < 0 or sum(by_batch.values()) != delta["replays"]
            or (delta["replays"] + delta["eager_fallbacks"] != (calls if graph else 0))):
        raise ValueError("Draft graph counters do not reconcile with executed proposals.")
    return {
        **{name: summary[name] for name in (
            "offered", "completed", "seconds", "completed_output_tokens", "output_tokens_per_second",
            "ttft_ms", "tpot_ms", "e2e_ms", "speculative",
        )},
        "proposal_calls": calls,
        "proposal_graph": {**delta, "replays_by_batch": by_batch,
                           "resident_batches": current["resident_batches"], "staging_bytes": current["staging_bytes"]},
        "target_token_capacity": after["max_total_num_tokens"],
        "cumulative_peak_borrowed_visual_rows": end["peak_proposal_borrowed_visual_tokens"],
        "live_requests_after": end["live_requests"],
        "private_text_kv_bytes_after": end["text_kv_bytes"],
    }


def compare_outputs(case, baseline):
    ref = {row["id"]: row for row in baseline["requests"]}
    rows = case["requests"]
    if len(ref) != len(rows) or {row["id"] for row in rows} != ref.keys():
        raise ValueError("Offered request identities differ between paired arms.")
    compared, matches, text_compared, text_matches = 0, 0, 0, 0
    differences = []
    for row in rows:
        expected = ref[row["id"]]
        if row["session_id"] != expected["session_id"] or row["prompt_token_count"] != expected["prompt_token_count"]:
            raise ValueError("Paired requests must use the same session and prompt length.")
        if row["status"] != "completed" or expected["status"] != "completed":
            continue
        compared += 1
        matches += row["tokens"] == expected["tokens"]
        if "visible_text" in row and "visible_text" in expected:
            text_compared += 1
            text_matches += row["visible_text"] == expected["visible_text"]
        if row["tokens"] != expected["tokens"]:
            first = next((i for i, (x, y) in enumerate(zip(row["tokens"], expected["tokens"])) if x != y),
                         min(len(row["tokens"]), len(expected["tokens"])))
            differences.append({"id": row["id"], "first_difference": first})
    return {"compared": compared, "token_matches": matches, "visible_text_compared": text_compared,
            "visible_text_matches": text_matches, "differences": differences}


def summarize_images(raw):
    reports = matched_reports(raw, IMAGE_ARMS, IMAGE_CONTROLS)
    cases = {label: {(x["workload"]["concurrency"], x["repeat"]): x for x in report["cases"]}
             for label, report in reports.items()}
    design = reports["eager-a"]
    keys = sorted((entry["concurrency"], repeat) for entry in design["workloads"] for repeat in range(design["repeats"]))
    if any(set(entries) != set(keys) or len(entries) != len(reports[label]["cases"]) for label, entries in cases.items()):
        raise ValueError("Measured cases do not match the declared closed-loop design.")
    process_stats = {}
    for label in IMAGE_ARMS:
        log = read(raw, f"{label}.log")
        if "Capture target verify CUDA graph end." not in log:
            raise ValueError(f"Expected the native verifier to capture on {label}.")
        samples = list(csv.reader(read(raw, f"{label}.gpu.csv").splitlines()))
        process_stats[label] = {
            "nvml_peak_used_mib": max(int(row[1]) for row in samples),
            "nvml_samples": len(samples),
            "native_decode_log_graph_batches": sum(
                "Decode batch" in row and "cuda graph: True" in row for row in log.splitlines()
            ),
        }

    windows = []
    for concurrency, repeat in keys:
        arms = {}
        for label in IMAGE_ARMS:
            case = cases[label][concurrency, repeat]
            status = case_readings(case, case["server_info_before"], case["server_info_after"], "graph" in label)
            if status["offered"] != design["requests_per_case"]:
                raise ValueError("Offered work differs from the committed load design.")
            arms[label] = status
        windows.append({
            "concurrency": concurrency, "repeat": repeat,
            "includes_a_capture": any(arm["proposal_graph"]["captures"] for arm in arms.values()),
            "arms": arms,
            "paired_outputs": {
                label: compare_outputs(cases[label][concurrency, repeat], cases[f"eager-{label[-1]}"][concurrency, repeat])
                for label in ("graph-a", "graph-b")
            } | {"eager_repeat": compare_outputs(cases["eager-b"][concurrency, repeat], cases["eager-a"][concurrency, repeat])},
        })

    steady = {}
    for concurrency in sorted({key[0] for key in keys}):
        kept = [w for w in windows if w["concurrency"] == concurrency and w["repeat"] > 0 and not w["includes_a_capture"]]
        rates = {}
        for mode in ("eager", "graph"):
            readings = [arm for w in kept for label, arm in w["arms"].items() if label.startswith(mode)]
            if readings:
                rates[mode] = sum(r["completed_output_tokens"] for r in readings) / sum(r["seconds"] for r in readings)
        steady[concurrency] = {"repeats": [w["repeat"] for w in kept], "tokens_per_second": rates}
    return {"process_stats": process_stats, "windows": windows, "steady": steady, "controls": {
        "requests_per_case": design["requests_per_case"], "warmup_requests": design["warmup_requests"],
        "repeats": design["repeats"], "temperature": design["sampling"]["temperature"],
        "max_new_tokens": design["sampling"]["max_new_tokens"],
        "unique_images": len(design["session_images"]),
    }}


def summarize_video(raw):
    reports = matched_reports(raw, ("video-eager", "video-graph"), (
        "arm", "format", "configuration", "sampling", "target_config_sha256", "draft_checkpoint_sha256",
        "video_sha256", "prompt_sha256", "video_decoder", "expected_native_video", "torch",
    ))
    baseline = reports["video-eager"]
    graph = reports["video-graph"]
    for expected, row in zip(baseline["case"]["requests"], graph["case"]["requests"], strict=True):
        geometry = baseline["expected_native_video"]
        if not (expected["video_geometry_matches"] and row["video_geometry_matches"]
                and expected["native_meta"]["video_tokens"] == row["native_meta"]["video_tokens"] == geometry["video_tokens"]
                and expected["native_video"]["native_prompt_ids_sha256"] == row["native_video"]["native_prompt_ids_sha256"]):
            raise ValueError("Expected matching native video geometry and token IDs.")
    arms = {label: case_readings(r["case"], r["server_info_before"], r["server_info_after"], "graph" in label)
            for label, r in reports.items()}
    return {"arms": arms, "geometry": baseline["expected_native_video"], "video_sha256": baseline["video_sha256"],
            "paired_outputs": compare_outputs(graph["case"], baseline["case"])}


def summarize_audit(raw):
    run = json.loads(read(raw, "paired-audit.json"))
    if int(read(raw, "paired-audit.exit")) or run["status"] != "complete":
        raise ValueError("Expected the untimed same-input replay audit to complete.")
    marker = "VELA_PROPOSAL_AUDIT "
    rows = [json.loads(line.split(marker, 1)[1]) for line in read(raw, "paired-audit.log").splitlines()
            if marker in line]
    if not rows or not any(row["first_capture"] for row in rows):
        raise ValueError("The native audit must observe real proposals including first replay.")
    batches = {}
    for batch in sorted({row["batch"] for row in rows}):
        selected = [r for r in rows if r["batch"] == batch]
        if any(row["rows"] != batch * run["configuration"]["speculative_dflash_block_size"] for row in selected):
            raise ValueError("The audited draft row shape disagrees with its live batch.")
        batches[batch] = {
            "observed": len(selected), "first_replays": sum(r["first_capture"] for r in selected),
            "exact_matches": sum(r["equal"] for r in selected),
            "max_absolute_difference": max(r["max_absolute_difference"] for r in selected),
        }
    return {"by_physical_batch": batches, "observed": len(rows), "exact_matches": sum(r["equal"] for r in rows),
            "max_absolute_difference": max(row["max_absolute_difference"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = {"images": summarize_images(args.raw), "video": summarize_video(args.raw),
               "same_input_native_audit": summarize_audit(args.raw)}
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
