"""Reconcile a graph-aware native width policy with actual dispatched verification."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_compact_graph_4090.summarize import GRAPH_ENV, graph_stats
from research.vela_v2_sglang_compact_verify_4090.summarize import budget, load, matched_tokens, read
from research.vela_v2_sglang_graph_budget_4090.fit import fit_graph
from vlm_dflash.serving._sglang_compact_verify_graph import CompactGraphConfig

RUNS = ("graph-a", "eager-a", "eager-b", "graph-b", "dense")
CAL_ENV = "VELA_SGLANG_VERIFY_CALIBRATED_POLICY"
CONTROLS = (
    "target_config_sha256", "draft_config_sha256", "draft_checkpoint_sha256", "source_sha256",
    "session_prompts_sha256", "session_images", "configuration", "engine_options_sha256",
    "workload_seed", "sampling", "workloads", "requests_per_case", "warmup_requests",
    "repeats", "torch", "cuda", "device", "sglang_source_sha256", "borrowed_runtime_sources_sha256",
)


def mode_stats(case):
    before, after = (budget(case[key]) for key in ("server_info_before", "server_info_after"))
    delta = {key: after[key] - before[key] for key in (
        "target_rows", "rectangular_rows", "calibrated_batches", "unprofiled_batches",
        "featureless_full_batches", "compacted_batches", "mixed_batches", "fallback_batches",
    )}
    hist = Counter()
    for row in case["requests"]:
        meta = row["native_meta"]
        counts = meta["spec_cap_lens_histogram"]
        if sum(counts) != meta["spec_verify_ct"]:
            raise ValueError("A native round is missing its accepted verification cap.")
        hist.update({width: count for width, count in enumerate(counts) if count})
    if (delta["fallback_batches"] or sum(width * count for width, count in hist.items()) != delta["target_rows"]
            or 8 * sum(hist.values()) != delta["rectangular_rows"]):
        raise ValueError("Per-request caps disagree with budget telemetry.")
    delta["width_histogram"] = dict(hist)
    if after["compact_target_graph"] is not None:
        graph = graph_stats(case)
        current = after["graph_budget_modes"]
        previous = before["graph_budget_modes"]
        modes = {mode: current.get(mode, 0) - previous.get(mode, 0)
                 for mode in ("eager", "full", "capture", "replay")}
        if (modes["capture"] != graph["captures"] or modes["capture"] + modes["replay"] != graph["replays"]
                or graph["eager_fallbacks"] or modes["eager"] + graph["replays"] != delta["compacted_batches"]
                or sum(modes.values()) != delta["calibrated_batches"] + delta["unprofiled_batches"]):
            raise ValueError("The predicted and actual target execution paths do not reconcile.")
        delta.update(graph=graph, modes=modes)
    return delta


def summarize(raw):
    train = load(raw, "train")
    policy = json.loads(read(raw, "policy.json"))
    expected = fit_graph(train, read(raw, "train.log"), CompactGraphConfig.parse("2,4,8"), 64)
    if policy != expected:
        raise ValueError("The deployed policy could not be reproduced from the original timing samples.")
    reports = {name: load(raw, name) for name in RUNS}
    control = reports["dense"]
    if set(control["session_images"].values()) & set(policy["calibration_images_sha256"].values()):
        raise ValueError("The serving panel overlaps training images.")
    by_run = {}
    for name, report in reports.items():
        if any(report[key] != control[key] for key in CONTROLS):
            raise ValueError(f"Serving controls changed in {name}.")
        expected_env = {**control["environment"], CAL_ENV: reports["graph-a"]["environment"][CAL_ENV]
                        if name != "dense" else None, GRAPH_ENV: "2,4,8" if name.startswith("graph") else None}
        if report["environment"] != expected_env:
            raise ValueError(f"Unexpected policy configuration in {name}.")
        by_run[name] = {(c["workload"]["concurrency"], c["repeat"]): c for c in report["cases"]}
        if len(by_run[name]) != len(report["workloads"]) * report["repeats"]:
            raise ValueError(f"At least one planned serving window is missing in {name}.")

    windows = []
    for key in sorted(by_run["dense"]):
        arms = {}
        for name, cases in by_run.items():
            case = cases[key]
            summary = case["summary"]
            spec = summary["speculative"]
            if summary["completed"] != control["requests_per_case"] or spec["status"] != "complete":
                raise ValueError(f"Not all requests completed in {name}.")
            rows = spec["rounds"] * 8
            data = {"tokens": summary["completed_output_tokens"], "seconds": summary["seconds"],
                    "requests": summary["completed"], "rounds": spec["rounds"], "accepted": spec["accepted"],
                    "tpot_p50_ms": summary["tpot_ms"]["p50"], "tpot_p99_ms": summary["tpot_ms"]["p99"]}
            if name != "dense":
                modes = mode_stats(case)
                if modes["rectangular_rows"] != rows:
                    raise ValueError("Scheduled width accounting disagrees with verification rounds.")
                data["budget"] = modes
                rows = modes["target_rows"] + modes.get("graph", {}).get("padded_rows", 0)
            if name.startswith("graph"):
                data["same_outputs_as_eager"] = matched_tokens(case, by_run[f"eager-{name[-1]}"][key])
            data["physical_rows"] = rows
            arms[name] = data
        windows.append({"concurrency": key[0], "repeat": key[1], "arms": arms,
                        "eager_repeat_outputs_equal": matched_tokens(by_run["eager-a"][key], by_run["eager-b"][key])})

    pooled = {}
    for concurrency in sorted({w["concurrency"] for w in windows}):
        selected = [w["arms"] for w in windows if w["concurrency"] == concurrency and w["repeat"] > 0]
        pooled[concurrency] = {}
        for mode in ("dense", "eager", "graph"):
            rows = [r for arms in selected for name, r in arms.items() if name.startswith(mode)]
            data = {"token_per_s": sum(r["tokens"] for r in rows) / sum(r["seconds"] for r in rows),
                    "tpot_p50_ms": median(r["tpot_p50_ms"] for r in rows),
                    "tpot_p99_ms": median(r["tpot_p99_ms"] for r in rows)}
            for field in ("requests", "physical_rows", "rounds", "accepted"):
                data[field] = sum(r[field] for r in rows)
            data["physical_rows_per_request"] = data["physical_rows"] / data["requests"]
            if mode == "graph":
                dispatch = Counter()
                for row in rows:
                    dispatch.update(row["budget"]["modes"])
                data["modes"] = dict(dispatch)
                data["same_outputs_as_eager"] = sum(r["same_outputs_as_eager"] for r in rows)
            pooled[concurrency][mode] = data
    processes = {}
    for name in ("graph-a", "graph-b"):
        snapshot = budget(reports[name]["cases"][-1]["server_info_after"])
        graph, modes = snapshot["compact_target_graph"], snapshot["graph_budget_modes"]
        if (modes.get("capture", 0) != graph["captures"]
                or modes.get("capture", 0) + modes.get("replay", 0) != graph["replays"]):
            raise ValueError(f"Whole-process graph replay counters disagree in {name}.")
        processes[name] = {"graph": graph, "modes": modes}
    return {"observations": len(policy["calibration"]["observations"]),
            "profiles": {field: len(policy[field]) for field in ("profiles", "graph_profiles", "capture_profiles")},
            "windows": windows, "pooled_repeat_1": pooled, "graph_processes": processes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, sort_keys=True, allow_nan=False) + "\n")
