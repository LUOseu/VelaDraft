"""Recompute compact native verifier work, output parity, and paired target timings."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median


RUNS = ("compact-a", "dense-a", "dense-b", "compact-b", "ar")
WIDTH_ENV = "VELA_SGLANG_VERIFY_WIDTH_BY_VISUAL"
BLOCK = 8


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as source:
        return source.read()


def load(raw, label):
    result = json.loads(read(raw, f"{label}.json"))
    if int(read(raw, f"{label}.exit")) or result["status"] != "complete":
        raise ValueError(f"Incomplete native workload {label}.")
    return result


def budget(snapshot):
    return snapshot["scheduler_states"][0]["velaserve"]["verify_budget"]


def matched_tokens(case, baseline):
    actual = {row["id"]: row for row in case["requests"]}
    control = {row["id"]: row for row in baseline["requests"]}
    if actual.keys() != control.keys() or any(row["session_id"] != control[key]["session_id"] for key, row in actual.items()):
        raise ValueError("Paired runs changed request identities or prompts.")
    return sum(row["tokens"] == control[key]["tokens"] for key, row in actual.items())


def actual_compact_rows(case, *, visual_token_key="image_tokens"):
    before, after = (budget(case[k]) for k in ("server_info_before", "server_info_after"))
    change = {k: after[k] - before[k] for k in (
        "compacted_batches", "mixed_batches", "fallback_batches", "target_rows", "rectangular_rows",
    )}
    forwarded = 0
    histogram = {}
    for row in case["requests"]:
        meta = row["native_meta"]
        counts = meta["spec_cap_lens_histogram"]
        actual = sum(i * count for i, count in enumerate(counts))
        expected = 3 if meta[visual_token_key] >= 256 else 6
        if set(i for i, count in enumerate(counts) if count) != {expected} or sum(counts) != meta["spec_verify_ct"]:
            raise ValueError("Native cap histogram does not match per-request visual policy.")
        forwarded += actual
        histogram[expected] = histogram.get(expected, 0) + sum(counts)
    if (forwarded != change["target_rows"] or change["fallback_batches"]
            or change["rectangular_rows"] != BLOCK * sum(histogram.values())):
        raise ValueError("Native scheduler cap telemetry disagrees with actual compact forward rows.")
    return {**change, "verified_width_histogram": histogram}


def summarize_load(raw):
    reports = {name: load(raw, name) for name in RUNS}
    base = reports["dense-a"]
    by_run = {}
    for name, report in reports.items():
        for key in ("target_config_sha256", "source_sha256", "session_prompts_sha256", "engine_options_sha256",
                    "sampling", "workload_seed", "timeout_seconds", "workloads", "requests_per_case",
                    "warmup_requests", "repeats", "torch", "cuda", "device", "sglang_source_sha256"):
            if report[key] != base[key]:
                raise ValueError(f"Input or run design changed for {name} at {key}.")
        if name != "ar":
            for key in ("configuration", "draft_checkpoint_sha256", "borrowed_runtime_sources_sha256"):
                if report[key] != base[key]:
                    raise ValueError(f"Speculative controls changed in {name}.")
            env = {**base["environment"], WIDTH_ENV: "256:5:2" if name.startswith("compact") else None}
            if report["environment"] != env:
                raise ValueError(f"Incorrect width policy in {name}.")
        cases = {(c["workload"]["concurrency"], c["repeat"]): c for c in report["cases"]}
        if len(cases) != len(report["workloads"]) * report["repeats"]:
            raise ValueError(f"Missing native load cases in {name}.")
        by_run[name] = cases

    windows = []
    for key in sorted(by_run["dense-a"]):
        arms = {}
        for label, cases in by_run.items():
            case = cases[key]
            summary = case["summary"]
            if summary["completed"] != base["requests_per_case"]:
                raise ValueError("Every offered request must have an observed completed result.")
            readings = {
                "tokens": summary["completed_output_tokens"], "seconds": summary["seconds"],
                "tpot_p50_ms": summary["tpot_ms"]["p50"], "tpot_p99_ms": summary["tpot_ms"]["p99"],
                "same_output_as_ar": matched_tokens(case, by_run["ar"][key]),
            }
            if label != "ar":
                spec = summary["speculative"]
                readings.update(verify_rounds=spec["rounds"], accepted_drafts=spec["accepted"])
                readings["same_output_as_paired_dense"] = matched_tokens(case, by_run[f"dense-{label[-1]}"][key])
                if label.startswith("compact"):
                    readings.update(actual_compact_rows(case))
                else:
                    readings["target_rows"] = spec["rounds"] * BLOCK
            arms[label] = readings
        windows.append({"concurrency": key[0], "repeat": key[1], "arms": arms,
                        "dense_repeat_outputs": matched_tokens(by_run["dense-b"][key], by_run["dense-a"][key])})

    steady = {}
    for concurrency in sorted({key[0] for key in by_run["dense-a"]}):
        selected = [w["arms"] for w in windows if w["concurrency"] == concurrency and w["repeat"] > 0]
        summary = {}
        for mode in ("ar", "dense", "compact"):
            rows = [arm for arms in selected for label, arm in arms.items() if label.startswith(mode)]
            grouped = {
                "tokens_per_second": sum(r["tokens"] for r in rows) / sum(r["seconds"] for r in rows),
                "tpot_window_median_ms": median(r["tpot_p50_ms"] for r in rows),
                "tpot_window_p99_median_ms": median(r["tpot_p99_ms"] for r in rows),
                "same_output_as_ar": sum(r["same_output_as_ar"] for r in rows),
            }
            if mode != "ar":
                grouped.update(target_rows=sum(r["target_rows"] for r in rows),
                               same_output_as_paired_dense=sum(r["same_output_as_paired_dense"] for r in rows),
                               accepted_drafts=sum(r["accepted_drafts"] for r in rows),
                               verify_rounds=sum(r["verify_rounds"] for r in rows))
            if mode == "compact":
                grouped.update(rectangular_rows=sum(r["rectangular_rows"] for r in rows),
                               mixed_batches=sum(r["mixed_batches"] for r in rows))
            summary[mode] = grouped
        steady[concurrency] = summary
    return {"windows": windows, "steady": steady}


def summarize_audit(raw):
    report = load(raw, "audit")
    marker = "VELA_COMPACT_VERIFY_AUDIT "
    rows = [json.loads(line.split(marker, 1)[1]) for line in read(raw, "audit.log").splitlines() if marker in line]
    if (not rows or len(rows) != budget(report["cases"][-1]["server_info_after"])["compacted_batches"]
            or not any(len(set(row["widths"])) > 1 for row in rows)):
        raise ValueError("Missing paired dense and compact audit rounds.")
    groups = {}
    for batch in sorted({r["batch"] for r in rows}):
        selected = [r for r in rows if r["batch"] == batch]
        groups[batch] = {
            "batches": len(selected), "dense_ms_p50": median(r["dense_ms"] for r in selected),
            "compact_ms_p50": median(r["compact_ms"] for r in selected),
            "target_dense_rows": sum(r["dense_rows"] for r in selected),
            "target_compact_rows": sum(r["compact_rows"] for r in selected),
            "matching_top1_rows": sum(r["matching_top1_rows"] for r in selected),
        }
    return {"batches": len(rows), "mixed_batches": sum(len(set(r["widths"])) > 1 for r in rows), "by_batch": groups,
            "matching_top1_rows": sum(r["matching_top1_rows"] for r in rows),
            "target_compact_rows": sum(r["compact_rows"] for r in rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"load": summarize_load(args.raw), "paired_target_audit": summarize_audit(args.raw)}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
