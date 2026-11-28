"""Verify disjoint fitting and recompute native calibrated-width load comparisons."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median

from fit import fit
from vlm_dflash.serving.calibrated_verification import VerificationCalibration


RUNS = ("calibrated-a", "dense-a", "dense-b", "calibrated-b")
POLICY_ENV = "VELA_SGLANG_VERIFY_CALIBRATED_POLICY"


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as source:
        return source.read()


def load(raw, label):
    result = json.loads(read(raw, f"{label}.json"))
    if int(read(raw, f"{label}.exit")) or result["status"] != "complete":
        raise ValueError(f"Incomplete engine run {label}.")
    return result


def worker(case, boundary):
    return case[boundary]["scheduler_states"][0]["velaserve"]


def actual_widths(case, profile_ids):
    before, after = (worker(case, phase)["verify_budget"] for phase in ("server_info_before", "server_info_after"))
    delta = {key: after[key] - before[key] for key in (
        "target_rows", "rectangular_rows", "calibrated_batches", "unprofiled_batches", "fallback_batches",
        "compacted_batches", "mixed_batches",
    )}
    hist = {key: value - before["profile_histogram"].get(key, 0) for key, value in after["profile_histogram"].items()}
    total_rounds = case["summary"]["speculative"]["rounds"]
    if (set(hist) - profile_ids or sum(hist.values()) != delta["calibrated_batches"]
            or delta["calibrated_batches"] + delta["unprofiled_batches"] + delta["fallback_batches"]
            != worker(case, "server_info_after")["proposal_calls"] - worker(case, "server_info_before")["proposal_calls"]):
        raise ValueError("Policy selections do not match the recorded native rounds.")
    widths = Counter()
    for row in case["requests"]:
        meta = row["native_meta"]
        histogram = meta["spec_cap_lens_histogram"]
        if sum(histogram) != meta["spec_verify_ct"]:
            raise ValueError("Missing actual native verification width for a request.")
        widths.update({width: count for width, count in enumerate(histogram) if count})
    if (sum(width * count for width, count in widths.items()) != delta["target_rows"]
            or total_rounds * 8 != delta["rectangular_rows"]):
        raise ValueError("Actual target rows do not reconcile with native per-request widths.")
    return {**delta, "widths": dict(widths), "profiles": {key: value for key, value in hist.items() if value}}


def matched_outputs(candidate, baseline):
    rows = {row["id"]: row for row in candidate["requests"]}
    control = {row["id"]: row for row in baseline["requests"]}
    if rows.keys() != control.keys() or any(row["session_id"] != control[key]["session_id"] for key, row in rows.items()):
        raise ValueError("Paired runs changed request identities or prompts.")
    return sum(row["tokens"] == control[key]["tokens"] for key, row in rows.items())


def summarize(raw):
    calibration = load(raw, "calibration")
    trace = read(raw, "calibration.log")
    fitted = fit(calibration, trace)
    survival = VerificationCalibration.from_payload(fitted["calibration"])
    measured_policy = json.loads(read(raw, "policy.json"))
    if measured_policy != fitted:
        raise ValueError("The deployed bundle is not reproducible from the training-side trace.")
    profile_ids = {entry["measurement_id"] for entry in fitted["profiles"]}
    reports = {name: load(raw, name) for name in RUNS}
    reference = reports["dense-a"]
    train_images = set(calibration["session_images"].values())
    eval_images = set(reference["session_images"].values())
    if train_images.intersection(eval_images):
        raise ValueError("Calibration and evaluation include the same images.")
    cases = {}
    for name, report in reports.items():
        for key in ("configuration", "session_images", "session_prompts_sha256", "workloads",
                    "sampling", "device", "draft_checkpoint_sha256", "target_config_sha256", "repeats",
                    "workload_seed", "requests_per_case", "warmup_requests", "target_processor_files_sha256",
                    "engine_options_sha256", "sglang_source_sha256", "torch", "cuda", "borrowed_runtime_sources_sha256"):
            if report[key] != reference[key]:
                raise ValueError(f"Evaluation controls changed: {name}/{key}.")
        if (report["environment"][POLICY_ENV] is not None) != name.startswith("calibrated"):
            raise ValueError(f"Unexpected policy setting for {name}.")
        if {key: value for key, value in report["environment"].items() if key != POLICY_ENV} != {
                key: value for key, value in reference["environment"].items() if key != POLICY_ENV}:
            raise ValueError("Evaluation backend or route changed.")
        cases[name] = {(c["workload"]["concurrency"], c["repeat"]): c for c in report["cases"]}

    windows = []
    for key in sorted(cases["dense-a"]):
        arms = {}
        for name, body in cases.items():
            case = body[key]
            summary = case["summary"]
            if summary["completed"] != reference["requests_per_case"]:
                raise ValueError("A matched native run did not complete every offered request.")
            spec = summary["speculative"]
            rows = {
                "tokens": summary["completed_output_tokens"], "seconds": summary["seconds"],
                "tpot_p50_ms": summary["tpot_ms"]["p50"], "tpot_p99_ms": summary["tpot_ms"]["p99"],
                "verification_rounds": spec["rounds"], "accepted_draft_tokens": spec["accepted"],
                "same_output_as_paired_dense": matched_outputs(case, cases[f"dense-{name[-1]}"][key]),
            }
            if name.startswith("calibrated"):
                rows.update(actual_widths(case, profile_ids))
            else:
                rows["target_rows"] = 8 * spec["rounds"]
            arms[name] = rows
        windows.append({"concurrency": key[0], "repeat": key[1], "arms": arms,
                        "dense_repeat_outputs": matched_outputs(cases["dense-b"][key], cases["dense-a"][key])})

    steady = {}
    for concurrency in sorted({key[0] for key in cases["dense-a"]}):
        kept = [w["arms"] for w in windows if w["repeat"] > 0 and w["concurrency"] == concurrency]
        modes = {}
        for mode in ("dense", "calibrated"):
            arms = [row for window in kept for label, row in window.items() if label.startswith(mode)]
            stats = {
                "tokens_per_second": sum(row["tokens"] for row in arms) / sum(row["seconds"] for row in arms),
                "tpot_window_median_ms": median(row["tpot_p50_ms"] for row in arms),
                "tpot_window_p99_median_ms": median(row["tpot_p99_ms"] for row in arms),
                **{key: sum(row[key] for row in arms) for key in (
                    "target_rows", "verification_rounds", "accepted_draft_tokens", "same_output_as_paired_dense",
                )},
            }
            if mode == "calibrated":
                stats.update({key: sum(row[key] for row in arms) for key in (
                    "rectangular_rows", "calibrated_batches", "unprofiled_batches", "compacted_batches", "mixed_batches",
                )})
                widths = Counter()
                for row in arms:
                    widths.update(row["widths"])
                stats["actual_widths"] = dict(widths)
            modes[mode] = stats
        steady[concurrency] = modes
    safety = load(raw, "safety")
    if (safety["draft_checkpoint_sha256"] != reference["draft_checkpoint_sha256"]
            or safety["target_config_sha256"] != reference["target_config_sha256"]
            or set(safety["session_images"].values()) - eval_images):
        raise ValueError("The boundary-mask smoke used different inputs or weights.")
    smoke = {case["workload"]["concurrency"]: {
        "completed": case["summary"]["completed"], **actual_widths(case, profile_ids),
    } for case in safety["cases"]}
    if (set(smoke) != {2, 8}
            or any(case["completed"] != 8 for case in smoke.values())
            or not sum(case["compacted_batches"] for case in smoke.values())):
        raise ValueError("The patched worker did not exercise native compaction.")
    return {"calibration_images": len(train_images), "evaluation_images": len(eval_images),
            "calibration_rounds": len(fitted["calibration"]["observations"]), "profiles": fitted["profiles"],
            "profiled_target_forwards": trace.count("VELA_NATIVE_PROFILE "),
            "visual_mass_threshold": survival.visual_mass_threshold, "draft_margin_threshold": survival.margin_threshold,
            "observed_strata": [
                {"high_visual_mass": visual, "high_margin": margin, "first_slot_at_risk": row.at_risk[0],
                 "first_slot_success_probability": row.conditional_success[0]}
                for (visual, margin), row in sorted(survival.strata.items())
            ],
            "windows": windows, "steady": steady, "boundary_mask_smoke": smoke}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, sort_keys=True, allow_nan=False) + "\n")
