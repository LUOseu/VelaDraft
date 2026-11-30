"""Verify native video geometry and recompute calibrated answer-first load results."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fit_video import fit_video
from video_qa import PROTOCOL, extract_leading_choice
from vlm_dflash.serving._sglang_verify_budget import NativeCalibratedWidths


POLICY_ENV = "VELA_SGLANG_VERIFY_CALIBRATED_POLICY"
FRAMES = (128, 256)


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as source:
        return source.read()


def load(raw, label):
    result = json.loads(read(raw, f"{label}.json"))
    if int(read(raw, f"{label}.exit")) or result["status"] != "complete":
        raise ValueError(f"Incomplete native run {label}.")
    return result


def budget(case, phase):
    return case[phase]["scheduler_states"][0]["velaserve"]["verify_budget"]


def check_video(report, frames, clips):
    expected_tokens = {128: 18816, 256: 37632}[frames]
    if (report["prompt_protocol"] != PROTOCOL
            or report["expected_native_video"]["video_tokens"] != expected_tokens
            or {row["video_id"] for row in report["video_mme_questions"].values()} != set(clips)):
        raise ValueError("Native Video-MME geometry or protocol changed.")
    for case in report["cases"]:
        rows = case["requests"]
        if (len(rows) != report["requests_per_case"] or len(rows) != len({row["id"] for row in rows})
                or any(row["status"] != "completed" or not row["video_geometry_matches"]
                       or row["native_meta"]["video_tokens"] != expected_tokens
                       or not row["native_video"]["native_prompt_ids_sha256"] for row in rows)):
            raise ValueError("Each planned video request needs a complete result and native geometry.")
        for row in rows:
            answer = report["video_mme_questions"][row["session_id"]]["answer"]
            extracted = extract_leading_choice(row["answer_text"])
            if (row["official_answer"], row["answer_choice"], row["answer_correct"]) != (
                answer, extracted, extracted == answer,
            ):
                raise ValueError("Answer-first grade does not reconcile with the response and annotation.")


def arm_stats(case, calibrated, profile_ids):
    rows, summary = case["requests"], case["summary"]
    rounds = sum(row["native_meta"].get("spec_verify_ct", 0) for row in rows)
    accepted = sum(row["native_meta"].get("spec_num_correct_drafts", 0) for row in rows)
    data = {
        "completed_requests": len(rows),
        "correct_options": sum(row["answer_correct"] for row in rows),
        "extracted_options": sum(bool(row["answer_choice"]) for row in rows),
        "output_tokens": summary["completed_output_tokens"],
        "tokens_per_second": summary["output_tokens_per_second"],
        "ttft_p50_ms": summary["ttft_ms"]["p50"],
        "tpot_p50_ms": summary["tpot_ms"]["p50"],
        "e2e_p50_ms": summary["e2e_ms"]["p50"],
        "target_rows": rounds * 8, "verification_rounds": rounds,
        "accepted_drafts": accepted,
    }
    if calibrated:
        before, after = (budget(case, phase) for phase in ("server_info_before", "server_info_after"))
        changes = {name: after[name] - before[name] for name in (
            "target_rows", "rectangular_rows", "compacted_batches", "mixed_batches", "calibrated_batches",
            "unprofiled_batches", "featureless_full_batches",
        )}
        widths = Counter()
        for request in rows:
            meta = request["native_meta"]
            hist = meta.get("spec_cap_lens_histogram", ())
            if sum(hist) != meta.get("spec_verify_ct", 0):
                raise ValueError("The worker did not record each evaluated per-request width.")
            widths.update({width: count for width, count in enumerate(hist) if count})
        ids = set(after["profile_histogram"]) - set(before["profile_histogram"])
        if (changes["rectangular_rows"] != rounds * 8
                or changes["target_rows"] != sum(width * count for width, count in widths.items())
                or ids - profile_ids):
            raise ValueError("Native widths, target rows or profiles do not reconcile.")
        data.update(changes, widths=dict(widths))
    return data


def summarize(raw):
    cal = [load(raw, f"cal-{frames}") for frames in FRAMES]
    for frames, report in zip(FRAMES, cal, strict=True):
        check_video(report, frames, {"163", "275"})
    fitted = fit_video([(report, read(raw, f"cal-{frames}.log")) for frames, report in zip(FRAMES, cal, strict=True)])
    deployed = json.loads(read(raw, "policy.json"))
    if deployed != fitted:
        raise ValueError("The deployed policy could not be reproduced from the calibration runs.")
    ids = {row["measurement_id"] for row in deployed["profiles"]}
    engine_policy = NativeCalibratedWidths.from_payload(deployed)
    for profile in engine_policy.profiles.values():
        if not engine_policy.full_width_feature_invariant(profile):
            raise ValueError("Expected full-width invariance for the measured singleton and paired video profiles.")
    trained = deployed["calibration_videos_sha256"]
    evaluation, invariant = {}, {}
    for frames in FRAMES:
        reference, policy = (load(raw, f"{frames}-{arm}") for arm in ("dense", "calibrated"))
        for report in (reference, policy):
            check_video(report, frames, {"355", "625"})
            holdout = {row["video_id"]: row["video_sha256"] for row in report["video_mme_questions"].values()}
            if set(holdout) & set(trained) or set(holdout.values()) & set(trained.values()):
                raise ValueError("Calibration and held-out videos overlap.")
        for key in ("video_mme_questions", "session_prompts_sha256", "configuration", "sampling", "workloads",
                    "target_config_sha256", "draft_checkpoint_sha256", "device", "torch", "cuda"):
            if reference[key] != policy[key]:
                raise ValueError(f"Matched evaluation changed {key}.")
        if (reference["environment"][POLICY_ENV] is not None or not policy["environment"][POLICY_ENV]
                or policy["environment"] != {**reference["environment"], POLICY_ENV: policy["environment"][POLICY_ENV]}):
            raise ValueError("Unexpected extra runtime setting in the calibrated arm.")
        before, = reference["cases"]
        after, = policy["cases"]
        refs = {row["id"]: row for row in before["requests"]}
        if {row["id"] for row in after["requests"]} != refs.keys():
            raise ValueError("Matched video requests changed identity.")
        matches = 0
        for row in after["requests"]:
            control = refs[row["id"]]
            if (row["session_id"] != control["session_id"]
                    or row["native_video"]["native_prompt_ids_sha256"] != control["native_video"]["native_prompt_ids_sha256"]):
                raise ValueError("Native tokenized video inputs changed across arms.")
            matches += row["tokens"] == control["tokens"]
        evaluation[frames] = {"native_video_tokens": reference["expected_native_video"]["video_tokens"],
                              "dense": arm_stats(before, False, ids), "calibrated": arm_stats(after, True, ids),
                              "exact_output_matches": matches}
        smoke = load(raw, f"invariant-{frames}")
        check_video(smoke, frames, {"355", "625"})
        one, = smoke["cases"]
        smoke_stats = arm_stats(one, True, ids)
        if (smoke_stats["completed_requests"] != 2 or not smoke_stats["calibrated_batches"]
                or smoke_stats["calibrated_batches"] != smoke_stats["featureless_full_batches"]
                or smoke_stats["unprofiled_batches"] or smoke_stats["compacted_batches"]
                or smoke_stats["target_rows"] != smoke_stats["rectangular_rows"]):
            raise ValueError("The exhaustive profile check did not eliminate live video features.")
        comparison = {row["id"]: row for row in after["requests"]}
        token_matches = 0
        for row in one["requests"]:
            other = comparison[row["id"]]
            if (row["session_id"] != other["session_id"]
                    or row["native_video"]["native_prompt_ids_sha256"] != other["native_video"]["native_prompt_ids_sha256"]):
                raise ValueError("The invariant smoke used different native inputs.")
            token_matches += row["tokens"] == other["tokens"]
        invariant[frames] = {**smoke_stats, "exact_output_matches_to_calibrated": token_matches}

    shortcut, = load(raw, "shortcut")["cases"]
    counts = budget(shortcut, "server_info_after")
    if (shortcut["summary"]["completed"] != 16 or counts["featureless_full_batches"] <= 0
            or counts["calibrated_batches"] != counts["featureless_full_batches"]
            or counts["target_rows"] != counts["featureless_full_batches"] * 8):
        raise ValueError("The single-request run did not exercise the profile dominance rule.")
    return {
        "calibration_clips": trained, "calibration_observations": len(deployed["calibration"]["observations"]),
        "profiles": deployed["profiles"], "evaluation": evaluation,
        "featureless_full_width": {"completed": shortcut["summary"]["completed"], **counts},
        "feature_invariant_video_smoke": invariant,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, sort_keys=True, allow_nan=False) + "\n")
