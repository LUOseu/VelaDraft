"""Fit native survival strata and exact measured totals from a calibration run."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vlm_dflash.serving.calibrated_verification import (
    VerificationObservation, VerifierCostProfile, fit_verification_calibration,
)


def open_text(path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open()


def fit(report, log, context_bucket_tokens=512):
    if report["status"] != "complete":
        raise ValueError("Calibration engine did not complete its workload.")
    observations = []
    costs = defaultdict(lambda: defaultdict(list))
    for line in log.splitlines():
        if "VELA_NATIVE_OBSERVATION " in line:
            observations.append(VerificationObservation(**json.loads(line.split("VELA_NATIVE_OBSERVATION ", 1)[1])))
        elif "VELA_NATIVE_PROFILE " in line:
            row = json.loads(line.split("VELA_NATIVE_PROFILE ", 1)[1])
            prefix = row.get("max_prefix_tokens", row["context_bound"])
            if (row["target_rows"] != row["batch"] + row["drafted_slots"]
                    or row.get("context_bucket_tokens", 512) != context_bucket_tokens
                    or row["context_bound"] != (prefix + context_bucket_tokens - 1) // context_bucket_tokens * context_bucket_tokens):
                raise ValueError("A native cost sample did not use its reported rows.")
            costs[row["batch"], row["context_bound"]][row["drafted_slots"]].append(row["milliseconds"] / 1e3)
    if not observations or not costs:
        raise ValueError("Missing live calibration or physical target timings.")
    block = report["configuration"]["speculative_dflash_block_size"]
    actual = report["cases"][-1]["server_info_after"]["scheduler_states"][0]["velaserve"]["verify_budget"]
    if (actual["target_rows"] != actual["rectangular_rows"]
            or actual["target_rows"] != block * len(observations)
            or any(row.offered_width != block - 1 for row in observations)):
        raise ValueError("Survival observations must match the native full-width rollout.")
    digest = sha256(log.encode()).hexdigest()
    calibration = fit_verification_calibration(observations, calibration_id=f"sglang-native-{digest[:16]}")
    profiles = []
    for (batch, bound), totals in sorted(costs.items()):
        repeated = {slots: median(values) for slots, values in totals.items() if len(values) >= 2}
        if len(repeated) > 1:
            profile = VerifierCostProfile(
                report["device"]["name"], batch, f"prefix-le-{bound}", f"{digest[:16]}-b{batch}-le{bound}", repeated,
            )
            profiles.append(profile.to_payload())
    if not profiles:
        raise ValueError("The cost study did not repeatedly observe a compatible verifier shape.")
    result = {
        "format": "sglang-native-width-policy-v1", "block_size": block,
        "context_bucket_tokens": context_bucket_tokens, "calibration": calibration.to_payload(), "profiles": profiles,
        "profile_log_sha256": digest,
        "runtime_identity": {
            **{key: report[key] for key in ("target_config_sha256", "draft_config_sha256", "draft_checkpoint_sha256")},
            "dtype": report["configuration"]["dtype"], "page_size": report["configuration"]["page_size"],
            "visual_route": report["environment"]["VELA_SGLANG_VISUAL_ROUTE"],
            "visual_route_backend": report["environment"]["VELA_SGLANG_VISUAL_ROUTE_BACKEND"],
        },
    }
    deterministic = report.get("effective_configuration", {}).get(
        "enable_deterministic_inference", report["configuration"].get("enable_deterministic_inference", False)
    )
    if type(deterministic) is not bool:
        raise ValueError("The calibration runtime must report a boolean deterministic mode.")
    if deterministic:
        result["runtime_identity"]["enable_deterministic_inference"] = True
    if "session_images" in report:
        result["calibration_images_sha256"] = report["session_images"]
    else:
        result["calibration_videos_sha256"] = {
            row["video_id"]: row["video_sha256"] for row in report["video_mme_questions"].values()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with open_text(args.report) as report, open_text(args.log) as log:
        result = fit(json.load(report), log.read())
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
