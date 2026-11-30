"""Combine physical native video cost profiles and fit on disjoint calibration clips."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_calibrated_budget_4090.fit import fit, open_text
from vlm_dflash.serving.calibrated_verification import VerificationObservation, fit_verification_calibration


CONTEXT_BUCKET = 4096


def fit_video(reports_and_logs):
    parts = [fit(report, log, context_bucket_tokens=CONTEXT_BUCKET) for report, log in reports_and_logs]
    base = parts[0]
    profiles = {}
    clips = {}
    for part in parts:
        if part["block_size"] != base["block_size"] or part["runtime_identity"] != base["runtime_identity"]:
            raise ValueError("Video profiles changed the target, draft or routing settings.")
        for clip, digest in part["calibration_videos_sha256"].items():
            if clip in clips and clips[clip] != digest:
                raise ValueError("Calibration clip contents changed.")
            clips[clip] = digest
        for profile in part["profiles"]:
            key = (profile["hardware"], profile["batch_size"], profile["context_bucket"])
            if key in profiles:
                raise ValueError("Video calibration runs sampled the same runtime setting.")
            profiles[key] = profile
    logs = [part["profile_log_sha256"] for part in parts]
    digest = sha256("".join(logs).encode()).hexdigest()
    observations = [VerificationObservation(**row) for part in parts for row in part["calibration"]["observations"]]
    calibration = fit_verification_calibration(observations, calibration_id=f"sglang-video-{digest[:16]}")
    result = {**base, "calibration": calibration.to_payload(), "profiles": list(profiles.values()),
              "calibration_videos_sha256": clips, "profile_log_sha256": digest, "calibration_trace_sha256": logs}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs=2, action="append", type=Path, required=True, metavar=("REPORT", "LOG"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for report_path, log_path in args.input:
        with open_text(report_path) as report, open_text(log_path) as log:
            rows.append((json.load(report), log.read()))
    args.output.write_text(json.dumps(fit_video(rows), indent=2, sort_keys=True, allow_nan=False) + "\n")
