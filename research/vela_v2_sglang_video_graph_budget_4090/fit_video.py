"""Fit one graph-aware bundle over disjoint long-video context buckets."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_calibrated_budget_4090.fit import open_text
from research.vela_v2_sglang_graph_budget_4090.fit import fit_graph
from vlm_dflash.serving._sglang_compact_verify_graph import CompactGraphConfig
from vlm_dflash.serving._sglang_verify_budget import NativeCalibratedWidths
from vlm_dflash.serving.calibrated_verification import VerificationObservation, fit_verification_calibration

CONTEXT_BUCKET = 4096
HORIZON = 64
BATCHES = CompactGraphConfig.parse("2")
GEOMETRY = (18816, 37632)
COST_FIELDS = ("profiles", "graph_profiles", "capture_profiles")


def fit_video(rows):
    rows = tuple(rows)
    if tuple(report["expected_native_video"]["video_tokens"] for report, _ in rows) != GEOMETRY:
        raise ValueError("Expected ordered 128- and 256-frame Video-MME calibration runs.")
    parts = [fit_graph(report, log, BATCHES, HORIZON, CONTEXT_BUCKET) for report, log in rows]
    base = parts[0]
    controls = ("block_size", "runtime_identity", "calibration_videos_sha256", "capture_horizon")
    if any(part[key] != base[key] for part in parts[1:] for key in controls):
        raise ValueError("Video calibration changed checkpoint, clips or execution settings.")
    logs = [part["profile_log_sha256"] for part in parts]
    digest = sha256("".join(logs).encode()).hexdigest()
    observations = [VerificationObservation(**row) for part in parts for row in part["calibration"]["observations"]]
    calibration = fit_verification_calibration(observations, calibration_id=f"sglang-video-graph-{digest[:16]}")
    combined = {**base, "calibration": calibration.to_payload(), "profile_log_sha256": digest,
                "calibration_trace_sha256": logs}
    for field in COST_FIELDS:
        combined[field] = [profile for part in parts for profile in part[field]]
    # Validates duplicates independently for each mode and checks graph
    # capacity and eager cost coverage on the exact same context bucket.
    NativeCalibratedWidths.from_payload(combined)
    return combined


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
