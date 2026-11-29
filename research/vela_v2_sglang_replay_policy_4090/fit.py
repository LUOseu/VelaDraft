"""Fit a replay-specific policy from measured width placements and native survival."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_calibrated_budget_4090.fit import open_text
from vlm_dflash.serving._sglang_verify_budget import (
    NativeCalibratedWidths, REPLAY_POLICY_FORMAT, replay_context_bucket,
)
from vlm_dflash.serving.calibrated_verification import (
    VerificationObservation, VerifierCostProfile, fit_verification_calibration,
)


BUCKET_TOKENS = 4096
PROFILE = "VELA_REPLAY_PROFILE "
OBSERVATION = "VELA_NATIVE_OBSERVATION "


def fit(report, log):
    configuration, effective, env = (report[key] for key in ("configuration", "effective_configuration", "environment"))
    block = configuration["speculative_dflash_block_size"]
    if (report["status"] != "complete" or configuration["dtype"] != "bfloat16" or block != 8
            or env.get("VELA_SGLANG_VERIFY_DECODE_REPLAY") != "1"
            or effective.get("attention_backend") != "triton" or effective.get("enable_deterministic_inference") is not True):
        raise ValueError("The calibration must measure a full-width deterministic Triton replay run.")
    if any(row["status"] != "completed" or not row["video_geometry_matches"]
           for case in report["cases"] for row in case["requests"]):
        raise ValueError("Each recorded calibration request must match its planned native video geometry.")
    observations, costs, measured_rows = [], defaultdict(lambda: defaultdict(dict)), 0
    for line in log.splitlines():
        if OBSERVATION in line:
            observations.append(VerificationObservation(**json.loads(line.split(OBSERVATION, 1)[1])))
        if PROFILE not in line:
            continue
        row = json.loads(line.split(PROFILE, 1)[1])
        lengths, widths = row["prefix_lengths"], row["widths"]
        batch = len(lengths)
        bucket = replay_context_bucket(lengths, BUCKET_TOKENS)
        seconds = row["milliseconds"] / 1000.
        sample = row["sample"]
        if (batch not in (1, 2) or batch != len(widths) or not all(1 <= w <= block for w in widths)
                or bucket != row["context_bucket"] or sum(widths) != row["target_rows"]
                or row["replayed_rows"] != row["target_rows"] or not math.isfinite(seconds) or seconds <= 0
                or type(sample) is not int or sample < 1):
            raise ValueError("A measured replay width does not match its physical query geometry.")
        measured_rows += row["target_rows"]
        if sample > 1:
            order = sorted(range(batch), key=lengths.__getitem__)
            placement = tuple(widths[i] for i in order)
            timed = costs[batch, bucket][placement]
            if sample in timed:
                raise ValueError("Duplicate measurement for one placement and replay sample.")
            timed[sample] = seconds
    state, = report["cases"][-1]["server_info_after"]["scheduler_states"]
    budget = state["velaserve"]["verify_budget"]
    replay = state["velaserve"]["verify_decode_replay"]
    if (not observations or not measured_rows or budget["compacted_batches"]
            or budget["target_rows"] != budget["rectangular_rows"] or budget["target_rows"] != block * len(observations)
            or replay["rows"] != budget["target_rows"] + measured_rows
            or any(row.offered_width != block - 1 for row in observations)):
        raise ValueError("Calibration observations do not match the full-width continuation and diagnostic replay counts.")
    digest = sha256(log.encode()).hexdigest()
    calibration = fit_verification_calibration(observations, calibration_id=f"sglang-replay-{digest[:16]}")
    profiles = []
    for (batch, bucket), placements in sorted(costs.items()):
        by_total = defaultdict(list)
        for widths in product(range(1, block + 1), repeat=batch):
            by_total[sum(widths) - batch].append(widths)
        prices = {
            total: max(median(placements[widths].values()) for widths in required)
            for total, required in by_total.items()
            if all(len(placements.get(widths, ())) >= 2 for widths in required)
        }
        if len(prices) > 1 and batch * (block - 1) in prices:
            profiles.append(VerifierCostProfile(report["device"]["name"], batch, bucket, f"{digest[:16]}-{bucket}",
                                                prices).to_payload())
    runtime = {
        **{key: report[key] for key in ("target_config_sha256", "draft_config_sha256", "draft_checkpoint_sha256")},
        "dtype": configuration["dtype"], "page_size": configuration["page_size"],
        "visual_route": env["VELA_SGLANG_VISUAL_ROUTE"], "visual_route_backend": env["VELA_SGLANG_VISUAL_ROUTE_BACKEND"],
        "attention_backend": "triton", "enable_deterministic_inference": True, "verifier_execution": "decode_replay",
    }
    videos = {row["video_id"]: row["video_sha256"] for row in report["video_mme_questions"].values()}
    result = {"format": REPLAY_POLICY_FORMAT, "block_size": block, "context_bucket_tokens": BUCKET_TOKENS,
              "calibration": calibration.to_payload(), "profiles": profiles, "runtime_identity": runtime,
              "calibration_videos_sha256": videos, "profile_log_sha256": digest,
              "profiled_query_rows": measured_rows}
    NativeCalibratedWidths.from_payload(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with open_text(args.report) as report, open_text(args.log) as log:
        result = fit(json.load(report), log.read())
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
