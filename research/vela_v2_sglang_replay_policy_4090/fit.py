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
    NativeCalibratedWidths, REPLAY_GRAPH_POLICY_FORMAT, REPLAY_POLICY_FORMAT, replay_context_bucket,
)
from vlm_dflash.serving.calibrated_verification import (
    VerificationObservation, VerifierCostProfile, fit_verification_calibration,
)


BUCKET_TOKENS = 4096
PROFILE = "VELA_REPLAY_PROFILE "
OBSERVATION = "VELA_NATIVE_OBSERVATION "


def fit(report, log, *, capture_horizon=None):
    graph_aware = capture_horizon is not None
    configuration, effective, env = (report[key] for key in ("configuration", "effective_configuration", "environment"))
    block = configuration["speculative_dflash_block_size"]
    if (report["status"] != "complete" or configuration["dtype"] != "bfloat16" or block != 8
            or env.get("VELA_SGLANG_VERIFY_DECODE_REPLAY") != "1"
            or effective.get("attention_backend") != "triton" or effective.get("enable_deterministic_inference") is not True):
        raise ValueError("The calibration must measure a full-width deterministic Triton replay run.")
    if any(row["status"] != "completed" or not row["video_geometry_matches"]
           for case in report["cases"] for row in case["requests"]):
        raise ValueError("Each recorded calibration request must match its planned native video geometry.")
    observations, costs = [], defaultdict(lambda: defaultdict(dict))
    capture = defaultdict(lambda: defaultdict(list))
    measured_rows = graph_rows = 0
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
        mode = row.get("mode", "eager")
        if (batch not in (1, 2) or batch != len(widths) or not all(1 <= w <= block for w in widths)
                or bucket != row["context_bucket"] or sum(widths) != row["target_rows"]
                or row["replayed_rows"] != row["target_rows"] or not math.isfinite(seconds) or seconds <= 0
                or type(sample) is not int or sample < 1):
            raise ValueError("A measured replay width does not match its physical query geometry.")
        if graph_aware and (row.get("physical_rows") != sum(widths) or "mode" not in row):
            raise ValueError("Graph-aware repricing requires exact physical row measurements for every mode.")
        total = sum(widths) - batch
        if mode != "eager" and (not graph_aware or mode not in ("capture", "graph") or batch != 2
                                or total == batch * (block - 1)):
            raise ValueError("The capture or graph price does not match a compact replay shape.")
        measured_rows += row["target_rows"]
        if mode != "eager":
            graph_rows += row["target_rows"]
        if mode == "capture":
            capture[batch, bucket][total].append(seconds)
        elif sample > 1:
            order = sorted(range(batch), key=lengths.__getitem__)
            placement = tuple(widths[i] for i in order)
            timed = costs[mode, batch, bucket][placement]
            if sample in timed:
                raise ValueError("Duplicate measurement for one placement and replay sample.")
            timed[sample] = seconds
    state, = report["cases"][-1]["server_info_after"]["scheduler_states"]
    budget = state["velaserve"]["verify_budget"]
    replay = state["velaserve"]["verify_decode_replay"]
    if (not observations or not measured_rows or budget["compacted_batches"]
            or budget["target_rows"] != budget["rectangular_rows"] or budget["target_rows"] != block * len(observations)
            or replay["rows"] != budget["target_rows"] + measured_rows
            or replay.get("graph_rows", 0) != graph_rows
            or any(row.offered_width != block - 1 for row in observations)):
        raise ValueError("Calibration observations do not match the full-width continuation and diagnostic replay counts.")
    digest = sha256(log.encode()).hexdigest()
    calibration = fit_verification_calibration(observations, calibration_id=f"sglang-replay-{digest[:16]}")
    profiles, graph_profiles, capture_profiles = [], [], []

    def prices_for(placements, batch):
        by_total = defaultdict(list)
        for widths in product(range(1, block + 1), repeat=batch):
            by_total[sum(widths) - batch].append(widths)
        return {
            total: max(median(placements[widths].values()) for widths in required)
            for total, required in by_total.items()
            if all(len(placements.get(widths, ())) >= 2 for widths in required)
        }

    def profile(batch, bucket, prices, mode):
        tag = f"{digest[:16]}-{bucket}" if mode == "eager" else f"{digest[:16]}-{mode}-{bucket}"
        return VerifierCostProfile(report["device"]["name"], batch, bucket, tag, prices).to_payload()

    for (mode, batch, bucket), placements in sorted(costs.items()):
        if mode != "eager":
            continue
        eager = prices_for(placements, batch)
        if len(eager) <= 1 or batch * (block - 1) not in eager:
            continue
        profiles.append(profile(batch, bucket, eager, "eager"))
        hot = prices_for(costs.get(("graph", batch, bucket), {}), batch)
        setups = capture.get((batch, bucket), {})
        common = eager.keys() & hot.keys() & setups.keys()
        if common:
            graph_profiles.append(profile(batch, bucket, {total: hot[total] for total in common}, "graph"))
            # Capture is timed once per exact shape and context bucket. Use
            # the largest observation if future runs measure it repeatedly.
            capture_profiles.append(profile(batch, bucket, {total: max(setups[total]) for total in common}, "capture"))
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
    if graph_aware:
        runtime["graph_batches"] = [2]
        result.update(format=REPLAY_GRAPH_POLICY_FORMAT, graph_profiles=graph_profiles, capture_profiles=capture_profiles,
                      capture_horizon=capture_horizon, profiled_graph_rows=graph_rows)
    NativeCalibratedWidths.from_payload(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-horizon", type=int, help="Fit exact replay graph costs with this amortization horizon.")
    args = parser.parse_args()
    with open_text(args.report) as report, open_text(args.log) as log:
        result = fit(json.load(report), log.read(), capture_horizon=args.capture_horizon)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
        out.write("\n")
