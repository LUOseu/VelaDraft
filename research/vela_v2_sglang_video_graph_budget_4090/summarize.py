"""Reproduce long-video graph-aware costs and compare held-out native requests."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_compact_verify_4090.summarize import load, read
from research.vela_v2_sglang_graph_budget_4090.summarize import CAL_ENV, GRAPH_ENV, mode_stats
from research.vela_v2_sglang_video_compact_graph_4090.summarize import (
    ARMS, CONTROLS, FRAMES, check_input, compare, record,
)
from research.vela_v2_sglang_video_graph_budget_4090.fit_video import COST_FIELDS, fit_video
from vlm_dflash.serving._sglang_verify_budget import NativeCalibratedWidths
from vlm_dflash.serving.calibrated_verification import VerificationRequest, select_verification_widths


def break_even_prices(policy, profile):
    """Highest target time that can tie full width in at least one feature stratum."""
    width, batch = policy.block_size - 1, profile.batch_size
    full = width * batch
    if full not in profile.cost_by_total or len(policy.calibration.pooled.at_risk) < width:
        return {}
    visual = policy.calibration.visual_mass_threshold
    margin = policy.calibration.margin_threshold
    representatives = tuple(product((0., visual) if visual else (0.,), (0., margin) if margin else (0.,)))
    if visual is not None and margin is not None:
        representatives += ((None, None),)
    thresholds = dict.fromkeys((total for total in profile.cost_by_total if total < full), 0.)
    full_seconds = profile.cost_by_total[full]
    for features in product(representatives, repeat=batch):
        requests = [VerificationRequest(mass, logit_margin, 0, width) for mass, logit_margin in features]

        def progress(total):
            isolated = replace(profile, cost_by_total={total: profile.cost_by_total[total]})
            return select_verification_widths(policy.calibration, requests, capacity=full, hardware=profile.hardware,
                                              context_bucket=profile.context_bucket, profile=isolated).allocation.expected_progress

        full_progress = progress(full)
        for total in thresholds:
            thresholds[total] = max(thresholds[total], full_seconds * progress(total) / full_progress)
    return {
        total: {"break_even_ms": seconds * 1000, "fastest_measured_ms": profile.cost_by_total[total] * 1000,
                "reduction_to_tie": 1 - seconds / profile.cost_by_total[total]}
        for total, seconds in thresholds.items()
    }


def summarize(raw):
    calibration = [(load(raw, f"cal-{frames}"), read(raw, f"cal-{frames}.log")) for frames in FRAMES]
    for (report, _), tokens in zip(calibration, FRAMES.values(), strict=True):
        if (len(report["cases"]) != 2
                or {case["workload"]["concurrency"] for case in report["cases"]} != {1, 2}
                or any(case["summary"]["completed"] != 4 for case in report["cases"])
                or any(not row["video_geometry_matches"] or row["native_meta"]["video_tokens"] != tokens
                       for case in report["cases"] for row in case["requests"])):
            raise ValueError("Calibration did not complete its declared native video geometry.")
    deployed = json.loads(read(raw, "policy.json"))
    if fit_video(calibration) != deployed:
        raise ValueError("Deployed profile differs from the native video traces.")
    policy = NativeCalibratedWidths.from_payload(deployed)
    train = deployed["calibration_videos_sha256"]
    if set(train) != {"163", "275"}:
        raise ValueError("Calibration used a different Video-MME partition.")
    invariants = {}
    for key, eager in policy.profiles.items():
        _, batch, prefix = key
        optimistic, totals = policy.dispatch_profile(eager)
        invariants[f"b{batch}-{prefix}"] = {
            "eager_full_width_feature_invariant": policy.full_width_feature_invariant(eager),
            "graph_full_width_feature_invariant": policy.full_width_feature_invariant(optimistic),
            "hot_graph_cheaper_drafted_totals": sorted(totals),
            "break_even_prices": break_even_prices(policy, optimistic),
        }

    loads = {}
    for frames, tokens in FRAMES.items():
        reports = {arm: load(raw, f"{frames}-{arm}") for arm in ARMS}
        stats, inputs = {}, {}
        control = reports["dense"]
        policy_path = reports["graph"]["environment"][CAL_ENV]
        if not policy_path:
            raise ValueError("Graph-aware arm did not load the calibrated policy.")
        for arm, report in reports.items():
            case, inputs[arm] = check_input(report, frames, {"355", "625"}, 6)
            heldout = {q["video_sha256"] for q in report["video_mme_questions"].values()}
            if heldout.intersection(train.values()) or any(report[key] != control[key] for key in CONTROLS):
                raise ValueError("Held-out native video identity or matched engine settings changed.")
            environment = {**control["environment"], CAL_ENV: policy_path if arm != "dense" else None,
                           GRAPH_ENV: "2" if arm == "graph" else None}
            if report["environment"] != environment:
                raise ValueError(f"Unexpected native execution mode in {frames}-{arm}.")
            stats[arm] = record(case, "dense", inputs[arm])
            if arm != "dense":
                modes = mode_stats(case)
                if modes["rectangular_rows"] != stats[arm]["target_physical_rows"]:
                    raise ValueError("Native width histograms disagree with accepted round accounting.")
                stats[arm]["budget"] = modes
                stats[arm]["target_physical_rows"] = modes["target_rows"] + modes.get("graph", {}).get("padded_rows", 0)
        comparisons = {f"{a}_vs_{b}": compare(inputs[a], inputs[b])
                       for a, b in (("eager", "dense"), ("graph", "dense"), ("graph", "eager"))}
        loads[frames] = {"video_tokens_per_request": tokens, "arms": stats, "comparisons": comparisons}
    return {"calibration_observations": len(policy.calibration.observations),
            "profile_counts": {key: len(deployed[key]) for key in COST_FIELDS},
            "full_width_checks": invariants, "heldout": loads}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, sort_keys=True, allow_nan=False) + "\n")
