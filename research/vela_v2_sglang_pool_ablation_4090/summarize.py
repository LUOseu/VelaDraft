"""Reconcile pooled and live verifier allocations on matched native video requests."""

from collections import Counter
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from research.vela_v2_sglang_production_decode_replay_4090.summarize import (
    CONTROLS, PROTOTYPE, count_matches, read_json, requests,
)


ARMS = ("live", "hybrid", "pooled")


def validate_bundles(raw):
    original = read_json(raw, "policy")
    derived = read_json(raw, "pooled-policy")
    fit = original["calibration"]
    expected = {**original, "calibration": {
        **fit, "calibration_id": fit["calibration_id"] + "-pooled-only",
        "observations": [dict(event, prior_visual_mass=None, first_slot_margin=None) for event in fit["observations"]],
    }}
    if derived != expected:
        raise ValueError("The pooled control changed more than the observed features.")
    return {entry["measurement_id"] for entry in original["profiles"]}


def summarize(raw):
    profile_ids = validate_bundles(raw)
    ar = read_json(PROTOTYPE, "reference-ar")
    ar_rows = requests(ar)
    raw_arms, results = {}, {}
    for arm in ARMS:
        with gzip.open(raw / f"{arm}.exit.gz", "rt") as outcome:
            if int(outcome.read()):
                raise ValueError(f"The native process failed for {arm}.")
        report = read_json(raw, arm)
        raw_arms[arm] = report
        actual = requests(report)
        case, = report["cases"]
        state, = case["server_info_after"]["scheduler_states"]
        vela = state["velaserve"]
        budget, replay = vela["verify_budget"], vela["verify_decode_replay"]
        env, effective = (report[key] for key in ("environment", "effective_configuration"))
        policy_path = Path(env["VELA_SGLANG_VERIFY_CALIBRATED_POLICY"]).name
        expected_bundle = "pooled-policy.json" if arm == "pooled" else "policy.json"
        if (policy_path != expected_bundle or env["VELA_SGLANG_VERIFY_DECODE_REPLAY"] != "1"
                or not effective["enable_deterministic_inference"] or effective["attention_backend"] != "triton"
                or effective["speculative_num_draft_tokens"] != 8
                or any(report[key] != ar[key] for key in CONTROLS)
                or not vela["borrowed_pages_alias_target_storage"] or vela["live_requests"] or vela["stock_draft_kv_pool_bytes"]
                or budget["fallback_batches"] or budget["unprofiled_batches"]
                or set(budget["profile_histogram"]) != profile_ids
                or sum(budget["profile_histogram"].values()) != budget["calibrated_batches"]
                or budget["calibrated_batches"] != replay["batches"]):
            raise ValueError(f"The replay workload, configured bundle or measured profiles changed for {arm}.")
        counts, by_request = Counter(), {}
        for session, row in actual.items():
            histogram = row["native_meta"]["spec_cap_lens_histogram"]
            rounds = row["native_meta"]["spec_verify_ct"]
            if histogram[0] or sum(histogram) != rounds or len(histogram) > 9:
                raise ValueError(f"Incomplete native width histogram for {arm}/{session}.")
            by_request[session] = histogram
            counts.update({width: value for width, value in enumerate(histogram) if value})
        physical = sum(width * value for width, value in counts.items())
        if (budget["target_rows"] != physical or physical != replay["rows"]
                or budget["rectangular_rows"] != 8 * sum(counts.values())
                or budget["draft_width_histogram"] != {str(width - 1): value for width, value in counts.items()}
                or budget["compacted_batches"] != replay.get("compact_batches", 0)
                or budget["mixed_batches"] != replay.get("mixed_width_batches", 0)):
            raise ValueError(f"Measured replay rows and per-request histories disagree for {arm}.")
        skipped = budget["featureless_compact_batches"] + budget["featureless_full_batches"]
        expected_skip = {"live": 0, "hybrid": replay["batches_by_request_count"]["1"], "pooled": replay["batches"]}[arm]
        if skipped != expected_skip or budget["featureless_full_batches"]:
            raise ValueError(f"Unexpected featureless allocation coverage for {arm}.")
        results[arm] = {
            "vs_deterministic_ar": count_matches(ar_rows, actual), "target_rows": physical,
            "request_rounds": sum(counts.values()), "batches": replay["batches"],
            "featureless_compact_batches": skipped, "live_feature_batches": replay["batches"] - skipped,
            "width_histogram": dict(counts), "per_request_width_histogram": by_request,
            "output_tokens_per_second": case["summary"]["output_tokens_per_second"],
            "tpot_p50_ms": case["summary"]["tpot_ms"]["p50"], "request_count_histogram": replay["batches_by_request_count"],
        }
    for key in ("draft_config_sha256", "draft_checkpoint_sha256", "borrowed_runtime_sources_sha256"):
        if any(raw_arms[name][key] != raw_arms["live"][key] for name in ARMS):
            raise ValueError("The rollout changed weights or source across ablation arms.")
    return {"arms": results,
            "shortcut_matches_live_width_histograms": results["hybrid"]["per_request_width_histogram"]
            == results["live"]["per_request_width_histogram"]}


if __name__ == "__main__":
    print(json.dumps(summarize(ROOT / "raw"), indent=2, sort_keys=True, allow_nan=False))
