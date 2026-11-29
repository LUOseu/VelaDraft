"""Audit replay-measured profiles, disjoint video evaluation, and native row counts."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from research.vela_v2_sglang_production_decode_replay_4090.summarize import (
    CONTROLS, PROTOTYPE, count_matches, read_json, requests,
)


def summarize(raw):
    report, policy, calibration = (read_json(raw, name) for name in ("holdout", "policy", "calibration"))
    ar = read_json(PROTOTYPE, "reference-ar")
    full = read_json(ROOT.parent / "vela_v2_sglang_ragged_decode_replay_4090" / "raw", "full")
    static = read_json(ROOT.parent / "vela_v2_sglang_ragged_decode_replay_4090" / "raw", "compact")
    if (policy["format"] != "sglang-native-width-policy-v3"
            or set(policy["calibration_videos_sha256"]) != {"163", "275"}
            or set(report["video_mme_questions"][key]["video_sha256"] for key in report["video_mme_questions"])
            & set(policy["calibration_videos_sha256"].values())):
        raise ValueError("The replay policy or disjoint calibration split changed.")
    if any(report[key] != ar[key] for key in CONTROLS):
        raise ValueError("Held-out inputs or deterministic backend differ from the AR control.")
    with gzip.open(raw / "calibration.log.gz", "rt") as trace:
        log = trace.read().encode()
    with gzip.open(raw / "policy.json.gz", "rb") as bundle:
        digest = sha256(bundle.read()).hexdigest()
    if sha256(log).hexdigest() != policy["profile_log_sha256"]:
        raise ValueError("The fitted replay bundle cites a different timing trace.")
    env = report["environment"]
    for name in ("calibration", "holdout"):
        with gzip.open(raw / f"{name}.exit.gz", "rt") as stream:
            if int(stream.read()):
                raise ValueError(f"Native {name} did not finish successfully.")
    configuration = report["effective_configuration"]
    if (env.get("VELA_SGLANG_VERIFY_DECODE_REPLAY") != "1" or env.get("VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES")
            or configuration["attention_backend"] != "triton" or not configuration["enable_deterministic_inference"]):
        raise ValueError("The held-out worker did not execute deterministic eager replay.")
    case, = report["cases"]
    state, = case["server_info_after"]["scheduler_states"]
    vela = state["velaserve"]
    budget, replay = vela["verify_budget"], vela["verify_decode_replay"]
    checked = requests(report)
    widths, by_request = Counter(), {}
    for session, row in checked.items():
        native = row["native_meta"]
        cap_hist = native["spec_cap_lens_histogram"]
        if not 1 < len(cap_hist) <= 9 or cap_hist[0] or sum(cap_hist) != native["spec_verify_ct"]:
            raise ValueError(f"Native verification width histogram is incomplete for {session}.")
        counts = {str(width - 1): times for width, times in enumerate(cap_hist) if times}
        widths.update(counts)
        by_request[session] = {"video_tokens": row["native_video"]["video_tokens"], "width_histogram": cap_hist}
    expected = sum((int(width) + 1) * times for width, times in widths.items())
    rectangle = 8 * sum(widths.values())
    identifiers = {profile["measurement_id"] for profile in policy["profiles"]}
    if (not vela["borrowed_pages_alias_target_storage"] or vela["live_requests"] or vela["stock_draft_kv_pool_bytes"]
            or budget["draft_width_histogram"] != dict(widths) or budget["target_rows"] != expected
            or budget["rectangular_rows"] != rectangle or replay["rows"] != expected
            or budget["compacted_batches"] != replay.get("compact_batches", 0)
            or budget["mixed_batches"] != replay.get("mixed_width_batches", 0)
            or not set(budget["profile_histogram"]) <= identifiers
            or sum(budget["profile_histogram"].values()) != budget["calibrated_batches"]
            or budget["calibrated_batches"] + budget["unprofiled_batches"] + budget["fallback_batches"] != replay["batches"]):
        raise ValueError("Policy activity, replay, and native per-request counters disagree.")
    calibration_case, = calibration["cases"]
    if any(not row["video_geometry_matches"] for row in calibration_case["requests"]):
        raise ValueError("Calibration frame sampling did not match the planned geometry.")
    summary = case["summary"]
    return {
        "policy_sha256": digest, "calibration_requests": len(calibration_case["requests"]),
        "calibration_observations": len(policy["calibration"]["observations"]),
        "diagnostic_replay_rows": policy["profiled_query_rows"], "profiles": policy["profiles"],
        "heldout_budget": budget, "heldout_replay": replay, "heldout_by_request": by_request,
        "vs_deterministic_ar": count_matches(requests(ar), checked), "vs_full": count_matches(requests(full), checked),
        "vs_static": count_matches(requests(static), checked), "rows_saved_at_realized_rounds": rectangle - expected,
        "tokens_per_second": summary["output_tokens_per_second"], "tpot_p50_ms": summary["tpot_ms"]["p50"],
        "prior_controls": {
            name: {"tokens_per_second": row["cases"][0]["summary"]["output_tokens_per_second"],
                   "replay_rows": row["cases"][0]["server_info_after"]["scheduler_states"][0]["velaserve"]["verify_decode_replay"]["rows"]}
            for name, row in (("full", full), ("static", static))
        },
    }


if __name__ == "__main__":
    print(json.dumps(summarize(ROOT / "raw"), indent=2, sort_keys=True, allow_nan=False))
