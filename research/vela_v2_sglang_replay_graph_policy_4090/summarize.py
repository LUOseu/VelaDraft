"""Audit learned graph dispatch, matched requests, and native replay rows."""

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


def prices(policy):
    result = []
    eager, hot, capture = [{(p["batch_size"], p["context_bucket"]): dict(p["cost_by_total"]) for p in policy[field]}
                           for field in ("profiles", "graph_profiles", "capture_profiles")]
    for (batch, bucket), costs in hot.items():
        for total, steady in sorted(costs.items()):
            base, first = eager[batch, bucket][total], capture[batch, bucket][total]
            setup = max(0., first - steady)
            threshold = setup / (base - steady) if steady < base else None
            result.append({"context_bucket": bucket, "physical_rows": batch + total,
                           "eager_ms": base * 1000, "warm_graph_ms": steady * 1000, "first_graph_ms": first * 1000,
                           "cold_price_ms": 1000 * (steady + setup / policy["capture_horizon"]),
                           "break_even_replays": threshold})
    return result


def summarize(raw):
    policy, calibration = (read_json(raw, name) for name in ("policy", "calibration"))
    ar = read_json(PROTOTYPE, "reference-ar")
    ar_rows = requests(ar)
    with gzip.open(raw / "calibration.log.gz", "rt") as trace:
        actual_trace = sha256(trace.read().encode()).hexdigest()
    fitted_videos = set(policy["calibration_videos_sha256"].values())
    measured_shapes = {f"{p['batch_size']}:{p['batch_size'] + total}"
                       for p in policy["graph_profiles"] for total, _ in p["cost_by_total"]}
    if (policy["format"] != "sglang-native-width-policy-v4" or policy["capture_horizon"] != 64
            or policy["runtime_identity"]["graph_batches"] != [2] or not policy["profiled_graph_rows"]
            or policy["profile_log_sha256"] != actual_trace or calibration["status"] != "complete"
            or set(policy["calibration_videos_sha256"]) != {"163", "275"}):
        raise ValueError("The exact replay calibration bundle or source trace changed.")
    output, reports = {}, {}
    for name in ("eager", "graph"):
        report = read_json(raw, name)
        reports[name] = report
        actual = requests(report)
        env = report["environment"]
        case, = report["cases"]
        state, = case["server_info_after"]["scheduler_states"]
        vela = state["velaserve"]
        budget, replay = vela["verify_budget"], vela["verify_decode_replay"]
        graph = budget["compact_target_graph"]
        with gzip.open(raw / f"{name}.exit.gz", "rt") as exit_code:
            if int(exit_code.read()):
                raise ValueError(f"Native {name} arm did not finish cleanly.")
        if (any(report[key] != ar[key] for key in CONTROLS)
                or fitted_videos & {row["video_sha256"] for row in report["video_mme_questions"].values()}
                or env["VELA_SGLANG_VERIFY_DECODE_REPLAY"] != "1" or not env["VELA_SGLANG_VERIFY_CALIBRATED_POLICY"]
                or env["VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES"] != ("2" if name == "graph" else None)
                or not vela["borrowed_pages_alias_target_storage"] or vela["live_requests"] or vela["stock_draft_kv_pool_bytes"]):
            raise ValueError(f"Replay controls, held-out clips, or page ownership changed for {name}.")
        widths = Counter()
        per_request = {}
        for session, row in actual.items():
            meta = row["native_meta"]
            hist = meta["spec_cap_lens_histogram"]
            if not 1 < len(hist) <= 9 or hist[0] or sum(hist) != meta["spec_verify_ct"]:
                raise ValueError(f"Missing native width counts for {name}/{session}.")
            per_request[session] = hist
            widths.update({i: n for i, n in enumerate(hist) if n})
        rows = sum(width * count for width, count in widths.items())
        rounds = sum(widths.values())
        if (rows != replay["rows"] or rows != budget["target_rows"] or budget["rectangular_rows"] != rounds * 8
                or budget["draft_width_histogram"] != {str(width - 1): count for width, count in widths.items()}
                or budget["compacted_batches"] != replay.get("compact_batches", 0)
                or budget["mixed_batches"] != replay.get("mixed_width_batches", 0)
                or budget["calibrated_batches"] + budget["unprofiled_batches"] + budget["fallback_batches"] != replay["batches"]):
            raise ValueError("Widths, physical rows and replay counts do not agree.")
        if name == "graph":
            modes = budget["graph_budget_modes"]
            shapes = graph["shape_replays"]
            if (graph["padded_rows"] or replay.get("graph_padded_rows", 0) or graph["eager_fallbacks"]
                    or graph["replays"] != replay.get("graph_batches", 0)
                    or modes.get("capture", 0) != graph["captures"]
                    or modes.get("capture", 0) + modes.get("replay", 0) != graph["replays"]
                    or not set(shapes) <= measured_shapes or sum(shapes.values()) != graph["replays"]
                    or sum(int(shape.split(":")[1]) * count for shape, count in shapes.items()) != replay.get("graph_rows", 0)
                    or sum(modes.values()) != replay["batches"]):
                raise ValueError("Learned graph routing statistics do not match physical replay.")
        elif graph is not None or replay.get("graph_batches"):
            raise ValueError("The eager control ran a graph.")
        output[name] = {"budget": budget, "replay": replay, "request_rounds": rounds, "per_request_width_histogram": per_request,
                        "vs_deterministic_ar": count_matches(ar_rows, actual),
                        "tokens_per_second": case["summary"]["output_tokens_per_second"],
                        "tpot_p50_ms": case["summary"]["tpot_ms"]["p50"]}
    controls = ("draft_config_sha256", "draft_checkpoint_sha256", "borrowed_runtime_sources_sha256")
    if any(reports["graph"][key] != reports["eager"][key] for key in controls):
        raise ValueError("Learned ablation arms changed runtime source or weights.")
    return {"arms": output, "same_tokens_graph_vs_eager": count_matches(requests(reports["eager"]), requests(reports["graph"])),
            "capture_horizon": policy["capture_horizon"], "prices": prices(policy),
            "observations": len(policy["calibration"]["observations"]),
            "profiled_query_rows": policy["profiled_query_rows"], "profiled_graph_rows": policy["profiled_graph_rows"]}


if __name__ == "__main__":
    print(json.dumps(summarize(ROOT / "raw"), indent=2, sort_keys=True, allow_nan=False))
