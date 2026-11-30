"""Verify request-bounded graph pricing and short/long native token parity."""

from collections import Counter
import gzip
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from research.vela_v2_sglang_production_decode_replay_4090.summarize import (
    CONTROLS, PROTOTYPE, count_matches, read_json, requests,
)


def request_rows(report, *, count, tokens, ignore_eos):
    case, = report["cases"]
    rows = {row["session_id"]: row for row in case["requests"]}
    summary = case["summary"]
    sampling = report["sampling"]
    if (report["status"] != "complete" or len(rows) != count or summary["completed"] != count
            or summary["completed_output_tokens"] != count * tokens or case["workload"]["concurrency"] != 2
            or sampling["max_new_tokens"] != tokens or sampling["ignore_eos"] is not ignore_eos
            or ignore_eos and sampling["stop_token_ids"]
            or not math.isclose(count * tokens / summary["seconds"], summary["output_tokens_per_second"])
            or any(row["status"] != "completed" or len(row["tokens"]) != tokens or not row["video_geometry_matches"]
                   for row in rows.values())):
        raise ValueError("Native request counts, output length or video geometry changed.")
    return case, rows


def replay_readout(report, case, rows, *, graph_enabled):
    state, = case["server_info_after"]["scheduler_states"]
    vela = state["velaserve"]
    budget, replay = vela["verify_budget"], vela["verify_decode_replay"]
    env = report["environment"]
    if (env["VELA_SGLANG_VERIFY_DECODE_REPLAY"] != "1" or not env["VELA_SGLANG_VERIFY_CALIBRATED_POLICY"]
            or env["VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES"] != ("2" if graph_enabled else None)
            or not vela["borrowed_pages_alias_target_storage"] or vela["live_requests"] or vela["stock_draft_kv_pool_bytes"]
            or case["summary"]["speculative"]["status"] != "complete"):
        raise ValueError("Replay policy execution or native storage ownership changed.")
    counts = Counter()
    for row in rows.values():
        meta = row["native_meta"]
        hist = meta["spec_cap_lens_histogram"]
        if hist[0] or sum(hist) != meta["spec_verify_ct"] or len(hist) > 9:
            raise ValueError("Incomplete native width histogram.")
        counts.update({width: n for width, n in enumerate(hist) if n})
    physical = sum(width * n for width, n in counts.items())
    if (physical != replay["rows"] or physical != budget["target_rows"]
            or budget["rectangular_rows"] != 8 * sum(counts.values())
            or budget["compacted_batches"] != replay.get("compact_batches", 0)
            or budget["draft_width_histogram"] != {str(width - 1): n for width, n in counts.items()}):
        raise ValueError("Native replay and per-request width counts disagree.")
    graph = budget["compact_target_graph"]
    if graph_enabled:
        modes = budget["graph_budget_modes"]
        shapes = graph["shape_replays"]
        if (graph["padded_rows"] or graph["eager_fallbacks"] or replay.get("graph_padded_rows", 0)
                or graph["replays"] != sum(shapes.values()) or graph["replays"] != replay.get("graph_batches", 0)
                or graph["captures"] != modes.get("capture", 0)
                or graph["replays"] != modes.get("capture", 0) + modes.get("replay", 0)
                or sum(int(size.split(":")[1]) * n for size, n in shapes.items()) != replay.get("graph_rows", 0)):
            raise ValueError("Graph playback, capture and physical rows do not reconcile.")
    elif graph is not None or replay.get("graph_batches"):
        raise ValueError("The eager control used graphs.")
    return {"budget": budget, "replay": replay, "native_widths": dict(counts), "request_rounds": sum(counts.values())}


def summarize(raw):
    previous = ROOT.parent / "vela_v2_sglang_replay_graph_policy_4090" / "raw"
    if read_json(raw, "policy") != read_json(previous, "policy"):
        raise ValueError("The capture estimator test changed the measured cost bundle.")
    controls = {}
    for name in ("short", "long-eager", "long-graph", "long-ar"):
        with gzip.open(raw / f"{name}.exit.gz", "rt") as stream:
            if int(stream.read()):
                raise ValueError(f"Native process failed for {name}.")
        controls[name] = read_json(raw, name)
    ar = read_json(PROTOTYPE, "reference-ar")
    prior = read_json(previous, "graph")
    long_ar = controls["long-ar"]
    if long_ar["configuration"].get("speculative_algorithm") is not None:
        raise ValueError("The long reference must use autoregressive decoding.")
    long_case, long_ref = request_rows(long_ar, count=2, tokens=256, ignore_eos=True)
    identity = ("draft_config_sha256", "draft_checkpoint_sha256", "borrowed_runtime_sources_sha256")
    if any(controls[name][key] != controls["short"][key] for name in ("long-eager", "long-graph") for key in identity):
        raise ValueError("A replay arm changed the actual weights or runtime source.")
    result = {"long-ar": {"output_tokens_per_second": long_case["summary"]["output_tokens_per_second"]}}
    for name in ("short", "long-eager", "long-graph"):
        report = controls[name]
        short = name == "short"
        reference = ar if short else long_ar
        if any(report[key] != reference[key] for key in CONTROLS):
            raise ValueError(f"Native requests or execution controls differ for {name}.")
        case, rows = request_rows(report, count=4 if short else 2, tokens=64 if short else 256, ignore_eos=not short)
        result[name] = {
            **replay_readout(report, case, rows, graph_enabled=name != "long-eager"),
            "vs_deterministic_ar": count_matches(requests(ar) if short else long_ref, rows),
            "output_tokens_per_second": case["summary"]["output_tokens_per_second"],
            "tpot_p50_ms": case["summary"]["tpot_ms"]["p50"],
        }
    old_case, = prior["cases"]
    old_state, = old_case["server_info_after"]["scheduler_states"]
    return {"arms": result, "fixed_horizon_short_reference": {
        "graph": old_state["velaserve"]["verify_budget"]["compact_target_graph"],
        "output_tokens_per_second": old_case["summary"]["output_tokens_per_second"],
    }}


if __name__ == "__main__":
    print(json.dumps(summarize(ROOT / "raw"), indent=2, sort_keys=True, allow_nan=False))
