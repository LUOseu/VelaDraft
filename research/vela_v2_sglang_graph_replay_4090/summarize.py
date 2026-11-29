"""Recompute graph replay, native request widths, and greedy parity."""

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


def summarize(raw):
    ar = read_json(PROTOTYPE, "reference-ar")
    ar_rows = requests(ar)
    output, reports = {}, {}
    for arm in ("eager", "graph", "exact"):
        report = read_json(raw, arm)
        reports[arm] = report
        actual = requests(report)
        with gzip.open(raw / f"{arm}.exit.gz", "rt") as stream:
            if int(stream.read()):
                raise ValueError(f"Native verifier failed for {arm}.")
        env, config = report["environment"], report["effective_configuration"]
        case, = report["cases"]
        state, = case["server_info_after"]["scheduler_states"]
        vela = state["velaserve"]
        stats, budget = vela["verify_decode_replay"], vela["verify_budget"]
        graphs = budget["compact_target_graph"]
        if (any(report[key] != ar[key] for key in CONTROLS)
                or env.get("VELA_SGLANG_VERIFY_DECODE_REPLAY") != "1"
                or env.get("VELA_SGLANG_VERIFY_WIDTH_BY_VISUAL") != "25000:3:1"
                or env.get("VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES") != (None if arm == "eager" else "2")
                or config["attention_backend"] != "triton" or not config["enable_deterministic_inference"]
                or config["speculative_num_draft_tokens"] != 8 or budget["fallback_batches"]
                or not vela["borrowed_pages_alias_target_storage"] or vela["live_requests"] or vela["stock_draft_kv_pool_bytes"]):
            raise ValueError(f"Verifier controls or cache ownership changed for {arm}.")

        rounds, widths = 0, Counter()
        for session, row in actual.items():
            native = row["native_meta"]
            count, histogram = native["spec_verify_ct"], native["spec_cap_lens_histogram"]
            width = {18816: 4, 37632: 2}[row["native_video"]["video_tokens"]]
            if len(histogram) <= width or histogram[width] != count or sum(histogram) != count:
                raise ValueError(f"The width policy changed for {session}/{arm}.")
            widths[width] += count
            rounds += count
        rows = sum(width * count for width, count in widths.items())
        if (stats["rows"] != rows or stats["compact_rows"] != rows or budget["rectangular_rows"] != 8 * rounds
                or budget["target_rows"] != rows or budget["compacted_batches"] != stats["compact_batches"]
                or budget["mixed_batches"] != stats["mixed_width_batches"] or stats["batches"] != stats["compact_batches"]
                or case["summary"]["speculative"]["rounds"] != rounds):
            raise ValueError(f"Server and request accounting disagree for {arm}.")
        if arm != "eager":
            graph_batches, padding = stats["graph_batches"], stats["graph_padded_rows"]
            shapes = graphs["shape_replays"]
            physical_rows = sum(int(shape.split(":")[1]) * count for shape, count in shapes.items())
            if (graphs["captures"] != len(shapes) or graph_batches != graphs["replays"] or padding != graphs["padded_rows"]
                    or not stats["mixed_width_batches"] or stats["graph_rows"] + padding != physical_rows
                    or sum(shapes.values()) != graph_batches
                    or graphs["eager_fallbacks"] != stats["batches_by_request_count"]["1"]
                    or graph_batches != stats["batches_by_request_count"]["2"]):
                raise ValueError("Graph replay, padding, or eager fallback was not reconciled.")
            if arm == "graph" and (not graphs["padded_replays"] or shapes != {"2:8": graph_batches}):
                raise ValueError("The padded graph control did not replay the eight-row bucket.")
            if arm == "exact" and (padding or graphs["padded_replays"] or shapes != {"2:6": graph_batches}):
                raise ValueError("Exact replay must use the six live query rows without padding.")
        elif graphs is not None or "graph_batches" in stats:
            raise ValueError("The eager control used a compact graph.")
        output[arm] = {"replay": stats, "graph": graphs, "request_rounds": rounds, "width_histogram": dict(widths),
                       "vs_deterministic_ar": count_matches(ar_rows, actual),
                       "output_tokens_per_second": case["summary"]["output_tokens_per_second"],
                       "tpot_p50_ms": case["summary"]["tpot_ms"]["p50"]}
    for key in ("draft_config_sha256", "draft_checkpoint_sha256", "borrowed_runtime_sources_sha256"):
        if reports["eager"][key] != reports["graph"][key]:
            raise ValueError("Draft or source changed across graph and eager execution arms.")
    exact, prior = reports["exact"], reports["graph"]
    sources = "borrowed_runtime_sources_sha256"
    if (any(exact[key] != prior[key] for key in ("draft_config_sha256", "draft_checkpoint_sha256"))
            or exact[sources].keys() != prior[sources].keys()
            or {key for key in exact[sources] if exact[sources][key] != prior[sources][key]}
            != {"_sglang_compact_verify_graph.py"}):
        raise ValueError("Only the graph bucketing implementation should change in the exact-width run.")
    eager_rows = requests(reports["eager"])
    return {"arms": output, "graph_vs_eager": count_matches(eager_rows, requests(prior)),
            "exact_vs_eager": count_matches(eager_rows, requests(exact))}


if __name__ == "__main__":
    print(json.dumps(summarize(ROOT / "raw"), indent=2, sort_keys=True, allow_nan=False))
