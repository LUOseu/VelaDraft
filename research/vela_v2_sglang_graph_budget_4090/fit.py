"""Build a graph-aware native width policy from measured Triton target forwards."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_calibrated_budget_4090.fit import fit, open_text
from vlm_dflash.serving._sglang_compact_verify_graph import CompactGraphConfig
from vlm_dflash.serving._sglang_verify_budget import NativeCalibratedWidths
from vlm_dflash.serving.calibrated_verification import VerifierCostProfile


def fit_graph(report, log, batches, horizon, context_bucket=512):
    cfg = report["configuration"]
    if cfg["attention_backend"] != "triton":
        raise ValueError("Graph-aware calibration requires the measured Triton target.")
    block, page = cfg["speculative_dflash_block_size"], cfg["page_size"]
    eager_lines, graph_costs = [], defaultdict(lambda: defaultdict(list))
    marker = "VELA_GRAPH_PROFILE "
    for line in log.splitlines():
        if "VELA_NATIVE_OBSERVATION " in line:
            eager_lines.append(line)
        if marker not in line:
            continue
        row = json.loads(line.split(marker, 1)[1])
        n, total, bound = (row[k] for k in ("batch", "drafted_slots", "context_bound"))
        cost, mode = row["milliseconds"] / 1000., row["mode"]
        expected = (row["max_prefix_tokens"] + context_bucket - 1) // context_bucket * context_bucket
        if (row["target_rows"] != n + total or expected != bound
                or row["context_bucket_tokens"] != context_bucket or mode not in ("eager", "graph", "capture")):
            raise ValueError("A profiling observation did not use its declared geometry.")
        if mode == "eager":
            if row["physical_rows"] != n + total:
                raise ValueError("Eager target cannot use padded graph rows.")
            eager_lines.append("VELA_NATIVE_PROFILE " + json.dumps(row))
        else:
            if batches.key_for_rows(n, n + total, block, page) != (n, row["physical_rows"]):
                raise ValueError("Profiled graph shape does not match the runtime graph cache key.")
            graph_costs[mode, n, bound][total].append(cost)
    payload = fit(report, "\n".join(eager_lines), context_bucket)
    digest = sha256(log.encode()).hexdigest()
    eager = {(p["batch_size"], p["context_bucket"]): dict(p["cost_by_total"]) for p in payload["profiles"]}
    measured = {"graph": [], "capture": []}
    for (mode, batch, bound), totals in sorted(graph_costs.items()):
        bucket = f"prefix-le-{bound}"
        baseline = eager.get((batch, bucket), {})
        costs = {total: median(times) for total, times in totals.items()
                 if total in baseline and len(times) >= (2 if mode == "graph" else 1)}
        if costs:
            profile = VerifierCostProfile(report["device"]["name"], batch, bucket,
                                          f"{digest[:16]}-{mode}-b{batch}-le{bound}", costs)
            measured[mode].append(profile.to_payload())
    payload.update(format="sglang-native-width-policy-v2", profile_log_sha256=digest,
                   graph_profiles=measured["graph"], capture_profiles=measured["capture"], capture_horizon=horizon)
    payload["runtime_identity"].update(attention_backend="triton", graph_batches=list(batches.batches))
    NativeCalibratedWidths.from_payload(payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--graph-batches", default="2,4,8")
    parser.add_argument("--capture-horizon", type=int, default=64)
    parser.add_argument("--context-bucket", type=int, default=512)
    args = parser.parse_args()
    with open_text(args.report) as report, open_text(args.log) as log:
        payload = fit_graph(json.load(report), log.read(), CompactGraphConfig.parse(args.graph_batches),
                            args.capture_horizon, args.context_bucket)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
