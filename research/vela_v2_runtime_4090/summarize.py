"""Recompute Vela V2 runtime experiments from raw rollout tokens and timings."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from statistics import median
from xml.etree import ElementTree


def _load(folder, name):
    with gzip.open(folder / (name + ".json.gz"), "rt") as source:
        return json.load(source)


def _mismatch(reference, candidate):
    for i, (expected, got) in enumerate(zip(reference, candidate)):
        if got != expected:
            return {"index": i, "target": expected, "draft": got}
    if len(reference) != len(candidate):
        return {"index": min(len(reference), len(candidate)), "target_length": len(reference), "length": len(candidate)}
    return None


def _tree(folder, name):
    data = _load(folder, name)
    arms = tuple(data["summary"])
    rows = data["records"]
    output = {}
    for arm in arms:
        samples = [r["arms"][arm] for r in rows]
        failures = []
        for row in rows:
            error = _mismatch(row["arms"]["ar"]["tokens"], row["arms"][arm]["tokens"])
            if error is not None:
                failures.append({"id": row["id"], "repeat": row["repeat"], **error})
        summ = data["summary"][arm]
        output[arm] = {
            "runs": len(rows),
            "exact_runs": len(rows) - len(failures),
            "failures": failures,
            "generated_tokens": sum(len(x["tokens"]) for x in samples),
            "median_seconds": median(x["seconds"] for x in samples),
            "target_forward_calls": sum(x["target_forward_calls"] for x in samples),
            "target_decode_rows": sum(x["target_decode_rows"] for x in samples),
            "tree_extra_nodes": summ["tree_extra_nodes"],
            "tree_accepted_non_spine": summ["tree_accepted_non_spine"],
            "guard_fallback_rounds": summ["guard_fallback_rounds"],
        }
        assert output[arm]["exact_runs"] == summ["exact"]
    return {"strict_margin": data["strict_margin"], "arms": output}


def _live(folder, name):
    raw = _load(folder, name)
    assert raw["complete"]
    result = {"round_overhead_s_by_bucket": raw.get("round_overhead_seconds_by_bucket", {}), "arms": {}}
    for arm in raw["summary"]:
        rows = [(case["target_tokens"], pair[arm]) for case in raw["heldout"] for pair in case["pairs"]]
        output = {
            "runs": len(rows),
            "exact_runs": sum(r["tokens"] == tokens for tokens, r in rows),
            "median_wall_seconds": median(r["seconds"] for _, r in rows),
            "generated_tokens": sum(len(r["tokens"]) for _, r in rows),
            **{
                key: sum(r.get(key, 0) for _, r in rows)
                for key in ("target_forward_calls", "verify_steps", "draft_tokens", "accepted_tokens", "visual_readout_seconds")
            },
        }
        assert output["exact_runs"] == raw["summary"][arm]["exact_runs"]
        result["arms"][arm] = output
    return result


def _qa(folder, name):
    with gzip.open(folder / (name + ".xml.gz"), "rb") as source:
        fields = ElementTree.parse(source).find("testsuite").attrib
    totals = {k: int(fields[k]) for k in ("tests", "failures", "errors", "skipped")}
    totals["passed"] = totals["tests"] - totals["failures"] - totals["errors"] - totals["skipped"]
    return totals


def summarize(folder):
    tree = {
        name: _tree(folder, name) for name in (
            "qwen3vl8b_tree16", "qwen3vl8b_tree_visual16", "qwen3vl8b_tree_calibration",
        )
    }
    visual = {
        name: _live(folder, name) for name in (
            "qwen3vl8b_adaptive_live", "qwen3vl8b_adaptive_live_round_cost",
        )
    }
    return {
        "tree": tree,
        "live_visual": visual,
        "qa": {name: _qa(folder, name) for name in ("native_v2_cpu", "native_v2_final_cuda")},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
