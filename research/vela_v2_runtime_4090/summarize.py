"""Recompute Vela V2 runtime experiments from raw rollout tokens and timings."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from random import Random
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


def _paired_round_cost(folder):
    raw = _load(folder, "qwen3vl8b_adaptive_paired_cost")
    image_totals = []
    for image in raw["heldout"]:
        verify = sum(row["borrowed_live_adaptive"]["seconds"] for row in image["pairs"])
        rounded = sum(row["borrowed_live_adaptive_round"]["seconds"] for row in image["pairs"])
        image_totals.append((verify, rounded))

    def ratio(images):
        return sum(image_totals[i][1] for i in images) / sum(image_totals[i][0] for i in images)

    rng = Random(441)
    images = range(len(image_totals))
    replicates = sorted(ratio(rng.choices(images, k=len(images))) for _ in range(2000))
    return {
        "images": len(images),
        "round_over_verifier_wall_ratio": ratio(images),
        "image_bootstrap_percentile_95": [replicates[50], replicates[1949]],
    }


def _native_vllm(folder):
    names = {
        "native_ar": "vllm_ar4",
        "vela_native_projected": "vllm_projected4",
        "vela_native_borrowed": "vllm_borrowed4",
    }
    available = {arm: name for arm, name in names.items() if (folder / (name + ".json.gz")).exists()}
    if not available:
        return None
    if available != names:
        return {"status": "incomplete", "available_arms": list(available)}

    raw = {arm: _load(folder, name) for arm, name in names.items()}
    reference = raw["native_ar"]
    matched_identity = (
        "vllm", "torch", "device", "requests", "source_sha256", "target_config_sha256", "session_images",
    )
    target_arguments = {k: v for k, v in reference["configuration"].items() if k != "speculative_config"}
    samples = reference["measurements"]
    assert samples, "Native AR archive has no measured rounds"
    result = {"status": "complete", "arms": {}}
    for arm, item in raw.items():
        assert item["arm"] == arm
        assert {k: item[k] for k in matched_identity} == {k: reference[k] for k in matched_identity}
        assert {k: v for k, v in item["configuration"].items() if k != "speculative_config"} == target_arguments
        assert item.get("sampling") == reference.get("sampling")
        assert len(item["measurements"]) == len(samples)
        failures = []
        total_tokens = 0
        for repeat, (base, measured) in enumerate(zip(samples, item["measurements"], strict=True)):
            assert set(base["tokens"]) == set(measured["tokens"]) == set(reference["session_images"])
            for request, tokens in measured["tokens"].items():
                total_tokens += len(tokens)
                error = _mismatch(base["tokens"][request], tokens)
                if error is not None:
                    failures.append({"id": request, "repeat": repeat, **error})
        seconds = sum(case["seconds"] for case in item["measurements"])
        assert seconds > 0
        result["arms"][arm] = {
            "request_runs": len(samples) * reference["requests"],
            "exact_runs": len(samples) * reference["requests"] - len(failures),
            "failures": failures,
            "generated_tokens": total_tokens,
            "wall_seconds": seconds,
            "wall_tokens_per_second": total_tokens / seconds,
            "native_speculative_counters": [case["speculative"] for case in item["measurements"]],
            "workers": item["worker"],
        }
    return result


def _native_vllm_load(folder):
    names = {"native_ar": "vllm_load_ar4", "vela_native_projected": "vllm_load_projected4",
             "vela_native_borrowed": "vllm_load_borrowed4"}
    available = {arm: _load(folder, name) for arm, name in names.items() if (folder / (name + ".json.gz")).exists()}
    if not available:
        return None
    if set(available) != set(names) or any(run["status"] != "complete" for run in available.values()):
        return {"status": "incomplete", "arm_status": {arm: run["status"] for arm, run in available.items()}}

    reference = available["native_ar"]
    matched = ("vllm", "vllm_source_sha256", "torch", "cuda", "device", "scheduler_configuration",
               "source_sha256", "target_config_sha256", "session_images",
               "sampling", "workload_seed", "workloads", "requests_per_case", "warmup_requests", "repeats")
    result = {"status": "complete", "arms": {}}
    for arm, item in available.items():
        assert item["arm"] == arm
        assert all(item[k] == reference[k] for k in matched)
        assert {k: v for k, v in item["configuration"].items() if k != "speculative_config"} == reference["configuration"]
        cases = []
        for base, case in zip(reference["cases"], item["cases"], strict=True):
            assert (case["workload"], case["repeat"]) == (base["workload"], base["repeat"])
            expected = {row["id"]: row for row in base["requests"]}
            assert {row["id"] for row in case["requests"]} == set(expected)
            failures = []
            for row in case["requests"]:
                before = expected[row["id"]]
                assert before["session_id"] == row["session_id"]
                if before["status"] == row["status"] == "completed":
                    mismatch = _mismatch(before["tokens"], row["tokens"])
                else:
                    mismatch = {"reference_status": before["status"], "observed_status": row["status"]}
                if mismatch is not None:
                    failures.append({"id": row["id"], "session_id": row["session_id"], **mismatch})
            completed = [row for row in case["requests"] if row["status"] == "completed"]
            tokens = sum(len(row["tokens"]) for row in completed)
            seconds = max(row["terminal_s"] for row in case["requests"])
            summary = case["summary"]
            assert summary["completed"] == len(completed) and summary["completed_output_tokens"] == tokens
            cases.append({
                "workload": case["workload"], "repeat": case["repeat"], "offered": len(expected),
                "completed": len(completed), "exact_runs": len(expected) - len(failures), "failures": failures,
                "output_tokens_per_second": tokens / seconds, "ttft_p99_ms": summary["ttft_ms"]["p99"],
                "tpot_p99_ms": summary["tpot_ms"]["p99"], "scheduled_observed": summary["engine_scheduled_observed"],
            })
        result["arms"][arm] = cases
    return result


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
    result = {
        "tree": tree,
        "live_visual": visual,
        "qa": {name: _qa(folder, name) for name in ("native_v2_cpu", "native_v2_final_cuda")},
    }
    paired = "qwen3vl8b_adaptive_paired_cost"
    if (folder / (paired + ".json.gz")).exists():
        visual[paired] = _live(folder, paired)
        result["paired_round_cost"] = _paired_round_cost(folder)
    native = _native_vllm(folder)
    if native is not None:
        result["native_vllm"] = native
    load = _native_vllm_load(folder)
    if load is not None:
        result["native_vllm_load"] = load
    for name in ("vllm_review_cpu", "vllm_review_cuda"):
        if (folder / (name + ".xml.gz")).is_file():
            result["qa"][name] = _qa(folder, name)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
