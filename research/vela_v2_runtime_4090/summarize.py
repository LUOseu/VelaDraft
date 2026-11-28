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


def _native_vllm_load(folder, names=None):
    if names is None:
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
    result = {"status": "complete", "device": reference["device"], "arms": {}}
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
            scheduler = case["scheduler"]
            worker = case["worker_after"]
            draft = worker["draft"] or {}
            cases.append({
                "workload": case["workload"], "repeat": case["repeat"], "offered": len(expected),
                "completed": len(completed), "exact_runs": len(expected) - len(failures), "failures": failures,
                "output_tokens_per_second": tokens / seconds, "ttft_p99_ms": summary["ttft_ms"]["p99"],
                "tpot_p99_ms": summary["tpot_ms"]["p99"], "e2e_p99_ms": summary["e2e_ms"]["p99"],
                "scheduled_observed": summary["engine_scheduled_observed"], "completed_output_tokens": tokens,
                "allocated_target_kv_blocks": worker["native_kv_blocks"],
                "peak_private_visual_rows_at_proposal_boundary_to_date":
                    draft.get("peak_private_visual_rows_at_proposal_boundary"),
                "max_reported_running_requests": scheduler["max_reported_running_requests"],
                "max_reported_waiting_requests": scheduler["max_reported_waiting_requests"],
                "max_reported_kv_cache_usage_fraction": scheduler["max_reported_kv_cache_usage_fraction"],
                "preemption_events": scheduler["preemption_events"],
                "speculative": scheduler["speculative"],
            })
        result["arms"][arm] = cases
    return result


def _decision_at(replay, index):
    if index >= len(replay["tokens"]):
        return None
    scores = [row for row in replay["logprobs"][index] if row["logprob"] is not None][:2]
    return {
        "generated_token_id": replay["tokens"][index], "top_two": scores,
        "margin_nats": scores[0]["logprob"] - scores[1]["logprob"] if len(scores) == 2 else None,
    }


def _concurrent_logprob_replay(folder):
    names = {"native_ar": "vllm_delta_trace_ar", "vela_native_projected": "vllm_delta_trace_projected",
             "vela_native_borrowed": "vllm_delta_trace_borrowed"}
    result = _native_vllm_load(folder, names)
    if result is None or result["status"] != "complete":
        return result
    reference = _load(folder, names["native_ar"])
    result["trace"] = reference["logprob_trace"]
    result["runtime_controls"] = _load(folder, "vllm_delta_trace_controls")
    for arm, name in names.items():
        observed = _load(folder, name)
        assert observed["logprob_trace"] == reference["logprob_trace"]
        for base, trial, summary in zip(reference["cases"], observed["cases"], result["arms"][arm], strict=True):
            expected = {row["id"]: row for row in base["requests"]}
            rows = {row["id"]: row for row in trial["requests"]}
            for failure in summary["failures"]:
                key = failure["id"]
                if "index" not in failure or not {"logprobs", "prompt_token_ids"} <= rows[key].keys():
                    continue
                assert expected[key]["prompt_token_ids"] == rows[key]["prompt_token_ids"]
                index = failure["index"]
                for row in (expected[key], rows[key]):
                    assert len(row["logprobs"]) == len(row["tokens"])
                failure["ar_decision"] = _decision_at(expected[key], index)
                failure["observed_decision"] = _decision_at(rows[key], index)
    return result


def _native_logprob_replay(folder, prefix="vllm_replay", names=("ar", "projected", "borrowed", "adapted")):
    available = {arm: _load(folder, f"{prefix}_{arm}") for arm in names
                 if (folder / f"{prefix}_{arm}.json.gz").exists()}
    if not available:
        return None
    if set(available) != set(names):
        return {"status": "incomplete", "available_arms": list(available)}
    reference = available["ar"]
    previous_ar = _load(folder, "vllm_ar4")["measurements"][0]["tokens"]
    previous_borrowed = _load(folder, "vllm_borrowed4")["measurements"][0]["tokens"]
    previous = [(key, error) for key, sequence in previous_ar.items()
                if (error := _mismatch(sequence, previous_borrowed[key])) is not None]
    result = {"status": "complete", "arms": {}, "archived_differences": []}
    if (folder / f"{prefix}_controls.json.gz").exists():
        result["runtime_controls"] = _load(folder, f"{prefix}_controls")
    for arm, item in available.items():
        assert all(item[key] == reference[key] for key in (
            "vllm", "torch", "device", "source_sha256", "target_config_sha256", "session_images", "requests"
        ))
        assert list(item["session_images"]) == list(reference["session_images"])
        assert {k: v for k, v in item["configuration"].items() if k != "speculative_config"} == reference["configuration"]
        traces = item["logprob_replay"]
        assert traces["requested_top_k"] == reference["logprob_replay"]["requested_top_k"]
        timed = []
        for base, trial in zip(reference["measurements"], item["measurements"], strict=True):
            assert set(trial["tokens"]) == set(base["tokens"]) == set(item["session_images"])
            timed.append({
                "token_exact_requests": sum(base["tokens"][k] == v for k, v in trial["tokens"].items()),
                "seconds": trial["seconds"], "speculative": trial["speculative"],
            })
        comparisons = {}
        for mode in ("batched", "single_request"):
            baseline = reference["logprob_replay"][mode]
            assert set(traces[mode]) == set(baseline) == set(item["session_images"])
            differences = []
            for key, trace in traces[mode].items():
                expected = baseline[key]
                assert trace["prompt_token_ids"] == expected["prompt_token_ids"]
                if (error := _mismatch(expected["tokens"], trace["tokens"])) is not None:
                    index = error["index"]
                    differences.append({"id": key, **error, "ar_decision": _decision_at(expected, index),
                                        "observed_decision": _decision_at(trace, index)})
            comparisons[mode] = {"token_exact_requests": len(baseline) - len(differences),
                                 "first_differences": differences}
        result["arms"][arm] = {"timed": timed, "logprob_replay": comparisons, "worker": item["worker"]}
    for key, error in previous:
        index = error["index"]
        readouts = {}
        for arm, item in available.items():
            readouts[arm] = {}
            for mode in ("batched", "single_request"):
                trace = item["logprob_replay"][mode][key]
                readouts[arm][mode] = {"same_generated_prefix": trace["tokens"][:index] == previous_ar[key][:index],
                                       "decision": _decision_at(trace, index)}
        result["archived_differences"].append({"id": key, **error, "replay": readouts})
    return result


def _native_draft_batch(folder, stage, batched_width):
    widths = (1, batched_width)
    prefix = f"vllm_{stage}_batch"
    counter = f"draft_{stage}"
    names = [f"{rep}-{width}" for rep in ("projected", "borrowed") for width in widths]
    available = {arm: _load(folder, f"{prefix}_{arm}") for arm in names
                 if (folder / f"{prefix}_{arm}.json.gz").exists()}
    if not available:
        return None
    if set(available) != set(names) or any(run["status"] != "complete" for run in available.values()):
        return {"status": "incomplete", "arm_status": {arm: run["status"] for arm, run in available.items()}}
    result = {"status": "complete", "arms": {}}
    for rep in ("projected", "borrowed"):
        baseline = available[f"{rep}-1"]
        for width in widths:
            arm = f"{rep}-{width}"
            item = available[arm]
            assert item["arm"] == baseline["arm"] == f"vela_native_{rep}"
            assert all(item[key] == baseline[key] for key in (
                "vllm", "vllm_source_sha256", "torch", "device", "cuda", "source_sha256", "target_config_sha256",
                "draft_checkpoint_sha256", "session_images", "workload_seed", "workloads", "sampling", "scheduler_configuration"
            ))
            assert {k: v for k, v in item["configuration"].items() if k != "speculative_config"} == (
                {k: v for k, v in baseline["configuration"].items() if k != "speculative_config"}
            )
            cases = []
            for control, case in zip(baseline["cases"], item["cases"], strict=True):
                assert case["workload"] == control["workload"] and case["repeat"] == control["repeat"]
                expected = {row["id"]: row for row in control["requests"]}
                same = 0
                for row in case["requests"]:
                    other = expected[row["id"]]
                    assert row["session_id"] == other["session_id"]
                    same += row["status"] == other["status"] == "completed" and row["tokens"] == other["tokens"]
                before = case["worker_before"]["draft"]
                after = case["worker_after"]["draft"]
                assert before[f"{counter}_batch_size"] == after[f"{counter}_batch_size"] == width
                if stage == "forward":
                    assert before["draft_head_batch_size"] == after["draft_head_batch_size"] == 16
                summary = case["summary"]
                cases.append({
                    "workload": case["workload"], "completed": summary["completed"],
                    "token_exact_vs_unbatched": same, "output_tokens_per_second": summary["output_tokens_per_second"],
                    "completed_output_tokens": summary["completed_output_tokens"],
                    "proposal_requests": after["proposal_requests"] - before["proposal_requests"],
                    f"{counter}_calls": after[f"{counter}_calls"] - before[f"{counter}_calls"],
                    f"{counter}_max_rows_per_call_to_date": after[f"{counter}_max_rows_per_call"],
                    "allocated_target_kv_blocks": case["worker_after"]["native_kv_blocks"],
                    "peak_private_visual_rows_to_date": after["peak_private_visual_rows_at_proposal_boundary"],
                    "ttft_p99_ms": summary["ttft_ms"]["p99"], "tpot_p99_ms": summary["tpot_ms"]["p99"],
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
    sweep = _native_vllm_load(folder, {
        "native_ar": "vllm_load_sweep_ar", "vela_native_projected": "vllm_load_sweep_projected",
        "vela_native_borrowed": "vllm_load_sweep_borrowed",
    })
    if sweep is not None:
        result["native_vllm_load_sweep"] = sweep
    replay = _native_logprob_replay(folder)
    if replay is not None:
        result["native_logprob_replay"] = replay
    head_batch = _native_draft_batch(folder, "head", 16)
    if head_batch is not None:
        result["native_draft_head_batch"] = head_batch
    forward_batch = _native_draft_batch(folder, "forward", 8)
    if forward_batch is not None:
        result["native_draft_forward_batch"] = forward_batch
    invariant_replay = _native_logprob_replay(folder, "vllm_invariant_replay", ("ar", "borrowed"))
    if invariant_replay is not None:
        result["native_batch_invariance_replay"] = invariant_replay
    invariant_load = _native_vllm_load(folder, {
        "native_ar": "vllm_invariant_load_ar64", "vela_native_projected": "vllm_invariant_load_projected64",
        "vela_native_borrowed": "vllm_invariant_load_borrowed64",
    })
    if invariant_load is not None:
        invariant_load["runtime_controls"] = _load(folder, "vllm_invariant_load_controls")
        result["native_batch_invariance_load"] = invariant_load
    delta_replay = _concurrent_logprob_replay(folder)
    if delta_replay is not None:
        result["native_concurrent_logprob_replay"] = delta_replay
    invariant_forward = _native_vllm_load(folder, {
        "native_ar": "vllm_invariant_forward_ar64", "vela_native_projected": "vllm_invariant_forward_projected64",
        "vela_native_borrowed": "vllm_invariant_forward_borrowed64",
    })
    if invariant_forward is not None:
        invariant_forward["runtime_controls"] = _load(folder, "vllm_invariant_forward_controls")
        result["native_batch_invariance_forward_load"] = invariant_forward
    for name in ("vllm_review_cpu", "vllm_review_cuda", "vela_continuation_cpu", "vllm_head_batch_cuda",
                 "vllm_forward_batch_cuda"):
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
