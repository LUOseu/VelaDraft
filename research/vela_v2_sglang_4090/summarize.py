"""Reconcile SGLang request traces with the matching native AR run."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


ARMS = ("ar", "projected", "borrowed")
CONTROLS = (
    "sampling", "workload_seed", "timeout_seconds", "repeats", "requests_per_case", "warmup_requests", "workloads",
    "harness_sha256", "shared_load_harness_sha256", "source_sha256", "session_images", "session_prompts_sha256",
    "target_config_sha256", "target_generation_config_sha256", "target_processor_files_sha256",
    "engine_options_sha256", "sglang", "sglang_source_sha256", "torch", "cuda", "device",
)


def read_arm(raw, mode, arm):
    with gzip.open(raw / f"load-{arm}-final-{mode}.json.gz", "rt") as source:
        run = json.load(source)
    if run["status"] != "complete":
        raise ValueError(f"{arm} {mode} trace is {run['status']}")
    expected = {(load["id"], repeat) for load in run["workloads"] for repeat in range(run["repeats"])}
    cases = {(case["workload"]["id"], case["repeat"]): case for case in run["cases"]}
    if len(run["cases"]) != len(cases) or cases.keys() != expected:
        raise ValueError(f"Missing or duplicate cases for {arm} {mode}")
    return run, cases


def settings(config):
    comparable = {key: value for key, value in config.items() if not key.startswith("speculative_")}
    if "cuda_graph_config" in comparable:
        comparable["cuda_graph_config"] = {
            phase: {"backend": "disabled"} if value["backend"] == "disabled" else value
            for phase, value in comparable["cuda_graph_config"].items()
        }
    return comparable


def scheduler(snapshot):
    if snapshot["status"] != "available":
        raise ValueError(f"Native server snapshot unavailable: {snapshot}")
    state, = snapshot["scheduler_states"]
    return {
        "max_total_num_tokens": snapshot["max_total_num_tokens"],
        "memory_usage": state["memory_usage"],
        **({"velaserve": state["velaserve"]} if "velaserve" in state else {}),
    }


def case_row(case, reference, offered):
    reported = case["summary"]
    expected = {row["id"]: row for row in reference["requests"]}
    tokens = 0
    variants = defaultdict(set)
    match, first_differences, incomplete = 0, [], []
    requests = case["requests"]
    seen = {row["id"] for row in requests}
    if len(seen) != len(requests) or len(seen) != offered or seen != expected.keys():
        raise ValueError("Expected identical, uniquely identified offered requests")
    for row in requests:
        ar = expected[row["id"]]
        if row["session_id"] != ar["session_id"]:
            raise ValueError(f"AR prompt order changed at {row['id']}")
        if row["status"] == "completed":
            tokens += len(row["tokens"])
            variants[row["session_id"]].add(tuple(row["tokens"]))
        if row["status"] != "completed" or ar["status"] != "completed":
            incomplete.append({"id": row["id"], "arm": row["status"], "ar": ar["status"]})
            continue
        if row["prompt_token_count"] != ar["prompt_token_count"]:
            raise ValueError(f"Native prompt token count changed at {row['id']}")
        left, right = ar["tokens"], row["tokens"]
        if left == right:
            match += 1
            continue
        offset = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))
        first_differences.append({
            "id": row["id"], "session_id": row["session_id"], "offset": offset,
            "ar_token": left[offset] if offset < len(left) else None,
            "arm_token": right[offset] if offset < len(right) else None,
        })
    if tokens != reported["completed_output_tokens"] or len(seen) != reported["offered"]:
        raise ValueError("Frontend token or request counts do not reconcile")
    before, after = scheduler(case["server_info_before"]), scheduler(case["server_info_after"])
    result = {key: reported[key] for key in (
        "offered", "completed", "rejected", "failed", "timed_out", "completed_output_tokens",
        "output_tokens_per_second", "ttft_ms", "tpot_ms", "e2e_ms", "peak_client_in_flight", "speculative",
    )}
    spec = result["speculative"]
    if spec.get("rounds"):
        result["accepted_drafts_per_round"] = spec["accepted"] / spec["rounds"]
    result.update(token_exact_vs_ar=match, first_differences=first_differences, incomparable=incomplete,
                  same_prompt_distinct_outputs={key: len(values) for key, values in variants.items()},
                  native_after=after)
    if "velaserve" in after:
        result["proposal_calls"] = after["velaserve"]["proposal_calls"] - before["velaserve"]["proposal_calls"]
    return result


def summarize(raw, mode):
    runs, cases = {}, {}
    for arm in ARMS:
        runs[arm], cases[arm] = read_arm(raw, mode, arm)
    ar, projected, borrowed = (runs[arm] for arm in ARMS)
    for candidate in (projected, borrowed):
        if any(candidate[key] != ar[key] for key in CONTROLS):
            raise ValueError("Arms use different data, sampler, engine, harness or workload controls")
        if any(settings(candidate[key]) != settings(ar[key]) for key in ("configuration", "effective_configuration")):
            raise ValueError("Arms use different target runtime settings")
    for key in ("draft_config_sha256", "draft_checkpoint_sha256", "plugin_source_sha256"):
        if not projected[key] or projected[key] != borrowed[key]:
            raise ValueError(f"Projected/borrowed mismatch in {key}")
    offered = ar["requests_per_case"]
    return {
        "mode": mode, "controls": {key: ar[key] for key in CONTROLS},
        "draft_checkpoint_sha256": projected["draft_checkpoint_sha256"],
        "plugin_source_sha256": borrowed["plugin_source_sha256"],
        "effective_engine_configuration": {arm: run["effective_configuration"] for arm, run in runs.items()},
        "cases": [
            {"workload": case["workload"]["id"], "repeat": case["repeat"], "arms": {
                arm: case_row(cases[arm][key], case, offered) for arm in ARMS
            }}
            for key, case in cases["ar"].items()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--mode", default="eager")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw, args.mode), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
