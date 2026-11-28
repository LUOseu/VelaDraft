"""Separate native target parity from visual routing and the logits fast path."""

import gzip
import hashlib
import json
import math
from pathlib import Path


ARMS = {
    "ar-reference": ("native_ar", None),
    "borrowed-routed": ("vela_native_borrowed", "attention:32:33"),
    "projected": ("vela_native_projected", None),
    "borrowed-unrouted": ("vela_native_borrowed", None),
    "ar-logprobs": ("native_ar", None),
    "projected-logprobs": ("vela_native_projected", None),
    "borrowed-logprobs": ("vela_native_borrowed", "attention:32:33"),
}
POSITIONS = {"355": 18816, "625": 37632}


def read(raw, name):
    return gzip.decompress((raw / f"{name}.gz").read_bytes())


def first_difference(a, b):
    for position, (left, right) in enumerate(zip(a, b), start=1):
        if left != right:
            return position
    return min(len(a), len(b)) + 1 if len(a) != len(b) else None


def positions(row):
    result = {}
    for chunk in row["chunks"]:
        observed = chunk.get("diagnostic_top_logprobs")
        if observed is None or not observed["values"]:
            continue
        end = observed["output_token_count"]
        values = observed["values"]
        start = end - len(values) + 1
        if not 0 < start <= end <= len(row["tokens"]):
            raise ValueError(f"Cannot align native logprobs to committed output in {row['session_id']}.")
        for index, candidates in enumerate(values, start=start):
            if not candidates:
                continue
            top = sorted(((token_id, value) for value, token_id, _ in candidates), key=lambda x: x[1], reverse=True)
            if len(top) != 2 or not all(type(token_id) is int and math.isfinite(value) for token_id, value in top):
                raise ValueError(f"Missing top-two native logprobs in {row['session_id']} at {index}.")
            if index in result and result[index] != top:
                raise ValueError(f"Duplicate native logprob positions disagree in {row['session_id']}.")
            result[index] = top
    return result


def decision(row, top, index):
    candidates = top.get(index)
    return {"committed_id": row["tokens"][index - 1], "top": candidates,
            "gap": candidates[0][1] - candidates[1][1] if candidates is not None else None}


def paired(left, right, logs=None):
    failures = []
    for session, ref in left.items():
        actual = right[session]
        at = first_difference(ref["tokens"], actual["tokens"])
        if at is None:
            continue
        delta = {"session": session, "output_position": at, "visual_tokens": actual["native_video"]["video_tokens"],
                 "reference_token_id": ref["tokens"][at - 1], "actual_token_id": actual["tokens"][at - 1]}
        if logs is not None:
            a, b = logs
            delta["reference_decision"] = decision(ref, a[session], at)
            delta["actual_decision"] = decision(actual, b[session], at)
            reference_top = delta["reference_decision"]["top"]
            actual_top = delta["actual_decision"]["top"]
            delta["same_top_two_ids"] = (reference_top is not None and actual_top is not None
                                         and {pair[0] for pair in reference_top} == {pair[0] for pair in actual_top})
        failures.append(delta)
    return {"exact_requests": len(left) - len(failures), "first_differences": failures}


def summarize(raw):
    arms, frames, identity, traces = {}, {}, None, {}
    reference_arm = "ar-reference"
    for name, (arm, route) in ARMS.items():
        report = json.loads(read(raw, f"{name}.json"))
        case, = report["cases"]
        rows = case["requests"]
        options = report["environment"]
        instrumented = name.endswith("-logprobs")
        if (int(read(raw, f"{name}.exit")) or report["status"] != "complete" or report["arm"] != arm
                or len(rows) != 4 or case["summary"]["completed"] != 4 or case["workload"]["concurrency"] != 2
                or report["sampling"]["max_new_tokens"] != 64 or report["sampling"]["temperature"] != 0.0
                or report["diagnostic_top_logprobs" if instrumented else "requests_per_case"] != (2 if instrumented else 4)
                or options["VELA_SGLANG_VISUAL_ROUTE"] != route
                or (arm == "vela_native_projected" and options["VELA_SGLANG_CAPTURE_ONLY"] != "1")
                or report["engine_options_sha256"] != hashlib.sha256(read(raw, "options.json")).hexdigest()):
            raise ValueError(f"Invalid initial controls or native serving result in {name}.")
        controls = tuple(report[key] for key in (
            "source_sha256", "video_frame_profile", "session_prompts_sha256",
            "target_config_sha256", "target_processor_files_sha256", "sampling", "sglang_source_sha256"
        ))
        if identity is None:
            identity = controls
        if controls != identity:
            raise ValueError(f"Changed native controls in {name}.")
        questions = report["video_mme_questions"]
        prompt_ids = {}
        frame_rows = {}
        for row in rows:
            session = row["session_id"]
            video = questions[session]["video_id"]
            actual = row["native_video"]
            if (not row["video_geometry_matches"] or row["status"] != "completed" or len(row["tokens"]) != 64
                    or actual["video_tokens"] != POSITIONS[video]):
                raise ValueError(f"Unverified native geometry or stream in {name}/{session}.")
            prompt_ids[session] = actual["native_prompt_ids_sha256"]
            frame_rows[session] = row
        if name == reference_arm:
            frames = prompt_ids
        if prompt_ids != frames:
            raise ValueError(f"Native tokenized prompts changed in {name}.")
        arms[name] = frame_rows
        if instrumented:
            traces[name] = {session: positions(row) for session, row in frame_rows.items()}
    failed = read(raw, "stock-projected.log").decode(errors="replace")
    if not int(read(raw, "stock-projected.exit")) or "has no attribute 'set_dflash_layers_to_capture'" not in failed:
        raise ValueError("The unadapted stock initialization failure was not preserved.")
    normal = {
        arm: paired(arms[reference_arm], arms[arm])
        for arm in ("borrowed-routed", "projected", "borrowed-unrouted")
    }
    instrumented = {
        arm: paired(arms["ar-logprobs"], arms[arm], (traces["ar-logprobs"], traces[arm]))
        for arm in ("projected-logprobs", "borrowed-logprobs")
    }
    instrumentation_deltas = {
        instrumented_arm: paired(arms[plain], arms[instrumented_arm])
        for plain, instrumented_arm in ((reference_arm, "ar-logprobs"), ("projected", "projected-logprobs"),
                                        ("borrowed-routed", "borrowed-logprobs"))
    }
    all_first_differences = [row for result in normal.values() for row in result["first_differences"]]
    original_ar_decisions = {
        f"{row['session']}:{row['output_position']}": decision(arms["ar-logprobs"][row["session"]],
                                                                    traces["ar-logprobs"][row["session"]],
                                                                    row["output_position"])
        for row in all_first_differences
    }
    return {"normal": normal, "with_logprobs": instrumented, "instrumentation_deltas": instrumentation_deltas,
            "original_ar_decisions": original_ar_decisions,
            "logprob_output_positions": {arm: {name: len(values) for name, values in trace.items()}
                                         for arm, trace in traces.items()}}


if __name__ == "__main__":
    data = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
