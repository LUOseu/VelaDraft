"""Reconcile matched native SGLang video request traces."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vlm_dflash.eval.video_mme import extract_choice


ARMS = ("ar", "projected", "borrowed")
ARM_LABELS = {"ar": "native_ar", "projected": "vela_native_projected", "borrowed": "vela_native_borrowed"}
PROFILES = ("long-128", "long-256", "panel-64")
MATCHED_CONTROLS = (
    "source_sha256", "target_config_sha256", "target_generation_config_sha256", "target_processor_files_sha256",
    "sampling", "requests_per_case", "warmup_requests", "workloads", "workload_seed", "video_decoder",
    "video_mme_questions", "expected_native_video", "session_prompts_sha256", "engine_options_sha256",
    "repeats", "timeout_seconds", "sglang", "sglang_source_sha256", "torch", "cuda", "device",
    "harness_sha256", "shared_load_harness_sha256",
)
ENGINE_CONTROLS = (
    "context_length", "max_running_requests", "mem_fraction_static", "attention_backend", "page_size",
    "sampling_backend", "chunked_prefill_size", "max_prefill_tokens", "disable_radix_cache",
    "disable_overlap_schedule", "mm_process_config", "allow_auto_truncate", "limit_mm_data_per_request",
    "disable_decode_cuda_graph", "disable_prefill_cuda_graph",
)
CASE_METRICS = (
    "completed", "rejected", "failed", "timed_out", "ttft_ms", "e2e_ms", "tpot_ms",
    "completed_requests_per_second", "output_tokens_per_second", "speculative",
)


def load(raw, name):
    with gzip.open(raw / f"{name}.json.gz", "rt") as source:
        return json.load(source)


def read_cases(report):
    cases = {(case["workload"]["id"], case["repeat"]): case for case in report["cases"]}
    if len(cases) != len(report["cases"]):
        raise ValueError("Duplicate native workload case.")
    if report["status"] == "complete":
        expected = {(load["id"], repeat) for load in report["workloads"] for repeat in range(report["repeats"])}
        if cases.keys() != expected:
            raise ValueError("Complete benchmark is missing one or more workload cases.")
    return cases


def kv_observations(snapshot):
    native_states = snapshot.get("scheduler_states") or []
    worker = native_states[0].get("velaserve") if native_states else None
    borrowing = bool(worker and worker["proposal_calls"] > 0 and worker["peak_proposal_borrowed_visual_tokens"] > 0
                     and worker["borrowed_pages_alias_target_storage"] is True)
    return {"native_target_kv_capacity_tokens": snapshot.get("max_total_num_tokens"),
            "worker": worker, "observed_native_borrow": borrowing}


def outcome(case, report):
    summary = case["summary"]
    rows = case["requests"]
    if len(rows) != report["requests_per_case"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected unique IDs and one terminal row for every offered request.")
    counts = {"offered": len(rows), "official_answered": 0, "correct": 0, "matching_native_video_geometry": 0}
    expected_geometry = report["expected_native_video"]
    groups = expected_geometry["video_grid_thw"][0][0]
    group_width = expected_geometry["video_tokens"] // groups
    for r in rows:
        answer = report["video_mme_questions"][r["session_id"]]["answer"]
        choice = extract_choice(r["answer_text"]) if r["status"] == "completed" else ""
        correct = bool(choice) and choice == answer
        native = r.get("native_video")
        geometry = bool(native) and all(native.get(k) == v for k, v in expected_geometry.items()) \
            and native.get("prompt_tokens") == r["prompt_token_count"]
        if (r["official_answer"], r["answer_choice"], r["answer_correct"], r["video_geometry_matches"]) != (
            answer, choice, correct, geometry,
        ):
            raise ValueError("Video-MME grading or geometry markers do not reconcile with the raw row.")
        if geometry and (r["native_meta"].get("video_tokens") != expected_geometry["video_tokens"]
                         or len(native["spans"]) != groups
                         or any(end + 1 - start != group_width for start, end in native["spans"])):
            raise ValueError("Native scheduler video counts or temporal groups disagree with tokenization.")
        counts["official_answered"] += bool(choice)
        counts["correct"] += correct
        counts["matching_native_video_geometry"] += geometry
    counts["unique_questions"] = len({r["session_id"] for r in rows})
    counts["offered_accuracy"] = counts["correct"] / counts["offered"]
    counts["official_answered_only_accuracy"] = (
        counts["correct"] / counts["official_answered"] if counts["official_answered"] else 0.0
    )
    if counts != summary["video_mme"]:
        raise ValueError("Raw request grading does not match the declared summary.")
    decode = [r["native_video"]["tokenization_seconds"] for r in rows if r["video_geometry_matches"]]
    return {
        **{key: summary[key] for key in CASE_METRICS},
        "video_mme": counts, "median_tokenization_ms": median(decode) * 1000 if decode else None,
        **kv_observations(case.get("server_info_after") or {}),
    }


def compare(case, reference):
    expected = {row["id"]: row for row in reference["requests"]}
    if {row["id"] for row in case["requests"]} != expected.keys():
        raise ValueError("Offered request IDs differ from the AR control.")
    paired_inputs = token_matches = eligible_answers = answer_matches = 0
    differences = []
    for row in case["requests"]:
        ar = expected[row["id"]]
        if ar["session_id"] != row["session_id"]:
            raise ValueError("A request ID was assigned a different question in a paired trial.")
        if (ar["status"] != "completed" or row["status"] != "completed"
                or not ar["video_geometry_matches"] or not row["video_geometry_matches"]):
            continue
        if ar["native_video"]["native_prompt_ids_sha256"] != row["native_video"]["native_prompt_ids_sha256"]:
            differences.append({"id": row["id"], "kind": "native_input_ids"})
            continue
        paired_inputs += 1
        token_matches += ar["tokens"] == row["tokens"]
        if ar["answer_choice"] and row["answer_choice"]:
            eligible_answers += 1
            answer_matches += ar["answer_choice"] == row["answer_choice"]
        if ar["tokens"] != row["tokens"]:
            differences.append({"id": row["id"], "kind": "output_ids", "ar": ar["tokens"], "arm": row["tokens"]})
    return {"paired_native_inputs": paired_inputs, "token_matches_to_ar": token_matches,
            "paired_parsed_answers": eligible_answers, "answer_matches_to_ar": answer_matches,
            "differences": differences}


def summarize_profile(raw, profile):
    arms = {arm: load(raw, f"{profile}-{arm}") for arm in ARMS}
    ar = arms["ar"]
    cases = {}
    runs = {}
    for role, report in arms.items():
        if report["format"] != "veladraft-native-video-sglang-load-v1":
            raise ValueError("Expected native video report.")
        if report["arm"] != ARM_LABELS[role]:
            raise ValueError(f"Mislabeled native arm at {profile}/{role}.")
        for key in MATCHED_CONTROLS:
            if ar[key] != report[key]:
                raise ValueError(f"Native {profile} controls differ for {role} at {key}.")
        for key in ENGINE_CONTROLS:
            if report["configuration"].get(key) != ar["configuration"].get(key):
                raise ValueError(f"Engine configuration differs for {role} at {key}.")
        cases[role] = read_cases(report)
        runs[role] = {"status": report["status"], "error": report.get("error")}
    projected, borrowed = (arms[role] for role in ("projected", "borrowed"))
    for key in ("draft_checkpoint_sha256", "draft_config_sha256"):
        if projected[key] != borrowed[key]:
            raise ValueError(f"Projected and borrowed decoders must match expected draft metadata at {key}.")
    if projected["configuration"]["speculative_dflash_block_size"] != borrowed["configuration"]["speculative_dflash_block_size"]:
        raise ValueError("Projected and borrowed decoders must use the same speculative block size.")
    windows = []
    for key in sorted(set.union(*(set(c) for c in cases.values()))):
        reference = cases["ar"].get(key)
        window = {"workload": key[0], "repeat": key[1], "arms": {}}
        for role, rows in cases.items():
            if key not in rows:
                continue
            result = outcome(rows[key], arms[role])
            if reference is not None:
                result["paired_to_ar"] = compare(rows[key], reference)
            window["arms"][role] = result
        windows.append(window)
    return {"runs": runs, "expected_video_geometry": ar["expected_native_video"],
            "annotations_sha256": ar["source_sha256"], "questions": ar["video_mme_questions"], "windows": windows}


def audit_replay(raw, frames):
    saved = load(raw, f"long-{frames}-ar")
    replay = load(raw, f"geometry-replay-{frames}")
    for key in ("source_sha256", "target_config_sha256", "expected_native_video", "video_decoder",
                "video_mme_questions", "session_prompts_sha256"):
        if saved[key] != replay[key]:
            raise ValueError(f"The strict input replay changed {key}.")
    if replay["status"] != "complete" or replay["arm"] != ARM_LABELS["ar"]:
        raise ValueError("Expected a complete native AR input-audit replay.")
    case = read_cases(replay)[("concurrency-1", 0)]
    outcome(case, replay)
    checked, = case["requests"]
    original = next(r for r in read_cases(saved)[("concurrency-1", 0)]["requests"]
                    if r["session_id"] == checked["session_id"])
    if (checked["status"] != "completed" or not checked["video_geometry_matches"]
            or checked["answer_text_source"] != "native_stream"
            or checked["native_video"]["native_prompt_ids_sha256"] != original["native_video"]["native_prompt_ids_sha256"]
            or checked["native_video"]["spans"] != original["native_video"]["spans"]):
        raise ValueError("Replay did not verify the original native video input and stream.")
    return {"question_id": checked["session_id"], "video_tokens": checked["native_video"]["video_tokens"],
            "video_token_id": checked["native_video"]["video_token_id"],
            "matched_archived_native_input": True, "answer_text_source": checked["answer_text_source"],
            "answer_matches_archived_ar": checked["answer_choice"] == original["answer_choice"]}


def summarize_description(raw, long_profile):
    reports = {arm: load(raw, f"description-{arm}") for arm in ARMS}
    ar = reports["ar"]
    projected, borrowed = reports["projected"], reports["borrowed"]
    if (not projected["draft_checkpoint_sha256"]
            or projected["draft_checkpoint_sha256"] != borrowed["draft_checkpoint_sha256"]
            or projected["configuration"] != borrowed["configuration"]):
        raise ValueError("Description speculative arms must share the draft and engine settings.")
    geometry = ar["expected_native_video"]
    official_video_hash, = {question["video_sha256"] for question in long_profile["questions"].values()}
    if geometry != long_profile["expected_video_geometry"] or ar["video_sha256"] != official_video_hash:
        raise ValueError("The description must use the same raw long video and input geometry.")
    groups = geometry["video_grid_thw"][0][0]
    group_width = geometry["video_tokens"] // groups
    ar_rows = {row["id"]: row for row in ar["case"]["requests"]}
    runs = {}
    for role, report in reports.items():
        if (report["format"], report["arm"], report["status"]) != (
            "veladraft-native-video-description-v1", ARM_LABELS[role], "complete",
        ):
            raise ValueError(f"Expected a complete native description arm for {role}.")
        for key in ("torch", "target_config_sha256", "video_sha256", "prompt_sha256",
                    "video_decoder", "sampling", "expected_native_video"):
            if report[key] != ar[key]:
                raise ValueError(f"Description controls differ for {role} at {key}.")
        config = {name: value for name, value in report["configuration"].items()
                  if not name.startswith("speculative_")}
        if config != ar["configuration"]:
            raise ValueError(f"Description target engine configuration changed for {role}.")
        case = report["case"]
        rows = case["requests"]
        summary = case["summary"]
        if (len(rows) != 2 or {row["id"] for row in rows} != ar_rows.keys()
                or summary["offered"] != len(rows) or summary["completed"] != len(rows)
                or summary["peak_client_in_flight"] != len(rows)):
            raise ValueError(f"Expected two matched concurrent requests for {role}.")
        for row in rows:
            reference = ar_rows[row["id"]]
            native = row["native_video"]
            if (row["status"] != "completed" or row["session_id"] != reference["session_id"]
                    or not row["video_geometry_matches"] or not row["visible_text"]
                    or any(native[k] != value for k, value in geometry.items())
                    or native["prompt_tokens"] != row["prompt_token_count"]
                    or native["native_prompt_ids_sha256"] != reference["native_video"]["native_prompt_ids_sha256"]
                    or row["native_meta"]["video_tokens"] != geometry["video_tokens"]
                    or len(native["spans"]) != groups
                    or any(end + 1 - start != group_width for start, end in native["spans"])):
                raise ValueError(f"Invalid description input, geometry or terminal result for {role}.")
        output_lengths = [len(row["tokens"]) for row in rows]
        if sum(output_lengths) != summary["completed_output_tokens"]:
            raise ValueError(f"Description output token count does not reconcile for {role}.")
        runs[role] = {
            **{key: summary[key] for key in CASE_METRICS},
            "output_tokens_per_request": output_lengths,
            "paired_native_inputs": len(rows),
            "token_matches_to_ar": sum(row["tokens"] == ar_rows[row["id"]]["tokens"] for row in rows),
            "visible_text_matches_to_ar": sum(
                row["visible_text"] == ar_rows[row["id"]]["visible_text"] for row in rows
            ),
            **kv_observations(report["server_info_after"]),
        }
    return {"video_geometry": geometry, "video_sha256": ar["video_sha256"], "sampling": ar["sampling"], "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profiles = {profile: summarize_profile(args.raw, profile) for profile in PROFILES}
    result = {
        "profiles": profiles,
        "strict_ar_input_replays": {str(frames): audit_replay(args.raw, frames) for frames in (128, 256)},
        "description": summarize_description(args.raw, profiles["long-256"]),
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
