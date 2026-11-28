"""Audit mixed video geometry, native overlap and verification widths."""

import gzip
import hashlib
import json
import math
from pathlib import Path
import re


LENGTHS = {"355": 18816, "625": 37632}
ARMS = ("ar", "full", "graph", "ar-repeat")
ALLOCATION = re.compile(r"Decode batch(?: \[[^\]]+\])?, #running-req: 2, #token: (\d+), #?")


def read(raw, name):
    return gzip.decompress((raw / f"{name}.gz").read_bytes())


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def first_difference(reference, actual):
    for index, (a, b) in enumerate(zip(reference, actual), start=1):
        if a != b:
            return index
    return min(len(reference), len(actual)) + 1 if len(reference) != len(actual) else None


def mixed_output_overlap(rows, video_ids):
    timing = {}
    for row in rows:
        first = min(chunk["received_s"] for chunk in row["chunks"] if chunk["token_count"] > 0)
        timing[row["id"]] = (video_ids[row["session_id"]]["video_id"], first, row["terminal_s"])
    return max((max(0.0, min(a[2], b[2]) - max(a[1], b[1]))
                for a in timing.values() for b in timing.values() if a[0] != b[0]), default=0.0)


def summarize(raw):
    report_rows, identity, reference, full = {}, None, {}, {}
    profile = json.loads(read(raw, "profiles.json"))
    policy = json.loads(read(raw, "policy.json"))
    if profile != {"fps": 0.25, "min_frames": 128, "max_frames": 256, "frames_by_video": {"355": 128, "625": 256}}:
        raise ValueError("Unexpected native frame profile.")
    for arm in ARMS:
        borrowed = arm in {"full", "graph"}
        expected_mode = "vela_native_borrowed" if borrowed else "native_ar"
        report = json.loads(read(raw, f"{arm}.json"))
        case, = report["cases"]
        rows = case["requests"]
        questions = report["video_mme_questions"]
        if (int(read(raw, f"{arm}.exit")) or report["status"] != "complete" or report["arm"] != expected_mode
                or report["video_frame_profile"] != profile or report["sampling"]["max_new_tokens"] != 64
                or report["sglang"].split("+")[0] != "0.5.23" or len(rows) != 4
                or case["workload"]["concurrency"] != 2 or case["summary"]["completed"] != len(rows)
                or {entry["video_id"] for entry in questions.values()} != set(LENGTHS)
                or any(q["video_sha256"] in policy["calibration_videos_sha256"].values() for q in questions.values())):
            raise ValueError(f"Input, calibration partition or serving controls changed in {arm}.")
        controls = (
            report["target_config_sha256"], report["target_processor_files_sha256"], report["sampling"],
            report["source_sha256"], report["engine_options_sha256"], report["session_prompts_sha256"],
            report["configuration"]["context_length"], report["configuration"]["max_running_requests"],
            report["sglang_source_sha256"], report["device"]["uuid"],
            [row["session_id"] for row in rows],
        )
        if identity is None:
            identity = controls
        if controls != identity or report["engine_options_sha256"] != sha256(read(raw, "options.json")):
            raise ValueError(f"Matched native serving arms have inconsistent controls in {arm}.")
        lengths, observed_prompts, deltas, full_deltas = set(), {name: [] for name in LENGTHS}, [], []
        correct = 0
        for row in rows:
            session = row["session_id"]
            name = questions[session]["video_id"]
            length = LENGTHS[name]
            geometry = report["expected_native_video_by_session"][session]
            actual = row["native_video"]
            if (not row["video_geometry_matches"] or row["status"] != "completed"
                    or geometry["video_tokens"] != length or actual["video_tokens"] != length
                    or row["native_meta"]["video_tokens"] != length
                    or not 0 < len(row["tokens"]) <= 64):
                raise ValueError(f"Native stream or geometry mismatch in {arm}/{session}.")
            lengths.add(length)
            correct += int(bool(row["answer_choice"]) and row["answer_choice"] == questions[session]["answer"])
            observed_prompts[name].append(row["prompt_token_count"])
            if arm == "ar":
                reference[session] = row["tokens"], actual["native_prompt_ids_sha256"]
            else:
                tokens, prompt = reference[session]
                if actual["native_prompt_ids_sha256"] != prompt:
                    raise ValueError(f"Native tokenized prompt changed in {arm}/{session}.")
                delta = first_difference(tokens, row["tokens"])
                if delta is not None:
                    deltas.append({"session_id": session, "video_tokens": length, "first_different_token": delta})
                if arm == "full":
                    full[session] = row["tokens"]
                elif arm == "graph":
                    other = first_difference(full[session], row["tokens"])
                    if other is not None:
                        full_deltas.append({"session_id": session, "first_different_token": other})
        if lengths != set(LENGTHS.values()):
            raise ValueError(f"Only one native video length ran in {arm}.")
        low = sum(min(rows) for rows in observed_prompts.values()) - 32
        high = sum(max(rows) for rows in observed_prompts.values()) + 176
        pool = [int(value) for value in ALLOCATION.findall(read(raw, f"{arm}.log").decode(errors="replace"))]
        mixed_pool_samples = [value for value in pool if low <= value <= high]
        stats = case["summary"]
        tokens = sum(len(row["tokens"]) for row in rows)
        if (tokens != stats["completed_output_tokens"] or correct != stats["video_mme"]["correct"]
                or not math.isclose(tokens / stats["seconds"], stats["output_tokens_per_second"])):
            raise ValueError(f"Inconsistent native output throughput in {arm}.")
        result = {
            "seconds": stats["seconds"], "generated_tokens": tokens, "tokens_per_s": stats["output_tokens_per_second"],
            "ttft_median_ms": stats["ttft_ms"]["p50"], "e2e_median_ms": stats["e2e_ms"]["p50"],
            "tpot_median_ms": stats["tpot_ms"]["p50"], "tpot_p99_ms": stats["tpot_ms"]["p99"],
            "video_mme_correct": stats["video_mme"]["correct"], "ar_exact_requests": len(rows) - len(deltas),
            "ar_differences": deltas, "max_mixed_output_overlap_s": mixed_output_overlap(rows, questions),
            "mixed_decode_pool_samples": mixed_pool_samples,
            "startup_kv_token_capacity": report["startup_server_info"]["max_total_num_tokens"],
        }
        if borrowed:
            state, = case["server_info_after"]["scheduler_states"]
            native = state["velaserve"]
            spec = stats["speculative"]
            if (spec["status"] != "complete" or not native["borrowed_pages_alias_target_storage"]
                    or native["live_requests"] or native["stock_draft_kv_pool_bytes"]):
                raise ValueError(f"Incomplete native borrowed-cache evidence in {arm}.")
            result["spec"] = spec
            result["max_proposal_batch"] = native["max_proposal_batch"]
            result["peak_borrowed_visual_rows"] = native["peak_proposal_borrowed_visual_tokens"]
            if arm == "graph":
                budget = native["verify_budget"]
                if budget["rectangular_rows"] != 8 * spec["rounds"] or not 0 < budget["target_rows"] <= budget["rectangular_rows"]:
                    raise ValueError("Native graph budget counters do not reconcile with verification rounds.")
                result["verification_budget"] = budget
                result["target_rows_including_padding"] = budget["target_rows"] + budget["compact_target_graph"]["padded_rows"]
                result["full_exact_requests"] = len(rows) - len(full_deltas)
                result["full_differences"] = full_deltas
            else:
                result["target_rows_including_padding"] = 8 * spec["rounds"]
        report_rows[arm] = result
    return {"arms": report_rows, "visual_tokens_by_clip": LENGTHS}


if __name__ == "__main__":
    value = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
