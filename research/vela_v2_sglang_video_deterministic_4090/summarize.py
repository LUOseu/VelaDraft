"""Compare mixed-video outputs within and across native numerical settings."""

import gzip
import hashlib
import json
import math
from pathlib import Path


MODES = {
    "ordinary-ar": ("native_ar", False, None),
    "ordinary-borrowed": ("vela_native_borrowed", False, 8),
    "det-ar": ("native_ar", True, None),
    "det-borrowed": ("vela_native_borrowed", True, 8),
    "narrow-borrowed": ("vela_native_borrowed", False, 2),
    "det-narrow-borrowed": ("vela_native_borrowed", True, 2),
}
LENGTHS = {"355": 18816, "625": 37632}


def read(raw, name):
    return gzip.decompress((raw / f"{name}.gz").read_bytes())


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def compare(reference, actual):
    mismatches = []
    for session, row in reference.items():
        after = actual[session]
        for pos, (a, b) in enumerate(zip(row["tokens"], after["tokens"]), start=1):
            if a != b:
                mismatches.append({"session": session, "first_different_token": pos, "reference_id": a, "actual_id": b})
                break
    return {"exact_requests": len(reference) - len(mismatches), "first_differences": mismatches}


def summarize(raw):
    outputs, prompts, controls, result = {}, None, None, {}
    for name, (arm, deterministic, width) in MODES.items():
        report = json.loads(read(raw, f"{name}.json"))
        case, = report["cases"]
        rows = case["requests"]
        config = report["configuration"]
        effective = report["effective_configuration"]
        questions = report["video_mme_questions"]
        options = "deterministic.json" if deterministic else "options.json"
        if (int(read(raw, f"{name}.exit")) or report["status"] != "complete"
                or report["arm"] != arm or report["engine_options_sha256"] != sha256(read(raw, options))
                or config.get("enable_deterministic_inference", False) != deterministic
                or effective.get("enable_deterministic_inference", False) != deterministic
                or config.get("speculative_dflash_block_size") != width
                or (width is not None and effective.get("speculative_num_draft_tokens") != width)
                or report["sampling"]["max_new_tokens"] != 64 or report["sampling"]["temperature"] != 0
                or case["workload"]["concurrency"] != 2 or case["summary"]["completed"] != 4 or len(rows) != 4):
            raise ValueError(f"Unexpected native execution configuration or completion in {name}.")
        current = (
            report["target_config_sha256"], report["target_processor_files_sha256"],
            report["session_prompts_sha256"], report["sampling"], report["source_sha256"],
            report["video_frame_profile"], report["sglang_source_sha256"], report["device"]["uuid"],
            [row["session_id"] for row in rows],
        )
        if controls is None:
            controls = current
        if controls != current:
            raise ValueError(f"Input, hardware or native target changed in {name}.")
        observed = {}
        for row in rows:
            session = row["session_id"]
            video = questions[session]["video_id"]
            actual = row["native_video"]
            if (not row["video_geometry_matches"] or row["status"] != "completed" or len(row["tokens"]) != 64
                    or actual["video_tokens"] != LENGTHS[video]):
                raise ValueError(f"Unverified native geometry or output in {name}/{session}.")
            observed[session] = actual["native_prompt_ids_sha256"]
        if prompts is None:
            prompts = observed
        if prompts != observed:
            raise ValueError(f"Tokenized prompt changed in {name}.")
        stats = case["summary"]
        if stats["completed_output_tokens"] != 256 or not math.isclose(256 / stats["seconds"],
                                                                       stats["output_tokens_per_second"]):
            raise ValueError(f"Unreconciled native throughput in {name}.")
        outputs[name] = {row["session_id"]: row for row in rows}
        item = {"deterministic": deterministic, "verifier_width": width, "seconds": stats["seconds"],
                "tokens_per_s": stats["output_tokens_per_second"], "tpot_p50_ms": stats["tpot_ms"]["p50"],
                "answer_correct": stats["video_mme"]["correct"]}
        if width is not None:
            native, = case["server_info_after"]["scheduler_states"]
            engine = native["velaserve"]
            spec = stats["speculative"]
            if (spec["status"] != "complete" or not engine["borrowed_pages_alias_target_storage"]
                    or engine["live_requests"] or engine["stock_draft_kv_pool_bytes"]):
                raise ValueError(f"Missing native borrowed or speculative counters in {name}.")
            item["verifier_rows"] = width * spec["rounds"]
            item["speculative"] = spec
        result[name] = item
    failure = read(raw, "profile-mismatch.log").decode(errors="replace")
    if (not int(read(raw, "profile-mismatch.exit"))
            or "Native verification policy configuration differs at: enable_deterministic_inference" not in failure):
        raise ValueError("The old profile did not fail determinism validation during native startup.")
    return {
        "arms": result, "legacy_profile_rejected_in_deterministic_service": True,
        "pairs": {
            "ordinary_borrowed_vs_ar": compare(outputs["ordinary-ar"], outputs["ordinary-borrowed"]),
            "det_ar_vs_ordinary_ar": compare(outputs["ordinary-ar"], outputs["det-ar"]),
            "det_borrowed_vs_det_ar": compare(outputs["det-ar"], outputs["det-borrowed"]),
            "det_borrowed_vs_ordinary_ar": compare(outputs["ordinary-ar"], outputs["det-borrowed"]),
            "narrow_borrowed_vs_ordinary_ar": compare(outputs["ordinary-ar"], outputs["narrow-borrowed"]),
            "narrow_borrowed_vs_det_ar": compare(outputs["det-ar"], outputs["narrow-borrowed"]),
            "det_narrow_borrowed_vs_det_ar": compare(outputs["det-ar"], outputs["det-narrow-borrowed"]),
            "det_narrow_borrowed_vs_ordinary_ar": compare(outputs["ordinary-ar"], outputs["det-narrow-borrowed"]),
            "det_narrow_borrowed_vs_det_wide": compare(outputs["det-borrowed"], outputs["det-narrow-borrowed"]),
        },
    }


if __name__ == "__main__":
    result = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
