"""Audit full native decode replay coverage, AR equality, and timing."""

import gzip
import hashlib
import json
import math
from pathlib import Path


MODES = {"reference-ar": None, "reference-2": 2, "reference-8": 8, "replay-2": 2, "replay-8": 8}
VISUAL = {"355": 18816, "625": 37632}


def read(raw, name):
    return gzip.decompress((raw / f"{name}.gz").read_bytes())


def compare(left, right):
    failures = []
    for session, reference in left.items():
        actual = right[session]
        for i, (a, b) in enumerate(zip(reference["tokens"], actual["tokens"]), 1):
            if a != b:
                failures.append({"session": session, "position": i, "reference_id": a, "actual_id": b})
                break
    return {"exact_requests": len(left) - len(failures), "first_differences": failures}


def summarize(raw):
    options = hashlib.sha256(read(raw, "deterministic.json")).hexdigest()
    outputs, controls, prompts, values = {}, None, None, {}
    for name, width in MODES.items():
        report = json.loads(read(raw, f"{name}.json"))
        case, = report["cases"]
        config = report["configuration"]
        effective = report["effective_configuration"]
        rows = case["requests"]
        is_replay = name.startswith("replay-")
        if (int(read(raw, f"{name}.exit")) or report["status"] != "complete"
                or report["engine_options_sha256"] != options
                or config.get("enable_deterministic_inference") is not True
                or effective.get("enable_deterministic_inference") is not True
                or config.get("speculative_dflash_block_size") != width
                or (width is not None and effective.get("speculative_num_draft_tokens") != width)
                or case["workload"]["concurrency"] != 2 or report["sampling"]["max_new_tokens"] != 64
                or case["summary"]["completed"] != 4 or len(rows) != 4):
            raise ValueError(f"Native runtime, width or completion changed for {name}.")
        signature = tuple(report[key] for key in (
            "target_config_sha256", "target_processor_files_sha256", "session_prompts_sha256",
            "source_sha256", "sglang_source_sha256", "device", "sampling", "video_frame_profile",
        ))
        if controls is None:
            controls = signature
        if controls != signature:
            raise ValueError(f"Matched target or workload controls changed for {name}.")
        clips = report["video_mme_questions"]
        actual = {}
        for row in rows:
            session = row["session_id"]
            native = row["native_video"]
            if (row["status"] != "completed" or not row["video_geometry_matches"] or len(row["tokens"]) != 64
                    or native["video_tokens"] != VISUAL[clips[session]["video_id"]]):
                raise ValueError(f"Unverified native prompt or output in {name}/{session}.")
            actual[session] = native["native_prompt_ids_sha256"]
        if prompts is None:
            prompts = actual
        if prompts != actual:
            raise ValueError(f"Native tokenized prompts changed in {name}.")
        outputs[name] = {row["session_id"]: row for row in rows}
        stats = case["summary"]
        if (stats["completed_output_tokens"] != 256
                or not math.isclose(256 / stats["seconds"], stats["output_tokens_per_second"])):
            raise ValueError(f"Elapsed or useful work is inconsistent for {name}.")
        item = {"tokens_per_second": stats["output_tokens_per_second"], "seconds": stats["seconds"],
                "tpot_p50_ms": stats["tpot_ms"]["p50"], "video_mme_correct": stats["video_mme"]["correct"]}
        if width is not None:
            state, = case["server_info_after"]["scheduler_states"]
            vela = state["velaserve"]
            spec = stats["speculative"]
            if (spec["status"] != "complete" or not vela["borrowed_pages_alias_target_storage"]
                    or vela["live_requests"] or vela["stock_draft_kv_pool_bytes"]):
                raise ValueError(f"Native borrowed evidence is incomplete in {name}.")
            item.update(verify_rounds=spec["rounds"], target_rows=width * spec["rounds"])
        if is_replay:
            marker = "VELA_BATCHED_DECODE_REPLAY "
            log = read(raw, f"{name}.log").decode(errors="replace")
            batches = [json.loads(line.split(marker, 1)[1]) for line in log.splitlines() if marker in line]
            if (sum(b["rows"] for b in batches) != item["target_rows"]
                    or any(b["width"] != width or b["rows"] != width * b["requests"] for b in batches)
                    or {b["requests"] for b in batches} != {1, 2}):
                raise ValueError(f"Native row replay did not cover the full measured workload for {name}.")
            item.update(replayed_batches=len(batches), replayed_rows=sum(b["rows"] for b in batches))
        values[name] = item
    ar = outputs["reference-ar"]
    return {
        "arms": values,
        "vs_deterministic_ar": {name: compare(ar, rows) for name, rows in outputs.items() if rows is not ar},
        "replay_width_equality": compare(outputs["replay-2"], outputs["replay-8"]),
    }


if __name__ == "__main__":
    value = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
