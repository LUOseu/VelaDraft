"""Audit public SGLang replay coverage against the archived deterministic controls."""

import gzip
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PROTOTYPE = ROOT.parent / "vela_v2_sglang_batched_decode_replay_4090" / "raw"
WIDTHS = (2, 8)
CONTROLS = (
    "target_config_sha256", "target_generation_config_sha256", "target_processor_files_sha256",
    "source_sha256", "sampling", "session_prompts_sha256", "video_frame_profile",
    "video_mme_questions", "prompt_protocol", "sglang_source_sha256", "engine_options_sha256",
    "device", "torch", "cuda",
)


def read_json(raw, name):
    with gzip.open(raw / f"{name}.json.gz", "rt") as stream:
        return json.load(stream)


def requests(report):
    case, = report["cases"]
    rows = case["requests"]
    summary = case["summary"]
    if (report["status"] != "complete" or len(rows) != 4 or summary["completed"] != 4
            or summary["completed_output_tokens"] != 256 or case["workload"]["concurrency"] != 2
            or not math.isclose(256 / summary["seconds"], summary["output_tokens_per_second"])
            or any(row["status"] != "completed" or len(row["tokens"]) != 64
                   or not row["video_geometry_matches"] for row in rows)):
        raise ValueError("Expected four complete 64-token native video requests at concurrency two.")
    return {row["session_id"]: row for row in rows}


def count_matches(reference, actual):
    if reference.keys() != actual.keys():
        raise ValueError("Native request identities changed.")
    exact_requests = identical_positions = 0
    for name, row in actual.items():
        expected = reference[name]
        if row["native_video"]["native_prompt_ids_sha256"] != expected["native_video"]["native_prompt_ids_sha256"]:
            raise ValueError(f"Native tokenized prompt changed for {name}.")
        exact_requests += row["tokens"] == expected["tokens"]
        identical_positions += sum(a == b for a, b in zip(row["tokens"], expected["tokens"]))
    return {"exact_requests": exact_requests, "identical_positions": identical_positions}


def summarize(raw):
    ar = read_json(PROTOTYPE, "reference-ar")
    ar_rows = requests(ar)
    runs = {}
    for width in WIDTHS:
        name = f"replay-{width}"
        current = read_json(raw, name)
        prototype = read_json(PROTOTYPE, name)
        ordinary = read_json(PROTOTYPE, f"reference-{width}")
        actual_rows = requests(current)
        if any(current[key] != ar[key] for key in CONTROLS):
            raise ValueError(f"Native controls changed for width {width}.")
        if any(current[key] != prototype[key] for key in ("draft_config_sha256", "draft_checkpoint_sha256")):
            raise ValueError("Draft config or weights changed.")
        config = current["configuration"]
        effective = current["effective_configuration"]
        case, = current["cases"]
        state, = case["server_info_after"]["scheduler_states"]
        vela = state["velaserve"]
        summary = case["summary"]
        spec = summary["speculative"]
        replay = vela["verify_decode_replay"]
        batches = replay["batches_by_request_count"]
        with gzip.open(raw / f"{name}.exit.gz", "rt") as outcome:
            exit_code = int(outcome.read())
        if (exit_code or current["environment"]["VELA_SGLANG_VERIFY_DECODE_REPLAY"] != "1"
                or config.get("speculative_dflash_block_size") != width
                or effective.get("speculative_num_draft_tokens") != width
                or not effective.get("enable_deterministic_inference") or effective.get("attention_backend") != "triton"
                or spec["status"] != "complete" or vela["verify_budget"] is not None
                or not vela["borrowed_pages_alias_target_storage"] or vela["stock_draft_kv_pool_bytes"]
                or vela["live_requests"] or set(batches) != {"1", "2"}
                or sum(batches.values()) != replay["batches"]
                or sum(int(size) * count * width for size, count in batches.items()) != replay["rows"]
                or spec["rounds"] * width != replay["rows"]):
            raise ValueError(f"Public replay mode or verifier row coverage changed for width {width}.")
        speed = summary["output_tokens_per_second"]
        runs[str(width)] = {
            "vs_deterministic_ar": count_matches(ar_rows, actual_rows),
            "vs_prototype": count_matches(requests(prototype), actual_rows),
            "output_tokens_per_second": speed,
            "original_verifier_tokens_per_second": ordinary["cases"][0]["summary"]["output_tokens_per_second"],
            "tpot_p50_ms": summary["tpot_ms"]["p50"],
            "replay": replay,
            "runtime_source_sha256": current["borrowed_runtime_sources_sha256"],
        }
    return {"ar_tokens_per_second": ar["cases"][0]["summary"]["output_tokens_per_second"], "arms": runs}


if __name__ == "__main__":
    print(json.dumps(summarize(ROOT / "raw"), indent=2, sort_keys=True, allow_nan=False))
