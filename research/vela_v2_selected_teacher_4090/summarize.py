"""Validate packed-teacher parity and summarize matched CUDA prefill windows."""

import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median


MODES = ("all", "selected")
ORDER = ("all", "selected", "selected", "all")
GIB = 2**30


def read(raw, name):
    return gzip.decompress((raw / f"{name}.gz").read_bytes())


def load(raw, label, modes, tokens, rope_chunk):
    result = json.loads(read(raw, f"{label}.json"))
    data = read(raw, f"{label}-capture.json")
    capture = json.loads(data)
    if (result["reference_sha256"] != hashlib.sha256(data).hexdigest()
            or any(result[key] != capture[key] for key in ("prompt_ids_sha256", "sequence_tokens", "video_tokens"))
            or result["mrope_sha256"] != capture["position3_sha256"]
            or result["dtype"] != "torch.bfloat16" or result["target_attention_backend"] != "sdpa"
            or result["options"] != {"modes": list(modes), "warmup": len(modes) > 1,
                                     "vision_rope_chunk_rows": rope_chunk}
            or result["video_tokens"] != tokens or len(set(result["anchors"])) != 4
            or min(result["anchors"]) < capture["prompt_tokens"]
            or max(result["anchors"]) + 7 >= capture["sequence_tokens"]):
        raise ValueError(f"Inputs or execution settings changed in {label}.")
    if int(read(raw, f"{label}.exit")):
        if (label != "625-64k-all" or result["complete"] or not result["out_of_memory"]
                or b"torch.OutOfMemoryError" not in read(raw, f"{label}.log")):
            raise ValueError(f"Unexpected failed run in {label}.")
        return result, {"status": "oom", "audited": False}, {}
    if not result["complete"] or [r["mode"] for r in result["windows"]] != list(modes):
        raise ValueError(f"Incomplete windows in {label}.")
    rows = {}
    audits = {}
    for mode in dict.fromkeys(modes):
        windows = [w for w in result["windows"] if w["mode"] == mode]
        fields = ("retained_hidden_slots", "retained_hidden_bytes", "retained_kv_bytes")
        if any(any(w[key] != windows[0][key] for key in fields) for w in windows):
            raise ValueError(f"Prefill cache layout changed in {label} {mode}.")
        checks = [w["audit"] for w in windows if "audit" in w]
        if (len(checks) != 1 or checks[0]["mrope_sha256"] != result["mrope_sha256"]
                or set(checks[0]["layer_sha256"]) != {str(i) for i in result["draft_layer_ids"]}):
            raise ValueError(f"Missing parity checks in {label} {mode}.")
        slots = windows[0]["retained_hidden_slots"]
        if (mode == "all" and slots != list(range(len(slots)))
                or mode == "selected" and set(slots) != {slots[-1], *(i + 1 for i in result["draft_layer_ids"])}
                or any(not math.isfinite(w["prefill_seconds"]) or w["prefill_seconds"] <= 0
                       or not (0 < w["start_allocated_bytes"] < w["live_after_prefill_bytes"]
                               <= w["peak_allocated_bytes"]) for w in windows)):
            raise ValueError(f"Invalid measured layout or CUDA window in {label} {mode}.")
        audits[mode] = checks[0]
        rows[mode] = {
            "prefill_seconds": median(w["prefill_seconds"] for w in windows),
            "peak_gib": max(w["peak_allocated_bytes"] for w in windows) / GIB,
            "live_prefill_delta_gib": median(w["live_after_prefill_bytes"] - w["start_allocated_bytes"]
                                            for w in windows) / GIB,
            "hidden_count": len(slots),
            "logical_hidden_gib": windows[0]["retained_hidden_bytes"] / GIB,
            "logical_kv_gib": windows[0]["retained_kv_bytes"] / GIB,
        }
    if len(rows) == 2 and (audits["all"] != audits["selected"]
                           or rows["all"]["logical_kv_gib"] != rows["selected"]["logical_kv_gib"]):
        raise ValueError(f"Selected capture changed audited teacher or draft outputs in {label}.")
    return result, {"status": "completed", "per_mode": rows, "audited": True}, audits


def summarize(raw):
    reports = {}
    controls = None
    for label, modes, length, rope in (
        ("sav-32k", ORDER, 33792, 0), ("625-32k", ORDER, 33792, 0),
        ("625-64k-all", ("all",), 67584, 32768), ("625-64k-selected", ("selected",), 67584, 32768),
    ):
        result, report, audits = load(raw, label, modes, length, rope)
        evidence = {key: result[key] for key in ("device", "torch", "draft_layer_ids", "checkpoint_sha256")}
        if controls is None:
            controls = evidence
        if evidence != controls:
            raise ValueError(f"The runtime or checkpoint changed in {label}.")
        reports[label] = report
        if label == "625-64k-all":
            long_input = (result["reference_sha256"], result["anchors"])
            long_audit = audits.get("all")
        elif label == "625-64k-selected":
            if long_input != (result["reference_sha256"], result["anchors"]):
                raise ValueError("64K arms loaded different inputs or anchors.")
            if long_audit is not None and long_audit != audits["selected"]:
                raise ValueError("Selected capture changed audited outputs at 64K.")
    return {"controls": controls, "cases": reports}


if __name__ == "__main__":
    value = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
