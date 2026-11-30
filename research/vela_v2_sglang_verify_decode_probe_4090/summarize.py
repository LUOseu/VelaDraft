"""Locate deterministic attention drift on the archived first divergent prefix."""

import gzip
import json
from pathlib import Path


MODES = ("ar", "observe", "replace")
LAYERS = 36


def read(raw, name):
    return gzip.decompress((raw / f"{name}.gz").read_bytes())


def requests(report):
    case, = report["cases"]
    if report["status"] != "complete" or case["summary"]["completed"] != 4:
        raise ValueError("The native trial did not finish all four requests.")
    return {row["session_id"]: row for row in case["requests"]}


def compare(reference, actual):
    failures = []
    for name, before in reference.items():
        after = actual[name]
        for index, (a, b) in enumerate(zip(before["tokens"], after["tokens"]), start=1):
            if a != b:
                failures.append({"session": name, "position": index, "before_id": a, "after_id": b})
                break
    return {"exact_requests": len(reference) - len(failures), "first_differences": failures}


def trace(raw, name, settings):
    marker = "VELA_VERIFY_DECODE_PROBE "
    rows = [json.loads(line.split(marker, 1)[1])
            for line in read(raw, f"{name}.log").decode(errors="replace").splitlines() if marker in line]
    if ([row["layer"] for row in rows] != list(range(LAYERS))
            or any(row["mode"] != name or row["query_position"] != settings["query_position"]
                   or row["query_token"] != settings["query_token"] or row["kv_tokens"] != settings["query_position"] + 1
                   or ("replay" in row) != (name != "ar") for row in rows)):
        raise ValueError(f"Incomplete or ambiguous layer trace for {name}.")
    return rows


def summarize(raw):
    reference = {
        name: requests(json.loads(read(raw, f"reference-{name}.json")))
        for name in ("ar", "verify")
    }
    settings = json.loads(read(raw, "ar-settings.json"))
    target = settings["session"]
    position = settings["output_position"]
    offset = position - 1
    ref = reference["ar"][target]
    initial = compare(reference["ar"], reference["verify"])["first_differences"]
    if ([row["session"] for row in initial] != [target] or initial[0]["position"] != position
            or ref["prompt_token_count"] + offset - 1 != settings["query_position"]
            or ref["tokens"][offset - 1] != settings["query_token"]):
        raise ValueError("Probe settings do not locate the prior first divergent query.")
    bodies, layers = {}, {}
    controls = None
    for name in MODES:
        if int(read(raw, f"{name}.exit")):
            raise ValueError(f"Native probe {name} failed.")
        report = json.loads(read(raw, f"{name}.json"))
        rows = requests(report)
        config = report["configuration"]
        call_settings = json.loads(read(raw, f"{name}-settings.json"))
        if (report["sampling"]["max_new_tokens"] != 64
                or config["enable_deterministic_inference"] is not True
                or config.get("speculative_dflash_block_size") != (None if name == "ar" else 2)
                or call_settings != {**settings, "mode": name}
                or rows.keys() != reference["ar"].keys()
                or any(not row["video_geometry_matches"] or len(row["tokens"]) != 64
                       or row["native_video"]["native_prompt_ids_sha256"]
                       != reference["ar"][key]["native_video"]["native_prompt_ids_sha256"]
                       for key, row in rows.items())
                or rows[target]["tokens"][:offset] != ref["tokens"][:offset]):
            raise ValueError(f"Mixed native query, prefix or runtime changed in {name}.")
        signature = tuple(report[key] for key in (
            "target_config_sha256", "target_processor_files_sha256", "engine_options_sha256",
            "source_sha256", "sglang_source_sha256", "device", "sampling", "session_prompts_sha256"
        ))
        if controls is None:
            controls = signature
        if controls != signature:
            raise ValueError(f"Benchmark inputs or engine version changed in {name}.")
        bodies[name] = rows
        layers[name] = trace(raw, name, call_settings)

    match_rails = []
    for a, b, c in zip(layers["ar"], layers["observe"], layers["replace"]):
        flags = {field: a[f"{field}_sha256"] == b[f"{field}_sha256"] for field in ("q", "k", "v")}
        match_rails.append({
            "layer": a["layer"], "matched_operands": flags,
            "ar_verify_attention_equal": a["attention_sha256"] == b["attention_sha256"],
            "ar_replayed_decode_equal": a["attention_sha256"] == b["replay"]["sha256"],
            "verify_decode": b["replay"],
            "ar_replacement_decode_equal": a["attention_sha256"] == c["replay"]["sha256"],
            "ar_batch": a["physical_batch"], "verify_batch": b["physical_batch"],
        })
    return {
        "probe": settings,
        "comparisons": {
            "recorded_ar_vs_reference_ar": compare(reference["ar"], bodies["ar"]),
            "observed_verify_vs_reference_verify": compare(reference["verify"], bodies["observe"]),
            "observed_verify_vs_ar": compare(bodies["ar"], bodies["observe"]),
            "replaced_verify_vs_ar": compare(bodies["ar"], bodies["replace"]),
        },
        "output_ids_at_probe": {name: rows[target]["tokens"][offset] for name, rows in bodies.items()},
        "same_qkv_layers": [r["layer"] for r in match_rails if all(r["matched_operands"].values())],
        "verify_decode_different_layers": [r["layer"] for r in match_rails if r["verify_decode"]["non_equal"]],
        "layers": match_rails,
    }


if __name__ == "__main__":
    data = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
