"""Verify matched native video teacher work and compare synchronized phases."""

import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median


CASES = (("sav", "16k"), ("625", "16k"), ("sav", "32k"), ("625", "32k"))
PHASES = ("prefill_s", "suffix_s", "head_s", "total_s")
MODES = ("serial", "tree")


def read(raw, name):
    return gzip.decompress((raw / f"{name}.gz").read_bytes())


def summarize(raw):
    result = json.loads(read(raw, "results.json"))
    options = result["options"]
    if (int(read(raw, "exit")) or not result["complete"] or len(result["cases"]) != len(CASES)
            or result["dtype"] != "torch.bfloat16" or result["target_attention_backend"] != "sdpa"
            or [options[key] for key in ("anchors", "branches", "horizon", "seed", "warmup", "repeats")]
            != [4, 2, 7, 42, 1, 2]):
        raise ValueError("The native video teacher run changed its comparison settings.")
    scopes = {}
    by_size = {size: {mode: [] for mode in MODES} for size in ("16k", "32k")}
    for (clip, size), case in zip(CASES, result["cases"]):
        capture_bytes = read(raw, f"{clip}-{size}-capture.json")
        capture = json.loads(capture_bytes)
        anchor_count, branches, horizon = (options[key] for key in ("anchors", "branches", "horizon"))
        anchors = case["anchors"]
        histories = case["proposal_tokens"]
        nodes = {(a, *seq[:depth]) for a, seq in zip(anchors, histories) for depth in range(1, horizon)}
        if (case["reference_sha256"] != hashlib.sha256(capture_bytes).hexdigest()
                or case["sample_id"] != capture["source"]["sample_id"]
                or case["video_sha256"] != capture["source"]["video_sha256"]
                or case["mrope_sha256"] != capture["position3_sha256"]
                or any(case[key] != capture[key] for key in ("prompt_ids_sha256", "sequence_tokens", "video_tokens"))
                or case["video_tokens"] != (16896 if size == "16k" else 33792)
                or len(anchors) != len(histories) or len(anchors) != anchor_count * branches
                or len(set(anchors)) != anchor_count or any(anchors.count(a) != branches for a in set(anchors))
                or min(anchors) < capture["prompt_tokens"] or max(anchors) + horizon >= capture["sequence_tokens"]
                or any(len(seq) != horizon for seq in histories) or case["tree_nodes"] != len(nodes)
                or case["unshared_suffix_tokens"] != len(anchors) * (horizon - 1)
                or [pair["order"] for pair in case["pairs"]] != [list(MODES), list(MODES[::-1])]):
            raise ValueError(f"Native input or matched branch work changed in {clip}-{size}.")
        scopes[f"{clip}-{size}"] = {
            "tree_nodes": len(nodes), "serial_nodes": case["unshared_suffix_tokens"], "per_mode": {},
        }
        for mode in MODES:
            readings = [pair[mode] for pair in case["pairs"]]
            diff = case["comparisons"][mode]
            if (any(r["vision_calls"] != 1 or r["text_calls"] != (2 if mode == "tree" else len(anchors) + 1)
                    or not all(math.isfinite(r[key]) and r[key] > 0 for key in PHASES)
                    or not math.isclose(sum(r[key] for key in PHASES[:-1]), r["total_s"])
                    or r["peak_allocated_bytes"] <= 0 for r in readings)
                    or diff["head_slots"] != len(anchors) * horizon
                    or not 0 <= diff["head_argmax_equal"] <= diff["head_slots"]
                    or not math.isfinite(diff["relative_l2_hidden"])):
                raise ValueError(f"Unexpected {mode} work, timing or parity for {clip}-{size}.")
            by_size[size][mode].extend(readings)
            scopes[f"{clip}-{size}"]["per_mode"][mode] = {
                **{key: median(r[key] for r in readings) for key in PHASES},
                "max_peak_allocated_gib": max(r["peak_allocated_bytes"] for r in readings) / 2**30,
                "argmax_equal": diff["head_argmax_equal"], "head_slots": diff["head_slots"],
                "relative_l2_hidden": diff["relative_l2_hidden"],
                "reference_margins_at_mismatch": diff["reference_margins_at_mismatch"],
            }
    pooled = {}
    for size, modes in by_size.items():
        serial = {key: sum(r[key] for r in modes["serial"]) for key in PHASES}
        tree = {key: sum(r[key] for r in modes["tree"]) for key in PHASES}
        row = {
            "suffix_speedup": serial["suffix_s"] / tree["suffix_s"],
            "total_speedup": serial["total_s"] / tree["total_s"],
            "tree_prefill_share": tree["prefill_s"] / tree["total_s"],
        }
        for mode in MODES:
            counts = [case["per_mode"][mode] for name, case in scopes.items() if name.endswith(size)]
            row[mode] = {"argmax_equal": sum(c["argmax_equal"] for c in counts),
                         "head_slots": sum(c["head_slots"] for c in counts)}
        pooled[size] = row
    return {"cases": scopes, "by_size": pooled}


if __name__ == "__main__":
    values = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(values, indent=2, sort_keys=True, allow_nan=False))
