"""Verify matched long-video inputs and summarize buffer lifetime measurements."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median
from xml.etree import ElementTree


RUNS = ("bf16-base-a", "bf16-packed-a", "bf16-release", "bf16-packed-b", "bf16-base-b",
        "fp32-base", "fp32-packed")


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as stream:
        return stream.read()


def probe_inputs(raw):
    marker = "INPUT_BUFFER "
    result = {}
    for variant in ("base", "release"):
        name = f"probe-{variant}"
        if int(read(raw, f"{name}.exit")):
            raise ValueError(f"Input probe failed in {variant}.")
        rows = [json.loads(line.split(marker, 1)[1]) for line in read(raw, f"{name}.log").splitlines() if marker in line]
        if ([row["step"] for row in rows] != [1, 2]
                or any(row["sample_id"] != "Video-MME/625"
                       or row["materialization_peak_bytes"] < row["before_return_allocated_bytes"]
                       or row["before_return_allocated_bytes"] <= row["entry_allocated_bytes"] for row in rows)):
            raise ValueError(f"Unexpected allocator samples in {name}.")
        result[variant] = rows
    return result


def summarize(raw):
    configs = {}
    by_run = {}
    for label in RUNS:
        if int(read(raw, f"{label}.exit")):
            raise ValueError(f"Failed training run {label}.")
        data = json.loads(read(raw, f"{label}.json"))
        expected_dtype = "bfloat16" if label.startswith("bf16") else "float32"
        if (data["draft_dtype"], data["optimizer_dtype"], data["device"], data["backend"],
            data["context_parallel_size"], data["data_parallel_size"]) != (
                expected_dtype, "float32", "cuda", "nccl", 1, 1,
            ):
            raise ValueError(f"Unexpected precision or runtime {label}.")
        losses = data["losses"]
        rows = data["profile"]["updates"]
        if (not data["updated_draft"] or len(losses) != 4 or not all(map(math.isfinite, losses))
                or [row["step"] for row in rows] != [1, 2, 3, 4]
                or any(row["sample_id"] != "Video-MME/625" or row["visual_rows"] != 135168
                       or row["anchor_blocks"] != 4 or row["supervised_slots"] != 28
                       or row["gradient_all_reduce_calls_per_rank"] != [26]
                       or row["gradient_input_bytes_per_rank"] != [2516716544]
                       or row["gradient_max_pack_bytes_per_rank"] != [33554432] for row in rows)):
            raise ValueError("The workload or optimizer payload changed between runs.")
        inputs = {key: data[key] for key in ("feature_digest", "initial_checkpoint_sha256", "visual_token_ids", "sample_ids")}
        inputs["execution"] = data["profile"]["execution"]
        inputs["per_step"] = [{key: row[key] for key in ("sample_id", "sequence_tokens", "loss_weight")} for row in rows]
        reference = configs.setdefault(expected_dtype, inputs)
        if reference != inputs:
            raise ValueError(f"Paired inputs drifted between {label} and its control.")
        by_run[label] = {
            "losses": losses, "updates": rows,
            "peak_allocated_bytes": max(row["peak_allocated_bytes_per_rank"][0] for row in rows),
            "peak_reserved_bytes": max(row["peak_reserved_bytes_per_rank"][0] for row in rows),
        }
    bf16 = configs["bfloat16"]
    fp32 = configs["float32"]
    if {**bf16, "execution": {**bf16["execution"], "draft_dtype": "float32"}} != fp32:
        raise ValueError("The precision follow-up changed controls beyond dtype.")
    summaries = {}
    for name, labels in (
        ("bf16_base", ("bf16-base-a", "bf16-base-b")),
        ("bf16_release", ("bf16-release",)),
        ("bf16_packed", ("bf16-packed-a", "bf16-packed-b")),
        ("fp32_base", ("fp32-base",)),
        ("fp32_packed", ("fp32-packed",)),
    ):
        runs = [by_run[label] for label in labels]
        warm = [update for run in runs for update in run["updates"][1:]]
        ref_loss = by_run["bf16-base-a" if name.startswith("bf16") else "fp32-base"]["losses"]
        summaries[name] = {
            "runs": labels, "timed_updates": len(warm),
            "input_p50_seconds": median(row["input_seconds"] for row in warm),
            "train_step_p50_seconds": median(row["train_step_seconds"] for row in warm),
            "update_p50_seconds": median(row["update_seconds"] for row in warm),
            "peak_allocated_bytes": max(run["peak_allocated_bytes"] for run in runs),
            "peak_reserved_bytes": max(run["peak_reserved_bytes"] for run in runs),
            "max_absolute_loss_delta_vs_default": max(abs(left - right) for run in runs
                                                       for left, right in zip(ref_loss, run["losses"], strict=True)),
        }
    suites = list(ElementTree.fromstring(read(raw, "test.xml")).iter("testsuite"))
    if not suites or any(int(s.get("failures", 0)) or int(s.get("errors", 0)) for s in suites):
        raise ValueError("The Linux test suite must complete without failures.")
    return {"order": RUNS, "controls": configs, "by_run": by_run, "summary": summaries, "input_probe": probe_inputs(raw),
            "linux_tests_passed": sum(int(s.get("tests")) - int(s.get("skipped", 0)) for s in suites)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, sort_keys=True, allow_nan=False) + "\n")
