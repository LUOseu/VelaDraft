"""Reconcile BF16/FP32 visual-sharded training over matched long-video updates."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median
from xml.etree import ElementTree


RUNS = ("fp32-a", "bf16-a", "bf16-b", "fp32-b")
VIDEO_ID = "Video-MME/625"
GRADIENT_BYTES = 2516716544


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as source:
        return source.read()


def load(raw, label):
    if int(read(raw, f"{label}.exit")):
        raise ValueError(f"Training failed in {label}.")
    report = json.loads(read(raw, f"{label}.json"))
    if not report["updated_draft"] or not all(math.isfinite(x) for x in report["losses"]):
        raise ValueError(f"Invalid optimizer update in {label}.")
    return report


def check_payload(updates, world):
    if any(row["gradient_input_bytes_per_rank"] != [GRADIENT_BYTES] * world
           or row["gradient_all_reduce_calls_per_rank"] != [26] * world
           or row["gradient_max_pack_bytes_per_rank"] != [32 << 20] * world for row in updates):
        raise ValueError("The replicated gradient reduction did not use the matching FP32 payload and buckets.")


def summarize(raw):
    reference = None
    results = {}
    for label in RUNS:
        report = load(raw, label)
        mode = "bfloat16" if label.startswith("bf16") else "float32"
        if (report["draft_dtype"], report["optimizer_dtype"], report["backend"],
            report["context_parallel_size"], report["data_parallel_size"], report["device"]) != (
                mode, "float32", "nccl", 1, 1, "cuda",
            ):
            raise ValueError(f"Precision or topology changed in {label}.")
        config = dict(report["profile"]["execution"])
        if config.pop("draft_dtype") != mode:
            raise ValueError("Profile compute dtype differs from the runtime summary.")
        steps = report["profile"]["updates"]
        work = [{k: row[k] for k in ("sample_id", "sequence_tokens", "visual_rows",
                                     "anchor_blocks", "supervised_slots", "loss_weight")} for row in steps]
        if (len(report["losses"]) != 4 or [row["step"] for row in steps] != [1, 2, 3, 4]
                or any(step["sample_id"] != VIDEO_ID or step["visual_rows"] != 135168
                       or step["anchor_blocks"] != 4 or step["supervised_slots"] != 28 for step in work)):
            raise ValueError("The matched comparison changed captured video geometry or anchor counts.")
        control = {"execution": config, "steps": work,
                   **{key: report[key] for key in ("feature_digest", "initial_checkpoint_sha256", "visual_token_ids")}}
        if reference is None:
            reference = control
        if control != reference:
            raise ValueError(f"Matched inputs drifted in {label}.")
        check_payload(steps, 1)
        results[label] = {
            "mode": mode, "losses": report["losses"], "updates": steps,
            "peak_allocated_bytes": max(row["peak_allocated_bytes_per_rank"][0] for row in steps),
            "peak_reserved_bytes": max(row["peak_reserved_bytes_per_rank"][0] for row in steps),
        }
    pooled = {}
    for mode in ("float32", "bfloat16"):
        selected = [run for run in results.values() if run["mode"] == mode]
        steady = [step for run in selected for step in run["updates"][1:]]
        pooled[mode] = {
            "median_training_seconds": median(step["train_step_seconds"] for step in steady),
            "median_update_seconds": median(step["update_seconds"] for step in steady),
            "median_input_seconds": median(step["input_seconds"] for step in steady),
            "peak_allocated_bytes": max(run["peak_allocated_bytes"] for run in selected),
            "peak_reserved_bytes": max(run["peak_reserved_bytes"] for run in selected),
            "repeat_losses_equal": selected[0]["losses"] == selected[1]["losses"],
        }
    cpu = load(raw, "bf16-dual-gloo")
    cpu_steps = cpu["profile"]["updates"]
    if (cpu["backend"], cpu["device"], cpu["draft_dtype"], cpu["optimizer_dtype"],
        cpu["context_parallel_size"], cpu["data_parallel_size"]) != ("gloo", "cpu", "bfloat16", "float32", 1, 2):
        raise ValueError("Captured-data Gloo smoke changed its precision or topology.")
    if (len(cpu["losses"]) != 2 or len(cpu_steps) != 2 or cpu["visual_rows_per_rank"] != [33792, 33792]
            or cpu["initial_checkpoint_sha256"] != reference["initial_checkpoint_sha256"]
            or any([sample["sample_id"] for sample in row["samples"]] != [VIDEO_ID, "sa-v/sav_000001"]
                   or row["visual_rows"] != 67584 or row["supervised_slots"] != 28 for row in cpu_steps)):
        raise ValueError("Real dual-video training did not consume its declared two references.")
    check_payload(cpu_steps, 2)
    warm_start = json.loads(read(raw, "warm-start.log").splitlines()[-1])
    if warm_start["steps"] != 2 or warm_start["weights_dtype"] != "float32" or warm_start["sub_bf16_values"] <= 0:
        raise ValueError("The checkpoint smoke did not preserve unrounded master weights.")
    suites = list(ElementTree.fromstring(read(raw, "test.xml")).iter("testsuite"))
    if not suites or any(int(suite.get("failures", 0)) or int(suite.get("errors", 0)) for suite in suites):
        raise ValueError("The Linux runtime suite did not pass.")
    return {"order": RUNS, "matched_controls": reference, "runs": results, "steady": pooled,
            "bf16_captured_gloo": {"losses": cpu["losses"], "updates": cpu_steps,
                                    "feature_digest": cpu["feature_digest"]},
            "warm_start": warm_start,
            "linux_tests": sum(int(suite.get("tests")) - int(suite.get("skipped", 0)) for suite in suites)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, sort_keys=True, allow_nan=False) + "\n")
