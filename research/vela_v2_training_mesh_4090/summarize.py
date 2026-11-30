"""Validate training mesh ownership and phase measurements from torchrun."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median
from xml.etree import ElementTree


ROWS = (33792, 67584, 135168)


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as source:
        return source.read()


def result(raw, name, *, context, data, backend, steps):
    if int(read(raw, f"{name}.exit")) != 0:
        raise ValueError(f"Incomplete distributed training run {name}.")
    report = json.loads(read(raw, f"{name}.json"))
    profiles = report["profile"]["updates"]
    if ((report["context_parallel_size"], report["data_parallel_size"], report["backend"])
            != (context, data, backend)
            or (report["profile"]["execution"]["context_parallel_ranks"],
                report["profile"]["execution"]["data_parallel_groups"]) != (context, data)
            or not report["updated_draft"] or len(report["losses"]) != steps
            or not all(math.isfinite(value) for value in report["losses"])
            or [row["step"] for row in profiles] != list(range(1, steps + 1))
            or any(len(report[field]) != context * data for field in ("visual_rows_per_rank", "anchor_blocks_per_rank"))
            or any(row["loss_weight"] <= 0 or row["update_seconds"] <= 0 for row in profiles)):
        raise ValueError(f"Invalid training mesh execution in {name}.")
    return report, profiles


def summarize(raw):
    synthetic = {}
    for rows in ROWS:
        run, updates = result(raw, f"synthetic-{rows}", context=4, data=2, backend="gloo", steps=2)
        if (run["input"] != "synthetic" or run["visual_rows_per_rank"] != [rows // 4] * 8
                or run["anchor_blocks_per_rank"] != [2] * 8
                or any([sample["sample_id"] for sample in row["samples"]] != ["synthetic-0", "synthetic-1"]
                       or any(sample["sequence_tokens"] != rows + 32 for sample in row["samples"])
                       or row["visual_rows"] != 2 * rows or row["anchor_blocks"] != 16
                       or row["supervised_slots"] != 48 for row in updates)):
            raise ValueError("Synthetic ownership does not match the declared two disjoint contexts.")
        synthetic[rows] = {
            "visual_rows_per_rank": run["visual_rows_per_rank"], "losses": run["losses"],
            "visual_rows_per_update": 2 * rows,
            "update_seconds_median": median(row["update_seconds"] for row in updates),
            "rank_profiles": updates,
        }

    nccl, (gpu_step,) = result(raw, "video-nccl", context=1, data=1, backend="nccl", steps=1)
    gloo, (cpu_step,) = result(raw, "video-gloo", context=1, data=2, backend="gloo", steps=1)
    videos = ("Video-MME/625", "sa-v/sav_000001")
    if (nccl["input"] != "offline" or gloo["input"] != "offline" or nccl["device"] != "cuda" or gloo["device"] != "cpu"
            or nccl["sample_ids"] != [videos[0]] or nccl["visual_rows_per_rank"] != [135168]
            or gloo["sample_ids_per_data_group"] != [[video] for video in videos]
            or gloo["visual_rows_per_rank"] != [33792, 33792]
            or [sample["sample_id"] for sample in cpu_step["samples"]] != list(videos)
            or nccl["initial_checkpoint_sha256"] != gloo["initial_checkpoint_sha256"]):
        raise ValueError("Captured-video ownership or common checkpoint failed to reconcile.")
    tests = list(ElementTree.fromstring(read(raw, "runtime-tests.xml")).iter("testsuite"))
    if not tests or any(int(suite.get("failures", 0)) or int(suite.get("errors", 0)) for suite in tests):
        raise ValueError("The distributed runtime parity suite did not pass.")
    return {
        "synthetic_gloo": synthetic,
        "captured_nccl": {"loss": nccl["losses"][0], "feature_digest": nccl["feature_digest"], "update": gpu_step},
        "captured_gloo": {"loss": gloo["losses"][0], "feature_digest": gloo["feature_digest"], "update": cpu_step},
        "initial_checkpoint_sha256": gloo["initial_checkpoint_sha256"],
        "distributed_runtime_tests": sum(int(suite.get("tests")) - int(suite.get("skipped", 0)) for suite in tests),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, sort_keys=True, allow_nan=False) + "\n")
