"""Check mixed-video ownership and reconcile Gloo input and collective traces."""

import argparse
import gzip
import json
import math
from pathlib import Path
from xml.etree import ElementTree

SHORT = "sa-v/sav_000001"
LONG = "Video-MME/625"


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as source:
        return source.read()


def load(raw, label, *, backend, ranks, steps):
    if int(read(raw, f"{label}.exit")):
        raise ValueError(f"The training process failed in {label}.")
    result = json.loads(read(raw, f"{label}.json"))
    if (result["backend"] != backend or result["draft_dtype"] != "bfloat16"
            or result["optimizer_dtype"] != "float32" or result["context_parallel_size"] != 1
            or result["data_parallel_size"] != ranks or not result["updated_draft"]
            or len(result["losses"]) != steps or not all(map(math.isfinite, result["losses"]))):
        raise ValueError("The launcher used a different configuration.")
    updates = result["profile"]["updates"]
    if [row["step"] for row in updates] != list(range(1, steps + 1)):
        raise ValueError("Missing or duplicated training updates.")
    if any(row["gradient_input_bytes_per_rank"] != [2516716544] * ranks
           or row["gradient_all_reduce_calls_per_rank"] != [26] * ranks for row in updates):
        raise ValueError("The FP32 gradient reduction payload differed from the common checkpoint.")
    return result, updates


def summarize(raw):
    gpu, gpu_steps = load(raw, "nccl-mixed", backend="nccl", ranks=1, steps=4)
    if (gpu["device"] != "cuda" or gpu["sample_ids"] != [SHORT, LONG, SHORT, LONG]
            or [r["visual_rows"] for r in gpu_steps] != [33792, 135168, 33792, 135168]
            or any(row["supervised_slots"] != 28 for row in gpu_steps)
            or gpu["profile"]["rank_updates"][0][-1]["sample_id"] != LONG):
        raise ValueError("CUDA training did not alternate the two captures.")

    variants = {}
    control = None
    for variant in ("base", "optimized"):
        report, updates = load(raw, f"gloo-{variant}", backend="gloo", ranks=2, steps=2)
        if (report["device"] != "cpu" or report["visual_rows_per_rank"] != [33792, 67584]
                or report["sample_ids_per_data_group"] != [[SHORT, SHORT], [LONG, LONG]]
                or any([sample["sample_id"] for sample in row["samples"]] != [SHORT, LONG]
                       or row["visual_rows"] != 101376 or row["supervised_slots"] != 28 for row in updates)
                or report["initial_checkpoint_sha256"] != gpu["initial_checkpoint_sha256"]):
            raise ValueError("Gloo training changed captured inputs or checkpoint.")
        current = (report["losses"], report["feature_digest"], report["profile"]["execution"])
        if control is None:
            control = current
        if current != control:
            raise ValueError("The eligibility scan changed the training stream or loss.")
        marker = "TRACE_MESH "
        ranks = [json.loads(line.split(marker, 1)[1])
                 for line in read(raw, f"gloo-{variant}.log").splitlines() if marker in line]
        ranks.sort(key=lambda row: row["rank"])
        if ([row["rank"] for row in ranks] != [0, 1]
                or any(len(row["gradient_sync"]) != 2 for row in ranks)):
            raise ValueError("Incomplete rank-local communication evidence.")
        expected_records = [[0, 1, 0, 0], [0, 1, 1, 1] if variant == "base" else [1, 1]]
        expected_loads = [["shard_000.pt", "shard_001.pt", "shard_000.pt"],
                          ["shard_000.pt", "shard_001.pt"] if variant == "base" else ["shard_001.pt"]]
        if ([row["records"] for row in ranks] != expected_records
                or [row["shards_loaded"] for row in ranks] != expected_loads):
            raise ValueError("The trace differs from the expected eligibility and materialization schedule.")
        arrivals = []
        for a, b in zip(*(row["gradient_sync"] for row in ranks), strict=True):
            if any(item["finish_ns"] < item["arrival_ns"] or item["calls"] != 26
                   or item["input_bytes"] != 2516716544 for item in (a, b)):
                raise ValueError("Invalid collective trace payload.")
            arrivals.append({
                "long_minus_short_arrival_seconds": (b["arrival_ns"] - a["arrival_ns"]) / 1e9,
                "sync_seconds_by_rank": [(r["finish_ns"] - r["arrival_ns"]) / 1e9 for r in (a, b)],
            })
        if variant == "optimized":
            rank_updates = report["profile"]["rank_updates"]
            if ([[r["sample_id"] for r in rows] for rows in rank_updates] != [[SHORT, SHORT], [LONG, LONG]]
                    or [[r["step"] for r in rows] for rows in rank_updates] != [[1, 2], [1, 2]]):
                raise ValueError("Rank-level profiling lost the two independent streams.")
        variants[variant] = {"losses": report["losses"], "ranks": ranks, "gradient_arrivals": arrivals,
                             "updates": updates, "rank_updates": report["profile"].get("rank_updates")}
    suites = list(ElementTree.fromstring(read(raw, "test.xml")).iter("testsuite"))
    if not suites or any(int(s.get("failures", 0)) or int(s.get("errors", 0)) for s in suites):
        raise ValueError("The runtime regression suite failed.")
    return {"nccl_mixed": {"losses": gpu["losses"], "updates": gpu_steps},
            "gloo_mixed": variants,
            "linux_tests": sum(int(s.get("tests")) - int(s.get("skipped", 0)) for s in suites)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, sort_keys=True, allow_nan=False) + "\n")
