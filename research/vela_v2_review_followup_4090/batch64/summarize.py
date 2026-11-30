"""Compare two micro-batch sizes at 64 samples per optimizer update."""

import gzip
import json
from pathlib import Path
from statistics import median


ORDER = ("8-a", "16-a", "16-b", "8-b")
IDENTITY = ("seed", "feature_digest", "checkpoint_sha256", "worktree_source_sha256", "torch", "device_name")


def read(raw, filename):
    with gzip.open(raw / filename, "rt") as source:
        return source.read()


def summarize(raw):
    readings = {}
    controls = None
    for arm in ORDER:
        result = json.loads(read(raw, f"{arm}.json.gz"))
        updates = [json.loads(line) for line in read(raw, f"{arm}_updates.jsonl.gz").splitlines()]
        window = result["window"]
        config = result["config"]
        train = config["train"]
        micro_batch = int(arm.split("-")[0])
        accumulation = 64 // micro_batch
        if [train.pop(key) for key in ("micro_batch_size", "grad_accumulation_steps")] != [micro_batch, accumulation]:
            raise ValueError(f"Unexpected batch geometry in {arm}.")
        start, stop = window["start_step"], window["stop_step"]
        measured = updates[start:stop]
        work = window["workload"]
        if (not window["synchronized"] or not window["wall_s"] > 0 or (start, stop) != (2, 10)
                or [row["step"] for row in updates] != list(range(1, stop + 1))
                or not (window["samples"] == sum(row["samples"] for row in measured) == 512)
                or any(row["samples"] != 64 or row["lr"] != 0 for row in measured)
                or not (window["updates"] == len(result["optimizer_cuda_ms"]) == len(measured))
                or work["effective_positions"] != sum(row["w_effective_positions"] for row in measured)
                or work["microbatches"] != accumulation * len(measured)
                or result["attention"]["measurement_window"]["effective_backends"] != ["flex_attention"]):
            raise ValueError(f"Inconsistent measured window in {arm}.")
        signature = {key: result[key] for key in IDENTITY}
        signature["config"] = config
        if controls is None:
            controls = signature
        if signature != controls:
            raise ValueError(f"Unexpected change in shared configuration or sources in {arm}.")
        readings[arm] = {
            "samples": window["samples"],
            "positions": work["effective_positions"],
            "backbone_rows": work["backbone_rows"],
            "head_calls": work["student_head_calls"],
            "wall_s": window["wall_s"],
            "process_s": float(read(raw, f"{arm}.wall.gz")),
            "optimizer_median_ms": median(result["optimizer_cuda_ms"]),
            "peak_allocated_gib": window["peak"][result["device"]]["allocated_gib"],
            "peak_reserved_gib": window["peak"][result["device"]]["reserved_gib"],
        }

    pooled = {}
    for label in ("8", "16"):
        arms = [reading for arm, reading in readings.items() if arm.startswith(f"{label}-")]
        if len({(row["samples"], row["positions"], row["backbone_rows"], row["head_calls"]) for row in arms}) != 1:
            raise ValueError(f"The repeated {label}-sample micro-batch windows executed different work.")
        seconds = sum(row["wall_s"] for row in arms)
        pooled[label] = {f"{key}_per_s": sum(row[key] for row in arms) / seconds for key in ("samples", "positions")}
    return {"controls": controls, "run_order": ORDER, "runs": readings, "pooled": pooled}


if __name__ == "__main__":
    summary = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(summary, sort_keys=True, indent=2, allow_nan=False))
