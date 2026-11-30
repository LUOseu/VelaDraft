"""Recompute the matched 4090 deferred-step-metrics comparison from archived runs."""

import argparse
import gzip
import json
import statistics
from pathlib import Path


ARMS = ("baseline-a", "deferred-a", "deferred-b", "baseline-b")
UPDATE_METRICS = ("step", "loss", "accuracy", "accept_len", "valid_tokens", "lr", "grad_norm", "slot0_accuracy")


def summarize(raw):
    readings = {}
    reference = None
    for arm in ARMS:
        with gzip.open(raw / f"{arm}.json.gz", "rt") as source:
            result = json.load(source)
        with gzip.open(raw / f"{arm}_updates.jsonl.gz", "rt") as source:
            updates = [json.loads(line) for line in source]
        config = result["config"]
        window = result["window"]
        if config["train"].pop("defer_step_metrics") is not arm.startswith("deferred-"):
            raise ValueError(f"Unexpected deferred metrics setting for {arm}")
        basis = {
            key: result[key] for key in (
                "seed", "feature_digest", "checkpoint_sha256", "worktree_source_sha256", "torch", "device_name"
            )
        }
        basis.update(config=config, window={key: window[key] for key in (
            "start_step", "stop_step", "updates", "samples", "workload",
        )})
        if reference is None:
            reference = basis
        if basis != reference or not window["synchronized"]:
            raise ValueError(f"Changed experiment controls in {arm}")
        if [row["step"] for row in updates] != list(range(1, window["stop_step"] + 1)):
            raise ValueError(f"Missing or duplicate update rows in {arm}")
        measure = updates[window["start_step"]:window["stop_step"]]
        positions = window["workload"]["effective_positions"]
        if (sum(row["w_effective_positions"] for row in measure) != positions
                or sum(row["samples"] for row in measure) != window["samples"]):
            raise ValueError(f"Effective positions or samples do not reconcile in {arm}")
        if len(result["optimizer_cuda_ms"]) != len(measure):
            raise ValueError(f"Expected one CUDA optimizer event pair per measured update in {arm}")
        readings[arm] = {
            "effective_positions": positions, "samples": window["samples"], "wall_s": window["wall_s"],
            "positions_per_s": positions / window["wall_s"],
            "data_host_ms_median": 1000 * statistics.median(row["data_s"] for row in measure),
            "optimizer_cuda_ms_median": statistics.median(result["optimizer_cuda_ms"]),
            "peak_allocated_gib": window["peak"][result["device"]]["allocated_gib"],
            "steps": len(measure),
            "raw_update_metrics": [{key: row[key] for key in UPDATE_METRICS} for row in measure],
        }
    expected = readings["baseline-a"]["raw_update_metrics"]
    differences = {}
    for arm, reading in readings.items():
        values = reading.pop("raw_update_metrics")
        differences[arm] = {
            key: max(abs(left[key] - right[key]) for left, right in zip(expected, values, strict=True))
            for key in UPDATE_METRICS
        }

    def pooled(prefix):
        runs = [run for name, run in readings.items() if name.startswith(prefix)]
        return sum(run["effective_positions"] for run in runs) / sum(run["wall_s"] for run in runs)

    baseline, deferred = pooled("baseline-"), pooled("deferred-")
    return {
        "controls": reference,
        "run_order": list(ARMS),
        "runs": readings,
        "pooled_baseline_positions_per_s": baseline,
        "pooled_deferred_positions_per_s": deferred,
        "change_percent": 100 * (deferred / baseline - 1),
        "max_absolute_difference_from_baseline_a": differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
