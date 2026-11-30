"""Compare matched 64-sample DFlash updates with and without layer compilation."""

import gzip
import json
from pathlib import Path
from statistics import mean, median


ORDER = ("eager-a", "compile-first", "compile-repeat", "eager-b")
IDENTITY = ("seed", "feature_digest", "checkpoint_sha256", "worktree_source_sha256", "torch", "device_name")
METRICS = ("loss", "accuracy", "accept_len", "grad_norm")


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as source:
        return source.read()


def summarize(raw):
    runs = {}
    reference = None
    for arm in ORDER:
        result = json.loads(read(raw, f"{arm}/result.json"))
        rows = [json.loads(line) for line in read(raw, f"{arm}/updates.jsonl").splitlines()]
        config = result["config"]
        train = config["train"]
        expected_compile = arm.startswith("compile-")
        if train.pop("compile_draft_layers") is not expected_compile:
            raise ValueError(f"Unexpected compilation setting in {arm}.")
        if (train["micro_batch_size"], train["grad_accumulation_steps"]) != (8, 8):
            raise ValueError(f"Unexpected batch geometry in {arm}.")
        window = result["window"]
        recorded_windows = [json.loads(line) for line in read(raw, f"{arm}/timing_windows.jsonl").splitlines()]
        work = window["workload"]
        optimizer_ms = result["optimizer_cuda_ms"]
        if (read(raw, f"{arm}.exit").strip() != "0" or not window["synchronized"]
                or recorded_windows != [window]
                or (window["start_step"], window["stop_step"], window["updates"]) != (4, 16, 12)
                or [row["step"] for row in rows] != list(range(1, 17))
                or any(row["samples"] != 64 or row["lr"] != 0 for row in rows)
                or not (window["samples"] == sum(row["samples"] for row in rows[4:]) == 768)
                or work["effective_positions"] != sum(row["w_effective_positions"] for row in rows[4:])
                or work["microbatches"] != 96 or len(optimizer_ms) != 12
                or result["attention"]["measurement_window"]["effective_backends"] != ["flex_attention"]):
            raise ValueError(f"Inconsistent synchronized window in {arm}.")
        signature = {key: result[key] for key in IDENTITY}
        signature.update(config=config, execution=result["execution"], measured_work=work, per_step_work=[
            {key: value for key, value in row.items() if key.startswith("w_") or key == "valid_tokens"}
            for row in rows
        ])
        if reference is None:
            reference = signature, rows
        if signature != reference[0]:
            raise ValueError(f"Shared configuration, inputs or actual work changed in {arm}.")
        wall_s = window["wall_s"]
        process_s = float(read(raw, f"{arm}.wall"))
        if not 0 < wall_s < process_s:
            raise ValueError(f"Invalid timing in {arm}.")
        peak = window["peak"][result["device"]]
        diagnostics = read(raw, f"{arm}.log")
        cache_before = (line.split("\t", maxsplit=1) for line in read(raw, f"{arm}.cache-before").splitlines())
        runs[arm] = {
            "window_s": wall_s,
            "process_s": process_s,
            "outside_window_s": process_s - wall_s,
            "first_update_host_s": rows[0]["update_s"],
            "samples_per_s": window["samples"] / wall_s,
            "positions_per_s": work["effective_positions"] / wall_s,
            "optimizer_median_ms": median(optimizer_ms),
            "peak_allocated_gib": peak["allocated_gib"],
            "peak_reserved_gib": peak["reserved_gib"],
            "recompile_reports": diagnostics.count("Recompiling function"),
            "recompile_limit_hits": sum(
                "hit config." in line and ("recompile_limit" in line or "cache_size_limit" in line)
                for line in diagnostics.splitlines()
            ),
            "cache_before_bytes": {Path(path).name: int(size) for size, path in cache_before},
            "max_abs_metric_delta_from_eager_a": {
                key: max(abs(row[key] - base[key]) for row, base in zip(rows[4:], reference[1][4:]))
                for key in METRICS
            },
        }
    eager_window_s = mean(runs[arm]["window_s"] for arm in ("eager-a", "eager-b"))
    eager_outside_s = runs["eager-b"]["outside_window_s"]
    for arm in ("compile-first", "compile-repeat"):
        row = runs[arm]
        step_saving = (eager_window_s - row["window_s"]) / 12
        extra_outside_s = row["outside_window_s"] - eager_outside_s
        row.update(
            throughput_delta_pct=100 * (eager_window_s / row["window_s"] - 1),
            extra_outside_window_s_vs_cached_eager=extra_outside_s,
            estimated_measured_updates_to_offset_overhead=(
                max(0.0, extra_outside_s) / step_saving if step_saving > 0 else None
            ),
        )
    controls = {key: value for key, value in reference[0].items() if key != "per_step_work"}
    return {"run_order": ORDER, "controls": controls, "eager_mean_window_s": eager_window_s, "runs": runs}


if __name__ == "__main__":
    result = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
