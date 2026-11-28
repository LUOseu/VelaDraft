"""Recompute the matched offline mmap shard-cache comparison."""

import gzip
import json
from pathlib import Path
from statistics import median


ARMS = {"one-a": 1, "sixteen-a": 16, "sixteen-b": 16, "one-b": 1}
IDENTITY = ("seed", "feature_digest", "checkpoint_sha256", "worktree_source_sha256", "torch", "device_name")
METRICS = ("loss", "accuracy", "accept_len", "grad_norm", "lr", "valid_tokens")


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as stream:
        return stream.read()


def summarize(raw):
    reference = None
    runs = {}
    for arm, capacity in ARMS.items():
        result = json.loads(read(raw, f"{arm}/result.json"))
        rows = [json.loads(line) for line in read(raw, f"{arm}/updates.jsonl").splitlines()]
        window = result["window"]
        measured = rows[2:]
        positions = window["workload"]["effective_positions"]
        config = result["config"]
        train = config["train"]
        cache = result["feature_shard_cache"]
        if (int(read(raw, f"{arm}.exit")) or train.pop("offline_feature_mmap_cache_shards") != capacity
                or train["offline_feature_mmap"] is not True or train["num_workers"] != 0
                or (train["micro_batch_size"], train["grad_accumulation_steps"]) != (8, 8)
                or train["compile_draft_layers"] is not True
                or [row["step"] for row in rows] != list(range(1, 11))
                or any(row["samples"] != 64 or row["lr"] != 0 for row in rows)
                or not window["synchronized"]
                or (window["start_step"], window["stop_step"], window["updates"], window["samples"]) != (2, 10, 8, 512)
                or positions != sum(row["w_effective_positions"] for row in measured)
                or [json.loads(line) for line in read(raw, f"{arm}/timing_windows.jsonl").splitlines()] != [window]
                or cache["capacity_shards"] != capacity or cache["resident_shards"] != capacity
                or cache["loads"] + cache["hits"] != sum(row["samples"] for row in rows)
                or len(result["optimizer_cuda_ms"]) != 8
                or result["attention"]["measurement_window"]["effective_backends"] != ["flex_attention"]):
            raise ValueError(f"Matched training window or cache coverage changed in {arm}.")

        signature = {key: result[key] for key in IDENTITY}
        signature.update(config=config, execution=result["execution"], work=window["workload"], metrics=[
            {key: value for key, value in row.items() if key in METRICS or key.startswith("w_")}
            for row in rows
        ])
        if reference is None:
            reference = signature
        if signature != reference:
            raise ValueError(f"Shared configuration, work or training metrics changed in {arm}.")
        rss, = [int(line.split()[1]) for line in read(raw, f"{arm}.log").splitlines()
                if line.startswith("process_peak_rss_kib ")]
        wall = float(read(raw, f"{arm}.wall"))
        if not 0 < window["wall_s"] < wall:
            raise ValueError(f"Invalid process or measurement time in {arm}.")
        runs[arm] = {
            "window_s": window["wall_s"],
            "process_s": wall,
            "samples_per_s": window["samples"] / window["wall_s"],
            "positions_per_s": positions / window["wall_s"],
            "fetch_median_ms_per_update": 1000 * median(row["data_s"] for row in measured),
            "fetch_sum_s": sum(row["data_s"] for row in measured),
            "optimizer_cuda_median_ms": median(result["optimizer_cuda_ms"]),
            "peak_allocated_gib": window["peak"][result["device"]]["allocated_gib"],
            "process_peak_rss_gib": rss / (1024 * 1024),
            "updated_samples": window["samples"],
            "supervised_positions": positions,
            "cache": cache,
        }
    groups = {}
    for capacity in (1, 16):
        group = [runs[arm] for arm, configured in ARMS.items() if configured == capacity]
        wall = sum(item["window_s"] for item in group)
        groups[str(capacity)] = {
            "positions_per_s": sum(item["supervised_positions"] for item in group) / wall,
            "samples_per_s": sum(item["updated_samples"] for item in group) / wall,
            "fetch_sum_s": sum(item["fetch_sum_s"] for item in group),
            "cache_loads": sum(item["cache"]["loads"] for item in group),
        }
    return {"identities": {key: reference[key] for key in IDENTITY},
            "per_step_metrics_equal": True, "runs": runs, "capacity_groups": groups,
            "throughput_delta_pct": 100 * (groups["16"]["positions_per_s"] / groups["1"]["positions_per_s"] - 1)}


if __name__ == "__main__":
    print(json.dumps(summarize(Path(__file__).with_name("raw")), indent=2, sort_keys=True, allow_nan=False))
