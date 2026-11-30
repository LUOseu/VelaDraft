"""Reconcile anchor draws, rank profiles and Gloo gradient arrival."""

import gzip
import json
import math
from pathlib import Path
from statistics import mean


ORDER = ("base-a", "bucket-a", "bucket-b", "base-b")
SCHEDULES = {"base": ((0, 1), (2, 3)), "bucket": ((0, 2), (3, 1))}
GRADIENT_BYTES = 2516716544
GRADIENT_CALLS = 26


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as source:
        return source.read()


def traces(log, prefix, records_key):
    ranks = sorted(
        (json.loads(line[len(prefix):]) for line in log.splitlines() if line.startswith(prefix)),
        key=lambda row: row["rank"],
    )
    if [row["rank"] for row in ranks] != [0, 1] or any(len(row[records_key]) != 2 for row in ranks):
        raise ValueError(f"Missing or incomplete {prefix} evidence.")
    return [row[records_key] for row in ranks]


def summarize(raw):
    rows = [json.loads(line) for line in read(raw, "index.jsonl").splitlines()]
    manifest = json.loads(read(raw, "manifest.json"))
    view_ids = [row["capture_view_id"] for row in rows]
    sizes = {row["capture_view_id"]: row["n_video_tokens"] for row in rows}
    if (view_ids != ["sav16", "mme32", "mme16", "sav32"]
            or list(sizes.values()) != [16896, 33792, 16896, 33792]
            or set(manifest["source"]["capture_manifests_sha256"]) != set(view_ids)):
        raise ValueError("The capture view differs from the benchmark panel.")
    controls, reference_draws, runs = None, None, {}
    for arm in ORDER:
        policy = arm.split("-")[0]
        report = json.loads(read(raw, f"{arm}/train_summary.json"))
        profile = report["profile"]
        execution = profile["execution"]
        bucket_steps = 2 if policy == "bucket" else 0
        if (int(read(raw, f"{arm}.exit")) or report["backend"] != "gloo" or report["device"] != "cpu"
                or report["draft_dtype"] != "bfloat16" or report["optimizer_dtype"] != "float32"
                or report["context_parallel_size"] != 1 or report["data_parallel_size"] != 2
                or not report["updated_draft"] or not all(map(math.isfinite, report["losses"]))
                or len(report["losses"]) != 2 or report.get("length_bucket_steps", 0) != bucket_steps
                or execution.pop("length_bucket_steps", 0) != bucket_steps
                or [update["step"] for update in profile["updates"]] != [1, 2]
                or [len(lane) for lane in profile["rank_updates"]] != [2, 2]):
            raise ValueError(f"Unexpected training control or update counts in {arm}.")
        identity = {key: report[key] for key in ("feature_digest", "initial_checkpoint_sha256")}
        identity["execution"] = execution
        if controls is None:
            controls = identity
        if identity != controls:
            raise ValueError(f"Feature store, checkpoint or shared execution settings changed in {arm}.")

        log = read(raw, f"{arm}.log")
        work = traces(log, "SCHEDULE_TRACE ", "work")
        collective = traces(log, "TRACE_MESH ", "gradient_sync")
        draws, measured = {}, []
        for step_index, (update, scheduled) in enumerate(zip(profile["updates"], SCHEDULES[policy])):
            timings, ordered_views = [], []
            for rank, index in enumerate(scheduled):
                row = rows[index]
                draw = work[rank][step_index]
                reading = profile["rank_updates"][rank][step_index]
                expected = {"sample_id": row["sample_id"], "sequence_tokens": row["seq_len"],
                            "visual_rows": row["n_video_tokens"]}
                sync = collective[rank][step_index]
                if (any(draw[key] != value or reading[key] != value for key, value in expected.items())
                        or draw["seed"] != execution["seed"] + index
                        or len(draw["anchors"]) != reading["anchor_blocks"] or reading["anchor_blocks"] != 2
                        or reading["step"] != step_index + 1 or reading["supervised_slots"] <= 0
                        or report["sample_ids_per_data_group"][rank][step_index] != row["sample_id"]
                        or sync["input_bytes"] != reading["gradient_input_bytes"]
                        or sync["calls"] != reading["gradient_all_reduce_calls"]
                        or sync["input_bytes"] != GRADIENT_BYTES or sync["calls"] != GRADIENT_CALLS
                        or not 0 < sync["arrival_ns"] < sync["finish_ns"]):
                    raise ValueError(f"Captured work or gradient payload differs for {arm}, rank {rank}.")
                view = row["capture_view_id"]
                draws[view] = {**draw, "supervised_slots": reading["supervised_slots"]}
                ordered_views.append(view)
                timings.append(sync)
            if (update["visual_rows"] != sum(sizes[view] for view in ordered_views)
                    or update["supervised_slots"] != sum(draws[view]["supervised_slots"] for view in ordered_views)
                    or update["gradient_input_bytes_per_rank"] != [GRADIENT_BYTES] * 2
                    or update["gradient_all_reduce_calls_per_rank"] != [GRADIENT_CALLS] * 2
                    or not 0 < update["update_seconds"]):
                raise ValueError(f"Invalid aggregate profile in {arm}.")
            measured.append({
                "views": ordered_views,
                "visual_rows": update["visual_rows"],
                "supervised_slots": update["supervised_slots"],
                "rank1_minus_rank0_arrival_s": (timings[1]["arrival_ns"] - timings[0]["arrival_ns"]) / 1e9,
                "sync_s_per_rank": [(r["finish_ns"] - r["arrival_ns"]) / 1e9 for r in timings],
                "update_s": update["update_seconds"],
            })
        if reference_draws is None:
            reference_draws = draws
        if draws != reference_draws:
            raise ValueError(f"Anchor seeds, absolute positions or supervision changed in {arm}.")
        runs[arm] = {
            "updates": measured,
            "profiled_update_total_s": sum(step["update_s"] for step in measured),
            "process_wall_s": float(read(raw, f"{arm}.wall")),
            "losses_by_step": report["losses"],
        }
    pooled = {}
    for policy in SCHEDULES:
        arms = [runs[arm] for arm in ORDER if arm.startswith(f"{policy}-")]
        steps = [step for arm in arms for step in arm["updates"]]
        pooled[policy] = {
            "mean_abs_arrival_gap_s": mean(abs(step["rank1_minus_rank0_arrival_s"]) for step in steps),
            "mean_two_update_total_s": mean(arm["profiled_update_total_s"] for arm in arms),
            "visual_rows_per_profiled_s": sum(step["visual_rows"] for step in steps)
            / sum(arm["profiled_update_total_s"] for arm in arms),
            "supervised_slots_per_profiled_s": sum(step["supervised_slots"] for step in steps)
            / sum(arm["profiled_update_total_s"] for arm in arms),
        }
    return {"order": ORDER, "controls": controls, "capture_draws": reference_draws,
            "runs": runs, "pooled": pooled}


if __name__ == "__main__":
    summary = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
