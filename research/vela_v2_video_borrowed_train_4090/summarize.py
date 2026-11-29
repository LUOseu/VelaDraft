"""Reconcile actual video work, student timings and borrowed-KV holdout results."""

import gzip
import json
import math
from pathlib import Path
from statistics import mean, median


ARMS = ("serial-a", "packed-a", "packed-b", "serial-b")
WORK = ("id", "anchor_count", "available_anchors", "student_proposal_slots", "branch_rows", "reference_length", "video_tokens")


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as stream:
        return stream.read()


def summarize(raw):
    reference = heldout = None
    arms, evals, times = {}, {}, {}
    weights = {}
    for arm in ARMS:
        if int(read(raw, f"{arm}.train.exit")):
            raise ValueError(f"Training failed for {arm}.")
        mode = arm.split("-")[0]
        report = json.loads(read(raw, f"{arm}.train.json"))
        journal = [json.loads(line) for line in read(raw, f"{arm}.updates.jsonl").splitlines()]
        student = json.loads(read(raw, f"{arm}.student-ms.json"))
        run, opts = report["run"], report["run"]["options"]
        borrowed = opts["borrowed_visual_kv"]
        expected = {"target_layer_ids": [1, 17, 33], "visual_budget": 1024, "selection": "first_prefix_visual_rows"}
        if mode == "packed":
            expected["anchor_execution"] = "packed"
        if (report["stopped_at"] != 3 or report["references_per_update"] != 1 or len(student) != 3
                or report["stop_reason"] != "steps" or report["checkpoint_policy"] != "weights_only"
                or opts["objective"] != "on_policy_tv" or opts["teacher_mode"] != "tree"
                or opts["reference_source"] != "native_video" or opts["teacher_hidden_capture"] != "selected"
                or opts["teacher_mlp_chunk_rows"] != 8192 or borrowed != expected
                or [r["step"] for r in journal] != [1, 2, 3]
                or any(len(r["micro_batches"]) != 1 or not math.isfinite(r["grad_norm"]) for r in journal)
                or any(not math.isfinite(ms) or ms <= 0 for ms in student)):
            raise ValueError(f"Native video training recipe or measurements changed for {arm}.")
        micro = [r["micro_batches"][0] for r in journal]
        work = [tuple(r[field] for field in WORK) for r in micro]
        if any((r["video_tokens"], r["anchor_count"], r["branch_rows"], r["student_proposal_slots"])
               != (33792, 4, 8, 28) for r in micro):
            raise ValueError(f"The timed optimizer updates changed actual video or supervision work for {arm}.")
        normalized = {**run, "options": {**opts, "borrowed_visual_kv": {
            key: value for key, value in borrowed.items() if key != "anchor_execution"
        }}}
        if reference is None:
            reference = normalized, work
        if (normalized, work) != reference:
            raise ValueError(f"The target, parent, media or actual workload changed for {arm}.")

        update_seconds = [r["wall_seconds"] for r in journal]
        if not math.isclose(sum(update_seconds), report["completed_update_wall_seconds"]):
            raise ValueError(f"Per-step and cumulative optimizer timings disagree for {arm}.")
        times[arm] = (update_seconds[1:], student[1:])
        arms[arm] = {"update_seconds": update_seconds, "student_forward_ms": student,
                     "steady_update_p50_seconds": median(update_seconds[1:]), "steady_student_p50_ms": median(student[1:]),
                     "peak_allocated_gib": report["peak_allocated_bytes"] / (2**30)}
        weights[arm] = read(raw, f"{arm}.weights.sha256").split()[0]

        if arm.endswith("-a"):
            evaluated = json.loads(read(raw, f"{arm}.eval.json"))
            rows, summary = evaluated["samples"], evaluated["summary"]
            if (not evaluated["complete"] or evaluated["checkpoint_step"] != 3
                    or evaluated["checkpoint_sha256"] != weights[arm] or evaluated["borrowed_visual_kv"] != expected
                    or evaluated["training_panel_digest"] != run["dataset_sha256"] or len(rows) != 3
                    or any(not row["token_exact"] or not row["cache_geometry_verified"] or row["video_tokens"] != 16896
                           or row["tokens"] != row["ar_tokens"] or len(row["tokens"]) != 32
                           or set(row["draft_attention_backends"]) != {"shared_visual_triton"} for row in rows)):
                raise ValueError(f"The held-out rollout did not use the measured borrowed checkpoint for {arm}.")
            prompts = [{key: r[key] for key in ("id", "video_sha256", "frames_sha256", "prompt_ids_sha256", "ar_tokens")}
                       for r in rows]
            if heldout is None:
                heldout = prompts
            if prompts != heldout or any(row["video_sha256"] in evaluated["training_video_sha256"] for row in rows):
                raise ValueError(f"Held-out input or source disjointness changed for {arm}.")
            evals[arm] = {"al_progress_tokens_per_round": summary["al_progress_tokens_per_round"],
                          "exact_outputs": sum(len(row["tokens"]) for row in rows),
                          "first_rejections_per_slot": summary["first_rejections_per_slot"]}

    pooled = {}
    for mode in ("serial", "packed"):
        groups = [values for arm, values in times.items() if arm.startswith(mode)]
        pooled[mode] = {
            "mean_update_seconds": mean(value for group in groups for value in group[0]),
            "mean_student_forward_ms": mean(value for group in groups for value in group[1]),
        }
    speedup = {key: pooled["serial"][key] / pooled["packed"][key] for key in pooled["serial"]}
    return {"arms": arms, "order": ARMS, "weights_sha256": weights, "steady_pooled": pooled,
            "speedup": speedup, "heldout": evals}


if __name__ == "__main__":
    print(json.dumps(summarize(Path(__file__).with_name("raw")), indent=2, sort_keys=True, allow_nan=False))
