"""Recompute matched borrowed-KV optimizer windows and held-out rollouts."""

import gzip
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from research.vela_v2_borrowed_budget_4090.summarize import CONTROLS, contrast, metrics, rollout


ARMS = ("serial-a", "packed-a", "packed-b", "serial-b")
STEPS = 48
WARMUP = 8
WORK = ("id", "anchor_count", "available_anchors", "student_proposal_slots", "branch_rows", "reference_length")


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as stream:
        return stream.read()


def summarize(raw):
    reference = None
    controls, training, weights, updates = {}, {}, {}, {}
    for arm in ARMS:
        mode = arm.split("-")[0]
        report = json.loads(read(raw, f"{arm}.train.json"))
        config = json.loads(read(raw, f"{arm}.config.json"))
        journal = [json.loads(line) for line in read(raw, f"{arm}.updates.jsonl").splitlines()]
        run = report["run"]
        options = run["options"]
        borrowed = options["borrowed_visual_kv"]
        expected = {"target_layer_ids": [1, 17, 33], "visual_budget": 128, "selection": "first_prefix_image_rows"}
        if mode == "packed":
            expected["anchor_execution"] = "packed"
        if (borrowed != expected or report["stopped_at"] != STEPS or report["stop_reason"] != "steps"
                or report["references_per_update"] != 1 or report["checkpoint_policy"] != "weights_only"
                or options["objective"] != "on_policy_tv" or options["steps"] != STEPS or options["horizon"] != 7
                or options["anchors"] != 4 or options["branches"] != 2 or options["teacher_mode"] != "tree"
                or config["train"]["seed"] != 42 or config["train"]["lr"] != 2e-5
                or not config["train"]["optimizer_fused"] or [row["step"] for row in journal] != list(range(1, STEPS + 1))
                or any(len(row["micro_batches"]) != 1 or not math.isfinite(row["grad_norm"]) for row in journal)
                or not math.isclose(sum(row["wall_seconds"] for row in journal), report["completed_update_wall_seconds"])):
            raise ValueError(f"Training geometry or intended execution changed for {arm}.")
        signature = {**run, "options": {**options, "borrowed_visual_kv": {
            key: value for key, value in borrowed.items() if key != "anchor_execution"
        }}}
        micro = [row["micro_batches"][0] for row in journal]
        work = [tuple(row[key] for key in WORK) for row in micro]
        if any(row["branch_rows"] != 2 * row["anchor_count"] or row["student_proposal_slots"] != 7 * row["anchor_count"]
               for row in micro):
            raise ValueError(f"Unexpected actual branch or proposal count for {arm}.")
        if reference is None:
            reference = signature, config, work
        if (signature, config, work) != reference:
            raise ValueError(f"Matched configs, inputs or actual branch work changed for {arm}.")
        seconds = [row["wall_seconds"] for row in journal[WARMUP:]]
        current = micro[WARMUP:]
        controls[arm] = sum(seconds)
        actual_anchors = sum(row["anchor_count"] for row in current)
        weights[arm] = read(raw, f"{arm}.weights.sha256").split()[0]
        updates[arm] = [row["loss"] for row in micro]
        training[arm] = {
            "updates": STEPS - WARMUP, "window_seconds": controls[arm],
            "updates_per_second": len(seconds) / controls[arm], "update_p50_ms": 1000 * median(seconds),
            "process_seconds": float(read(raw, f"{arm}.wall")), "peak_allocated_gib": report["peak_allocated_bytes"] / 2**30,
            "anchored_forward_branches": sum(row["branch_rows"] for row in current),
            "anchor_count": actual_anchors, "student_forwards": actual_anchors if mode == "serial" else len(current),
        }
    ratios = {mode: 2 * (STEPS - WARMUP) / sum(controls[arm] for arm in ARMS if arm.startswith(mode))
              for mode in ("serial", "packed")}
    heldout, eval_signature, prompts = {}, None, None
    for arm in ("serial-a", "packed-a"):
        report = json.loads(read(raw, f"{arm}.rollout.json"))
        rows, runs = rollout(report, ("borrowed_kv",))
        signature = tuple(report[key] for key in CONTROLS)
        if eval_signature is None:
            eval_signature, prompts = signature, rows
        if (signature != eval_signature or prompts != rows or report["checkpoint"]["sha256"] != weights[arm]
                or report["checkpoint"]["step"] != STEPS):
            raise ValueError(f"The held-out counterfactual is not matched for {arm}.")
        heldout[arm] = runs["borrowed_kv"]
    return {"run_order": ARMS, "warmup_updates": WARMUP, "training": training, "weights_sha256": weights,
            "pooled_updates_per_second": ratios, "update_rate_change_pct": 100 * (ratios["packed"] / ratios["serial"] - 1),
            "max_abs_loss_difference": {suffix: max(abs(a - b) for a, b in zip(updates[f"serial-{suffix}"],
                                                                              updates[f"packed-{suffix}"]))
                                        for suffix in ("a", "b")},
            "heldout": {arm: metrics(rows) for arm, rows in heldout.items()},
            "heldout_packed_minus_serial": contrast([heldout["packed-a"]], [heldout["serial-a"]])}


if __name__ == "__main__":
    print(json.dumps(summarize(ROOT / "raw"), indent=2, sort_keys=True, allow_nan=False))
