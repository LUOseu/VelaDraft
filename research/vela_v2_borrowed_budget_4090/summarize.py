"""Audit matched visual budgets, adaptation compute and held-out acceptance."""

import gzip
import itertools
import json
import math
import random
from pathlib import Path
from statistics import quantiles


BASELINE_ARMS = ("projected_kv", "projected_budget", "borrowed_kv")
CONTROL_ARMS = ("projected_budget", "borrowed_sdpa", "borrowed_kv")
BORROWED_BACKENDS = {"borrowed_sdpa": "gathered_sdpa", "borrowed_kv": "shared_visual_triton"}
SEEDS = (42, 43)
MODES = ("off", "on")
CONTROLS = ("dataset", "identity", "config_file_sha256", "effective_config_sha256", "source_sha256",
            "device_name", "dtype", "torch", "cuda_runtime", "transformers", "block_size", "verification")


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as source:
        return source.read()


def rollout(report, arms, *, projected_backend="flex_attention"):
    if (not report["passed"] or not report["complete"] or tuple(report["arms"]) != arms
            or report["block_size"] != 8 or report["max_new_tokens"] != 32 or report["borrowed_visual_limit"] != 128
            or report["native_kv_target_layer_ids"] != [1, 17, 33]
            or report["warmup_pairs_per_prompt"] != 0 or report["measured_pairs_per_prompt"] != 1
            or len(report["samples"]) != 16 or len({row["id"] for row in report["samples"]}) != 16):
        raise ValueError("The expected full greedy panel or matched-budget settings were not executed.")
    results = {arm: [] for arm in arms}
    prompts = []
    for row in report["samples"]:
        pair, = row["pairs"]
        visual = row["prompt_visual_tokens"]
        retained = min(128, visual)
        text = row["prompt_tokens"] - visual
        if row["borrowed_visual_tokens"] != retained:
            raise ValueError(f"Unmatched visual budget for {row['id']}.")
        prompts.append({key: row[key] for key in ("id", "images", "prompt_tokens", "prompt_visual_tokens", "target_tokens")})
        for arm in arms:
            item = pair[arm]
            local_visual = {"projected_kv": visual, "projected_budget": retained}.get(arm, 0)
            rounds = item["acceptance_events"]
            per_slot = [(sum(event["accepted_tokens"] >= k for event in rounds),
                         sum(event["draft_tokens"] >= k for event in rounds)) for k in range(1, 8)]
            if (not item["token_exact"] or not item["cache_geometry_verified"] or item["tokens"] != row["target_tokens"]
                    or item["new_tokens"] != len(row["target_tokens"]) or item["new_tokens"] != 32
                    or item["verify_steps"] != len(rounds)
                    or item["first_draft_cache_rows"] != [text + local_visual + 8] * 3
                    or item["draft_attention_backends"] != [BORROWED_BACKENDS.get(arm, projected_backend)] * 3
                    or sum(event["accepted_tokens"] for event in rounds) != item["accepted_tokens"]):
                raise ValueError(f"Invalid parity, draft cache or acceptance trace for {row['id']}/{arm}.")
            results[arm].append((item["new_tokens"], len(rounds), per_slot))
    return prompts, results


def metrics(rows):
    tokens = sum(item[0] for item in rows)
    rounds = sum(item[1] for item in rows)
    accepted = [sum(item[2][k][0] for item in rows) for k in range(7)]
    offered = [sum(item[2][k][1] for item in rows) for k in range(7)]
    return {"new_tokens": tokens, "verify_steps": rounds, "al": tokens / rounds,
            "slot_accepted": accepted, "slot_opportunities": offered,
            "slot_acceptance": [a / n if n else None for a, n in zip(accepted, offered)]}


def contrast(treatment, control):
    rng = random.Random(20261129)
    # Match every resampled image across arms and across the fixed training seeds.
    images = range(len(treatment[0]))

    def estimate(arms, indices):
        items = [arm[i] for arm in arms for i in indices]
        return sum(row[0] for row in items) / sum(row[1] for row in items)

    def delta(indices):
        return estimate(treatment, indices) - estimate(control, indices)

    steps = [delta(rng.choices(images, k=len(images))) for _ in range(4000)]
    interval = quantiles(steps, n=40, method="inclusive")
    return {"al_delta": delta(images), "paired_image_95pct": [interval[0], interval[-1]]}


def verify_training(raw, key, reference, evaluated, mode, seed):
    summary = json.loads(read(raw, f"{key}.train.json"))
    config = json.loads(read(raw, f"{key}.config.json"))
    rows = [json.loads(row) for row in read(raw, f"{key}.updates.jsonl").splitlines()]
    seconds = sum(row["wall_seconds"] for row in rows)
    run = summary["run"]
    options = run["options"]
    batches = tuple(batch for row in rows for batch in row["micro_batches"])
    budget = {"target_layer_ids": [1, 17, 33], "visual_budget": 128, "selection": "first_prefix_image_rows"}
    if (summary["time_budget_seconds"] != 24 or summary["stop_reason"] != "time_budget"
            or not 24 <= seconds < 24 + rows[-1]["wall_seconds"] or not 0 < len(rows) < 256
            or not math.isclose(seconds, summary["completed_update_wall_seconds"])
            or summary["stopped_at"] != len(rows) or evaluated["checkpoint"]["step"] != len(rows)
            or reference["checkpoint"]["sha256"] != run["draft_checkpoint_sha256"]
            or reference["checkpoint"]["sha256"] == evaluated["checkpoint"]["sha256"]
            or summary["checkpoint_policy"] != "weights_only" or summary["references_per_update"] != 1
            or options["steps"] != 256 or options["anchors"] != 4 or options["horizon"] != 7 or options["branches"] != 2
            or options["borrowed_visual_kv"] != budget or options["objective"] != f"{mode}_policy_tv"
            or config["train"]["seed"] != seed or config["train"]["lr"] != 2e-5
            or not config["train"]["optimizer_fused"]
            or any(len(row["micro_batches"]) != 1 for row in rows)
            or any(batch["branch_rows"] != (2 * batch["anchor_count"] if mode == "on" else 0)
                   or batch["student_proposal_slots"] != 7 * batch["anchor_count"] for batch in batches)
            or [row["step"] for row in rows] != list(range(1, len(rows) + 1))):
        raise ValueError(f"Training run identity or synchronized budget changed for {key}.")
    return ({"updates": len(rows), "update_seconds": seconds, "wall_seconds": float(read(raw, f"{key}.train.wall")),
             "peak_allocated_gib": summary["peak_allocated_bytes"] / 2**30,
             "teacher_branch_rows": sum(batch["branch_rows"] for batch in batches),
             "student_proposal_slots": sum(batch["student_proposal_slots"] for batch in batches),
             "last_loss": batches[-1]["loss"], "weights_sha256": evaluated["checkpoint"]["sha256"]},
            [batch["id"] for batch in batches], run["dataset_sha256"])


def summarize(raw):
    data = json.loads(read(raw, "data-audit.json"))
    if (data["regenerated_validation_image_overlap"] or data["train_validation_image_overlap"]
            or data["regenerated_rows"] != 64 or data["selected_image_count"] != 16):
        raise ValueError("Expected independent prepared and regenerated media.")
    baseline = json.loads(read(raw, "baseline.rollout.json"))
    prompts, release = rollout(baseline, BASELINE_ARMS)
    control = json.loads(read(raw, "representation-control.rollout.json"))
    control_prompts, controlled = rollout(control, CONTROL_ARMS, projected_backend="sdpa")
    if (control_prompts != prompts or control["checkpoint"]["sha256"] != baseline["checkpoint"]["sha256"]
            or any(control[key] != baseline[key] for key in CONTROLS if key != "source_sha256")):
        raise ValueError("The borrowed SDPA control changed the workload, checkpoint or runtime.")
    training, adapted, contrasts = {}, {}, {}
    dataset = None
    for seed in SEEDS:
        previous_ids = None
        for mode in MODES:
            key = f"{mode}-{seed}"
            evaluated = json.loads(read(raw, f"{key}.rollout.json"))
            if any(evaluated[name] != baseline[name] for name in CONTROLS):
                raise ValueError(f"Evaluation settings or target changed for {key}.")
            adapted_prompts, runs = rollout(evaluated, ("borrowed_kv",))
            if adapted_prompts != prompts:
                raise ValueError(f"Held-out workloads changed for {key}.")
            adapted[key] = runs["borrowed_kv"]
            training[key], ids, identity = verify_training(raw, key, baseline, evaluated, mode, seed)
            if previous_ids is not None and any(a != b for a, b in zip(previous_ids, ids)):
                raise ValueError(f"Training order changed across objectives at seed {seed}.")
            if dataset is not None and dataset != identity:
                raise ValueError("Continuation datasets changed across training arms.")
            previous_ids, dataset = ids, identity
        contrasts[f"on_minus_off_{seed}"] = contrast([adapted[f"on-{seed}"]], [adapted[f"off-{seed}"]])
    matched, borrowed = release["projected_budget"], release["borrowed_kv"]
    pooled = {mode: [adapted[f"{mode}-{seed}"] for seed in SEEDS] for mode in MODES}
    contrasts.update(projected_budget_minus_full=contrast([matched], [release["projected_kv"]]),
                     borrowed_minus_projected_budget=contrast([borrowed], [matched]),
                     borrowed_sdpa_minus_projected=contrast([controlled["borrowed_sdpa"]], [controlled["projected_budget"]]),
                     borrowed_triton_minus_sdpa=contrast([controlled["borrowed_kv"]], [controlled["borrowed_sdpa"]]),
                     on_minus_off=contrast(pooled["on"], pooled["off"]))
    for mode in MODES:
        contrasts[f"{mode}_minus_published_borrowed"] = contrast(pooled[mode], [borrowed] * len(SEEDS))
    return {"eval_images": len(prompts), "active_budget_images": sum(p["prompt_visual_tokens"] > 128 for p in prompts),
            "continued_weights": training, "baseline": {arm: metrics(rows) for arm, rows in release.items()},
            "representation_control": {arm: metrics(rows) for arm, rows in controlled.items()},
            "adapted": {arm: metrics(rows) for arm, rows in adapted.items()}, "contrasts": contrasts,
            "adapted_pooled": {mode: metrics(list(itertools.chain.from_iterable(arms))) for mode, arms in pooled.items()}}


if __name__ == "__main__":
    print(json.dumps(summarize(Path(__file__).with_name("raw")), indent=2, sort_keys=True, allow_nan=False))
