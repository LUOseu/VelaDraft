"""Verify and compare matched multi-seed DFlash training and acceptance."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_time_frontier_4090.summarize import _holdout, _read, _rows, visual_round_counts


ARMS = ("full", "cheap", "ht")
SEEDS = {42: 101, 73: 211, 104: 307}
METRICS = ("q4_reached_acceptance", "q4_fixed_coverage", "mal")
PROVENANCE = (
    "parent_checkpoint_sha256", "parent_step", "feature_source_digest", "contract_sha256", "config_sha256",
    "worktree_source_sha256", "host_threads", "torch", "device", "device_name",
)
COUNTS = ("q4_accepted", "q4_reached", "q4_positions", "generated", "rounds")


def verify_sample(row, prompt, cutoff):
    canonical = [token["answer_id"] for token in prompt["tokens"]]
    events = row["acceptance_events"]
    if (row["prompt_ids_sha256"] != prompt["image_prompt_sha256"]
            or row["target_tokens"] != canonical or row["spec_tokens"] != canonical
            or not row["equivalent"] or row["new_tokens"] != len(canonical)
            or len(events) != row["verify_steps"]
            or sum(event["accepted_tokens"] for event in events) != row["accepted_tokens"]):
        raise ValueError(f"Evaluator changed prompt, target tokens or round accounting for {row['id']}.")
    scores = [token["kl_image_to_text"] for token in prompt["tokens"]]
    counts = visual_round_counts(events, scores, cutoff=cutoff)
    q4 = {pos for pos, score in enumerate(scores) if score >= cutoff}
    reached = set()
    accepted = set()
    for event in events:
        start = event["generated_position"]
        end = min(start + event["accepted_tokens"], len(canonical))
        offered_end = min(start + event["draft_tokens"], len(canonical))
        accepted.update(q4.intersection(range(start, end)))
        reached.update(q4.intersection(range(start, end + int(end < offered_end))))
    if len(accepted) != counts["q4_accepted"] or len(reached) != counts["q4_reached"]:
        raise ValueError(f"Position and event accounting disagree for {row['id']}.")
    counts.update(q4_positions=len(q4), generated=len(canonical), rounds=len(events))
    return counts, accepted, reached


def metrics(counts):
    return {
        "q4_reached_acceptance": counts["q4_accepted"] / counts["q4_reached"],
        "q4_fixed_coverage": counts["q4_accepted"] / counts["q4_positions"],
        "mal": counts["generated"] / counts["rounds"],
    }


def add(rows):
    total = Counter()
    for counts, _, _ in rows:
        total.update(counts)
    return total


def timing(steps):
    durations = defaultdict(list)
    for row in steps:
        for stage in row["stages"]:
            durations[stage["name"]].append(stage["seconds"])
    return {
        "update_p50_ms": 1000 * statistics.median(row["update_wall_s"] for row in steps),
        "clip_optimizer_p50_ms": 1000 * statistics.median(row["clip_optimizer_wall_s"] for row in steps),
        "passes": {name: {"count": len(values), "p50_ms": 1000 * statistics.median(values)}
                   for name, values in durations.items()},
    }


def bootstrap(population, treatment, baseline, draws=4000):
    """Resample shared seed IDs and shared image IDs across both arms."""
    rng = random.Random(20261129)
    seeds = tuple(population)
    images = tuple(population[seeds[0]][baseline])
    distribution = {key: [] for key in METRICS}
    for _ in range(draws):
        sampled_seeds = rng.choices(seeds, k=len(seeds))
        sampled_images = rng.choices(images, k=len(images))
        totals = {}
        for arm in (treatment, baseline):
            total = dict.fromkeys(COUNTS, 0)
            for seed in sampled_seeds:
                samples = population[seed][arm]
                for image in sampled_images:
                    counts = samples[image][0]
                    for key in COUNTS:
                        total[key] += counts[key]
            totals[arm] = total
        if any(not totals[arm]["q4_reached"] for arm in totals):
            continue
        values = {arm: metrics(counts) for arm, counts in totals.items()}
        for key in METRICS:
            distribution[key].append(values[treatment][key] - values[baseline][key])
    quantiles = {key: statistics.quantiles(deltas, n=40, method="inclusive")
                 for key, deltas in distribution.items()}
    return {key: [values[0], values[-1]] for key, values in quantiles.items()}


def summarize(raw, holdout):
    prompts, cutoff, panel = _holdout(holdout)
    readings = {}
    population = {}
    reference = None
    train_ids = None
    eval_identity = None
    for seed, draw_seed in SEEDS.items():
        per_arm = {}
        population[seed] = {}
        updates_by_arm = {}
        for arm in ARMS:
            label = f"s{seed}-{arm}"
            with gzip.open(raw / f"{label}-exit.txt.gz", "rt") as source:
                if int(source.read()) != 0:
                    raise ValueError(f"Job {label} exited unsuccessfully.")
            run = _read(raw, f"{label}-result")
            steps = _rows(raw, f"{label}-updates")
            summary = run["summary"]
            if (run["seed"] != seed or run["arm"] != arm or run["parent_step"] != 75000
                    or run["draw_seed"] != (draw_seed if arm == "ht" else None)
                    or run["attention"]["effective_backends"] != ["vela_attn_triton"]
                    or run["attention"]["fallback_reasons"]
                    or run["moment_every"] != 32 or run["active_seconds_limit"] != 48
                    or summary["stop_reason"] != "active_seconds" or summary["active_wall_s"] < 48
                    or len(steps) != summary["updates_completed"] or len(steps) < 2
                    or [row["update"] for row in steps] != list(range(1, len(steps) + 1))
                    or steps[-2]["active_wall_s"] >= 48
                    or not math.isclose(steps[-1]["active_wall_s"], summary["active_wall_s"], abs_tol=1e-9)
                    or not math.isclose(sum(row["update_wall_s"] for row in steps)
                                        + sum(row["wall_s"] for row in run["skipped"]),
                                        summary["active_wall_s"], abs_tol=1e-9)
                    or [row["update"] for row in steps if "vhat_mean" in row] != list(range(32, len(steps) + 1, 32))):
                raise ValueError(f"Invalid training budget or trace in {label}.")
            if (run["optimizer"]["lr"] != 2e-5 or run["optimizer"]["max_grad_norm"] != 1.
                    or run["image_fraction"] != .5 or run["anchor_fraction"] != .5
                    or run["config"]["train"].pop("seed") != seed):
                raise ValueError(f"Unexpected training settings in {label}.")
            signature = {name: run[name] for name in PROVENANCE}
            signature.update(config=run["config"], optimizer=run["optimizer"])
            if reference is None:
                reference = signature
            if signature != reference:
                raise ValueError(f"Paired training controls were changed in {label}.")
            updates_by_arm[arm] = steps
            observed_ids = {image for row in steps for image in row["sample_ids"]}
            if train_ids is None:
                train_ids = observed_ids
            if len(train_ids) != 64 or observed_ids != train_ids or observed_ids.intersection(prompts):
                raise ValueError(f"The training and evaluation partitions changed in {label}.")

            evaluation = _read(raw, f"{label}-eval")
            observations = _rows(raw, f"{label}-samples")
            if eval_identity is None:
                eval_identity = evaluation["identity"]
            if (set(evaluation["runs"]) != {"ckpt_final.pt"}
                    or evaluation["runs"]["ckpt_final.pt"]["checkpoint_step"] != len(steps)
                    or evaluation["equivalence_check"]["verification"] != "sequential"
                    or not evaluation["equivalence_check"]["token_exact"] or evaluation["identity"] != eval_identity
                    or len(observations) != len(prompts) or {row["id"] for row in observations} != set(prompts)):
                raise ValueError(f"Evaluation controls were changed in {label}.")
            samples = {row["id"]: verify_sample(row, prompts[row["id"]], cutoff) for row in observations}
            population[seed][arm] = samples
            with gzip.open(raw / f"{label}-train.wall.gz", "rt") as source:
                process_wall_s = float(source.read())
            per_arm[arm] = {
                "training": summary, "checkpoint_sha256": run["checkpoint_sha256"], "exact_samples": len(samples),
                "training_process_wall_s": process_wall_s, "timing": timing(steps),
                "counts": (total := add(samples.values())), "metrics": metrics(total),
            }
        common = min(map(len, updates_by_arm.values()))
        reference_steps = updates_by_arm["full"][:common]
        for arm, steps in updates_by_arm.items():
            if any((a["dataset_indices"], a["sample_ids"], a["logical_anchors"])
                   != (b["dataset_indices"], b["sample_ids"], b["logical_anchors"])
                   for a, b in zip(reference_steps, steps[:common], strict=True)):
                raise ValueError(f"Training samples or anchors changed at seed {seed}, arm {arm}.")
            moment_step = common // 32 * 32
            if moment_step:
                last = steps[moment_step - 1]
                per_arm[arm]["shared_step_moments"] = {
                    "step": moment_step,
                    **{field: last[field] for field in ("mhat_rms", "vhat_mean", "adam_denominator_mean")},
                }
        readings[seed] = {"shared_steps": common, "arms": per_arm}

    pooled = {}
    for arm in ARMS:
        total = add(row for seed in SEEDS for row in population[seed][arm].values())
        pooled[arm] = {"counts": total, "metrics": metrics(total)}
    comparisons = {}
    for treatment, baseline in (("ht", "full"), ("ht", "cheap"), ("cheap", "full")):
        common_reach = Counter()
        for seed in SEEDS:
            for image in prompts:
                _, a_accepted, a_reached = population[seed][treatment][image]
                _, b_accepted, b_reached = population[seed][baseline][image]
                shared = a_reached & b_reached
                common_reach.update(reached=len(shared), treatment_accepted=len(a_accepted & shared),
                                    baseline_accepted=len(b_accepted & shared))
        comparisons[f"{treatment}_minus_{baseline}"] = {
            "pooled_delta": {key: pooled[treatment]["metrics"][key] - pooled[baseline]["metrics"][key] for key in METRICS},
            "bootstrap_95pct": bootstrap(population, treatment, baseline),
            "common_q4_positions": common_reach,
        }
    return {"panel": panel, "controls": reference, "train_ids": sorted(train_ids),
            "by_seed": readings, "pooled": pooled, "comparisons": comparisons}


def summarize_merge(raw, controls):
    run = _read(raw, "merge-comparison")
    rows = run["rows"]
    if (run["checkpoint_sha256"] != controls["parent_checkpoint_sha256"]
            or run["feature_digest"] != controls["feature_source_digest"]
            or run["contract_sha256"] != controls["contract_sha256"]
            or run["config"]["train"]["lr"] != 0.
            or [r["step"] for r in rows] != list(range(1, 15))
            or [r["step"] for r in rows if r["warmup"]] != [1, 2]):
        raise ValueError("Invalid controls for the fixed-weight merged-pass comparison.")
    for row in rows:
        before, after = row["separate"], row["merged"]
        if (before["draw"] != after["draw"] or not before["draw"]["selected"]
                or before["logical_decay_denominator"] != after["logical_decay_denominator"]
                or len(before["stages"]) != 2 * len(after["stages"]) - 1
                or any(stage["name"] == "cheap_correction" for stage in after["stages"])):
            raise ValueError(f"Comparison changed the paired draw or executed unexpected work at step {row['step']}.")
    timed = rows[2:]
    report = {}
    for arm in ("separate", "merged"):
        readings = [row[arm] for row in timed]
        values = {
            "update_ms_p50": 1000 * statistics.median(row["wall_s"] for row in readings),
            "gradient_ms_p50": 1000 * statistics.median(row["gradient_wall_s"] for row in readings),
            "max_peak_bytes": max(row["peak_allocated_bytes"] for row in readings),
            "physical_passes": sum(len(row["stages"]) for row in readings),
        }
        if values != run["summary"][arm]:
            raise ValueError(f"Unexpected timing or work rollup for {arm}.")
        report[arm] = values
    errors = [row["error"] for row in timed]
    return {"timed_batches": len(timed), "arms": report,
            "max_gradient_relative_l2": max(row["preclip_relative_l2"] for row in errors),
            "min_postclip_cosine": min(row["postclip_cosine"] for row in errors)}


def summarize_merge_learning(raw, holdout, controls):
    label = "s42-ht-merged"
    with gzip.open(raw / f"{label}-exit.txt.gz", "rt") as source:
        if int(source.read()) != 0:
            raise ValueError("Merged-pass learning did not exit successfully.")
    before = _rows(raw, "s42-ht-updates")
    after = _rows(raw, f"{label}-updates")
    run = _read(raw, f"{label}-result")
    summary = run["summary"]
    evaluation = _read(raw, f"{label}-eval")
    identity_fields = tuple(field for field in PROVENANCE if field != "worktree_source_sha256")
    if (not run["merged_cheap_passes"] or run["arm"] != "ht" or run["seed"] != 42 or run["draw_seed"] != 101
            or any(run[field] != controls[field] for field in identity_fields)
            or run["optimizer"] != controls["optimizer"]
            or run["attention"]["effective_backends"] != ["vela_attn_triton"]
            or run["attention"]["fallback_reasons"]
            or run["config"]["train"].pop("seed") != 42 or run["config"] != controls["config"]
            or run["active_seconds_limit"] != 48 or run["moment_every"] != 32
            or summary["stop_reason"] != "active_seconds" or summary["active_wall_s"] < 48
            or len(after) != summary["updates_completed"] or after[-2]["active_wall_s"] >= 48
            or evaluation["runs"]["ckpt_final.pt"]["checkpoint_step"] != len(after)
            or not evaluation["equivalence_check"]["token_exact"]
            or evaluation["equivalence_check"]["verification"] != "sequential"):
        raise ValueError("Merged-pass learning did not follow the matched seed-42 protocol.")
    fields = ("dataset_indices", "sample_ids", "logical_anchors", "draw")
    common = min(len(before), len(after))
    for a, b in zip(before[:common], after[:common], strict=True):
        if any(a[field] != b[field] for field in fields):
            raise ValueError(f"Paired merged-pass learning inputs changed at step {b['update']}.")
    prompts, cutoff, _ = _holdout(holdout)
    samples = _rows(raw, f"{label}-samples")
    if len(samples) != len(prompts) or {sample["id"] for sample in samples} != set(prompts):
        raise ValueError("Merged-pass learning evaluated a different held-out panel.")
    total = add(verify_sample(row, prompts[row["id"]], cutoff) for row in samples)
    return {"shared_steps": common, "training": summary, "timing": timing(after),
            "checkpoint_sha256": run["checkpoint_sha256"], "exact_samples": len(samples),
            "counts": total, "metrics": metrics(total)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.raw, args.holdout)
    result["merged_passes"] = summarize_merge(args.raw, result["controls"])
    result["merged_passes"]["learning"] = summarize_merge_learning(args.raw, args.holdout, result["controls"])
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
