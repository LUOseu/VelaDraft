"""Recompute the paired DFlash2 continuation and selector evidence."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean, median, quantiles
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.benchmark_sampling import summarize_run
from vlm_dflash.eval.sampling import OCRBENCH_V1, Reference, request_image_groups, score_pair
from vlm_dflash.eval.slot_oracle import summarize_oracle

PANELS = ("allava", "ocrbench")
STAGES = ("published", "stage1", "stage2_off", "stage2_off_time", "stage2_on")
TRAINED = (*STAGES[1:], "visual_edr_smoke")


def read(raw, name, suffix="json"):
    with gzip.open(raw / f"{name}.{suffix}.gz", "rt") as source:
        return [json.loads(line) for line in source] if suffix == "jsonl" else json.load(source)


def training(raw, parameter_changes, checkpoint_hashes):
    summary = {}
    logs = {}
    for stage in TRAINED:
        run = read(raw, f"{stage}-summary")
        updates = read(raw, f"{stage}-updates", "jsonl")
        batches = [batch for update in updates for batch in update["micro_batches"]]
        assert [update["step"] for update in updates] == list(range(1, run["stopped_at"] + 1))
        assert run["updates"] == len(updates) and run["end"] == updates[-1]
        assert sum(update["wall_seconds"] for update in updates) == run["completed_update_wall_seconds"]
        assert run["peak_allocated_bytes"] == max(update["peak_allocated_bytes"] for update in updates)
        options = run["run"]["options"]
        weights = parameter_changes[stage]
        assert weights["algorithm"] == "dflash2" and weights["step"] == len(updates)
        assert weights["recorded_parent_sha256"] == checkpoint_hashes[weights["parent"]]
        assert run["run"]["draft_checkpoint_sha256"] == weights["recorded_parent_sha256"]
        assert weights["objective_profile"] == run["objective"] == options["objective"]
        assert weights["proposal_policy"] == run["proposal_policy"]
        assert all(0 < tensor["changed"] <= tensor["coordinates"] for tensor in weights["tensors"].values())
        branches = sum(batch["branch_rows"] for batch in batches)
        slots = sum(batch["student_proposal_slots"] for batch in batches)
        if stage == "stage2_on":
            assert all(batch["branch_rows"] == batch["anchor_count"] * options["branches"] for batch in batches)
        else:
            assert branches == 0
        rows = sum(batch.get("selector_rows", 0) for batch in batches)
        saturated = sum(batch.get("selector_saturated_rows", 0) for batch in batches)
        assert 0 <= saturated <= rows
        if stage != "visual_edr_smoke":
            assert rows == slots * (options["branches"] if stage == "stage2_on" else 1)
        summary[stage] = {
            "parent_checkpoint_sha256": weights["recorded_parent_sha256"],
            "checkpoint_sha256": checkpoint_hashes[stage],
            "shared_dataset_sha256": run["run"]["dataset_sha256"],
            "config_sha256": run["run"]["config_sha256"],
            "objective": run["objective"],
            "options": options,
            "updates": len(updates),
            "updates_wall_seconds": run["completed_update_wall_seconds"],
            "stop_reason": run["stop_reason"],
            "time_budget_seconds": run["time_budget_seconds"],
            "time_budget_overshoot_seconds": run["time_budget_overshoot_seconds"],
            "peak_allocated_bytes": run["peak_allocated_bytes"],
            "student_token_slots": slots,
            "target_branch_rows": branches,
            "preclip_grad_norm_mean": mean(update["grad_norm"] for update in updates),
            "selector_rows": rows,
            "selector_saturated_rows": saturated,
            "saturated_fraction": saturated / rows if rows else None,
            "mean_target_candidate_mass": (
                sum(batch["selector_mean_target_candidate_mass"] * batch["selector_rows"] for batch in batches) / rows
                if rows else None
            ),
            "mean_visual_edr_rounds": (
                mean(batch["conditional_rounds"] for batch in batches) if stage == "visual_edr_smoke" else None
            ),
        }
        logs[stage] = updates
    assert len({item["shared_dataset_sha256"] for item in summary.values()}) == 1
    on, off, off_time = (summary[name] for name in ("stage2_on", "stage2_off", "stage2_off_time"))
    for row in (on, off, off_time):
        assert row["parent_checkpoint_sha256"] == checkpoint_hashes["stage1"]
        assert row["config_sha256"] == on["config_sha256"]
    assert on["updates"] == off["updates"]
    assert off_time["time_budget_seconds"] == on["updates_wall_seconds"]
    assert 0 <= off_time["time_budget_overshoot_seconds"] <= logs["stage2_off_time"][-1]["wall_seconds"]

    def reference_trace(updates):
        return [(row["cursor"], row["lr"], [(b["id"], b["anchor_count"]) for b in row["micro_batches"]])
                for row in updates]

    for control in ("stage2_off", "stage2_off_time"):
        paired = min(len(logs["stage2_on"]), len(logs[control]))
        assert reference_trace(logs["stage2_on"][:paired]) == reference_trace(logs[control][:paired])
        summary[control]["matched_reference_updates_with_stage2_on"] = paired
    return summary


def paired_mal(baseline, treatment, *, resamples=4000, seed=42):
    paired = [(a["deployed_greedy"], b["deployed_greedy"]) for a, b in zip(baseline, treatment, strict=True)]

    def difference(rows):
        before, after = zip(*rows, strict=True)
        return (sum(row["new_tokens"] for row in after) / sum(row["verify_steps"] for row in after)
                - sum(row["new_tokens"] for row in before) / sum(row["verify_steps"] for row in before))

    rng = Random(seed)
    draws = [difference(rng.choices(paired, k=len(paired))) for _ in range(resamples)]
    percentiles = quantiles(draws, n=200, method="inclusive")
    return {
        "delta_progress_tokens_per_round": difference(paired),
        "prompt_bootstrap_95_ci": [percentiles[4], percentiles[194]],
        "resamples": resamples,
        "seed": seed,
        "paired_prompts": len(paired),
    }


def _coordinates(records, history):
    return {(row["id"], anchor["generated_anchor_index"], slot["slot"]): slot
            for row in records for anchor in row["anchors"] for slot in anchor[history]}


def paired_slot_changes(baseline, treatment):
    by_history = {}
    keys = ("one_minus_tv", "selector_one_minus_tv", "target_candidate_mass", "trunk_topK_hit", "selector_hit")
    for history in ("teacher_forced", "self_draft"):
        before, after = (_coordinates(rows, history) for rows in (baseline, treatment))
        common = sorted(before.keys() & after.keys())
        by_history[history] = {"common_coordinates": len(common)}
        for key in keys:
            a, b = (mean(rows[coordinate][key] for coordinate in common) for rows in (before, after))
            by_history[history][key] = {"baseline": a, "treatment": b, "delta": b - a}
    return by_history


def oracle_panel(raw, panel, metadata, checkpoint_hashes, disjointness):
    data = read(raw, f"{panel}-oracle")
    assert data["algorithm"] == "dflash2"
    expected = data["panel"]["selected_row_ids"]
    assert metadata["panel_sha256"] == data["panel"]["rows_sha256"]
    assert [sample["id"] for sample in metadata["samples"]] == expected
    assert len(expected) == disjointness["unique_decoded_images"]
    assert disjointness["overlapping_decoded_images_against_64_row_training"] == 0
    by_stage = {}
    for stage, sha in checkpoint_hashes.items():
        if stage not in STAGES:
            continue
        result = data["checkpoints"][stage]
        records = result["records"]
        assert [row["id"] for row in records] == expected and result["sha256"] == sha
        assert result["actual_top_k"] == 16 and result["target_identity_verified"]
        published = data["checkpoints"]["published"]["records"]
        for row, ref in zip(records, published, strict=True):
            assert row["prompt_ids_sha256"] == ref["prompt_ids_sha256"]
            assert row["target_greedy_ids"] == ref["target_greedy_ids"]
            assert row["deployed_greedy"]["token_exact"] == (
                row["deployed_greedy"]["generated_ids"] == row["target_greedy_ids"]
            )
            for anchor in row["anchors"]:
                for history in ("teacher_forced", "self_draft"):
                    assert all(0 <= slot["selector_one_minus_tv"] <= slot["target_candidate_mass"]
                               for slot in anchor[history])
        oracle, greedy = summarize_oracle(records, block_size=data["block_size"])
        assert oracle == result["oracle_summary"] and greedy == result["deployed_greedy"]
        forced_slots = [slot for row in records for anchor in row["anchors"] for slot in anchor["teacher_forced"]]
        by_stage[stage] = {
            "oracle": oracle, "greedy": greedy,
            "literal_exact_prompts": sum(row["deployed_greedy"]["generated_ids"] == row["target_greedy_ids"]
                                         for row in records),
            "teacher_forced_argmax_matches_reference": {
                "matches": sum(slot["target_matches_reference"] for slot in forced_slots),
                "positions": len(forced_slots),
            },
        }
    comparisons = {}
    pairs = (("published", "stage1"), ("stage1", "stage2_on"), ("stage2_off", "stage2_on"),
             ("stage2_off_time", "stage2_on"))
    for baseline, treatment in pairs:
        before, after = (data["checkpoints"][stage]["records"] for stage in (baseline, treatment))
        comparisons[f"{treatment}_vs_{baseline}"] = {
            "greedy": paired_mal(before, after),
            "oracle": paired_slot_changes(before, after),
        }
    return {"data": data["panel"], "by_stage": by_stage, "comparisons": comparisons}


def sampling(raw, checkpoint_hash, panel, metadata):
    data = read(raw, "ocrbench-sampling")
    assert data["complete"] and data["checkpoint"]["sha256"] == checkpoint_hash
    assert data["data"]["panel_sha256"] == panel["data"]["panel_sha256"]
    refs = data["references"]
    assert refs["metric_id"] == OCRBENCH_V1 and refs["sha256"] == metadata["references_sha256"]
    requests = data["requests"]
    for request in requests:
        ref = request["reference"]
        reference = Reference(ref["task"], tuple(ref["answers"]), ref["dataset_name"])
        assert sorted((pair["temperature"], pair["seed"]) for pair in request["pairs"]) == sorted(
            (temperature, seed) for temperature in data["temperatures"] for seed in data["seeds"]
        )
        for pair in request["pairs"]:
            before = [pair[arm]["reference_score"] for arm in ("target_only", "drafter")]
            score_pair(pair, reference, metric=OCRBENCH_V1)
            assert before == [pair[arm]["reference_score"] for arm in ("target_only", "drafter")]
            assert pair["token_exact"] == (pair["target_only"]["tokens"] == pair["drafter"]["tokens"])
    args = SimpleNamespace(seeds=data["seeds"], temperatures=data["temperatures"],
                           bootstrap_resamples=refs["bootstrap_resamples"], bootstrap_seed=refs["bootstrap_seed"],
                           references=True)
    groups = request_image_groups([(request, request["images"]) for request in requests])
    result = summarize_run(requests, args, data["checkpoint"]["block_size"], request_groups=groups)
    assert result == data["summary"]
    return {"scorer": OCRBENCH_V1, "seeds": data["seeds"], "by_temperature": result}


def branch_teacher(raw, checkpoint_hash, reference_hash):
    data = read(raw, "teacher-shared")
    assert data["algorithm"] == "dflash2" and data["proposal_rule"] == "dflash2_candidate_selector"
    assert data["checkpoint_sha256"] == checkpoint_hash and data["reference_sha256"] == reference_hash
    modes = ("literal", "serial", "tree")
    samples = data["samples"]
    assert len(samples) == data["images"]
    for sample in samples:
        paths = list(zip(sample["anchors"], sample["proposal_tokens"], strict=True))
        assert sample["unshared_suffix_tokens"] == sum(len(path) - 1 for _, path in paths)
        assert sample["tree_nodes"] == len({(a, *path[:depth]) for a, path in paths
                                           for depth in range(1, len(path))})
        assert len(sample["pairs"]) == data["arguments"]["repeats"]
        for pair in sample["pairs"]:
            assert sorted(pair["order"]) == sorted(modes)
            assert pair["literal"]["vision_forward_calls"] == len(paths)
            assert pair["tree"]["vision_forward_calls"] == pair["serial"]["vision_forward_calls"] == 1
    result = {}
    for mode in modes:
        timed = [pair[mode] for sample in samples for pair in sample["pairs"]]
        parity = [sample["parity"][mode] for sample in samples]
        result[mode] = {
            "total_wall_seconds": sum(row["combined_s"] for row in timed),
            "median_wall_ms": 1000 * median(row["combined_s"] for row in timed),
            "vision_forward_calls": sum(row["vision_forward_calls"] for row in timed),
            "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in timed),
            "argmax_matches": sum(row["head_argmax_equal"] for row in parity),
            "argmax_slots": sum(row["head_slots"] for row in parity),
            "max_hidden_relative_l2": max(row["relative_l2_hidden"] for row in parity),
        }
        saved = data["summary"][mode]
        assert result[mode]["total_wall_seconds"] == saved["combined_s"]
        assert result[mode]["vision_forward_calls"] == saved["vision_forward_calls"]
        assert result[mode]["argmax_matches"] == saved["argmax_equal"]
    assert data["passed"] == all(
        row["max_hidden_relative_l2"] <= data["relative_l2_tolerance"] for row in result.values()
    )
    return {
        "images": len(samples),
        "timed_windows": sum(len(sample["pairs"]) for sample in samples),
        "unshared_suffix_tokens": sum(sample["unshared_suffix_tokens"] for sample in samples),
        "tree_nodes": sum(sample["tree_nodes"] for sample in samples),
        "by_mode": result,
        "literal_over_tree_time": result["literal"]["total_wall_seconds"] / result["tree"]["total_wall_seconds"],
        "serial_over_tree_time": result["serial"]["total_wall_seconds"] / result["tree"]["total_wall_seconds"],
    }


def verify_export(raw, checkpoints, policy):
    result = read(raw, "export-verification")
    assert result["checkpoint_sha256"] == checkpoints["stage2_on"]
    assert result["parent_checkpoint_sha256"] == checkpoints["stage1"]
    assert result["proposal_policy"] == policy
    for name in ("algorithm.json", "training_manifest.json", "model_card.md"):
        with gzip.open(raw / f"export-{name}.gz", "rb") as source:
            assert sha256(source.read()).hexdigest() == result["checksums"][name]
    return result


def summarize(raw):
    common = raw.parent.parent / "vela_v2_external_4090" / "raw"
    published = read(common, "dflash2-source")
    overlap = read(common, "external-pilot-overlap")
    with gzip.open(raw / "checkpoints.sha256.gz", "rt") as source:
        checkpoints = {Path(path).stem: digest for digest, path in (line.split() for line in source)}
    checkpoints = {"published": published["checkpoint"]["lfs"]["sha256"], **checkpoints}
    with gzip.open(raw / "inputs.sha256.gz", "rt") as source:
        assert dict((Path(path).name, digest) for digest, path in (line.split() for line in source))[
            "target_data.jsonl"
        ] == overlap["training_rows_sha256"]
    assert set(checkpoints) == set(STAGES) | {"visual_edr_smoke"}
    weights = read(raw, "parameter-changes")
    train = training(raw, weights, checkpoints)
    panels = {
        panel: oracle_panel(raw, panel, read(common, f"{panel}-meta"), checkpoints, overlap["panels"][panel])
        for panel in PANELS
    }
    return {
        "format": "vela-v2-dflash2-continuation-4090-v1",
        "runtime": read(raw, "runtime"),
        "published_checkpoint": published,
        "external_panel_image_disjointness": overlap,
        "training": train,
        "parameter_changes": weights,
        "branch_teacher": branch_teacher(raw, checkpoints["stage1"], overlap["training_rows_sha256"]),
        "oracle": panels,
        "ocrbench_sampling": sampling(raw, checkpoints["stage2_on"], panels["ocrbench"], read(common, "ocrbench-meta")),
        "export": verify_export(raw, checkpoints, weights["stage2_on"]["proposal_policy"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw.resolve()), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
