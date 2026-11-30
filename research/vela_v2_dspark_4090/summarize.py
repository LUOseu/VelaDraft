"""Recompute the DSpark single-card branch-distillation and visual diagnostics."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.vela_v2_dflash2_4090.summarize import paired_mal, read, verify_export
from research.vela_v2_time_frontier_4090.summarize import _eval_summary, _holdout, visual_round_counts
from scripts.benchmark_sampling import summarize_run
from vlm_dflash.eval.sampling import OCRBENCH_V1, Reference, request_image_groups, score_pair
from vlm_dflash.eval.slot_oracle import summarize_oracle

EVAL_STAGES = ("published", "stage1", "stage2_off_time", "stage2_on")
TRAIN_STAGES = (*EVAL_STAGES[1:], "visual_edr_smoke")


def hashes(raw, name):
    with gzip.open(raw / f"{name}.sha256.gz", "rt") as source:
        return {Path(path).name: sha for sha, path in (line.split() for line in source)}


def training(raw, weights, checksums):
    result, traces = {}, {}
    for stage in TRAIN_STAGES:
        note = read(raw, f"{stage}-summary")
        records = read(raw, f"{stage}-updates", "jsonl")
        assert [row["step"] for row in records] == list(range(1, note["stopped_at"] + 1))
        assert sum(row["wall_seconds"] for row in records) == note["completed_update_wall_seconds"]
        assert note["peak_allocated_bytes"] == max(row["peak_allocated_bytes"] for row in records)
        assert records[-1] == note["end"]
        options, policy = note["run"]["options"], note["proposal_policy"]
        assert options["horizon"] == policy["proposal_slots"] == 8 and policy["sample_from_anchor"]
        assert policy["name"] == "dspark_markov" and policy["markov_head_type"] == "vanilla"
        assert policy["target_distribution"] == "full_vocabulary" and policy["confidence_coef"] == 1.0
        assert weights[stage]["recorded_parent_sha256"] == checksums[weights[stage]["parent"]]
        assert note["run"]["draft_checkpoint_sha256"] == weights[stage]["recorded_parent_sha256"]
        assert note["objective"] == weights[stage]["objective_profile"] == options["objective"]
        assert policy == weights[stage]["proposal_policy"]
        assert weights[stage]["step"] == len(records)
        assert all(0 < item["changed"] <= item["coordinates"] for item in weights[stage]["tensors"].values())
        batches = [batch for row in records for batch in row["micro_batches"]]
        assert all(batch["student_proposal_slots"] == batch["anchor_count"] * options["horizon"] for batch in batches)
        if stage == "stage2_on":
            assert all(batch["branch_rows"] == batch["anchor_count"] * options["branches"] for batch in batches)
        else:
            assert all(batch["branch_rows"] == 0 for batch in batches)
        assert all(0 < batch["confidence_bce"] and 0 <= batch["confidence_target_mean"] <= 1 for batch in batches)
        result[stage] = {
            "checkpoint_sha256": checksums[stage],
            "parent_sha256": weights[stage]["recorded_parent_sha256"],
            "options": options,
            "updates": len(records),
            "completed_update_wall_seconds": note["completed_update_wall_seconds"],
            "time_budget_seconds": note["time_budget_seconds"],
            "time_budget_overshoot_seconds": note["time_budget_overshoot_seconds"],
            "peak_allocated_bytes": note["peak_allocated_bytes"],
            "new_teacher_branches": sum(batch["branch_rows"] for batch in batches),
            "new_teacher_branch_slots": sum(batch["branch_rows"] for batch in batches) * options["horizon"],
            "draft_proposal_slots": sum(batch["student_proposal_slots"] for batch in batches),
            "mean_confidence_bce": mean(batch["confidence_bce"] for batch in batches),
            "mean_confidence_predicted": mean(batch["confidence_pred_mean"] for batch in batches),
            "mean_confidence_overlap_target": mean(batch["confidence_target_mean"] for batch in batches),
            "mean_preclip_grad_norm": mean(row["grad_norm"] for row in records),
        }
        traces[stage] = (note["run"]["dataset_sha256"], note["run"]["config_sha256"],
                         [(row["cursor"], row["lr"], [(b["id"], b["anchor_count"]) for b in row["micro_batches"]])
                          for row in records])
    on, off = result["stage2_on"], result["stage2_off_time"]
    assert on["time_budget_seconds"] is None and off["time_budget_seconds"] == on["completed_update_wall_seconds"]
    assert on["parent_sha256"] == off["parent_sha256"] == checksums["stage1"]
    last_update = read(raw, "stage2_off_time-updates", "jsonl")[-1]
    assert 0 <= off["time_budget_overshoot_seconds"] <= last_update["wall_seconds"]
    before, after = traces["stage2_on"], traces["stage2_off_time"]
    matched = min(len(before[2]), len(after[2]))
    assert len({row[0] for row in traces.values()}) == 1
    assert before[:2] == after[:2] and before[2][:matched] == after[2][:matched]
    return result, matched


def oracle_panel(raw, panel, metadata, checksums):
    data = read(raw, f"{panel}-oracle")
    assert data["algorithm"] == "dspark" and data["block_size"] == 8
    assert data["panel"]["rows_sha256"] == metadata["panel_sha256"]
    ids = [sample["id"] for sample in metadata["samples"]]
    assert len(ids) == len(set(ids)) == 16
    assert data["panel"]["selected_row_ids"] == ids
    baseline = data["checkpoints"]["published"]["records"]
    result = {}
    for stage in EVAL_STAGES:
        item = data["checkpoints"][stage]
        assert item["sha256"] == checksums[stage] and item["target_identity_verified"]
        assert item["sample_from_anchor"] and item["proposal_width"] == 8 and item["diagnostic_top_k"] == 16
        assert item["proposal_rule"] == "predecessor_conditioned_full_vocab_markov"
        rows = item["records"]
        assert [row["id"] for row in rows] == ids
        exact = 0
        for row, ref in zip(rows, baseline, strict=True):
            assert (row["prompt_ids_sha256"], row["target_greedy_ids"]) == (ref["prompt_ids_sha256"], ref["target_greedy_ids"])
            same = row["deployed_greedy"]["generated_ids"] == ref["target_greedy_ids"]
            exact += same
            assert row["deployed_greedy"]["token_exact"] == same
        oracle, greedy = summarize_oracle(rows, block_size=8, proposal_width=8)
        assert oracle == item["oracle_summary"] and greedy == item["deployed_greedy"]
        assert len(greedy["per_slot_acceptance"]) == 8
        self_draft = [slot for row in rows for anchor in row["anchors"] for slot in anchor["self_draft"]]
        reached = [slot for slot in self_draft if not slot["after_first_rejection"]]
        assert all(0 <= s["markov_one_minus_tv"] <= 1 and 0 <= s["confidence_probability"] <= 1 for s in self_draft)
        result[stage] = {
            "oracle": oracle, "greedy": greedy, "literal_exact_prompts": exact,
            "confidence": {
                "self_draft_slots": len(self_draft),
                "reached_self_draft_slots": len(reached),
                "mean_probability": mean(slot["confidence_probability"] for slot in self_draft),
                "mean_unary_overlap": mean(slot["one_minus_tv"] for slot in self_draft),
                "mean_markov_overlap": mean(slot["markov_one_minus_tv"] for slot in self_draft),
                "absolute_error_vs_markov_overlap": mean(abs(slot["confidence_probability"] - slot["markov_one_minus_tv"])
                                                         for slot in self_draft),
                "brier_vs_reached_greedy_hit": mean((slot["confidence_probability"] - slot["proposal_hit"]) ** 2
                                                   for slot in reached),
            },
        }
    comparisons = {}
    for parent in ("stage1", "stage2_off_time"):
        first, second = (data["checkpoints"][label]["records"] for label in (parent, "stage2_on"))
        comparisons[f"stage2_on_vs_{parent}"] = paired_mal(first, second)
    return {"panel": data["panel"], "by_stage": result, "comparisons": comparisons}


def teacher_readout(raw, name, checksums, reference_digest):
    data = read(raw, name)
    assert data["algorithm"] == "dspark" and data["proposal_rule"] == "dspark_markov"
    assert data["checkpoint_sha256"] == checksums["stage1"] and data["reference_sha256"] == reference_digest
    modes = ("literal", "serial", "tree")
    draws = data["samples"]
    assert len(draws) == data["images"] == 8 and data["arguments"]["horizon"] == 8
    for row in draws:
        roots = list(zip(row["anchors"], row["proposal_tokens"], strict=True))
        assert len(roots) == 16 and row["unshared_suffix_tokens"] == 112
        assert row["tree_nodes"] == len({(anchor, *tokens[:length]) for anchor, tokens in roots
                                        for length in range(1, len(tokens))})
        assert len(row["pairs"]) == 3
        for pair in row["pairs"]:
            assert set(pair["order"]) == set(modes)
            assert pair["literal"]["vision_forward_calls"] == 16
            assert pair["serial"]["vision_forward_calls"] == pair["tree"]["vision_forward_calls"] == 1
    reported = data["summary"]
    for mode in modes:
        windows = [pair[mode] for row in draws for pair in row["pairs"]]
        assert sum(row["combined_s"] for row in windows) == reported[mode]["combined_s"]
        assert sum(row["vision_forward_calls"] for row in windows) == reported[mode]["vision_forward_calls"]
        assert sum(row["parity"][mode]["head_argmax_equal"] for row in draws) == reported[mode]["argmax_equal"]
    return {
        "by_mode": reported, "images": data["images"], "paired_windows": sum(len(row["pairs"]) for row in draws),
        "literal_split_paths": sum(row["literal_split_paths"] for row in draws),
        "unshared_suffix_tokens": sum(row["unshared_suffix_tokens"] for row in draws),
        "tree_nodes": sum(row["tree_nodes"] for row in draws),
        "literal_over_tree_time": reported["literal"]["combined_s"] / reported["tree"]["combined_s"],
        "serial_over_tree_time": reported["serial"]["combined_s"] / reported["tree"]["combined_s"],
        "proposals": [{"id": row["id"], "anchors": row["anchors"], "token_paths": row["proposal_tokens"]} for row in draws],
    }


def sampling(raw, checkpoint_hash, panel, metadata):
    data = read(raw, "ocrbench-sampling")
    assert data["complete"] and data["checkpoint"]["sha256"] == checkpoint_hash
    assert data["data"]["panel_sha256"] == panel["panel_sha256"]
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
    assert data["checkpoint"]["proposal_slots"] == 8
    result = summarize_run(requests, args, 9, request_groups=groups)
    assert result == data["summary"]
    return {"scorer": OCRBENCH_V1, "seeds": data["seeds"], "by_temperature": result}


def visual_holdout(raw, common, checksums):
    prompts, cutoff, metadata = _holdout(common)
    rows = read(raw, "q4-eval-samples", "jsonl")
    result = _eval_summary(rows, prompts, cutoff)
    aliases = hashes(raw, "q4-checkpoints")
    assert result.keys() == aliases.keys()
    eval_result = read(raw, "q4-eval-result")
    assert eval_result["algorithm"] == "dspark"
    arms = {}
    for checkpoint, measures in result.items():
        stage = Path(checkpoint).stem.removeprefix("ckpt_")
        assert aliases[checkpoint] == checksums[stage]
        run = eval_result["runs"][checkpoint]
        assert len(run["per_slot_acceptance"]) == 8 and run["mean_al"] == measures["mal"]
        arms[stage] = {**measures, "all_eight_slot_acceptance": run["per_slot_acceptance"]}
    paths = {(row["id"], row["checkpoint"]): row for row in rows}
    paired = []
    matched_coordinates = [0, 0, 0]

    def reached_labels(events, scores):
        positions = {}
        for event in events:
            start = event["generated_position"]
            offered = min(event["draft_tokens"], max(0, len(scores) - start))
            accepted = min(event["accepted_tokens"], offered)
            for offset in range(accepted + int(accepted < offered)):
                if scores[start + offset] >= cutoff:
                    assert start + offset not in positions
                    positions[start + offset] = offset < accepted
        return positions

    for image, prompt in prompts.items():
        tokens = [slot["answer_id"] for slot in prompt["tokens"]]
        scores = [slot["kl_image_to_text"] for slot in prompt["tokens"]]
        before, after = (paths[image, f"ckpt_{stage}.pt"] for stage in ("stage2_off_time", "stage2_on"))
        if before["spec_tokens"] != tokens or after["spec_tokens"] != tokens:
            continue
        pairs = tuple(visual_round_counts(row["acceptance_events"], scores, cutoff=cutoff) for row in (before, after))
        paired.append(tuple((item["q4_accepted"], item["q4_reached"]) for item in pairs))
        left, right = (reached_labels(row["acceptance_events"], scores) for row in (before, after))
        assert tuple((sum(p.values()), len(p)) for p in (left, right)) == paired[-1]
        common_positions = left.keys() & right.keys()
        matched_coordinates[0] += len(common_positions)
        matched_coordinates[1] += sum(left[pos] for pos in common_positions)
        matched_coordinates[2] += sum(right[pos] for pos in common_positions)

    def difference(draw):
        before, after = zip(*draw, strict=True)
        yes_before, reached_before = map(sum, zip(*before, strict=True))
        yes_after, reached_after = map(sum, zip(*after, strict=True))
        if reached_before and reached_after:
            return yes_after / reached_after - yes_before / reached_before
        return None

    rng = Random(42)
    draws = [difference(rng.choices(paired, k=len(paired))) for _ in range(4000)] if paired else []
    valid = [value for value in draws if value is not None]
    interval = quantiles(valid, n=200, method="inclusive") if len(valid) > 1 else None
    return {
        "labels": metadata,
        "arms": arms,
        "stage2_on_minus_off_time": {
            "q4_reached_acceptance_delta": difference(paired) if paired else None,
            "prompt_bootstrap_95_ci": [interval[4], interval[194]] if interval else None,
            "seed": 42,
            "valid_bootstrap_draws": len(valid),
            "exact_pairs": len(paired),
            "common_reached_q4_positions": matched_coordinates[0],
            "off_accepted_on_common_positions": matched_coordinates[1],
            "on_accepted_on_common_positions": matched_coordinates[2],
        },
    }


def summarize(raw):
    research = raw.parent.parent
    common = research / "vela_v2_external_4090" / "raw"
    source = read(raw, "published-source")
    inputs = hashes(raw, "inputs")
    assert inputs["published.pt"] == source["sha256"]
    overlap = read(common, "external-pilot-overlap")
    assert inputs["target_data.jsonl"] == overlap["training_rows_sha256"]
    assert all(panel["overlapping_decoded_images_against_64_row_training"] == 0 for panel in overlap["panels"].values())
    checksums = {"published": source["sha256"], **{Path(p).stem: h for p, h in hashes(raw, "checkpoints").items()}}
    assert set(checksums) == {"published", *TRAIN_STAGES}
    weights = read(raw, "parameter-changes")
    train, matched = training(raw, weights, checksums)
    panels = {p: oracle_panel(raw, p, read(common, f"{p}-meta"), checksums) for p in ("allava", "ocrbench")}
    teachers = [teacher_readout(raw, name, checksums, inputs["target_data.jsonl"])
                for name in ("teacher-shared", "teacher-shared-repeat")]
    assert teachers[0]["proposals"] == teachers[1]["proposals"]
    return {
        "format": "vela-v2-dspark-continuation-4090-v1",
        "published": source, "runtime": read(raw, "runtime"),
        "matched_stage2_reference_updates": matched, "training": train, "parameter_changes": weights,
        "image_disjointness": overlap, "oracle": panels, "teacher_repeats": teachers,
        "visual_holdout": visual_holdout(raw, research / "vela_v2_time_frontier_4090" / "raw", checksums),
        "ocrbench_sampling": sampling(raw, checksums["stage2_on"], panels["ocrbench"]["panel"], read(common, "ocrbench-meta")),
        "export": verify_export(raw, checksums, weights["stage2_on"]["proposal_policy"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw.resolve()), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
