"""Recompute the DFlare continuation, EDR, and OPD checkpoint pilot."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.vela_v2_dflash2_4090.summarize import paired_mal, read
from research.vela_v2_dspark_4090.summarize import hashes
from research.vela_v2_time_frontier_4090.summarize import _eval_summary, _holdout, visual_round_counts
from scripts.benchmark_sampling import summarize_run
from vlm_dflash.eval.sampling import OCRBENCH_V1, Reference, request_image_groups, score_pair
from vlm_dflash.eval.slot_oracle import summarize_oracle

ORACLE_STAGES = ("published", "stage1", "stage2_off_time", "stage2_on")
TRAIN_STAGES = (*ORACLE_STAGES[1:], "edr", "edr_visual")


def delta_matrix(initial, final):
    delta = [abs(a - b) for row, other in zip(initial, final, strict=True) for a, b in zip(row, other, strict=True)]
    return {"coordinates": len(delta), "changed": sum(value > 0 for value in delta), "max_abs_delta": max(delta)}


def training(raw, weights, checksums):
    result, traces = {}, {}
    for stage in TRAIN_STAGES:
        note = read(raw, f"{stage}-summary")
        journal = read(raw, f"{stage}-updates", "jsonl")
        assert [row["step"] for row in journal] == list(range(1, note["stopped_at"] + 1))
        assert len(journal) == weights[stage]["step"] and note["end"] == journal[-1]
        assert sum(row["wall_seconds"] for row in journal) == note["completed_update_wall_seconds"]
        assert note["peak_allocated_bytes"] == max(row["peak_allocated_bytes"] for row in journal)
        assert note["run"]["draft_checkpoint_sha256"] == weights[stage]["recorded_parent_sha256"]
        assert weights[stage]["recorded_parent_sha256"] == checksums[weights[stage]["parent"]]
        assert note["checkpoint_policy"] == "weights_only" and note["checkpoint_bytes"]["resume_state"] == 0
        assert note["objective"] == weights[stage]["objective_profile"]
        options = note["run"]["options"]
        assert options["horizon"] == 7
        batches = [batch for row in journal for batch in row["micro_batches"]]
        counts = sum(batch["branch_rows"] for batch in batches)
        if stage == "stage2_on":
            assert all(batch["branch_rows"] == batch["anchor_count"] * options["branches"] for batch in batches)
        else:
            assert counts == 0
        fusion = note["dflare_fusion"]
        assert fusion["context_layer_ids"] == weights[stage]["dflare"]["context_layer_ids"] == [1, 17, 33]
        assert fusion["final"]["live_logits"] == weights[stage]["live_fusion_logits"]
        movement = {key: delta_matrix(fusion["initial"][key], fusion["final"][key])
                    for key in ("live_logits", "live_probabilities", "master_logits")}
        assert movement["live_logits"]["changed"] == weights[stage]["tensors"]["layer_fusion_weights"]["changed"]
        result[stage] = {
            "checkpoint_sha256": checksums[stage],
            "parent_sha256": note["run"]["draft_checkpoint_sha256"],
            "options": options,
            "updates": len(journal),
            "update_wall_seconds": note["completed_update_wall_seconds"],
            "time_budget_seconds": note["time_budget_seconds"],
            "overshoot_seconds": note["time_budget_overshoot_seconds"],
            "last_update_seconds": journal[-1]["wall_seconds"],
            "peak_allocated_bytes": note["peak_allocated_bytes"],
            "checkpoint_bytes": note["checkpoint_bytes"],
            "branch_paths": counts,
            "branch_slots": counts * options["horizon"],
            "mean_edr_conditional_rounds": mean(batch["conditional_rounds"] for batch in batches)
                if note["objective"] == "edr" else None,
            "mean_edr_sampling_coverage": mean(batch["sampling_coverage"] for batch in batches)
                if note["objective"] == "edr" else None,
            "fusion": movement,
        }
        traces[stage] = (
            note["run"]["config_sha256"], note["run"]["dataset_sha256"],
            [(row["cursor"], row["lr"], [(b["id"], b["anchor_count"], b["available_anchors"])
                                         for b in row["micro_batches"]]) for row in journal],
        )
    assert len({item[1] for item in traces.values()}) == 1
    assert result["stage2_off_time"]["time_budget_seconds"] == result["stage2_on"]["update_wall_seconds"]
    assert result["edr_visual"]["time_budget_seconds"] == result["edr"]["time_budget_seconds"] == 12
    assert result["edr_visual"]["options"]["edr_visual_priority"] == 1
    assert result["edr"]["options"]["edr_visual_priority"] == 0
    matches = {}
    for first, second in (("stage2_off_time", "stage2_on"), ("edr", "edr_visual")):
        a, b = traces[first], traces[second]
        n = min(len(a[2]), len(b[2]))
        assert a[:2] == b[:2] and a[2][:n] == b[2][:n]
        assert result[first]["parent_sha256"] == result[second]["parent_sha256"]
        matches[f"{second}_vs_{first}"] = n
    for stage in ("stage2_off_time", "edr", "edr_visual"):
        r = result[stage]
        assert 0 <= r["overshoot_seconds"] <= r["last_update_seconds"]
    return {"by_stage": result, "matched_reference_updates": matches}


def oracle_panel(raw, panel, metadata, checksums):
    data = read(raw, f"{panel}-oracle")
    assert data["algorithm"] == "dflare" and data["block_size"] == 8
    assert data["panel"]["rows_sha256"] == metadata["panel_sha256"]
    ids = [sample["id"] for sample in metadata["samples"]]
    assert len(ids) == len(set(ids)) == 16 and data["panel"]["selected_row_ids"] == ids
    baseline = data["checkpoints"]["published"]["records"]
    stages = {}
    for stage in ORACLE_STAGES:
        item = data["checkpoints"][stage]
        assert item["sha256"] == checksums[stage] and item["target_identity_verified"]
        rows = item["records"]
        assert [row["id"] for row in rows] == ids
        exact = 0
        for row, ref in zip(rows, baseline, strict=True):
            assert (row["prompt_ids_sha256"], row["target_greedy_ids"]) == (ref["prompt_ids_sha256"], ref["target_greedy_ids"])
            same = row["deployed_greedy"]["generated_ids"] == ref["target_greedy_ids"]
            exact += same
            assert row["deployed_greedy"]["token_exact"] == same
        oracle, greedy = summarize_oracle(rows, block_size=8)
        assert oracle == item["oracle_summary"] and greedy == item["deployed_greedy"]
        assert len(greedy["per_slot_acceptance"]) == 7
        stages[stage] = {"oracle": oracle, "greedy": greedy, "literal_exact_prompts": exact}
    comparisons = {}
    for label in ("stage1", "stage2_off_time"):
        before, after = (data["checkpoints"][name]["records"] for name in (label, "stage2_on"))
        comparisons[f"stage2_on_vs_{label}"] = paired_mal(before, after)
    return {"panel": data["panel"], "by_stage": stages, "comparisons": comparisons}


def teacher_readout(raw, name, stage1, reference_sha):
    data = read(raw, name)
    assert (data["algorithm"], data["proposal_rule"], data["checkpoint_sha256"]) == ("dflare", "unary_full_vocabulary", stage1)
    assert data["reference_sha256"] == reference_sha
    draws = data["samples"]
    modes = ("literal", "serial", "tree")
    assert len(draws) == data["images"] == 8 and data["arguments"]["horizon"] == 7
    for row in draws:
        paths = list(zip(row["anchors"], row["proposal_tokens"], strict=True))
        assert len(paths) == 16 and row["unshared_suffix_tokens"] == 96
        assert row["tree_nodes"] == len({(anchor, *tokens[:depth])
                                        for anchor, tokens in paths for depth in range(1, len(tokens))})
        assert len(row["pairs"]) == 3
        for pair in row["pairs"]:
            assert set(pair["order"]) == set(modes)
            assert pair["literal"]["vision_forward_calls"] == 16
            assert pair["serial"]["vision_forward_calls"] == pair["tree"]["vision_forward_calls"] == 1
    stats = data["summary"]
    for mode in modes:
        windows = [pair[mode] for row in draws for pair in row["pairs"]]
        assert sum(window["combined_s"] for window in windows) == stats[mode]["combined_s"]
        assert sum(window["vision_forward_calls"] for window in windows) == stats[mode]["vision_forward_calls"]
        assert sum(row["parity"][mode]["head_argmax_equal"] for row in draws) == stats[mode]["argmax_equal"]
    return {
        "images": len(draws), "paired_windows": sum(len(row["pairs"]) for row in draws),
        "unshared_suffix_tokens": sum(row["unshared_suffix_tokens"] for row in draws),
        "tree_nodes": sum(row["tree_nodes"] for row in draws),
        "literal_split_paths": sum(row["literal_split_paths"] for row in draws),
        "by_mode": stats,
        "literal_over_tree_time": stats["literal"]["combined_s"] / stats["tree"]["combined_s"],
        "serial_over_tree_time": stats["serial"]["combined_s"] / stats["tree"]["combined_s"],
        "tree_reference_margins_at_mismatch": [value for row in draws
                                               for value in row["parity"]["tree"]["reference_margins_at_mismatch"]],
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
    assert data["checkpoint"]["proposal_slots"] == 7
    result = summarize_run(requests, args, 8, request_groups=groups)
    assert result == data["summary"]
    return {"scorer": OCRBENCH_V1, "seeds": data["seeds"], "by_temperature": result}


def paired_q4(prompts, rows, cutoff, before, after):
    by_key = {(row["id"], row["checkpoint"]): row for row in rows}
    pairs = []
    common_positions = 0

    def reached_positions(events, scores):
        offsets = set()
        for event in events:
            start = event["generated_position"]
            offered = min(event["draft_tokens"], max(0, len(scores) - start))
            accepted = min(event["accepted_tokens"], offered)
            for offset in range(start, start + accepted + int(accepted < offered)):
                if scores[offset] >= cutoff:
                    offsets.add(offset)
        return offsets

    for image, prompt in prompts.items():
        tokens = [slot["answer_id"] for slot in prompt["tokens"]]
        scores = [slot["kl_image_to_text"] for slot in prompt["tokens"]]
        a, b = (by_key[image, f"ckpt_{stage}.pt"] for stage in (before, after))
        if a["spec_tokens"] != tokens or b["spec_tokens"] != tokens:
            continue
        counts = [visual_round_counts(row["acceptance_events"], scores, cutoff=cutoff) for row in (a, b)]
        pairs.append(tuple((item["q4_accepted"], item["q4_reached"]) for item in counts))
        first, second = (reached_positions(row["acceptance_events"], scores) for row in (a, b))
        assert (len(first), len(second)) == tuple(item["q4_reached"] for item in counts)
        common_positions += len(first & second)

    def delta(draw):
        first, second = zip(*draw, strict=True)
        yes_a, total_a = map(sum, zip(*first, strict=True))
        yes_b, total_b = map(sum, zip(*second, strict=True))
        return yes_b / total_b - yes_a / total_a if total_a and total_b else None

    rng = Random(42)
    draws = [delta(rng.choices(pairs, k=len(pairs))) for _ in range(4000)] if pairs else []
    valid = [value for value in draws if value is not None]
    ci = quantiles(valid, n=200, method="inclusive") if len(valid) > 1 else None
    return {"exact_pairs": len(pairs), "common_reached_q4_positions": common_positions,
            "delta_reached_acceptance": delta(pairs) if pairs else None,
            "prompt_bootstrap_95_ci": [ci[4], ci[194]] if ci else None, "valid_draws": len(valid), "seed": 42}


def visual_holdout(raw, common, checksums):
    prompts, cutoff, metadata = _holdout(common)
    rows = read(raw, "q4-eval-samples", "jsonl")
    values = _eval_summary(rows, prompts, cutoff)
    aliases = hashes(raw, "q4-checkpoints")
    assert values.keys() == aliases.keys()
    report = read(raw, "q4-eval-result")
    assert report["algorithm"] == "dflare"
    stages = {}
    for checkpoint, metrics in values.items():
        stage = Path(checkpoint).stem.removeprefix("ckpt_")
        assert aliases[checkpoint] == checksums[stage]
        run = report["runs"][checkpoint]
        assert run["mean_al"] == metrics["mal"] and len(run["per_slot_acceptance"]) == 7
        stages[stage] = {**metrics, "slot_acceptance": run["per_slot_acceptance"]}
    return {"labels": metadata, "stages": stages,
            "stage2_on_minus_off_time": paired_q4(prompts, rows, cutoff, "stage2_off_time", "stage2_on"),
            "edr_visual_minus_edr": paired_q4(prompts, rows, cutoff, "edr", "edr_visual")}


def checkpoint_readout(raw):
    comparison = read(raw, "checkpoint-comparison")
    pause = read(raw, "checkpoint-pause-proof")
    assert pause["step"] == 4 and comparison["step"] == 8
    assert not comparison["light_resume_state_present"]
    assert 0 <= comparison["matching_update_records"] <= 8
    assert comparison["exact"] == (not comparison["tensor_mismatches"] and comparison["matching_update_records"] == 8)
    a, b = (read(raw, f"checkpoint-{name}-summary") for name in ("resume", "weights-only"))
    assert a["run"] == b["run"] and a["stopped_at"] == b["stopped_at"] == 8
    assert (a["checkpoint_policy"], b["checkpoint_policy"]) == ("resumable", "weights_only")
    assert a["checkpoint_bytes"]["resume_state"] == comparison["resume_state_bytes"]
    assert b["checkpoint_bytes"]["resume_state"] == 0
    io = {stage: read(raw, f"io-{stage}", "jsonl") for stage in ("pause", "resume", "weights-only")}
    for stage in ("pause", "resume"):
        state, = (item for item in io[stage] if item["name"] == "opd_last.pt")
        expect = pause if stage == "pause" else comparison
        assert (state["bytes"], state["step"]) == (expect["resume_state_bytes"], expect["step"])
    assert all(item["name"] != "opd_last.pt" for item in io["weights-only"])
    return {"comparison": comparison, "paused_state": pause, "io": io}


def export_readout(raw, checksums, weights):
    proof = read(raw, "export-verification")
    assert proof["checkpoint_sha256"] == checksums["stage2_on"] and proof["parent_checkpoint_sha256"] == checksums["stage1"]
    assert proof["dflare"] == weights["stage2_on"]["dflare"]
    for name in ("algorithm.json", "training_manifest.json", "model_card.md"):
        with gzip.open(raw / f"export-{name}.gz", "rb") as source:
            assert sha256(source.read()).hexdigest() == proof["checksums"][name]
    return proof


def summarize(raw):
    research = raw.parent.parent
    common = research / "vela_v2_external_4090" / "raw"
    publication = read(raw, "published-source")
    inputs = hashes(raw, "inputs")
    assert inputs["ckpt_final.pt"] == publication["sha256"]
    overlap = read(common, "external-pilot-overlap")
    assert inputs["target_data.jsonl"] == overlap["training_rows_sha256"]
    assert all(x["overlapping_decoded_images_against_64_row_training"] == 0 for x in overlap["panels"].values())
    checksums = {"published": publication["sha256"], **{Path(k).stem: v for k, v in hashes(raw, "checkpoints").items()}}
    assert set(checksums) == {"published", *TRAIN_STAGES}
    weights = read(raw, "parameter-changes")
    panels = {p: oracle_panel(raw, p, read(common, f"{p}-meta"), checksums) for p in ("allava", "ocrbench")}
    teacher = [teacher_readout(raw, name, checksums["stage1"], inputs["target_data.jsonl"])
               for name in ("teacher-shared", "teacher-shared-repeat")]
    assert teacher[0]["proposals"] == teacher[1]["proposals"]
    return {
        "format": "vela-v2-dflare-continuation-4090-v1", "published": publication, "runtime": read(raw, "runtime"),
        "training": training(raw, weights, checksums), "parameters": weights, "image_disjointness": overlap,
        "oracle": panels, "teacher_repeats": teacher,
        "visual_holdout": visual_holdout(raw, research / "vela_v2_time_frontier_4090" / "raw", checksums),
        "ocrbench_sampling": sampling(raw, checksums["stage2_on"], panels["ocrbench"]["panel"], read(common, "ocrbench-meta")),
        "checkpoint_modes": checkpoint_readout(raw), "export": export_readout(raw, checksums, weights),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw.resolve()), indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
