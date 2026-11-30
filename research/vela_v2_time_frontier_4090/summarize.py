"""Recompute the synchronized 4090 learning and held-out acceptance measurements."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path


def _read(root, name):
    with gzip.open(root / f"{name}.json.gz", "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _rows(root, name):
    with gzip.open(root / f"{name}.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def visual_round_counts(events, scores, *, cutoff):
    """Count accepted and first-rejected verification slots inside the observed answer."""
    counts = dict(accepted=0, reached=0, first_rejections=0, q4_accepted=0, q4_reached=0, q4_first_rejections=0)
    for event in events:
        start, accepted, offered = (event[key] for key in ("generated_position", "accepted_tokens", "draft_tokens"))
        if start < 0 or not 0 <= accepted <= offered:
            raise ValueError("Invalid verification event.")
        offered = min(offered, max(0, len(scores) - start))
        accepted = min(accepted, offered)
        rejected = int(accepted < offered)
        q4_accepted = sum(value >= cutoff for value in scores[start : start + accepted])
        q4_rejected = int(bool(rejected and scores[start + accepted] >= cutoff))
        counts["accepted"] += accepted
        counts["reached"] += accepted + rejected
        counts["first_rejections"] += rejected
        counts["q4_accepted"] += q4_accepted
        counts["q4_reached"] += q4_accepted + q4_rejected
        counts["q4_first_rejections"] += q4_rejected
    return counts


def _holdout(root):
    probe = _read(root, "heldout-visual-dependence")
    prompts = {prompt["sample_id"]: prompt for prompt in probe["samples"]}
    scores = sorted(entry["kl_image_to_text"] for prompt in prompts.values() for entry in prompt["tokens"])
    cutoff = scores[math.ceil(0.75 * len(scores)) - 1]
    return prompts, cutoff, {
        "prompts": len(prompts), "generated_tokens": len(scores), "q4_cutoff_nats": cutoff,
        "q4_tokens_including_boundary_ties": sum(score >= cutoff for score in scores),
        "definition": "Full-vocabulary KL with/without the image on identical target forced tokens.",
    }


def _eval_summary(eval_rows, prompts, cutoff):
    groups = defaultdict(list)
    for row in eval_rows:
        groups[row["checkpoint"]].append(row)
    result = {}
    for checkpoint, rows in groups.items():
        assert {row["id"] for row in rows} == set(prompts) and len(rows) == len(prompts)
        rounds = sum(row["verify_steps"] for row in rows)
        generated = sum(row["new_tokens"] for row in rows)
        literal_matches = visual_scored = 0
        counts = Counter()
        for row in rows:
            prompt = prompts[row["id"]]
            assert row["prompt_ids_sha256"] == prompt["image_prompt_sha256"]
            canon = [item["answer_id"] for item in prompt["tokens"]]
            assert canon == row["target_tokens"]
            events = row["acceptance_events"]
            assert len(events) == row["verify_steps"]
            assert sum(event["accepted_tokens"] for event in events) == row["accepted_tokens"]
            literal_matches += row["spec_tokens"] == canon
            common = min(len(canon), len(row["spec_tokens"]))
            if row["equivalent"] and row["spec_tokens"][:common] == canon[:common]:
                visual_scored += 1
                ks = [item["kl_image_to_text"] for item in prompt["tokens"][:common]]
                counts.update(visual_round_counts(events, ks, cutoff=cutoff))
        result[checkpoint] = {
            "prompts": len(rows), "exact_prompts": literal_matches, "visual_scored_prompts": visual_scored,
            "new_tokens": generated, "verification_rounds": rounds, "mal": generated / rounds if rounds else None,
            "target_forward_calls": sum(row["target_forward_calls"] for row in rows),
            "visual_round_counts": dict(counts),
            "q4_reached_acceptance": counts["q4_accepted"] / counts["q4_reached"] if counts["q4_reached"] else None,
            "q4_share_of_first_rejections": counts["q4_first_rejections"] / counts["first_rejections"]
                if counts["first_rejections"] else None,
        }
    return result


def _update_rollup(updates, summary):
    assert len(updates) == summary["stopped_at"]
    assert [row["step"] for row in updates] == list(range(1, len(updates) + 1))
    wall = sum(row["wall_seconds"] for row in updates)
    assert math.isclose(wall, summary["completed_update_wall_seconds"], abs_tol=1e-9)


def _verify_teacher_cache(rows, prep):
    all_kl = sorted(kl for row in rows for kl in row["kl_image_to_text"])
    assert len(all_kl) == prep["scored_response_tokens"] and len(rows) == prep["rows"]
    assert sum(bool(row["answer_ids"]) for row in rows) == prep["image_forward_calls"] == prep["text_forward_calls"]
    for row in rows:
        count = len(row["answer_ids"])
        for view in ("image", "text"):
            first = row[f"{view}_prompt_length"] - 1
            assert row[f"{view}_query_positions"] == list(range(first, first + count))
        assert count == len(row["grounding"])
        for kl, entropy, measured in zip(row["kl_image_to_text"], row["image_entropy"], row["grounding"], strict=True):
            expected = bisect_right(all_kl, kl) / len(all_kl) * math.exp(-entropy)
            assert math.isclose(expected, measured, rel_tol=3e-7, abs_tol=2e-8)
    return rows


def summarize(root):
    prompts, cutoff, metadata = _holdout(root)
    result = {"holdout": metadata}
    map_opd = _read(root, "frontier-checkpoints")
    eval_opd = _eval_summary(_rows(root, "eval_samples_time_frontier"), prompts, cutoff)
    assert set(eval_opd) == set(map_opd)
    opd = {}
    for arm in ("off_policy_tv", "on_policy_tv", "edr", "edr_visual", "chain_edr_visual", "chain_on_policy_tv"):
        summary = _read(root, f"opd-{arm}-summary")
        _update_rollup(_rows(root, f"opd-{arm}-updates"), summary)
        opd[arm] = summary
    assert opd["chain_on_policy_tv"]["run"]["draft_checkpoint_sha256"] == next(
        item["checkpoint_sha256"] for item in map_opd.values() if item["arm"] == "chain_edr_visual"
    )
    result["opd"] = {"total_update_wall": {arm: r["completed_update_wall_seconds"] for arm, r in opd.items()},
                     "checkpoints": {name: {**map_opd[name], **value} for name, value in eval_opd.items()}}

    if (root / "eval_samples_control_learning.jsonl.gz").exists():
        evaluations = _eval_summary(_rows(root, "eval_samples_control_learning"), prompts, cutoff)
        result["control_learning"] = {"published": evaluations["ckpt_init.pt"]}
        baseline = None
        records_by_arm = {}
        for arm in ("full", "cheap", "ht"):
            raw = _read(root, f"control-{arm}-result")
            identity = tuple(raw[key] for key in ("parent_checkpoint_sha256", "feature_source_digest", "seed"))
            if baseline is None:
                baseline = identity
            assert identity == baseline
            records = _rows(root, f"control-{arm}-updates")
            assert len(records) == raw["summary"]["updates_completed"]
            assert math.isclose(records[-1]["active_wall_s"], raw["summary"]["active_wall_s"], abs_tol=1e-9)
            records_by_arm[arm] = records
            result["control_learning"][arm] = {"training": raw["summary"], "eval": evaluations[f"ckpt_{arm}.pt"],
                                                "checkpoint_sha256": raw["checkpoint_sha256"]}
        common_step = min(map(len, records_by_arm.values()))
        for arm, records in records_by_arm.items():
            for reference, candidate in zip(records_by_arm["full"][:common_step], records[:common_step], strict=True):
                assert all(reference[key] == candidate[key] for key in ("sample_ids", "logical_anchors"))
            state = records[common_step - 1]
            result["control_learning"][arm]["moments_at_common_step"] = {
                "step": common_step, **{key: state[key] for key in ("mhat_rms", "vhat_mean", "adam_denominator_mean")},
            }

    if (root / "eval_samples_mmflash_image.jsonl.gz").exists():
        evaluations = _eval_summary(_rows(root, "eval_samples_mmflash_image"), prompts, cutoff)
        manifests = _read(root, "mmflash-checkpoints")
        assert set(evaluations) == set(manifests)
        result["mmflash_image"] = {
            "preparation": {}, "checkpoints": {name: {**manifests[name], **value} for name, value in evaluations.items()},
        }
        cache_rows = {}
        for arm in ("chain", "mmflash"):
            summary = _read(root, f"mmflash-{arm}-summary")
            _update_rollup(_rows(root, f"mmflash-{arm}-updates"), summary)
            assert summary["run"]["dataset_sha256"] == opd["off_policy_tv"]["run"]["dataset_sha256"]
            assert summary["run"]["initial_checkpoint"]["sha256"] == map_opd["ckpt_init.pt"]["checkpoint_sha256"]
            assert math.isclose(summary["charged_preparation_seconds"] + summary["completed_update_wall_seconds"],
                                summary["budget_clock_seconds"], abs_tol=1e-9)
            result["mmflash_image"]["preparation"][arm] = summary["teacher_preparation"]
            cache_rows[arm] = _verify_teacher_cache(_rows(root, f"mmflash-{arm}-teacher-cache"), summary["teacher_preparation"])
        shared = ("id", "answer_ids", "image_query_positions", "text_query_positions")
        pairs = list(zip(cache_rows["chain"], cache_rows["mmflash"], strict=True))
        assert all(all(a[key] == b[key] for key in shared) for a, b in pairs)
        result["mmflash_image"]["max_grounding_difference"] = max(
            abs(g - h) for a, b in pairs for g, h in zip(a["grounding"], b["grounding"], strict=True)
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, allow_nan=False) + "\n", encoding="utf-8")
