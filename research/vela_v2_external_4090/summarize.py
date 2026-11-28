"""Recompute the external panel Oracle and score comparisons from the raw archive."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vlm_dflash.eval.sampling import (OCRBENCH_V1, Reference, request_image_groups, score_pair,
                                      summarize_pairs, summarize_references)
from vlm_dflash.eval.slot_oracle import summarize_oracle


def _read(raw, name):
    with gzip.open(raw / f"{name}.json.gz", "rt") as source:
        return json.load(source)


def _by_slot(records, mode):
    return {(row["id"], anchor["generated_anchor_index"], step["slot"]): step
            for row in records for anchor in row["anchors"] for step in anchor[mode]}


def _matched_stage_change(stages):
    result = {}
    for mode in ("teacher_forced", "self_draft"):
        first, second = (_by_slot(stages[stage]["records"], mode) for stage in ("stage1", "stage2"))
        common = sorted(first.keys() & second.keys())
        result[mode] = {
            "common_coordinates": len(common),
            "stage1_overlap": mean(first[key]["one_minus_tv"] for key in common),
            "stage2_overlap": mean(second[key]["one_minus_tv"] for key in common),
        }
    return result


def _summarize_oracle(data, metadata):
    assert data["panel"]["rows_sha256"] == metadata["panel_sha256"]
    expected = data["panel"]["selected_row_ids"]
    output = {"algorithm": data["algorithm"], "panel": data["panel"], "checkpoints": {}}
    for stage, item in data["checkpoints"].items():
        records = item["records"]
        assert [row["id"] for row in records] == expected
        for row in records:
            assert row["deployed_greedy"]["token_exact"] == (
                row["deployed_greedy"]["generated_ids"] == row["target_greedy_ids"]
            )
        oracle, greedy = summarize_oracle(records, block_size=data["block_size"])
        assert oracle == item["oracle_summary"] and greedy == item["deployed_greedy"]
        output["checkpoints"][stage] = {
            "sha256": item["sha256"], "actual_top_k": item["actual_top_k"], "proposal_rule": item["proposal_rule"],
            "oracle": oracle, "greedy": greedy,
        }
    if data["algorithm"] == "dflash":
        stages = data["checkpoints"]
        assert stages["stage1"]["sha256"] == stages["stage2"]["base_checkpoint_sha256"]
        output["matched_stage_change"] = _matched_stage_change(stages)
    return output


def _ocrbench_sampling(payload, metadata):
    assert payload["complete"] and payload["references"]["metric_id"] == OCRBENCH_V1
    assert payload["references"]["sha256"] == metadata["references_sha256"]
    requests = payload["requests"]
    groups = request_image_groups([(item, item["images"]) for item in requests])
    result = {}
    for temperature in payload["temperatures"]:
        rows = []
        for request in requests:
            reference = request["reference"]
            reference = Reference(reference["task"], tuple(reference["answers"]), reference["dataset_name"])
            selected = [dict(pair, id=request["id"]) for pair in request["pairs"] if pair["temperature"] == temperature]
            assert sorted(pair["seed"] for pair in selected) == sorted(payload["seeds"])
            for pair in selected:
                assert pair["token_exact"] == (pair["target_only"]["tokens"] == pair["drafter"]["tokens"])
                before = [pair[arm]["reference_score"] for arm in ("target_only", "drafter")]
                score_pair(pair, reference, metric=OCRBENCH_V1)
                assert before == [pair[arm]["reference_score"] for arm in ("target_only", "drafter")]
            rows.extend(selected)
        scores = summarize_references(
            rows, bootstrap_resamples=payload["references"]["bootstrap_resamples"],
            bootstrap_seed=payload["references"]["bootstrap_seed"], request_groups=groups,
        )
        assert scores == payload["summary"][str(temperature)]["scores_by_task"]
        result[str(temperature)] = {
            "paired_tokens": summarize_pairs(rows, payload["checkpoint"]["block_size"]),
            "scores_by_task": scores,
            "target_only_subset_score": mean(row["target_only"]["reference_score"] for row in rows),
            "drafter_subset_score": mean(row["drafter"]["reference_score"] for row in rows),
        }
    return {"panel_sha256": payload["data"]["panel_sha256"], "metric": OCRBENCH_V1,
            "seeds": payload["seeds"], "by_temperature": result}


def summarize(raw):
    source = _read(raw, "dflash2-source")
    result = {"image_overlap": _read(raw, "external-pilot-overlap"), "dflash2_source": source, "oracle": {}}
    for panel in ("allava", "ocrbench"):
        metadata = _read(raw, f"{panel}-meta")
        arms = {}
        for algorithm in ("dflash", "dflash2"):
            data = _read(raw, f"{panel}-{algorithm}-oracle")
            arms[algorithm] = _summarize_oracle(data, metadata)
        assert arms["dflash"]["panel"]["panel_sha256"] == arms["dflash2"]["panel"]["panel_sha256"]
        assert arms["dflash2"]["checkpoints"]["published"]["sha256"] == source["checkpoint"]["lfs"]["sha256"]
        result["oracle"][panel] = arms
    sampled = _read(raw, "ocrbench-dflash-sampling")
    result["ocrbench_sampling"] = _ocrbench_sampling(sampled, _read(raw, "ocrbench-meta"))
    assert result["ocrbench_sampling"]["panel_sha256"] == result["oracle"]["ocrbench"]["dflash"]["panel"]["panel_sha256"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, allow_nan=False) + "\n", encoding="utf-8")
