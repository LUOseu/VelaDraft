"""Recompute slot diagnostics and paired token equality from raw rounds."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.benchmark_visual_probe import _head_audit_timing
from vlm_dflash.eval.sampling import summarize_pairs
from vlm_dflash.eval.slot_oracle import summarize_oracle
from vlm_dflash.eval.visual_probe_audit import _candidates, spearman, split_probe_images, summarize_head_audit


def read_record(raw, name):
    with gzip.open(raw / f"{name}.json.gz", "rt") as fh:
        return json.load(fh)


def _head_readout(raw):
    report = read_record(raw, "qwen3vl8b_head_audit")
    captured = report["head_audit"]
    rows = report["samples"]
    with np.load(raw / "qwen3vl8b_head_masses.npz", allow_pickle=False) as data:
        for index, sample in enumerate(rows):
            sample["visual_head_mass"] = data[f"sample_{index}"].tolist()
    split = split_probe_images(rows, calibration_fraction=captured["calibration_fraction"], seed=captured["split_seed"])
    layers, vocab_size = captured["layer_ids"], captured["vocab_size"]
    summary = summarize_head_audit(rows, split, layer_ids=layers,
                                   reference_layer_ids=captured["reference_layer_ids"], vocab_size=vocab_size)
    assert all(summary[key] == captured[key] for key in summary)
    timing = _head_audit_timing(rows)
    assert timing == captured["timing"]

    selected = summary["selected_candidate"]
    clusters = defaultdict(dict)
    for index in split["heldout"]:
        row = rows[index]
        tokens = row["tokens"]
        mass = np.asarray([token["visual_mass"] for token in tokens])
        entropy = np.asarray([token["target_entropy"] for token in tokens]) / math.log(vocab_size)
        kl = np.asarray([token["kl_image_to_text"] for token in tokens])
        heads = np.asarray(row["visual_head_mass"])
        values = next(values for name, _, values in _candidates(heads, mass, entropy, layers) if name == selected)
        items = clusters[row["stratum"]].setdefault(row["image_rgb_sha256"], [])
        items.append(np.stack((values, mass * entropy, kl)))

    groups = [[np.concatenate(items, axis=1) for items in images.values()] for images in clusters.values()]
    rng = random.Random(42)
    bootstrap = []
    for _ in range(2000):
        a, b, kl = np.concatenate([image for group in groups for image in rng.choices(group, k=len(group))], axis=1)
        first, second = spearman(a, kl), spearman(b, kl)
        if first is not None and second is not None:
            bootstrap.append(first - second)
    return {
        "images_by_split": {key: summary["split"][key]["image_count"] for key in split},
        "tokens_by_split": {key: summary["split"][key]["token_count"] for key in split},
        "selected": {"candidate": selected, **summary["candidates"][selected]},
        "heldout": summary["heldout"],
        "timing": timing,
        "heldout_fixed_candidate_delta_ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "heldout_bootstrap_images": {"seed": 42, "valid_resamples": len(bootstrap), "stratification": "task"},
    }


def summarize(raw):
    oracle = read_record(raw, "qwen3vl8b_slot_oracle")
    sampling = read_record(raw, "qwen3vl8b_sampling")
    lineage = read_record(raw, "stage2_lineage")
    stages = oracle["checkpoints"]
    assert stages["stage1"]["sha256"] == stages["stage2"]["base_checkpoint_sha256"] == lineage["stage1_sha256"]
    assert stages["stage2"]["sha256"] == sampling["checkpoint"]["sha256"] == lineage["stage2_sha256"]
    assert oracle["panel"]["rows_sha256"] == sampling["data"]["validation_sha256"]
    assert oracle["target_identity"] == sampling["target_identity"]
    assert sampling["complete"] and sampling["data"]["train_validation_image_overlap"] == 0
    ids = [request["id"] for request in sampling["requests"]]
    output = {"images": len(ids), "slot_oracle": {}, "sampling": {}, "stage2": {}}
    paired_anchors = None
    for name, stage in stages.items():
        records = stage["records"]
        assert [record["id"] for record in records] == ids
        anchors = [[(a["generated_anchor_index"], a["anchor_token_id"]) for a in r["anchors"]] for r in records]
        if paired_anchors is None:
            paired_anchors = anchors
        assert paired_anchors == anchors
        for record in records:
            deployed = record["deployed_greedy"]
            assert deployed["token_exact"] == (deployed["generated_ids"] == record["target_greedy_ids"])
        by_slot, greedy = summarize_oracle(records, block_size=oracle["block_size"])
        assert by_slot == stage["oracle_summary"] and greedy == stage["deployed_greedy"]
        output["slot_oracle"][name] = {"by_slot": by_slot, "deployed_greedy": greedy}

    for temperature in sampling["temperatures"]:
        pairs = []
        distinct = {}
        for request in sampling["requests"]:
            runs = [pair for pair in request["pairs"] if pair["temperature"] == temperature]
            assert sorted(pair["seed"] for pair in runs) == sorted(sampling["seeds"])
            for pair in runs:
                assert pair["token_exact"] == (pair["target_only"]["tokens"] == pair["drafter"]["tokens"])
            pairs.extend(runs)
            distinct[request["id"]] = len({tuple(pair["target_only"]["tokens"]) for pair in runs})
        counts = summarize_pairs(pairs, sampling["checkpoint"]["block_size"])
        counts["distinct_target_completions_per_request"] = distinct
        assert counts == sampling["summary"][str(temperature)]["all_seeds"]
        output["sampling"][str(temperature)] = counts

    training = read_record(raw, "stage2_train_summary")
    with gzip.open(raw / "stage2_train_log.jsonl.gz", "rt") as fh:
        steps = [json.loads(line) for line in fh if line.strip()]
    assert training["updates"] == len(steps) == lineage["stage2_step"]
    output["stage2"] = {"updates": len(steps), **{
        key: training[key] for key in ("objective", "completed_update_wall_seconds", "peak_allocated_bytes")
    }}
    if (raw / "qwen3vl8b_head_audit.json.gz").is_file():
        output["head_audit"] = _head_readout(raw)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, allow_nan=False) + "\n", encoding="utf-8")
