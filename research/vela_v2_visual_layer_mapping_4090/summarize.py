"""Recompute the calibration selection and matched greedy rollout contrasts."""

import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_borrowed_budget_4090.summarize import contrast, metrics


ARMS = ("projected_budget", "borrowed_kv", "borrowed_candidate")


def load(raw, name):
    with gzip.open(raw / f"{name}.json.gz", "rt") as stream:
        return json.load(stream)


def verify_stage(stage, baseline, heldout, *, settings_key="mappings"):
    maps = [tuple(mapping) for mapping in stage[settings_key]]
    samples = stage["samples"]
    if (len(samples) != 12 or len({row["id"] for row in samples}) != 12 or len(maps) != len(set(maps))
            or maps[0] != baseline
            or settings_key == "mappings" and any(tuple(sorted(set(mapping))) != mapping for mapping in maps)):
        raise ValueError("The planned calibration stage changed.")
    hashes = set()
    counts = [[0] * 7 for _ in maps]
    for row in samples:
        media = set(row["image_sha256"])
        if (not media or media.intersection(heldout | hashes) or len(set(row["anchors"])) != 3
                or len(row["teacher_ids"]) != 3 or len(row["visual_rows"]) != 3
                or len(row["draft_ids_by_mapping"]) != len(maps)
                or any(not 0 < size <= 128 for size in row["visual_rows"])):
            raise ValueError(f"Overlapping calibration media or unmatched visual budget for {row['id']}.")
        hashes.update(media)
        for k, proposals in enumerate(row["draft_ids_by_mapping"]):
            if len(proposals) != 3:
                raise ValueError("Every mapping must score every anchor.")
            for proposed, expected in zip(proposals, row["teacher_ids"]):
                if len(proposed) != 7 or len(expected) != 7:
                    raise ValueError("Unexpected proposal or teacher horizon.")
                for slot, (a, b) in enumerate(zip(proposed, expected)):
                    if a != b:
                        break
                    counts[k][slot] += 1
    if counts != stage["survival_counts"]:
        raise ValueError("Archived calibration predictions do not match prefix counts.")
    ranked = sorted(zip(maps, counts), key=lambda item: (-sum(item[1]), -item[1][2], item[0] != baseline, item[0]))
    return ranked, hashes


def readout(holdout, arms):
    runs = {arm: [] for arm in arms}
    for sample in holdout["samples"]:
        pair, = sample["pairs"]
        visual = sample["prompt_visual_tokens"]
        text = sample["prompt_tokens"] - visual
        if min(visual, 128) != sample["borrowed_visual_tokens"]:
            raise ValueError("The held-out visual budget changed.")
        for arm in arms:
            row = pair[arm]
            projected = arm == "projected_budget"
            cache = text + (min(visual, 128) if projected else 0) + 8
            events = row["acceptance_events"]
            slots = [(sum(event["accepted_tokens"] >= k for event in events),
                      sum(event["draft_tokens"] >= k for event in events)) for k in range(1, 8)]
            if (not row["token_exact"] or row["tokens"] != sample["target_tokens"] or row["new_tokens"] != 32
                    or len(row["tokens"]) != 32 or not row["cache_geometry_verified"]
                    or row["first_draft_cache_rows"] != [cache] * 3 or len(events) != row["verify_steps"]
                    or row["draft_attention_backends"] != ["flex_attention" if projected else "shared_visual_triton"] * 3):
                raise ValueError(f"Invalid acceptance or cache trace for {sample['id']}/{arm}.")
            runs[arm].append((32, len(events), slots))
    return runs


def summarize(raw):
    calibration = load(raw, "calibration")
    holdout = load(raw, "holdout")
    baseline = tuple(calibration["baseline"])
    heldout = set(calibration["heldout_image_sha256"])
    screen, screen_images = verify_stage(calibration["search"], baseline, heldout)
    shortlist, _ = verify_stage(calibration["selection"], baseline, heldout | screen_images)
    candidate = next(item[0] for item in shortlist if item[0] != baseline)
    expected_shortlist = [baseline, *(item[0] for item in screen if item[0] != baseline)][:5]
    if (len(screen) != 64 or baseline != (1, 17, 33)
            or any(sum(a != b for a, b in zip(mapping, baseline)) > 1 for mapping, _ in screen)
            or calibration["images_per_stage"] != 12 or calibration["shortlist_size"] != 4
            or calibration["visual_limit"] != 128 or calibration["seed"] != 42
            or list(shortlist[0][0]) != calibration["selected"]
            or [tuple(mapping) for mapping in calibration["selection"]["mappings"]] != expected_shortlist
            or tuple(holdout["arms"]) != ARMS or tuple(holdout["native_kv_target_layer_ids"]) != baseline
            or tuple(holdout["candidate_native_kv_target_layer_ids"]) != candidate
            or holdout["dataset"] != calibration["heldout_data"]
            or holdout["checkpoint"]["sha256"] != calibration["checkpoint_sha256"]
            or holdout["config_file_sha256"] != calibration["config_file_sha256"]
            or holdout["borrowed_visual_limit"] != 128 or holdout["block_size"] != 8
            or not holdout["passed"] or not holdout["complete"] or len(holdout["samples"]) != 16
            or {item["sha256"] for row in holdout["samples"] for item in row["images"]} != heldout):
        raise ValueError("Calibration decisions or held-out controls changed.")

    runs = readout(holdout, ARMS)
    result = {arm: metrics(items) for arm, items in runs.items()}
    alternative, default = runs["borrowed_candidate"], runs["borrowed_kv"]
    per_image = [b[1] - a[1] for a, b in zip(alternative, default)]
    return {
        "baseline": baseline, "selected": calibration["selected"], "evaluated_alternative": candidate,
        "searched_mappings": len(screen), "search_top_and_default": [screen[0], next(x for x in screen if x[0] == baseline)],
        "selection_ranking": shortlist, "calibration_stage_seconds": {
            key: calibration[key]["synchronized_seconds"] for key in ("search", "selection")
        },
        "holdout": result,
        "alternative_minus_default": contrast([alternative], [default]),
        "alternative_minus_projected": contrast([alternative], [runs["projected_budget"]]),
        "images_with_fewer_equal_more_rounds": [sum(d > 0 for d in per_image), sum(d == 0 for d in per_image),
                                               sum(d < 0 for d in per_image)],
    }


if __name__ == "__main__":
    print(json.dumps(summarize(Path(__file__).with_name("raw")), indent=2, sort_keys=True, allow_nan=False))
