"""Recompute the visual logit bias selection and matched rollout effects."""

import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_borrowed_budget_4090.summarize import contrast, metrics
from research.vela_v2_visual_layer_mapping_4090.summarize import load, readout, verify_stage


ARMS = ("projected_budget", "borrowed_kv", "borrowed_bias")
LAYER_BIASES = "visual_logit_biases"


def summarize(raw):
    calibration = load(raw, "calibration")
    holdout = load(raw, "holdout")
    baseline = (0., 0., 0.)
    heldout_hashes = set(calibration["heldout_image_sha256"])
    screen, screen_images = verify_stage(calibration["search"], baseline, heldout_hashes, settings_key=LAYER_BIASES)
    selection, _ = verify_stage(calibration["selection"], baseline, heldout_hashes | screen_images,
                                settings_key=LAYER_BIASES)
    candidate = next(row[0] for row in selection if row[0] != baseline)
    expected = {baseline}
    for value in (-4., -2., -1., 1., 2., 4.):
        expected |= {(value,) * 3, (value, 0., 0.), (0., value, 0.), (0., 0., value)}
    expected_shortlist = [baseline, *(row[0] for row in screen if row[0] != baseline)][:5]
    if (expected != {bias for bias, _ in screen} or tuple(calibration["baseline"]) != baseline
            or [tuple(row) for row in calibration["selection"][LAYER_BIASES]] != expected_shortlist
            or tuple(calibration["selected"]) != selection[0][0] or calibration["seed"] != 42
            or calibration["visual_limit"] != 128 or calibration["images_per_stage"] != 12
            or calibration["native_kv_target_layer_ids"] != [1, 17, 33]
            or holdout["native_kv_target_layer_ids"] != calibration["native_kv_target_layer_ids"]
            or tuple(holdout[LAYER_BIASES]) != candidate or tuple(holdout["arms"]) != ARMS
            or holdout["config_file_sha256"] != calibration["config_file_sha256"]
            or holdout["checkpoint"]["sha256"] != calibration["checkpoint_sha256"]
            or holdout["borrowed_visual_limit"] != 128 or holdout["block_size"] != 8
            or holdout["dataset"] != calibration["heldout_data"] or len(holdout["samples"]) != 16
            or not holdout["complete"] or not holdout["passed"]
            or {item["sha256"] for row in holdout["samples"] for item in row["images"]} != heldout_hashes):
        raise ValueError("Calibration decision or held-out execution has changed.")
    runs = readout(holdout, ARMS)
    baseline_run, bias_run, projected = runs["borrowed_kv"], runs["borrowed_bias"], runs["projected_budget"]
    difference = [b[1] - a[1] for a, b in zip(bias_run, baseline_run)]
    kernel = load(raw, "kernel")
    geometry = (kernel["dtype"], kernel["query_heads"], kernel["kv_heads"], kernel["query_tokens"],
                kernel["local_tokens"], kernel["head_size"], kernel["launches_per_graph"])
    cases = kernel["cases"]
    if (geometry != ("torch.bfloat16", 32, 8, 8, 256, 128, 64)
            or [(case["batch"], case["visual_tokens"]) for case in cases] != [(1, 128), (2, 128), (1, 1024), (2, 1024)]):
        raise ValueError("The matched kernel benchmark geometry changed.")
    timings = []
    for case in cases:
        windows = case["kernel_us_windows"]
        if (set(windows) != {"0.0", "-4.0"}
                or any(len(values) != 8 or any(not math.isfinite(v) or v <= 0 for v in values)
                       for values in windows.values())):
            raise ValueError("Expected eight positive timing windows per bias and geometry.")
        medians = {bias: median(values) for bias, values in windows.items()}
        if medians != case["kernel_us_median"]:
            raise ValueError("Kernel medians disagree with raw timing windows.")
        timings.append({"batch": case["batch"], "visual_tokens": case["visual_tokens"], "median_us": medians,
                        "bias_delta_pct": 100 * (medians["-4.0"] / medians["0.0"] - 1)})
    return {
        "selected": selection[0][0], "evaluated_biases": candidate, "searched_configurations": len(screen),
        "search_top_and_default": [screen[0], next(row for row in screen if row[0] == baseline)],
        "selection_ranking": selection,
        "calibration_stage_seconds": {key: calibration[key]["synchronized_seconds"] for key in ("search", "selection")},
        "holdout": {arm: metrics(rows) for arm, rows in runs.items()},
        "vs_default": contrast([bias_run], [baseline_run]), "vs_projected": contrast([bias_run], [projected]),
        "images_with_fewer_equal_more_rounds": [sum(d > 0 for d in difference), sum(d == 0 for d in difference),
                                               sum(d < 0 for d in difference)],
        "kernel": timings,
    }


if __name__ == "__main__":
    print(json.dumps(summarize(Path(__file__).with_name("raw")), indent=2, sort_keys=True, allow_nan=False))
