"""Reconcile gradient collective counters and matched training windows."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as source:
        return source.read()


def load(raw, label):
    if int(read(raw, f"{label}.exit")):
        raise ValueError(f"Failed distributed run {label}.")
    return json.loads(read(raw, f"{label}.json"))


def gradient_only(raw):
    report = load(raw, "gradient-only")
    shapes = report["parameters"]
    payload = 4 * sum(math.prod(shape) for _, shape in shapes)
    ranks = report["windows_by_rank"]
    if len(ranks) != report["world"] or report["world"] != 4 or report["backend"] != "gloo":
        raise ValueError("Gradient communication ran on a different topology.")
    by_cap = {}
    for cap in report["bucket_mib"]:
        windows = []
        stats = None
        for rows in zip(*ranks, strict=True):
            if rows[0]["bucket_mib"] == cap:
                if any(row["bucket_mib"] != cap or row["repeat"] != rows[0]["repeat"]
                       or not row["elementwise_verified"] or row["input_bytes"] != payload
                       or row["max_pack_bytes"] > cap << 20 for row in rows):
                    raise ValueError("Gradient collective timing doesn't match the verified inputs.")
                for row in rows:
                    current = {key: row[key] for key in ("calls", "input_bytes", "max_pack_bytes")}
                    if stats is None:
                        stats = current
                    if current != stats:
                        raise ValueError("The effective collective layout changed between ranks or windows.")
                if rows[0]["repeat"]:
                    windows.append(max(row["seconds"] for row in rows))
        if stats is None or len(windows) != report["repeats"] or any(not math.isfinite(s) or s <= 0 for s in windows):
            raise ValueError("Missing gradient timing windows.")
        by_cap[cap] = {**stats, "critical_rank_seconds": windows, "median_seconds": median(windows)}
    if by_cap[0]["calls"] != len(shapes) or by_cap[0]["max_pack_bytes"]:
        raise ValueError("The baseline didn't submit each trainable parameter individually.")
    return {"parameters": len(shapes), "elements": payload // 4, "world": report["world"],
            "checkpoint_sha256": report["checkpoint_sha256"], "by_cap": by_cap}


def training_pair(raw, prefix, cap, *, steps, rows, world, backend):
    baseline = load(raw, f"{prefix}-0")
    treatment = load(raw, f"{prefix}-{cap}")
    if (
        len(baseline["losses"]) != steps or len(treatment["losses"]) != steps
        or not all(math.isclose(a, b, rel_tol=2e-6, abs_tol=3e-6)
                   for a, b in zip(baseline["losses"], treatment["losses"], strict=True))
        or any(not run["updated_draft"] or len(run["visual_rows_per_rank"]) != world or run["backend"] != backend
               for run in (baseline, treatment))
    ):
        raise ValueError("Training controls changed the topology, loss or update count.")
    out = {}
    ref_cfg = dict(baseline["profile"]["execution"])
    if ref_cfg.pop("grad_bucket_bytes") != 0:
        raise ValueError("Expected the baseline to use per-tensor gradient reductions.")
    for arm, limit, run in (("individual", 0, baseline), ("bucketed", cap << 20, treatment)):
        profile = run["profile"]
        config = dict(profile["execution"])
        if config.pop("grad_bucket_bytes") != limit or config != ref_cfg:
            raise ValueError("The training configuration changed beyond the bucket cap.")
        updates = profile["updates"]
        if len(updates) != steps or any(u["visual_rows"] != rows for u in updates):
            raise ValueError("The training pair processed different visual work.")
        workload = []
        for item in updates:
            counts = item["gradient_all_reduce_calls_per_rank"]
            payload = item["gradient_input_bytes_per_rank"]
            pack = item["gradient_max_pack_bytes_per_rank"]
            if any(len(v) != world or len(set(v)) != 1 for v in (counts, payload, pack)) or pack[0] > limit:
                raise ValueError("Reported parameter collectives differ by rank or exceed the cap.")
            workload.append({"calls": counts[0], "input_bytes": payload[0], "max_pack_bytes": pack[0]})
        if not all(w == workload[0] for w in workload):
            raise ValueError("The parameter layouts changed across training updates.")
        measured = updates[1:] if steps > 1 else updates
        out[arm] = {**workload[0], "losses": run["losses"],
                    "median_update_seconds": median(u["update_seconds"] for u in measured),
                    "median_train_step_seconds": median(u["train_step_seconds"] for u in measured),
                    "peak_allocated_bytes": max((v for u in measured for v in u["peak_allocated_bytes_per_rank"]
                                                 if v is not None), default=None),
                    "all_updates": updates}
    if out["individual"]["input_bytes"] != out["bucketed"]["input_bytes"]:
        raise ValueError("The training comparison changed gradient payload size.")
    for key in ("sample_ids", "visual_rows_per_rank", "anchor_blocks_per_rank",
                "feature_digest", "initial_checkpoint_sha256"):
        if baseline.get(key) != treatment.get(key):
            raise ValueError(f"Changed training input at {key}.")
    return out


def summarize(raw):
    gradients = gradient_only(raw)
    video = training_pair(raw, "video", 64, steps=1, rows=135168, world=1, backend="nccl")
    if (gradients["checkpoint_sha256"] != load(raw, "video-0")["initial_checkpoint_sha256"]
            or any(video[mode][field] != gradients["by_cap"][cap][field]
                   for mode, cap in (("individual", 0), ("bucketed", 64))
                   for field in ("calls", "input_bytes", "max_pack_bytes"))):
        raise ValueError("The captured-video run used a different real parameter layout or checkpoint.")
    return {
        "gradient_only": gradients,
        "synthetic_gloo_training": training_pair(raw, "synthetic", 1, steps=4, rows=270336, world=8, backend="gloo"),
        "captured_nccl_training": video,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, sort_keys=True, allow_nan=False) + "\n")
