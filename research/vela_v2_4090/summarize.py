"""Recompute the single-GPU pilot tables from the archived JSON observations."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

import numpy as np


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as fh:
        return json.load(fh)


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[inverse]


def correlation(x, y):
    x, y = ranks(x), ranks(y)
    return np.corrcoef(x, y)[0, 1] if np.ptp(x) and np.ptp(y) else np.nan


def probe_summary(record):
    # Resample complete images within each task. Multiple answer tokens from
    # the same image are correlated and stay together in every bootstrap draw.
    samples = record["samples"]
    groups = {k: [i for i, s in enumerate(samples) if s["stratum"] == k] for k in {s["stratum"] for s in samples}}
    toks = [np.asarray([(t["proxy"], t["kl_image_to_text"]) for t in s["tokens"]]) for s in samples]
    times = np.asarray([[sum(t[a + "_seconds"] for t in s["timings"]) for a in ("off", "on")] for s in samples])
    rng = np.random.default_rng(42)
    intervals = []
    for _ in range(1000):
        ix = np.concatenate([rng.choice(groups[k], len(groups[k]), replace=True) for k in sorted(groups)])
        tok = np.concatenate([toks[i] for i in ix])
        off, on = times[ix].sum(0)
        intervals.append((correlation(tok[:, 0], tok[:, 1]), (on / off - 1) * 100))
    ci = np.nanquantile(intervals, [0.025, 0.975], axis=0)
    metrics = record["summary"]
    return {
        "images": len(samples),
        "tokens": metrics["token_count"],
        "spearman": metrics["spearman_proxy_kl"],
        "image_bootstrap_rho95": ci[:, 0].tolist(),
        "overhead_percent": metrics["probe_overhead_percent"],
        "image_bootstrap_overhead95": ci[:, 1].tolist(),
        "by_stratum": metrics["by_stratum"],
    }


def window_summary(records):
    reference = records[0]
    for r in records:
        w = r["window"]
        if not w["synchronized"] or w["updates"] != reference["window"]["updates"]:
            raise ValueError("Incomplete or unequal training windows")
        for key in ("device_name", "feature_digest", "checkpoint_sha256", "seed"):
            if r[key] != reference[key]:
                raise ValueError(f"Changed training-window identity: {key}")
        for key in ("samples", "effective_positions", "allocated_blocks", "kept_blocks"):
            if w["workload"][key] != reference["window"]["workload"][key]:
                raise ValueError(f"Unmatched logical workload: {key}")
    windows = [x["window"] for x in records]
    wall = sum(w["wall_s"] for w in windows)
    return {
        "n": len(records),
        "per_window_ms": [w["update_time_ms"] for w in windows],
        "median_ms": median(w["update_time_ms"] for w in windows),
        "pooled_positions_per_s": sum(w["workload"]["effective_positions"] for w in windows) / wall,
        "peak_allocated_gib": max(w["peak"]["cuda:0"]["allocated_gib"] for w in windows),
        "peak_reserved_gib": max(w["peak"]["cuda:0"]["reserved_gib"] for w in windows),
        "per_window_workload": reference["window"]["workload"],
    }


def summarize(folder):
    records = {
        p.name.split(".json")[0]: read(p)
        for p in sorted(folder.iterdir())
        if p.name.endswith((".json", ".json.gz"))
    }
    out = {"training": {}, "kernels": {}, "probes": {}}
    train = {k: v for k, v in records.items() if k.startswith(("real_", "dynamic_owner_"))}
    if train:
        window_summary(list(train.values()))
    for arm in ("real_ref", "real_head", "real_compact", "real_owner", "dynamic_owner"):
        rows = [v for k, v in train.items() if k.rsplit("_", 1)[0] == arm]
        if rows:
            out["training"][arm] = window_summary(rows)
    for k, v in records.items():
        if k.startswith(("final_exact_", "latest_exact_", "latest_routed_")):
            out["kernels"][k] = {
                a: {
                    "status": x["status"],
                    "forward_backward_ms": x.get("median", {}).get("forward_backward_ms"),
                    "prepare_forward_backward_ms": x.get("median", {}).get("prepare_forward_backward_ms"),
                    "independent_parity": x.get(
                        "independent_parity_verified", x.get("parity", {}).get("independent_parity_verified")
                    ),
                }
                for a, x in v["arms"].items()
            }
        if k.startswith("current_probe_"):
            out["probes"][k] = probe_summary(v)
    if "scoring_8b" in records:
        out["scoring"] = records["scoring_8b"]["summary"]
    for name in ("control_v2", "control_warm"):
        if name in records:
            out[name] = records[name]["summary"]
    layouts = {k: v for k, v in records.items() if k.startswith("layout_")}
    if layouts:
        first = next(iter(layouts.values()))
        for value in layouts.values():
            for key in ("seed", "device_name", "feature_digest", "checkpoint_sha256"):
                if first[key] != value[key]:
                    raise ValueError(f"Changed layout comparison identity: {key}")
            for key in ("samples", "effective_positions", "kept_blocks"):
                if first["window"]["workload"][key] != value["window"]["workload"][key]:
                    raise ValueError(f"Changed logical supervision between layout arms: {key}")
    out["layout"] = {k: window_summary([v]) for k, v in layouts.items()}
    if "route_weight_smoke" in records:
        r = records["route_weight_smoke"]
        out["route_weight_smoke"] = {"layout": r["execution"], "window": r["window"]}
    if "cli_resume" in records:
        out["cli_resume"] = records["cli_resume"]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = json.dumps(summarize(args.raw), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(result)
    else:
        print(result, end="")
