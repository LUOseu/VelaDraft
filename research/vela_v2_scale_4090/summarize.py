"""Recompute the training throughput, probe, optimizer and serving pilot from its archive."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from xml.etree import ElementTree


def _read(raw, name):
    with gzip.open(raw / f"{name}.json.gz", "rt") as inp:
        return json.load(inp)


def _ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.] * len(order)
    lo = 0
    while lo < len(order):
        hi = lo + 1
        while hi < len(order) and values[order[hi]] == values[order[lo]]:
            hi += 1
        for index in order[lo:hi]:
            ranks[index] = (lo + hi - 1) / 2
        lo = hi
    return ranks


def _rho(x, y):
    first, second = _ranks(x), _ranks(y)
    mean = (len(first) - 1) / 2
    values = [(a - mean, b - mean) for a, b in zip(first, second, strict=True)]
    return sum(a * b for a, b in values) / math.sqrt(sum(a*a for a, _ in values) * sum(b*b for _, b in values))


def _train_arm(raw, name):
    result = _read(raw, name)
    window = result["window"]
    included = _window_updates(raw, name, window)
    peak = next(iter(window["peak"].values()))
    out = {
        "samples": window["samples"],
        "effective_positions": window["workload"]["effective_positions"],
        "seconds": window["wall_s"],
        "positions_per_second": window["effective_positions_per_s"],
        "samples_per_second": window["samples_per_s"],
        "ms_per_update": window["update_time_ms"],
        "peak_allocated_gib": peak["allocated_gib"],
        "head_calls": window["workload"]["student_head_calls"],
        "median_loader_wait_ms": 1e3 * median(row["data_s"] for row in included),
    }
    if "optimizer_cuda_ms" in result:
        out["median_optimizer_cuda_ms"] = median(result["optimizer_cuda_ms"])
    return out


def _window_updates(raw, name, window):
    with gzip.open(raw / f"{name}_updates.jsonl.gz", "rt") as inp:
        updates = [json.loads(line) for line in inp if line.strip()]
    return [row for row in updates if window["start_step"] < row["step"] <= window["stop_step"]]


def _sync_review(raw):
    series = {
        "microbatch_reads": {
            "baseline": ("base", "base_repeat"), "anchor_counts": ("counts", "counts_repeat"),
            "loss_check_at_update": ("loss", "loss_repeat"), "both": ("both", "both_repeat"),
        },
        "mmap_io": {"mmap": ("mmap_base_final", "mmap_base_final_repeat"),
                    "mmap_workers2_pinned": ("mmap_workers", "mmap_workers_repeat")},
    }
    varying_train_keys = {"offline_anchor_counts", "check_loss_at_update", "num_workers", "pin_memory", "non_blocking"}
    result = {}
    for experiment, arms in series.items():
        identity = None
        results = result[experiment] = {}
        for arm, names in arms.items():
            windows, waits, optimizer_times = [], [], []
            for name in names:
                name = f"sync_{name}"
                source = _read(raw, name)
                window = source["window"]
                config = dict(source["config"])
                config["train"] = {k: v for k, v in config["train"].items() if k not in varying_train_keys}
                observed = tuple(source[k] for k in (
                    "worktree_source_sha256", "feature_digest", "checkpoint_sha256", "torch", "device_name", "seed"
                )) + (config, window["samples"], window["workload"])
                if identity is None:
                    identity = observed
                assert observed == identity, f"Configuration or workload mismatch in {name}"
                updates = _window_updates(raw, name, window)
                assert len(updates) == window["updates"] == len(source["optimizer_cuda_ms"])
                waits.extend(row["data_s"] for row in updates)
                optimizer_times.extend(source["optimizer_cuda_ms"])
                windows.append(window)
            positions = sum(window["workload"]["effective_positions"] for window in windows)
            results[arm] = {
                "effective_positions": positions,
                "pooled_positions_per_s": positions / sum(w["wall_s"] for w in windows),
                "positions_per_s_by_window": [w["effective_positions_per_s"] for w in windows],
                "median_loader_wait_ms": 1e3 * median(waits),
                "median_optimizer_cuda_ms": median(optimizer_times),
                "max_allocated_gib": max(max(v["allocated_gib"] for v in w["peak"].values()) for w in windows),
            }
    return result


def _layer_compile_review(raw, training):
    result = {}
    reference = None
    eager_updates = None
    for mode in ("eager", "compile", "compile_stats_eager", "compile_stats_eager_repeat", "eager_repeat"):
        name = f"layers_{mode}"
        if name not in training:
            continue
        source = _read(raw, name)
        window = source["window"]
        identity = tuple(source[key] for key in (
            "worktree_source_sha256", "feature_digest", "checkpoint_sha256", "torch", "seed", "config"
        )) + (window["samples"], window["workload"])
        updates = _window_updates(raw, name, window)
        if reference is None:
            reference = identity
            eager_updates = updates
        assert identity == reference, f"Configuration or workload mismatch in {name}"
        with gzip.open(raw / f"{name}.log.gz", "rt") as fh:
            log = fh.read()
        compile_info = source["draft_layer_compile"]
        result[mode] = {
            **training[name],
            "benchmark_wall_seconds": compile_info["benchmark_wall_seconds"],
            "dynamo_unique_graphs": compile_info["counters"]["stats"]["unique_graphs"],
            "dynamo_hits_recompile_limit": "hit config.recompile_limit" in log,
            "max_abs_logged_delta_vs_eager": {
                key: max(abs(a[key] - b[key]) for a, b in zip(updates, eager_updates, strict=True))
                for key in ("loss", "accuracy", "accept_len", "grad_norm")
            },
        }
    pooled = {}
    for mode in ("eager", "compile_stats_eager"):
        windows = [result[name] for name in (mode, f"{mode}_repeat") if name in result]
        pooled[mode] = sum(window["effective_positions"] for window in windows) / sum(w["seconds"] for w in windows)
    return {"windows": result, "pooled_positions_per_s": pooled}


def _context_attention_sweep(raw):
    names = [f"{layout}-{length}" for layout in ("exact", "routed") for length in (512, 1024, 4096, 8192, 16384)]
    names.append("packed-ragged")
    result = {}
    for name in names:
        payload = _read(raw, f"context_attention_{name}")
        workload = payload["workload"]
        if name != "packed-ragged":
            length = int(name.rsplit("-", 1)[1])
            assert workload["image_tokens_per_row"] == [length]
            assert workload["routed_k"] == (256 if name.startswith("routed-") else None)
        result[name] = {
            "workload": workload,
            "gpu": payload["gpu"],
            "counter_status": {arm: row["status"] for arm, row in payload["counters"].items()},
            "arms": {arm: {key: row[key] for key in ("status", "median", "parity") if key in row}
                     for arm, row in payload["arms"].items()},
        }
    return result


def _probe(raw, name):
    report = _read(raw, name)
    rows = report["samples"]
    a = sum(pair["off_seconds"] for row in rows for pair in row["timings"])
    b = sum(pair["on_seconds"] for row in rows for pair in row["timings"])
    tokens = [token for row in rows for token in row["tokens"]]
    return {
        "samples": len(rows),
        "tokens": len(tokens),
        "off_seconds": a,
        "on_seconds": b,
        "overhead_percent": 100 * (b / a - 1),
        "correlation_to_kl": {k: _rho([t[k] for t in tokens], [t["kl_image_to_text"] for t in tokens])
                              for k in ("visual_mass", "target_entropy", "proxy")},
    }, tokens


def _junit(raw, name):
    with gzip.open(raw / f"{name}.xml.gz", "rb") as inp:
        suite = ElementTree.parse(inp).find("testsuite")
    stats = {k: int(suite.attrib[k]) for k in ("tests", "errors", "failures", "skipped")}
    return dict(**stats, passed=stats["tests"] - stats["errors"] - stats["failures"] - stats["skipped"])


def summarize(raw):
    out = {"training": {}, "probe": {}, "grouped_attention": {}, "rollout": {}, "smoke": {}}
    for path in sorted(raw.glob("*_updates.jsonl.gz")):
        run = path.name.removesuffix("_updates.jsonl.gz")
        out["training"][run] = _train_arm(raw, run)
    for label, arms in (("base", ("opt_base", "opt_base_repeat")),
                        ("worker2_ce512", ("opt_worker2_ce512", "opt_worker2_ce512_repeat"))):
        rows = [out["training"][arm] for arm in arms]
        out.setdefault("pooled_training_positions_per_second", {})[label] = (
            sum(row["effective_positions"] for row in rows) / sum(row["seconds"] for row in rows)
        )
    comparison = {}
    for name in ("q8-e8", "q8-e256", "q64-e8", "q64-e256"):
        out["probe"][name], comparison[name] = _probe(raw, name)
    base, best = comparison["q8-e8"], comparison["q64-e256"]
    assert [t["answer_id"] for t in base] == [t["answer_id"] for t in best]
    out["probe_numeric"] = {
        "max_abs_deltas": {k: max(abs(a[k] - b[k]) for a, b in zip(base, best, strict=True))
                           for k in ("visual_mass", "target_entropy", "proxy")},
        "matching_topk_index_digest": sum(a["ranked_indices_sha256"] == b["ranked_indices_sha256"]
                                          for a, b in zip(base, best, strict=True)),
    }
    for name in ("grouped_v512", "grouped_v8192", "grouped_v16384", "grouped_routed_v16384"):
        probe = _read(raw, name)
        out["grouped_attention"][name] = {arm: result["median"] for arm, result in probe["arms"].items()}
    plain = _read(raw, "representation_validation")
    out["representation"] = {
        name: {
            "prefix_tokens": sum(sample["representation"]["arms"][name]["matched_prefix"] for sample in plain["samples"]),
            "first_slot_hits": sum(sample["representation"]["arms"][name]["slot0_hit"] for sample in plain["samples"]),
        } for name in ("published_full", "published_matched", "borrowed_matched")
    }
    for name in ("borrowed_rollout", "borrowed_adapted64_rollout"):
        rollout = _read(raw, name)
        assert rollout["complete"]
        out["rollout"][name] = rollout["summary"]
    for path in sorted(raw.glob("*_train_summary.json.gz")):
        name = path.name.removesuffix(".json.gz")
        out["smoke"][name] = _read(raw, name)
    out["allocator_cpu"] = _read(raw, "allocator_cpu")["runs"]
    out["qa"] = {name: _junit(raw, name) for name in ("final_cuda", "extended_cuda", "extended_cpu", "grouped_cuda")}
    if "sync_base" in out["training"]:
        out["execution_sync_review"] = _sync_review(raw)
    if "layers_eager" in out["training"]:
        out["draft_layer_compile_review"] = _layer_compile_review(raw, out["training"])
    if (raw / "sync_final_cuda.xml.gz").is_file():
        out["qa"]["sync_final_cuda"] = _junit(raw, "sync_final_cuda")
    if (raw / "context_attention_exact-512.json.gz").is_file():
        out["context_attention_sweep"] = _context_attention_sweep(raw)
        out["qa"]["context_attention_cuda"] = _junit(raw, "context_attention_cuda")
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.write_text(json.dumps(summarize(args.raw), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
