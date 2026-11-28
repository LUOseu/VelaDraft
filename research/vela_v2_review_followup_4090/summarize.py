"""Recompute the two paired 4090 training comparisons from archived windows."""

import argparse
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import median


COMPARISONS = {
    "stack": (
        ("eager", "stacked"),
        {"train": {"compile_draft_layers": (False, True), "defer_step_metrics": (False, True)}},
    ),
    "video": (
        ("flex", "vela"),
        {"drafter": {"attention_backend": ("flex_attention", "vela_attn"), "vela_backward": ("atomic", "kv_owner"),
                     "vela_grouped_forward": (False, True), "vela_contiguous_context": (False, True)}},
    ),
}
STEP_METRICS = ("loss", "accuracy", "accept_len", "slot0_accuracy", "grad_norm")
CUDA_BACKENDS = {"flex_attention": "flex_attention", "vela_attn": "vela_attn_triton"}


def read_text(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as source:
        return source.read()


def compare(raw, labels, switches):
    baseline, treatment = labels
    order = (f"{baseline}-a", f"{treatment}-a", f"{treatment}-b", f"{baseline}-b")
    readings = {}
    failed = {}
    controls = reference = None
    for arm in order:
        exit_code = int(read_text(raw, f"{arm}.exit"))
        if exit_code:
            lines = read_text(raw, f"{arm}.log").strip().splitlines()
            failed[arm] = {"exit_code": exit_code, "last_log_line": lines[-1] if lines else None}
            continue
        result = json.loads(read_text(raw, f"{arm}.json"))
        steps = [json.loads(row) for row in read_text(raw, f"{arm}_updates.jsonl").splitlines()]
        config = result["config"]
        expected_backend = CUDA_BACKENDS[config["drafter"]["attention_backend"]]
        treated = arm.startswith(f"{treatment}-")
        for section, settings in switches.items():
            for name, (original, changed) in settings.items():
                value = config[section].pop(name, original)
                if value != (changed if treated else original):
                    raise ValueError(f"Unexpected {section}.{name} for {arm}.")

        window = result["window"]
        start, stop = window["start_step"], window["stop_step"]
        measured = steps[start:stop]
        attention = result["attention"]
        context = attention["memory_plan"]["context_len"]
        work = window["workload"]
        positions = work["effective_positions"]
        if ([step["step"] for step in steps] != list(range(1, stop + 1)) or window["updates"] != stop - start
                or sum(row["w_effective_positions"] for row in measured) != positions
                or sum(row["samples"] for row in measured) != window["samples"]
                or len(result["optimizer_cuda_ms"]) != len(measured)
                or not window["synchronized"] or not isfinite(window["wall_s"]) or window["wall_s"] <= 0):
            raise ValueError(f"Inconsistent timed work for {arm}.")
        effective_backends = attention["measurement_window"]["effective_backends"]
        if effective_backends != [expected_backend] or attention["fallback_reasons"]:
            raise ValueError(f"Unexpected attention backend or fallback in {arm}: {effective_backends}.")
        signature = {key: result[key] for key in (
            "seed", "feature_digest", "checkpoint_sha256", "worktree_source_sha256", "torch", "device_name",
        )}
        signature.update(config=config, window={key: window[key] for key in (
            "start_step", "stop_step", "samples", "workload",
        )}, last_context_tokens=context,
            per_step_positions=[row["w_effective_positions"] for row in measured])
        metrics = [{key: row[key] for key in STEP_METRICS} for row in measured]
        if any(not isfinite(value) for row in metrics for value in row.values()):
            raise ValueError(f"Nonfinite training metrics for {arm}.")
        if controls is None:
            controls, reference = signature, metrics
        if signature != controls:
            raise ValueError(f"Training inputs or supervised work differ in {arm}.")
        readings[arm] = {
            "samples": window["samples"], "positions": positions, "seconds": window["wall_s"],
            "positions_per_s": positions / window["wall_s"],
            "update_ms": 1000 * window["wall_s"] / len(measured),
            "peak_allocated_gib": window["peak"][result["device"]]["allocated_gib"],
            "optimizer_cuda_ms_median": median(result["optimizer_cuda_ms"]),
            "process_seconds": float(read_text(raw, f"{arm}.wall")),
            "effective_attention_backends": effective_backends,
            "max_abs_step_delta": {
                key: max(abs(a[key] - b[key]) for a, b in zip(reference, metrics, strict=True))
                for key in STEP_METRICS
            },
        }

    pooled = {}
    for label in labels:
        group = [readings[arm] for arm in order if arm.startswith(f"{label}-") and arm in readings]
        if group:
            pooled[label] = sum(row["positions"] for row in group) / sum(row["seconds"] for row in group)
    return {
        "controls": controls, "run_order": order, "runs": readings, "failed_runs": failed,
        "pooled_positions_per_s": pooled,
        "change_percent": 100 * (pooled[treatment] / pooled[baseline] - 1) if not failed else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {name: compare(args.raw / name, *setting) for name, setting in COMPARISONS.items()}
    capture = json.loads(read_text(args.raw / "video", "capture_summary.json"))
    if result["video"]["controls"]["last_context_tokens"] != capture["sequence_tokens"]:
        raise ValueError("The ordinary trainer must consume the full captured video sequence.")
    result["video"]["capture"] = {key: capture[key] for key in (
        "video_tokens", "sequence_tokens", "video_grid_thw", "video_token_id", "hidden_sha256", "position3_sha256",
    )}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
