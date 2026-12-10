"""Publication plots for observed VelaServe workloads."""

from __future__ import annotations

from collections import defaultdict
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {
    "triton-ar": "SGLang Triton",
    "flashinfer-ar": "SGLang FlashInfer",
    "vllm-ar": "vLLM AR",
    "projected": "Projected DFlash",
    "vela-triton": "VelaServe Triton",
    "vela-flashinfer": "VelaServe FlashInfer",
    "vela-static": "Static route",
    "vela-no-verify": "−VelaVerify",
    "vela-no-route": "−VelaRoute",
    "vela-no-schedule": "−VelaSchedule",
    "vela-no-text-prefill": "−TextOnlyPrefill",
}
COLORS = ("#0072B2", "#56B4E9", "#CC79A7", "#E69F00", "#009E73", "#D55E00", "#777777")
STAGES = {
    "prefill": "Prefill",
    "draft": "Draft",
    "route": "Routing",
    "target": "Target",
    "verify": "Target verify",
    "host": "Host",
    "residual": "Other scheduler",
}


def _label(arm, variant):
    label = LABELS.get(arm, arm)
    return f"{label} (unified)" if variant == "unified" else label


def _key(row):
    return row["arm"], row["variant"]


def _save(fig, out, name):
    paths = []
    for suffix, metadata in (("svg", {"Date": None}), ("png", {"Software": "VelaServe suite"})):
        path = out / f"{name}.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight", metadata=metadata)
        paths.append(str(path.relative_to(out.parent)))
    plt.close(fig)
    return paths


def _lines(points, out, name, xlabel, ylabel):
    if not points:
        return []
    fig, axis = plt.subplots(figsize=(6.2, 3.4))
    for index, ((arm, variant), pairs) in enumerate(sorted(points.items())):
        grouped = defaultdict(list)
        for x_value, y_value in pairs:
            grouped[x_value].append(y_value)
        x = sorted(grouped)
        y = [median(grouped[value]) for value in x]
        axis.plot(x, y, marker=("o", "s", "^", "d")[index % 4],
                  color=COLORS[index % len(COLORS)], label=_label(arm, variant))
    axis.axhline(1, color="#909090", linewidth=0.8, linestyle="--")
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.legend(frameon=False, fontsize=8, ncols=2)
    return _save(fig, out, name)


def _throughput(rows, out, *, table, field, name, xlabel):
    points = defaultdict(list)
    for row in rows:
        work = row["workload"]
        if row["table"] != table or field not in work or row["speedup_vs_triton_ar"] is None:
            continue
        if table == 2 and work.get("concurrency") != 1:
            continue
        x = work[field] if field != "visual_tokens" else work[field] / 1024
        points[_key(row)].append((x, row["speedup_vs_triton_ar"]))
    return _lines(points, out, name, xlabel, "Output throughput speedup vs Triton AR")


def _radix(rows, out):
    by_clip = defaultdict(list)
    for row in rows:
        work = row["workload"]
        if row["table"] == 3 and work.get("turn") and row["ttft_p50_ms"]:
            identity = tuple(work.get("clip_ids") or ()), work.get("visual_tokens")
            by_clip[identity].append(row)
    paths = []
    for index, (_, group) in enumerate(sorted(by_clip.items(), key=lambda item: str(item[0])), 1):
        cold = {_key(row): row["ttft_p50_ms"] for row in group if row["workload"]["turn"] == 1}
        points = defaultdict(list)
        for row in group:
            if reference := cold.get(_key(row)):
                points[_key(row)].append((row["workload"]["turn"], reference / row["ttft_p50_ms"]))
        paths.extend(_lines(points, out, f"radix_turn_speedup_{index}", "Dialogue turn", "TTFT speedup vs cold turn"))
    return paths


def _comparison(rows, tables, condition):
    groups = defaultdict(list)
    for row in rows:
        if row["table"] in tables and condition(row):
            groups[(row["table"], row["workload"]["id"])].append(row)
    if groups:
        key = max(groups, key=lambda k: (len(groups[k]), groups[k][0]["workload"].get("visual_tokens") or 0,
                                        groups[k][0]["workload"].get("concurrency") or 0, k))
        return groups[key]
    return []


def _stages(rows, out):
    picked = _comparison(rows, (2, 3), lambda row: bool(STAGES.keys() & row["stage_ms"].keys()))
    if not picked:
        return []
    fig, axis = plt.subplots(figsize=(6.4, max(2.5, 0.48 * len(picked) + 0.8)))
    left = [0.0] * len(picked)
    for index, (key, label) in enumerate(STAGES.items()):
        bars = [row["stage_ms"].get(key, 0) for row in picked]
        if any(bars):
            axis.barh([_label(*_key(row)) for row in picked], bars,
                      left=left, label=label, color=COLORS[index])
            left = [a + b for a, b in zip(left, bars)]
    axis.set_xlabel("Mean instrumented stage latency (ms)")
    axis.legend(frameon=False, fontsize=8, ncols=3)
    axis.invert_yaxis()
    return _save(fig, out, "stage_latency_waterfall")


def _capacity(rows, out):
    picked = _comparison(rows, (4,), lambda row: row["kv_pool_slots"] is not None or row["goodput_req_s"] is not None)
    if not picked:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(7.4, max(2.7, 0.38 * len(picked) + 0.7)), sharey=True)
    labels = [_label(*_key(row)) for row in picked]
    for axis, key, xlabel in zip(axes, ("kv_pool_slots", "goodput_req_s"), ("KV pool slots", "Goodput (req/s)")):
        indices = [index for index, row in enumerate(picked) if row[key] is not None]
        axis.barh(indices, [picked[index][key] for index in indices], color=[COLORS[index % len(COLORS)] for index in indices])
        axis.set_xlabel(xlabel)
    axes[0].set_yticks(range(len(labels)), labels)
    axes[0].invert_yaxis()
    return _save(fig, out, "capacity_ablation")


def render(rows, out):
    complete = [row for row in rows if row["status"] == "complete"]
    if not complete:
        return []
    out.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.right": False,
             "axes.spines.top": False, "axes.axisbelow": True, "svg.hashsalt": "velaserve-suite-v1"}
    with plt.rc_context(style):
        return [
            *_throughput(complete, out, table=1, field="concurrency", name="image_speedup", xlabel="Client concurrency"),
            *_throughput(complete, out, table=2, field="visual_tokens", name="video_speedup", xlabel="Visual tokens (Ki)"),
            *_stages(complete, out),
            *_radix(complete, out),
            *_capacity(complete, out),
        ]
