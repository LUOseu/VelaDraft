"""Publication figures from complete, measured VelaServe receipts."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter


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
MARKERS = ("o", "s", "^", "D", "P", "v", "X", "<", "h", ">", "p")
STAGES = {
    "prefill": "Prefill",
    "draft": "Draft",
    "route": "Routing",
    "target": "Target",
    "verify": "Target verify",
    "host": "Host",
    "residual": "Other scheduler",
}
FIGURE_NAMES = (
    "fig1_image_concurrency",
    "fig2_video_scaling",
    "fig3_radix_multiturn",
    "fig4_kv_capacity_ablation",
    "fig5_kernel_bandwidth",
)
ANALYTICAL_FIGURE = "fig3b_analytical_multiturn"
KERNELS = {
    "VelaVerify": "median_us",
    "SGLang Triton extend": "triton_extend_us",
    "FlashInfer prefill": "flashinfer_prefill_us",
    "vLLM paged FA2": "fa2_paged_us",
}


def _label(arm, variant):
    label = LABELS.get(arm, arm)
    return f"{label} (unified)" if variant == "unified" else label


def _key(row):
    return row["arm"], row["variant"]


def _sorted_keys(keys):
    order = {arm: i for i, arm in enumerate(LABELS)}
    return sorted(keys, key=lambda key: (order.get(key[0], len(order)), *key))


def _style(key):
    order = tuple(LABELS)
    index = order.index(key[0]) if key[0] in LABELS else len(order)
    return {
        "color": COLORS[index % len(COLORS)], "marker": MARKERS[index % len(MARKERS)],
        "linestyle": "--" if key[1] == "unified" else "-", "markersize": 4.5, "linewidth": 1.35,
    }


def _save(fig, out, name):
    paths = []
    for suffix, metadata in (("svg", {"Date": None}), ("png", {"Software": "VelaServe suite"})):
        path = out / f"{name}.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight", metadata=metadata)
        paths.append(str(path.relative_to(out.parent)))
    plt.close(fig)
    return paths


def _value(row, metric):
    value = row.get(metric)
    return value if type(value) in (float, int) and math.isfinite(value) and value >= 0 else None


def _points(rows, x_value, metric, scale=1):
    points = defaultdict(lambda: defaultdict(list))
    for row in rows:
        x, y = x_value(row["workload"]), _value(row, metric)
        if x is not None and y is not None:
            points[_key(row)][x].append(y / scale)
    return points


def _line_panel(axis, points, xs, xlabel, ylabel):
    for key in _sorted_keys(points):
        # Preserve holes in the measured grid. A line cannot bridge a failed case.
        observed = points[key]
        y = [median(observed[x]) if x in observed else math.nan for x in xs]
        axis.plot(xs, y, label=_label(*key), **_style(key))
    if not points:
        axis.text(0.5, 0.5, "Measurement unavailable", transform=axis.transAxes, ha="center", va="center")
    axis.set_xticks(xs, xs)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", linewidth=0.5, color="#DADADA")


def _legend(fig, keys):
    handles = [Line2D([], [], **_style(key), label=_label(*key)) for key in _sorted_keys(keys)]
    if handles:
        columns = min(4, len(handles))
        rows = math.ceil(len(handles) / columns)
        fig.legend(handles=handles, loc="upper center", frameon=False, fontsize=8, ncols=columns)
        fig.tight_layout(rect=(0, 0, 1, 1 - (0.26 * rows + 0.12) / fig.get_figheight()))


def _scaling(rows, out, table):
    single = table == 2
    selected = [row for row in rows if row["table"] == table and
                (not single or row["workload"].get("concurrency") == 1)]
    field = "visual_tokens" if single else "concurrency"
    xlabel = "Visual context (Ki tokens), C=1" if single else "Client concurrency"
    xs = (16, 32, 64) if single else (1, 4, 8, 16, 32, 64)

    def x_value(workload):
        value = _value(workload, field)
        x = value / 1024 if single and value is not None else value
        return x if x in xs else None

    throughput = _points(selected, x_value, "valid_output_tok_s")
    latency = _points(selected, x_value, "ttft_p99_ms", scale=1000)
    native = _points(selected, x_value, "decode_tok_s") if single else {}
    keys = throughput.keys() | latency.keys() | native.keys()
    if not keys:
        return []
    if single:
        xs = tuple(x for x in xs if any(x in values for metric in (throughput, latency, native)
                                        for values in metric.values()))
    if native:
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4), layout=None)
        _line_panel(axes[0], native, xs, xlabel, "Native decode p50 (tokens/s)")
        axes = axes[1:]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.4), layout=None)
    if table == 1:
        for axis in axes:
            axis.set_xscale("log", base=2)
    _line_panel(axes[0], throughput, xs, xlabel, "Client output throughput (tokens/s)" if single else "Output tokens/s")
    _line_panel(axes[1], latency, xs, xlabel, "TTFT p99 (s)")
    _legend(fig, keys)
    return _save(fig, out, FIGURE_NAMES[table - 1])


def _radix(rows, out, table=3):
    cohorts = defaultdict(list)
    for row in rows:
        work = row["workload"]
        if (row["table"] == table and work.get("turn") in (1, 2, 3, 4)
                and (_value(row, "client_e2e_ms") is not None or _value(row, "engine_service_ms") is not None)):
            cohorts[(tuple(work.get("clip_ids") or ()), work.get("visual_tokens") or 0)].append(row)
    if not cohorts:
        return []
    metrics = (("client_e2e_ms", "Client end-to-end p50 (s)", 1000),
               ("engine_service_ms", "Engine service p50 (s)", 1000))
    if table == 5:
        metrics += (("decode_tok_s", "Native decode p50 (tokens/s)", 1),)
    fig, axes = plt.subplots(len(cohorts), len(metrics),
                            figsize=(8.1 if table == 3 else 11.8, max(3.4, 2.45 * len(cohorts) + 0.25)),
                            squeeze=False, sharey="col")
    keys = set()
    for axis_pair, ((clips, width), group) in zip(axes, sorted(cohorts.items())):
        clip = ", ".join(clips) if clips else "Dialogue"
        for axis, (metric, label, divisor) in zip(axis_pair, metrics):
            points = _points(group, lambda work: work.get("turn"), metric, scale=divisor)
            if metric != "decode_tok_s":
                axis.set_yscale("log")
                label = f"{label}, log scale"
            _line_panel(axis, points, (1, 2, 3, 4), "Dialogue turn", label)
            axis.set_title(f"Clip {clip}, {width / 1024:g} Ki tokens")
            keys.update(points)
    _legend(fig, keys)
    return _save(fig, out, ANALYTICAL_FIGURE if table == 5 else FIGURE_NAMES[2])


def _comparison(rows, tables, condition):
    groups = defaultdict(list)
    for row in rows:
        if row["table"] in tables and condition(row):
            groups[(row["table"], row["workload"]["id"])].append(row)
    if not groups:
        return []
    key = max(groups, key=lambda k: (len(groups[k]), groups[k][0]["workload"].get("visual_tokens") or 0,
                                    groups[k][0]["workload"].get("concurrency") or 0, k))
    lookup = {_key(row): row for row in groups[key]}
    return [lookup[key] for key in _sorted_keys(lookup)]


def _stages(rows, out):
    picked = _comparison(rows, (2, 3), lambda row: bool(STAGES.keys() & (row.get("stage_ms") or {}).keys()))
    if not picked:
        return []
    fig, axis = plt.subplots(figsize=(6.4, max(2.5, 0.48 * len(picked) + 0.8)))
    left = [0.0] * len(picked)
    for index, (key, label) in enumerate(STAGES.items()):
        observed = [row["stage_ms"].get(key) for row in picked]
        indices = [i for i, value in enumerate(observed) if value is not None]
        if indices:
            axis.barh(indices, [observed[i] for i in indices], left=[left[i] for i in indices],
                      label=label, color=COLORS[index])
            left = [a + (b if b is not None else 0) for a, b in zip(left, observed)]
    axis.set_yticks(range(len(picked)), [_label(*_key(row)) for row in picked])
    axis.set_xlabel("Mean observed stage spans (ms)")
    axis.legend(frameon=False, fontsize=8, ncols=3)
    axis.invert_yaxis()
    return _save(fig, out, "stage_latency_waterfall")


def _capacity(rows, out):
    picked = _comparison(rows, (4,), lambda row: any(_value(row, key) is not None
                                                    for key in ("kv_pool_slots", "e2e_p99_ms", "goodput_req_s")))
    if not picked:
        return []
    fig, axes = plt.subplots(1, 3, figsize=(10.1, max(2.8, 0.4 * len(picked) + 0.9)), sharey=True)
    label = picked[0]["workload"]
    visual = label.get("visual_tokens")
    title = f"{visual / 1024:g} Ki visual tokens, C={label.get('concurrency')}" if visual else label["id"]
    fig.suptitle(title)
    panels = (("kv_pool_slots", "KV pool slots", 1), ("e2e_p99_ms", "Client E2E p99 (s)", 1000),
              ("goodput_req_s", "SLO goodput (req/s)", 1))
    for axis, (metric, xlabel, scale) in zip(axes, panels):
        observed = [_value(row, metric) for row in picked]
        indices = [index for index, value in enumerate(observed) if value is not None]
        axis.barh(indices, [observed[index] / scale for index in indices],
                  color=[_style(_key(picked[index]))["color"] for index in indices])
        for index, value in enumerate(observed):
            if value in (None, 0):
                axis.text(0.02, index, "—" if value is None else "0", transform=axis.get_yaxis_transform(), va="center")
        if indices and not any(observed[i] for i in indices):
            axis.set_xlim(0, 1)
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}" if metric == "kv_pool_slots" else "{x:g}"))
        axis.set_xlabel(xlabel)
    axes[0].set_yticks(range(len(picked)), [_label(*_key(row)) for row in picked])
    axes[0].invert_yaxis()
    fig.tight_layout()
    return _save(fig, out, FIGURE_NAMES[3])


def _positive(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def kernel_points(path):
    """Use successful, tested rectangular W=8 NHD cells from the archived grid."""
    panels, seen = defaultdict(lambda: defaultdict(dict)), set()
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"length_prefix", "batch", "width", "widths", "payload_bytes", "layout",
                    "status", "precision_pass", "max_abs_diff", "median_us"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Expected an archived VelaVerify kernel-grid CSV.")
        for row in reader:
            if row["status"] != "ok" or str(row["precision_pass"]).lower() != "true" or row["layout"] != "nhd":
                continue
            try:
                batch, length, width = (int(row[key]) for key in ("batch", "length_prefix", "width"))
                widths = json.loads(row["widths"])
                error = float(row["max_abs_diff"])
            except (TypeError, ValueError, OverflowError):
                continue
            payload = _positive(row["payload_bytes"])
            if (batch not in (1, 4, 8) or length <= 0 or width != 8 or widths != [8] * batch
                    or not 0 <= error < 3e-3 or payload is None):
                continue
            if (batch, length) in seen:
                raise ValueError(f"Duplicate rectangular kernel background for B={batch}, L={length}.")
            seen.add((batch, length))
            for label, latency in KERNELS.items():
                if (elapsed := _positive(row.get(latency))) is not None:
                    # Original payload bytes / microsecond, converted to decimal GB/s.
                    panels[batch][label][length // 1024] = payload / (1000 * elapsed)
    return panels


def _kernel(path, out):
    panels = kernel_points(path)
    if not panels:
        return []
    observed_lengths = {length for group in panels.values() for series in group.values() for length in series}
    lengths = sorted({1, 8, 16, 32, 64, 128} | observed_lengths)
    fig, axes = plt.subplots(1, len(panels), figsize=(max(4, 3.1 * len(panels)), 3.7), sharey=True, squeeze=False)
    labels = set()
    for axis, (batch, series) in zip(axes[0], sorted(panels.items())):
        for index, label in enumerate(KERNELS):
            if label in series:
                y = [series[label].get(length, math.nan) for length in lengths]
                axis.plot(lengths, y, label=label, marker=MARKERS[index], color=COLORS[index], linewidth=1.35)
                labels.add(label)
        axis.set_xscale("log", base=2)
        axis.set_xticks(lengths, lengths)
        axis.set_title(f"B={batch}, W=8")
        axis.set_xlabel("KV prefix (Ki tokens)")
        axis.grid(axis="y", linewidth=0.5, color="#DADADA")
    axes[0][0].set_ylabel("Effective bandwidth (GB/s)")
    handles = [Line2D([], [], label=label, marker=MARKERS[i], color=COLORS[i], linewidth=1.35)
               for i, label in enumerate(KERNELS) if label in labels]
    fig.legend(handles=handles, loc="upper center", ncols=2, frameon=False, fontsize=8)
    fig.subplots_adjust(top=0.80, bottom=0.17, wspace=0.14)
    return _save(fig, out, FIGURE_NAMES[4])


def render(rows, out, *, kernel_csv=None, stage_waterfall=True):
    complete = [row for row in rows if row["status"] == "complete" and row.get("eos_audit_status") != "invalid"
                and not row.get("video_geometry_mismatches") and row.get("comparison_verified") is not False]
    if not complete and kernel_csv is None:
        return []
    out.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.spines.right": False,
             "axes.spines.top": False, "axes.axisbelow": True, "svg.hashsalt": "velaserve-suite-v1", "svg.fonttype": "none"}
    with plt.rc_context(style):
        return [
            *_scaling(complete, out, 1),
            *_scaling(complete, out, 2),
            *_radix(complete, out),
            *_radix(complete, out, table=5),
            *_capacity(complete, out),
            *(_kernel(kernel_csv, out) if kernel_csv is not None else []),
            *(_stages(complete, out) if stage_waterfall else []),
        ]
