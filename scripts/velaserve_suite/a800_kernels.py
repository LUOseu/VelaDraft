"""Plan or run the Sprint 9A kernel comparisons on one leased A800."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from itertools import product
from pathlib import Path

from scripts.velaserve_suite.campaign import _digest_json
from scripts.velaserve_suite.phase6_pool import try_lease, write_status


QH, KVH, DIM, PAGE, WIDTH = 32, 8, 128, 16, 8
LENGTHS, BATCHES = (32768, 65536, 131072), (1, 4, 8)
SGLANG_VERSION, VLLM_VERSION = "0.5.23", "0.22.1"
ATTENTION_SEED, ENVELOPE_SEED = 20261211, 153
ATOL = 3e-3
SCHEMA_VERSION = 1
OPERATORS = {
    "sglang": {
        "velaverify": "vlm_dflash.serving._sglang_vela_verify_triton.verify_attention",
        "sglang_triton_decode": "sglang.kernels.ops.attention.decode_attention.decode_attention_fwd",
        "sglang_triton_extend": "sglang.kernels.ops.attention.extend_attention.extend_attention_fwd",
        "flashinfer_prefill_fa2": "flashinfer.BatchPrefillWithPagedKVCacheWrapper(backend='fa2')",
    },
    "vllm": {"vllm_fa2_paged_varlen": "vllm.vllm_flash_attn.flash_attn_varlen_func(fa_version=2)"},
    "envelope": {
        "gathered_reference": "vlm_dflash.page_summary_route.VisualPageSummary.from_key_chunks",
        "fused": "vlm_dflash.serving._sglang_visual_route_triton.build_page_envelopes_triton",
    },
}


def build_plan(kind, bandwidth, *, samples=50, warmup=10):
    """Return comparable case geometry without importing any CUDA package."""
    if kind not in OPERATORS:
        raise ValueError(f"Unknown kernel comparison {kind!r}.")
    if not math.isfinite(bandwidth) or bandwidth <= 0 or samples < 1 or warmup < 1:
        raise ValueError("Bandwidth must be finite and positive, and samples and warmup must be positive.")
    plan = {
        "kind": kind, "bandwidth_gb_s": float(bandwidth), "dtype": "bfloat16",
        "required_gpu": "NVIDIA A800", "compute_capability": [8, 0],
        "operators": OPERATORS[kind], "samples": samples, "warmup": warmup,
        "timing": "Single CUDA graph replay per sample, timed with CUDA events. Alternate operator order. "
                  "Exclude setup, planning, warmup and capture.",
    }
    if kind == "envelope":
        plan.update(
            required_packages={}, seed=ENVELOPE_SEED, sink_tokens=4, gather_chunk_rows=4096,
            precision="Exact BF16 minimum and maximum equality against gathered resident keys.",
            bandwidth_metric="Unique nonsink resident-key bytes divided by time.",
            cases=[dict(layout=layout, physical_page_size=physical, logical_page_size=logical, rows=count)
                   for layout, physical, logical, count in product(("nhd", "hnd"), (1, 16), (32, 64), (16384, 32771))],
        )
    else:
        plan.update(
            required_packages={"sglang": SGLANG_VERSION} if kind == "sglang" else {"vllm": VLLM_VERSION},
            seed=ATTENTION_SEED, layout="nhd", query_heads=QH, kv_heads=KVH, head_dim=DIM, page_size=PAGE,
            precision="BF16 Q/K/V/output with FP32 causal attention reference and TF32 disabled. "
                      "Report maximum absolute error against both FP32 output and its BF16 rounding.",
            precision_atol=ATOL,
            bandwidth_metric="Unique visible K and V bytes divided by time. HBM floor assumes a cold read.",
            cases=[dict(length_prefix=length, batch=batch, width=WIDTH)
                   for length, batch in product(LENGTHS, BATCHES)],
        )
        if kind == "sglang":
            plan.update(paired_ar_width=1, ar_max_kv_splits=8)
    return plan


def timing(samples):
    if not samples or any(not math.isfinite(value) or value <= 0 for value in samples):
        raise ValueError("CUDA event latency samples must be finite and positive.")
    return {"cuda_us": samples, "median_us": statistics.median(samples)}


def attention_timing(samples, *, length, batch, width, bandwidth):
    stats = timing(samples)
    # Each sequence's prefix and causal suffix are visible to at least one row.
    payload = batch * (length + width) * 2 * KVH * DIM * 2
    return dict(stats, payload_bytes=payload, hbm_floor_us=payload / (bandwidth * 1000),
                effective_gb_s=payload / (stats["median_us"] * 1000))


def _restore(path, report):
    """Read integrity-checked rows from an identical execution setup."""
    existing = json.loads(path.read_text())
    if any(existing.get(key) != report[key] for key in ("schema_version", "kind", "signature", "metadata")):
        raise ValueError(f"{path} has an incompatible benchmark signature. Use a fresh output directory.")
    saved = {}
    for row in existing["rows"]:
        fields = {key: value for key, value in row.items() if key != "row_sha256"}
        index = row.get("case_index")
        if (type(index) is not int or not 0 <= index < len(report["metadata"]["plan"]["cases"])
                or index in saved or row.get("status") not in ("ok", "error")
                or row.get("row_sha256") != _digest_json([report["signature"], fields])):
            raise ValueError(f"{path} has an invalid result signature. Recover the original file or use a fresh directory.")
        saved[index] = row
    return saved


def run_cases(path, plan, runtime, evaluate):
    metadata = {"plan": plan, "runtime": runtime}
    report = {"schema_version": SCHEMA_VERSION, "kind": plan["kind"], "metadata": metadata,
              "signature": _digest_json([SCHEMA_VERSION, metadata]), "rows": []}
    path.parent.mkdir(parents=True, exist_ok=True)
    with try_lease(path.with_suffix(".lock")) as leased:
        if not leased:
            raise RuntimeError(f"A benchmark already holds the result lease for {path}.")
        saved = _restore(path, report) if path.exists() else {}
        for index, case in enumerate(plan["cases"]):
            if index in saved and saved[index]["status"] == "ok":
                continue
            try:
                result = evaluate(case)
            except Exception as exc:
                result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            row = {"status": "ok", **result, **case, "case_index": index}
            row["row_sha256"] = _digest_json([report["signature"], row])
            saved[index] = row
            report["rows"] = [saved[i] for i in sorted(saved)]
            write_status(path, report)
            print(f"{plan['kind']} {index + 1}/{len(plan['cases'])} {case} {row['status']}", file=sys.stderr, flush=True)
            if row["status"] == "error":
                print(row["error"], file=sys.stderr, flush=True)
    return int(any(row["status"] != "ok" for row in saved.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bandwidth", type=float, required=True, metavar="GB/S")
    parser.add_argument("--kind", choices=tuple(OPERATORS), required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args.kind, args.bandwidth, samples=args.samples, warmup=args.warmup)
    except ValueError as exc:
        parser.error(str(exc))
    path = args.output_dir / f"{args.kind}.json"
    if args.plan_only:
        print(json.dumps({**plan, "output": str(path)}, indent=2, allow_nan=False))
        return 0

    try:
        from scripts.velaserve_suite.a800_kernel_runtime import load_benchmark

        runtime, evaluate = load_benchmark(plan)
        exit_code = run_cases(path, plan, runtime, evaluate)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"{args.kind}: {exc}", file=sys.stderr)
        return 1
    if exit_code:
        print(f"{args.kind}: comparison failed. See {path} and rerun after fixing the reported errors.", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
