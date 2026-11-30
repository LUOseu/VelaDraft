#!/usr/bin/env python3
"""Sweep grouped VelaAttn forward tiles against the production tile for each layout."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_tri_attention as bench


DEFAULT_TILES = tuple((bm, bn, 4, stages) for bm, bn in ((32, 64), (64, 32), (64, 64)) for stages in (1, 2))


def parse_tile(value):
    try:
        tile = tuple(map(int, value.split(",")))
        if len(tile) == 4 and min(tile) > 0:
            return tile
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("use four positive integers BM,BN,WARPS,STAGES")


def tile_name(tile):
    return "production" if tile is None else "bm{}_bn{}_w{}_s{}".format(*tile)


class ForwardTile:
    """Intercept only the grouped forward launch in the benchmark process."""

    def __init__(self, kernel, tile, record):
        self.kernel, self.tile, self.record = kernel, tile, record

    def __getitem__(self, grid):
        def launch(*args, **meta):
            launch_grid = grid
            if self.tile is not None:
                bm, bn, warps, stages = self.tile
                rows_per_anchor = meta["L"] * (meta["H"] // meta["HK"])
                # Routed tiles are padded within each anchor, even when BM
                # exceeds the anchor's flattened token and head dimension.
                q_tiles = (meta["N"] * ((rows_per_anchor + bm - 1) // bm) if meta["RK"] >= 0
                           else (meta["N"] * rows_per_anchor + bm - 1) // bm)
                launch_grid = (q_tiles, grid[1])
                meta.update(BM=bm, BN=bn, num_warps=warps, num_stages=stages)
            if self.record is not None:
                self.record["launch"] = dict(grid=list(launch_grid), **meta)
            kernel = self.kernel[launch_grid](*args, **meta)
            if self.record is not None:
                self.record["kernel_resources"] = {
                    "registers_per_thread": getattr(kernel, "n_regs", None),
                    "spills": getattr(kernel, "n_spills", None),
                    "shared_bytes_per_block": getattr(getattr(kernel, "metadata", None), "shared", None),
                }
            return kernel

        return launch


def failure(row, phase, exc):
    row.update(status="error", error=dict(phase=phase, type=type(exc).__name__, message=str(exc)))


def run_case(args, device, dtype, backend, layout, visual, variants, case, save):
    rows = case["arms"]
    total = visual + args.text_tokens
    workload_args = argparse.Namespace(
        context=total, visual_fraction=visual / total, anchors=args.anchors, batch_size=1, packed_docs=1,
        image_spans=1, block_size=8, heads=32, kv_heads=8, head_dim=128, causal=args.causal,
        routed_k=None if layout == "exact" else args.routed_k, seed=args.seed,
    )
    grouped = "tri_grouped_contiguous" if layout == "exact" else "tri_grouped"
    try:
        data, qkv, dy, workload = bench.fixed_workload(workload_args, device, dtype)
        if args.backward_mode == "kv_owner":
            def prepare():
                spec = bench.build_tri_attention_spec(
                    data["anchors"], data["keep"], data["image"], workload_args.block_size,
                    causal=args.causal, backward_mode="kv_owner", contiguous_context=True,
                )
                return lambda: bench.tri_attention(*qkv, spec, grouped_forward=True)
        else:
            prepare = bench.make_prepare(grouped, workload_args, data, qkv)
        case["workload"] = workload
    except Exception as exc:
        for row in rows.values():
            failure(row, "workload", exc)
        save()
        return

    def observe(label, tile, *, cold=False, measured=False):
        replacement = ForwardTile(backend._forward, tile, rows[label] if cold else None)
        with patch.object(backend, "_forward", replacement):
            return bench.observation(label, prepare, qkv, dy, return_tensors=cold, measured=measured)

    # Compile each arm and check output/dQ/dK/dV outside its timing window.
    reference = None
    for label, tile in variants.items():
        row = rows[label]
        try:
            sample, tensors = observe(label, tile, cold=True)
            row["cold"] = sample
            if tile is None:
                finite = {name: bool(t.isfinite().all()) for name, t in tensors.items()}
                row["parity"] = dict(reference=None, passed=None, finite=finite)
                row["validated"] = all(finite.values())
                if row["validated"]:
                    reference = tensors
            elif reference is not None:
                row["parity"] = dict(reference="production", **bench.parity(reference, tensors, dtype))
                row["validated"] = row["parity"]["passed"]
            else:
                row["parity"] = dict(reference="production", passed=None, reason="production reference unavailable")
                row["validated"] = False
            row["status"] = "ready"
            del tensors
        except Exception as exc:
            failure(row, "cold_launch_or_parity", exc)
        save()
    del reference

    for phase, count in (("warmup", args.warmup), ("measured", args.repeats)):
        measured = phase == "measured"
        for repeat in range(count):
            order = [label for label in variants if rows[label]["status"] == "ready"]
            if repeat % 2:
                order.reverse()
            case["order"][phase].append(order)
            for label in order:
                row = rows[label]
                try:
                    sample, _ = observe(label, variants[label], measured=measured)
                    if measured:
                        row["raw"].append(sample)
                except Exception as exc:
                    failure(row, f"{phase}_{repeat}", exc)
            if measured:
                save()

    for row in rows.values():
        if row["raw"]:
            row["median"] = {key: statistics.median(sample[key] for sample in row["raw"])
                             for key, value in row["raw"][0].items() if value is not None}
        if row["status"] == "ready":
            row["status"] = "ok" if row["validated"] else "parity_failed"
    save()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--visual-lengths", nargs="+", type=int, default=[512, 4096, 16384])
    parser.add_argument("--layouts", nargs="+", choices=("exact", "routed"), default=["exact", "routed"])
    parser.add_argument("--tiles", nargs="+", type=parse_tile, default=DEFAULT_TILES, metavar="BM,BN,W,S",
                        help="candidate tiles; the production tile is always included")
    parser.add_argument("--anchors", type=int, default=48)
    parser.add_argument("--text-tokens", type=int, default=256)
    parser.add_argument("--routed-k", type=int, default=256)
    parser.add_argument("--backward-mode", choices=("atomic", "kv_owner"), default="atomic")
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--seed", type=int, default=754)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(*args.visual_lengths, args.anchors, args.text_tokens, args.warmup, args.repeats) < 1 or args.routed_k < 0:
        parser.error("visual lengths, anchors, text tokens, warmup and repeats must be positive; routed-k may be zero")
    if any(len(items) != len(set(items)) for items in (args.visual_lengths, args.layouts, args.tiles)):
        parser.error("visual lengths, layouts and tiles must be unique within a sweep")
    if args.backward_mode == "kv_owner" and "routed" in args.layouts:
        parser.error("kv_owner requires --layouts exact")
    device = torch.device(args.device)
    if device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available():
        parser.error("the sweep requires NVIDIA CUDA")

    import triton
    from vlm_dflash.dflash import _tri_attention_triton as backend

    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    dtype = getattr(torch, args.dtype)
    variants = {tile_name(tile): tile for tile in (None, *args.tiles)}
    cases = {(layout, visual): f"{layout}_v{visual}" for layout in args.layouts for visual in args.visual_lengths}
    report = dict(
        scope=f"grouped CUDA forward tile sweep with {args.backward_mode} backward",
        parity_scope="output and all gradients against the production tile with the same layout and backward",
        timing_scope="CUDA events include the same output layout conversion for all arms; cold compile is separate",
        measurement_order="interleaved rounds alternating forward and reverse arm order",
        complete=False,
        config={**vars(args), "out": str(args.out)},
        device=dict(name=props.name, capability=[props.major, props.minor], multiprocessors=props.multi_processor_count,
                    total_memory_bytes=props.total_memory, uuid=str(getattr(props, "uuid", "unknown")),
                    CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES")),
        torch=str(torch.__version__), cuda_runtime=torch.version.cuda, triton=triton.__version__,
        python=platform.python_version(), platform=platform.platform(), cpu_threads=torch.get_num_threads(),
        source_sha256={path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
                       for path in (*bench.LOCAL_SOURCES, Path(__file__).relative_to(ROOT).as_posix())},
        cases={key: dict(layout=layout, requested_visual_tokens=visual, order=dict(warmup=[], measured=[]),
                         arms={label: dict(tile=tile, status="pending", raw=[]) for label, tile in variants.items()})
               for (layout, visual), key in cases.items()},
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)

    def save():
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out)

    save()
    for (layout, visual), key in cases.items():
        run_case(args, device, dtype, backend, layout, visual, variants, report["cases"][key], save)
    report["complete"] = True
    summary = {key: {label: dict(status=row["status"], forward_ms=row.get("median", {}).get("forward_ms"),
                               error=row.get("error")) for label, row in case["arms"].items()}
               for key, case in report["cases"].items()}
    save()
    print(json.dumps(summary))
    if any(case["production"]["status"] != "ok" for case in summary.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
