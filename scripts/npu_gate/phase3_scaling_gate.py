#!/usr/bin/env python3
"""Phase 3 Track A1: production-geometry long visual-shard scaling gate.

Runs ``scripts/train_visual_sharded.py`` under ``torch.distributed.run`` at the
Qwen3-VL-8B drafter geometry (hidden 4096, 32 heads, 8 KV heads, head_dim 128,
5 draft layers, block 16, 64 anchors) for 16K/32K/64K/128K visual rows.

Arms at CP=world, DP=1:
  * ``query-frozen-overlap``: Query-Exchange + frozen visual K/V + 64 MiB
    async gradient buckets
  * ``kv``: KV-Exchange control

At 32K and 64K it also runs both exchanges at CP=world/2, DP=2 for the mesh
comparison. Every case is a fresh subprocess with its own log and
``train_summary.json``; an OOM, timeout or nonzero exit is recorded as a
measured boundary instead of aborting the matrix.

Launch this script directly on the node (it spawns torchrun itself).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OOM_PATTERNS = re.compile(
    r"out of memory|OutOfMemoryError|NPU out of memory|ACL_ERROR|EZ9999|"
    r"allocator.*failed|RuntimeError: NPU",
    re.IGNORECASE,
)

GEOMETRY = {
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "layers": 5,
    "heads": 32,
    "kv_heads": 8,
    "head_dim": 128,
    "block_size": 16,
    "vocab_size": 151936,
    "mask_token": 151935,
    "target_layers": [17, 25, 33],
    "spatial_rope_sections": [32, 16, 16],
}


def geometry_flags(geometry):
    return [
        "--synthetic-hidden-size", geometry["hidden_size"],
        "--synthetic-intermediate-size", geometry["intermediate_size"],
        "--synthetic-layers", geometry["layers"],
        "--synthetic-heads", geometry["heads"],
        "--synthetic-kv-heads", geometry["kv_heads"],
        "--synthetic-head-dim", geometry["head_dim"],
        "--synthetic-block-size", geometry["block_size"],
        "--synthetic-vocab-size", geometry["vocab_size"],
        "--synthetic-mask-token", geometry["mask_token"],
        "--synthetic-target-layers", *geometry["target_layers"],
        "--synthetic-spatial-rope-sections", *geometry["spatial_rope_sections"],
    ]


def preflight(world):
    command = f"""import torch
from vlm_dflash import runtime
if not runtime.npu_available():
    raise SystemExit('no working torch_npu/CANN install')
devices = torch.npu.device_count()
if devices < {world} or not runtime.distributed_backend_available('hccl'):
    raise SystemExit(f'need {world} NPUs with HCCL, found {{devices}}')
for npu in range({world}):
    free, total = torch.npu.mem_get_info(npu)
    print(npu, torch.npu.get_device_name(npu), free, total)
"""
    subprocess.run([sys.executable, "-c", command], cwd=ROOT, timeout=120, check=True)


def run_case(command, out, timeout):
    command = [str(part) for part in command]
    log_path = out.with_suffix(".log") if out.suffix else out.parent / f"{out.name}.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command, cwd=ROOT, env=os.environ, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, text=True,
        )
        try:
            returncode = process.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=10)
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            returncode, timed_out = 124, True
    return returncode, timed_out, round(time.perf_counter() - started, 2), log_path


def tail(log_path, lines=40):
    text = Path(log_path).read_text(errors="replace").splitlines()
    return "\n".join(text[-lines:])


def measured(report):
    profile = report.get("profile") or {}
    updates = profile.get("updates") or []
    steady = updates[1:] if len(updates) > 1 else updates
    seconds = [update["update_seconds"] for update in steady if "update_seconds" in update]
    slots = sum(update["supervised_slots"] for update in steady) if steady else 0
    peaks = [peak for update in updates for peak in update.get("peak_allocated_bytes_per_rank", [])]
    counters = {}
    for key in ("gradient_all_reduce_calls_per_rank", "gradient_max_pack_bytes_per_rank",
                "gradient_readiness_calls_per_rank", "gradient_overlapped_calls_per_rank",
                "gradient_input_bytes_per_rank"):
        values = [value for update in updates for value in update.get(key, [])]
        counters[key.removesuffix("_per_rank")] = {"min": min(values), "max": max(values)} if values else None
    return {
        "losses": report.get("losses"),
        "update_seconds_steady": seconds,
        "supervised_slots_per_second": (slots / sum(seconds)) if seconds and sum(seconds) > 0 else None,
        "peak_allocated_bytes_per_rank": peaks,
        "peak_allocated_gib_per_rank": [round(value / 2**30, 2) for value in peaks],
        "gradient_counters": counters,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hccl", "gloo"), default="hccl")
    parser.add_argument("--world", type=int, default=8)
    parser.add_argument("--contexts", type=int, nargs="+", default=[16384, 32768, 65536, 131072])
    parser.add_argument("--mesh-contexts", type=int, nargs="+", default=[32768, 65536],
                        help="contexts that also run the CP=world/2, DP=2 mesh comparison")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--anchors", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=1800, help="wall-clock limit per case")
    parser.add_argument("--skip-mesh", action="store_true")
    parser.add_argument("--out", type=Path,
                        default=Path("/data/veladraft/npu_v2/runs/phase3/node_a_scaling"))
    parser.add_argument("--geometry-json", type=Path, help="override the production geometry defaults")
    args = parser.parse_args()
    if args.world < 2 or args.world % 2:
        parser.error("--world must be a positive even rank count")
    if min(args.steps, args.anchors, args.timeout) < 1:
        parser.error("steps, anchors and timeout must be positive")
    if min(args.contexts) < args.anchors * 2:
        parser.error("each context needs at least two anchors worth of rows")

    geometry = GEOMETRY
    if args.geometry_json:
        geometry = {**geometry, **json.loads(args.geometry_json.read_text())}
    flags = geometry_flags(geometry)
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    preflight(args.world)

    def launch(name, length, cp, extra):
        dp = args.world // cp
        out = root / f"context-{length}" / name
        if (out / "train_summary.json").is_file():
            report = json.loads((out / "train_summary.json").read_text())
            return {"visual_rows": length, "context_parallel": cp, "data_parallel": dp,
                    "arm": name, "status": "reused", "report": str(out / "train_summary.json"),
                    "metrics": measured(report)}
        if out.exists():
            shutil.rmtree(out)
        command = [
            sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes", "1",
            "--nproc-per-node", str(args.world), "scripts/train_visual_sharded.py",
            "--backend", args.backend, "--context-parallel-size", str(cp),
            "--draft-dtype", "bfloat16", "--steps", str(args.steps), "--anchors", str(args.anchors),
            "--visual-rows", str(length), "--profile-phases", "--no-save-weights",
            *flags, *extra, "--out", str(out),
        ]
        print(f"[{time.strftime('%H:%M:%S')}] {name} rows={length} cp={cp} dp={dp}", flush=True)
        returncode, timed_out, seconds, log_path = run_case(command, out, args.timeout)
        entry = {"visual_rows": length, "context_parallel": cp, "data_parallel": dp,
                 "arm": name, "returncode": returncode, "wall_seconds": seconds,
                 "log": str(log_path)}
        if timed_out:
            entry.update(status="timeout", timeout_seconds=args.timeout)
        elif returncode:
            text = log_path.read_text(errors="replace")
            entry.update(status="oom" if OOM_PATTERNS.search(text) else "error",
                         error_tail=tail(log_path))
        else:
            report = json.loads((out / "train_summary.json").read_text())
            entry.update(status="ok", report=str(out / "train_summary.json"), metrics=measured(report))
        return entry

    cases = {}
    for length in args.contexts:
        arms = {
            "query-frozen-overlap": [
                "--visual-exchange", "query", "--frozen-visual-kv",
                "--grad-bucket-mib", "64", "--overlap-gradients",
            ],
            "kv": ["--visual-exchange", "kv"],
        }
        cases[length] = {name: launch(name, length, args.world, extra) for name, extra in arms.items()}
        for name, entry in cases[length].items():
            print(f"  {name}: {entry['status']}"
                  + (f" steady={entry['metrics']['update_seconds_steady']}" if entry.get("metrics") else ""),
                  flush=True)

    if not args.skip_mesh:
        for length in args.mesh_contexts:
            if length not in args.contexts:
                continue
            cp = args.world // 2
            mesh = {
                "query-cp-half": ["--visual-exchange", "query"],
                "kv-cp-half": ["--visual-exchange", "kv"],
            }
            cases[length].update({
                name: launch(name, length, cp, extra) for name, extra in mesh.items()
            })
            for name in mesh:
                entry = cases[length][name]
                print(f"  {name}: {entry['status']}", flush=True)

    comparisons = {}
    for length, arms in cases.items():
        if all(arms[name]["status"] in ("ok", "reused") for name in ("query-frozen-overlap", "kv")):
            left = arms["query-frozen-overlap"]["metrics"]["update_seconds_steady"]
            right = arms["kv"]["metrics"]["update_seconds_steady"]
            if left and right and sum(left) > 0:
                comparisons.setdefault("overlap_vs_kv", {})[str(length)] = {
                    "query_frozen_overlap_seconds": left,
                    "kv_seconds": right,
                    "kv_over_query_speedup": sum(right) / sum(left),
                }
        if all(arms.get(name, {}).get("status") in ("ok", "reused")
               for name in ("query-cp-half", "query-frozen-overlap")):
            full = arms["query-frozen-overlap"]["metrics"]
            half = arms["query-cp-half"]["metrics"]
            comparisons.setdefault("cp_full_over_cp_half", {})[str(length)] = {
                "cp_full_peak_allocated_gib": max(full["peak_allocated_gib_per_rank"], default=None),
                "cp_half_peak_allocated_gib": max(half["peak_allocated_gib_per_rank"], default=None),
                "cp_full_update_seconds": full["update_seconds_steady"],
                "cp_half_update_seconds": half["update_seconds_steady"],
            }
    overlap_counters = {
        str(length): arms["query-frozen-overlap"]["metrics"]["gradient_counters"]
        ["gradient_overlapped_calls"]
        for length, arms in cases.items()
        if arms["query-frozen-overlap"].get("metrics")
    }

    report = {
        "phase": "3-A1",
        "backend": args.backend,
        "world": args.world,
        "steps": args.steps,
        "anchors": args.anchors,
        "dtype": "bfloat16",
        "geometry": geometry,
        "cases": cases,
        "comparisons": comparisons,
        "overlap_calls_per_rank": overlap_counters,
        "boundaries": [
            {"visual_rows": entry["visual_rows"], "arm": entry["arm"], "status": entry["status"],
             "context_parallel": entry["context_parallel"],
             "error_tail": entry.get("error_tail")}
            for arms in cases.values() for entry in arms.values()
            if entry["status"] not in ("ok", "reused")
        ],
    }
    path = root / "node_a_scaling.json"
    path.write_text(json.dumps(report, indent=2))
    print(path)
    return 0 if all(entry["status"] in ("ok", "reused") for arms in cases.values() for entry in arms.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
