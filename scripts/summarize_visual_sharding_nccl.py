#!/usr/bin/env python3
"""Measure NCCL kernel time and overlap inside one traced training update per rank."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash.utils import read_json, sha256_file, write_json

UPDATE = "vela.visual_sharded_update"
NCCL_MARKERS = {"vela.parameter_gradient_all_reduce": "parameter_gradient",
                "vela.gradient_readiness_all_reduce": "gradient_readiness"}


def _union_duration(intervals):
    duration = 0.
    previous_end = float("-inf")
    for start, end in sorted(intervals):
        duration += max(0., end - max(start, previous_end))
        previous_end = max(previous_end, end)
    return duration


def _collective_tags(events, start, end):
    marked_threads = {}
    kinds = set()
    for event in events:
        if (event.get("cat") == "user_annotation" and event.get("ph") == "X"
                and event.get("name") in NCCL_MARKERS and start <= event["ts"] < end):
            kind = NCCL_MARKERS[event["name"]]
            marked_threads.setdefault((event.get("pid"), event.get("tid")), []).append(
                (event["ts"], event["ts"] + event["dur"], kind)
            )
            kinds.add(kind)
    tagged = {}
    for event in events:
        if event.get("cat") != "cpu_op" or event.get("ph") != "X" or event.get("name") != "record_param_comms":
            continue
        extern = event.get("args", {}).get("External id")
        if extern is None:
            continue
        for left, right, kind in marked_threads.get((event.get("pid"), event.get("tid")), ()):
            if left <= event["ts"] and event["ts"] + event["dur"] <= right:
                tagged[extern] = kind
                break
    return tagged, {kind: [] for kind in sorted(kinds)}


def rank_communication(trace):
    events = trace["traceEvents"]
    # Kineto can mirror a CPU user range onto the GPU timeline. The host range
    # includes the final device synchronization and defines the update window.
    windows = [event for event in events if event.get("ph") == "X" and event.get("name") == UPDATE
               and event.get("cat") == "user_annotation"]
    if len(windows) != 1 or windows[0]["dur"] <= 0:
        raise ValueError("Expected exactly one positive synchronized training update in the trace.")
    start, dur = windows[0]["ts"], windows[0]["dur"]
    end = start + dur
    tagged, attributed = _collective_tags(events, start, end)
    nccl, compute = [], []
    nccl_names = set()
    visual_kernels = {"_shard_forward": [], "_shard_backward": []}
    for event in events:
        if event.get("ph") != "X" or event.get("cat") != "kernel":
            continue
        left, right = max(start, event["ts"]), min(end, event["ts"] + event["dur"])
        if left >= right:
            continue
        name = event["name"]
        if "nccl" in name.lower():
            nccl.append((left, right))
            nccl_names.add(name)
            kind = tagged.get(event.get("args", {}).get("External id"))
            if kind is not None:
                attributed[kind].append((left, right))
        else:
            compute.append((left, right))
        if name in visual_kernels:
            visual_kernels[name].append((left, right))
    if not nccl:
        raise ValueError("No NCCL kernels found in the training range. Check CUDA tracing and device permissions.")
    if not compute:
        raise ValueError("No compute kernels found in the training range. Check CUDA tracing.")
    active = _union_duration(nccl)
    union_compute = _union_duration(compute)
    overlap = max(0., active + union_compute - _union_duration([*nccl, *compute]))
    exposed = max(0., active - overlap)
    # The earliest collective can include time spent waiting for peers. Keep
    # the original total and recompute the union with that kernel omitted.
    later_collectives = sorted(nccl)[1:]
    exposed_without_first = max(0., _union_duration([*later_collectives, *compute]) - union_compute)
    breakdown = {}
    for kind, intervals in attributed.items():
        active_us = _union_duration(intervals)
        overlapped_us = max(0., active_us + union_compute - _union_duration([*intervals, *compute]))
        breakdown[f"{kind}_nccl_kernel_launches"] = len(intervals)
        breakdown[f"{kind}_nccl_active_us"] = active_us
        breakdown[f"{kind}_nccl_exposed_us"] = max(0., active_us - overlapped_us)
    return {"training_region_us": dur, "nccl_kernel_launches": len(nccl), "nccl_kernel_names": sorted(nccl_names),
            "nccl_active_us": active, "nccl_overlapped_gpu_kernel_us": overlap, "nccl_exposed_gpu_us": exposed,
            "nccl_active_fraction": active / dur, "nccl_exposed_fraction": exposed / dur,
            "first_nccl_only_exposed_gpu_us": max(0., exposed - exposed_without_first),
            "nccl_exposed_without_first_gpu_us": exposed_without_first,
            "visual_shard_forward_gpu_us": _union_duration(visual_kernels["_shard_forward"]),
            "visual_shard_backward_gpu_us": _union_duration(visual_kernels["_shard_backward"]),
            "visual_shard_forward_kernel_launches": len(visual_kernels["_shard_forward"]),
            "visual_shard_backward_kernel_launches": len(visual_kernels["_shard_backward"]), **breakdown}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Completed multi-rank training directory with --cuda-trace-step")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = read_json(args.directory / "train_summary.json")
    ranks = len(run["visual_rows_per_rank"])
    step = run.get("cuda_trace_step")
    if run["backend"] != "nccl" or ranks < 2 or step is None:
        parser.error("A multi-rank NCCL summary and traced update are required.")
    measured = []
    for rank in range(ranks):
        path = args.directory / f"cuda-step{step:04d}-rank{rank:02d}.json"
        with path.open() as handle:
            stats = rank_communication(json.load(handle))
        measured.append({"rank": rank, "trace": str(path), "trace_sha256": sha256_file(path), **stats})
    slowest = max(measured, key=lambda item: item["training_region_us"])
    write_json(args.output, {"traced_step": step, "slowest_rank": slowest["rank"],
                             "slowest_rank_nccl_active_fraction": slowest["nccl_active_fraction"],
                             "slowest_rank_nccl_exposed_fraction": slowest["nccl_exposed_fraction"],
                             "per_rank": measured})
    print(args.output)


if __name__ == "__main__":
    main()
