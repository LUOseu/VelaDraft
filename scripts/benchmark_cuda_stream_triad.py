#!/usr/bin/env python3
"""Measure one CUDA device's streaming payload bandwidth with a fused triad."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash.utils import write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mib-per-array", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("The bandwidth calibration requires a CUDA device.")
    if min(args.mib_per_array, args.warmup, args.repeats) < 1:
        parser.error("Array size, warmup and repeats must be positive.")
    with torch.cuda.device(device), torch.inference_mode():
        count = (args.mib_per_array << 20) // 4
        a = torch.full((count,), 1.5, dtype=torch.float32, device=device)
        b = torch.full_like(a, 2.)
        c = torch.empty_like(a)
        for _ in range(args.warmup):
            torch.add(a, b, alpha=3., out=c)
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.repeats)]
        stops = [torch.cuda.Event(enable_timing=True) for _ in starts]
        for begin, end in zip(starts, stops, strict=True):
            begin.record()
            torch.add(a, b, alpha=3., out=c)
            end.record()
        stops[-1].synchronize()
        elapsed = [begin.elapsed_time(end) for begin, end in zip(starts, stops, strict=True)]
        if min(elapsed) <= 0 or c[0].item() != 7.5 or c[-1].item() != 7.5:
            raise RuntimeError("The measured triad produced invalid timing or output.")
        payload = a.nbytes + b.nbytes + c.nbytes
        props = torch.cuda.get_device_properties(device)
        result = {"device": props.name, "compute_capability": [props.major, props.minor],
                  "dtype": "float32", "bytes_per_array": a.nbytes, "payload_bytes_per_triad": payload,
                  "median_kernel_ms": median(elapsed), "median_payload_gb_per_second": payload / median(elapsed) / 1e6,
                  "kernel_ms": elapsed, "cuda": torch.version.cuda, "torch": str(torch.__version__)}
    write_json(args.out, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
