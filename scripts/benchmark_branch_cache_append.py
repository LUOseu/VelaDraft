#!/usr/bin/env python3
"""Measure the cache append portion of one verifier layer on CUDA."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash.target.branch_scoring import _ReservedTailLayer


def measure(fn, repeats):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return {"median_ms": median(times), "raw_ms": times}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual-rows", nargs="+", type=int, default=[32768, 65536])
    parser.add_argument("--tail-rows", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    workloads = []
    for length in args.visual_rows:
        prefix = tuple(torch.randn(1, 8, length, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2))
        tail = tuple(torch.randn(1, 8, args.tail_rows, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2))
        reserved = _ReservedTailLayer(args.tail_rows)
        reserved.update(*prefix)

        def concatenate():
            return tuple(torch.cat((old, branch), dim=-2) for old, branch in zip(prefix, tail, strict=True))

        expected, actual = concatenate(), reserved.write_tail(*tail)
        for left, right in zip(expected, actual, strict=True):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        del expected, actual
        workloads.append({"prefix_rows": length, "tail_rows": args.tail_rows,
                          "copied_prefix_bytes_in_cat": sum(t.numel() * t.element_size() for t in prefix),
                          "concatenate": measure(concatenate, args.repeats),
                          "reserved": measure(lambda: reserved.write_tail(*tail), args.repeats)})
    args.out.write_text(json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__,
                                    "scope": "one warmed cache update, excluding prefill and decoder blocks",
                                    "workloads": workloads}, indent=2) + "\n")


if __name__ == "__main__":
    main()
