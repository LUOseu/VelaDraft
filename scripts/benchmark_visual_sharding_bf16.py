#!/usr/bin/env python3
"""Compare BF16 Tensor Core and FP32 IEEE fused visual sharding on one CUDA device."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HEADS, KV_HEADS, DIM = 32, 8, 128  # Qwen3-VL-8B text decoder


def measurements(state, q, k, v, positions, cutoffs, upstream, *, bf16, warmup, repeats):
    inputs = tuple(t for t in (q, k, v) if t.requires_grad)
    windows, peaks = [], []
    for index in range(warmup + repeats):
        start, forward_done, backward_done = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        initial_bytes = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start.record()
        key, value = (k, v) if bf16 else (k.float(), v.float())
        outputs = state(q, key, value, cutoffs, positions, DIM ** -0.5)
        forward_done.record()
        grads = torch.autograd.grad(outputs, inputs, upstream)
        backward_done.record()
        backward_done.synchronize()
        if index >= warmup:
            windows.append(dict(forward_ms=start.elapsed_time(forward_done),
                                backward_ms=forward_done.elapsed_time(backward_done)))
            peaks.append(torch.cuda.max_memory_allocated() - initial_bytes)
        if index == warmup + repeats - 1:
            values = tuple(t.detach() for t in (*outputs, *grads))
        del key, value, outputs, grads
    return dict(windows=windows, peak_extra_allocated_bytes=max(peaks),
                median_forward_ms=statistics.median(x["forward_ms"] for x in windows),
                median_backward_ms=statistics.median(x["backward_ms"] for x in windows)), values


def parity(actual, expected):
    actual, expected = actual.float(), expected.float()
    if not (torch.isfinite(actual).all() and torch.isfinite(expected).all()):
        return dict(finite=False, max_absolute=None, relative_l2=None)
    difference = actual - expected
    return dict(finite=True, max_absolute=float(difference.abs().max()),
                relative_l2=float(difference.norm() / expected.norm().clamp_min(1e-30)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual-rows", nargs="+", type=int, default=(32768, 65536, 131072))
    parser.add_argument("--anchors", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--gradients", choices=("q", "qkv"), nargs="+", default=("q", "qkv"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=711)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(*args.visual_rows, args.anchors, args.block_size, args.repeats) < 1 or args.warmup < 0:
        parser.error("visual rows, anchors, block size and repeats must be positive, and warmup must be nonnegative")
    if not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 8:
        parser.error("requires a CUDA device with native BF16 support")

    import triton

    from vlm_dflash.dflash._visual_sharded_triton import cuda_visual_shard_state

    results = []
    rows = args.anchors * args.block_size
    for length in args.visual_rows:
        rng = torch.Generator(device="cuda").manual_seed(args.seed)
        # Quantize before either arm so its FP32 scores reference the same inputs.
        q = torch.randn((1, HEADS, rows, DIM), generator=rng, device="cuda").bfloat16().float().requires_grad_()
        k, v = [torch.randn((KV_HEADS, length, DIM), generator=rng, device="cuda", dtype=torch.bfloat16)
                for _ in range(2)]
        positions = torch.arange(length, device="cuda")
        block = torch.arange(rows, device="cuda") // args.block_size
        cutoffs = ((block + 1) * length // args.anchors)[None, :]
        upstream = tuple(torch.randn(shape, generator=rng, device="cuda") for shape in (q.shape, q.shape[:-1]))
        for gradients in args.gradients:
            k.requires_grad_("k" in gradients)
            v.requires_grad_("v" in gradients)
            arm_results, values = {}, {}
            for name, bf16 in (("fp32_ieee", False), ("bf16_tensor_core", True)):
                arm_results[name], values[name] = measurements(
                    cuda_visual_shard_state, q, k, v, positions, cutoffs, upstream,
                    bf16=bf16, warmup=args.warmup, repeats=args.repeats,
                )
            labels = ("output", "lse", *gradients)
            errors = {name: parity(bf16, fp32) for name, bf16, fp32 in
                      zip(labels, values["bf16_tensor_core"], values["fp32_ieee"], strict=True)}
            case = dict(visual_rows=length, gradients=gradients, arms=arm_results, parity=errors)
            results.append(case)
            print(json.dumps(case), flush=True)
            del values
        del q, k, v, upstream

    report = dict(gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(), torch=torch.__version__,
                  triton=triton.__version__, cuda=torch.version.cuda, heads=HEADS, kv_heads=KV_HEADS, dim=DIM,
                  query_rows=rows, anchors=args.anchors, block_size=args.block_size, seed=args.seed, cases=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
