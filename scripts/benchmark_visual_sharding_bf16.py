#!/usr/bin/env python3
"""Compare fused and IEEE visual sharding on one CUDA or Ascend NPU device."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash import runtime

HEADS, KV_HEADS, DIM = 32, 8, 128  # Qwen3-VL-8B text decoder
NPU_CHUNK_ROWS = 4096


def measurements(state, q, k, v, positions, cutoffs, upstream, *, bf16, warmup, repeats, device):
    inputs = tuple(t for t in (q, k, v) if t.requires_grad)
    windows, peaks = [], []
    for index in range(warmup + repeats):
        start, forward_done, backward_done = (runtime.create_event(device) for _ in range(3))
        runtime.synchronize(device)
        initial_bytes = runtime.memory_allocated(device) or 0
        runtime.reset_peak_memory_stats(device)
        start.record()
        key, value = (k, v) if bf16 else (k.float(), v.float())
        # The fused NPU kernel takes every operand unchanged, so the half-
        # precision arm must feed Q in the K/V dtype; the FP32 reference arm
        # keeps the widened quantized Q.
        query = q.to(key.dtype) if q.dtype != key.dtype else q
        outputs = state(query, key, value, cutoffs, positions, DIM ** -0.5)
        forward_done.record()
        grads = torch.autograd.grad(outputs, inputs, upstream)
        backward_done.record()
        backward_done.synchronize()
        if index >= warmup:
            windows.append(dict(forward_ms=start.elapsed_time(forward_done),
                                backward_ms=forward_done.elapsed_time(backward_done)))
            peak = runtime.max_memory_allocated(device)
            peaks.append(None if peak is None else peak - initial_bytes)
        if index == warmup + repeats - 1:
            values = tuple(t.detach() for t in (*outputs, *grads))
        del key, value, outputs, grads
    observed = [peak for peak in peaks if peak is not None]
    return dict(windows=windows, peak_extra_allocated_bytes=max(observed, default=None),
                median_forward_ms=statistics.median(x["forward_ms"] for x in windows),
                median_backward_ms=statistics.median(x["backward_ms"] for x in windows)), values


def torch_visual_state(query, key, value, cutoffs, positions, scale):
    """The exact chunked PyTorch visual state used when fusion is unavailable."""
    from vlm_dflash.dflash.visual_sharded_attention import _attention_state, _combine

    output = lse = None
    for key_chunk, value_chunk, position_chunk in zip(
        key.split(NPU_CHUNK_ROWS, dim=1), value.split(NPU_CHUNK_ROWS, dim=1),
        positions.split(NPU_CHUNK_ROWS), strict=True,
    ):
        visible = position_chunk < cutoffs[..., None]
        state = _attention_state(query, key_chunk, value_chunk, visible, scale)
        output, lse = state if output is None else _combine(output, lse, *state)
    return output, lse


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
    parser.add_argument("--device", default="cuda", help="cuda, npu, or an explicit device like npu:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(*args.visual_rows, args.anchors, args.block_size, args.repeats) < 1 or args.warmup < 0:
        parser.error("visual rows, anchors, block size and repeats must be positive, and warmup must be nonnegative")

    if args.device == "cuda" or args.device.startswith("cuda:"):
        if not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 8:
            parser.error("requires a CUDA device with native BF16 support")
        import triton

        from vlm_dflash.dflash._visual_sharded_triton import cuda_visual_shard_state as fused_state

        device = torch.device("cuda")
        arms = (("fp32_ieee", False), ("bf16_tensor_core", True))
        fused_arm, reference_arm = "bf16_tensor_core", "fp32_ieee"
    else:
        device = runtime.ensure_runtime_device("npu:0" if args.device == "npu" else args.device)
        from vlm_dflash.dflash._visual_sharded_npu import npu_visual_shard_state as fused_state

        arms = (("npu_fused", True), ("torch_chunked", True))
        fused_arm, reference_arm = "npu_fused", "torch_chunked"

    results = []
    rows = args.anchors * args.block_size
    for length in args.visual_rows:
        rng = torch.Generator(device=device).manual_seed(args.seed)
        # Quantize before either arm so the FP32 reference sees the same inputs.
        q = torch.randn((1, HEADS, rows, DIM), generator=rng, device=device).bfloat16().float().requires_grad_()
        k, v = [torch.randn((KV_HEADS, length, DIM), generator=rng, device=device, dtype=torch.bfloat16)
                for _ in range(2)]
        positions = torch.arange(length, device=device)
        block = torch.arange(rows, device=device) // args.block_size
        cutoffs = ((block + 1) * length // args.anchors)[None, :]
        upstream = tuple(torch.randn(shape, generator=rng, device=device) for shape in (q.shape, q.shape[:-1]))
        for gradients in args.gradients:
            k.requires_grad_("k" in gradients)
            v.requires_grad_("v" in gradients)
            arm_results, values = {}, {}
            for name, bf16 in arms:
                state = fused_state if name == fused_arm else torch_visual_state
                arm_results[name], values[name] = measurements(
                    state, q, k, v, positions, cutoffs, upstream,
                    bf16=bf16, warmup=args.warmup, repeats=args.repeats, device=device,
                )
            labels = ("output", "lse", *gradients)
            errors = {name: parity(values[fused_arm][index], values[reference_arm][index])
                      for index, name in enumerate(labels)}
            case = dict(visual_rows=length, gradients=gradients, arms=arm_results, parity=errors)
            results.append(case)
            print(json.dumps(case), flush=True)
            del values
        del q, k, v, upstream

    if args.device == "cuda" or args.device.startswith("cuda:"):
        hardware = dict(gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                        triton=triton.__version__, cuda=torch.version.cuda)
    else:
        hardware = dict(npu=runtime.device_name(device), cann=runtime.environment_report()["cann"])
    report = dict(device=args.device, **hardware, heads=HEADS, kv_heads=KV_HEADS, dim=DIM,
                  query_rows=rows, anchors=args.anchors, block_size=args.block_size, seed=args.seed, cases=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
