#!/usr/bin/env python3
"""Time CUDA Graph replay of the borrowed-page primitive and a materialized SDPA comparison."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlm_dflash.serving.shared_visual_kv import shared_visual_kv_attention


def materialized(q, pk, pv, slots, lk, lv, visibility, out, *, force_cuda_flash=False):
    """Gather both visual tensors per request before calling native grouped SDPA."""
    safe = slots.long() if visibility is None else slots.clamp_min(0).long()
    page, offset = safe // pk.size(1), safe % pk.size(1)
    hk = math.lcm(pk.size(2), lk.size(1))
    def concatenate(paged, local):
        visual = paged[page, offset].transpose(1, 2)
        if visual.size(1) != hk:
            visual = visual.repeat_interleave(hk // visual.size(1), 1)
        if local.size(1) != hk:
            local = local.repeat_interleave(hk // local.size(1), 1)
        return torch.cat((visual, local), 2)
    k, v = concatenate(pk, lk), concatenate(pv, lv)
    mask = None
    if visibility is not None:
        mask = torch.cat(((slots >= 0)[:, None].expand(-1, q.size(2), -1), visibility), dim=-1)[:, None]
    if k.size(2):
        context = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if force_cuda_flash else nullcontext()
        with context:
            out.copy_(F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=q.size(1) != hk))
    else:
        out.zero_()
    return out


def run_arm(fn, out, warmup, repeats):
    gpu = out.is_cuda
    for _ in range(max(1, warmup)):
        fn()
    if gpu:
        torch.cuda.synchronize(out.device)
        gc.collect()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated(out.device)
        torch.cuda.reset_peak_memory_stats(out.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        graph.replay()
        torch.cuda.synchronize(out.device)
        times = []
        for _ in range(repeats):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        peak = torch.cuda.max_memory_allocated(out.device)
        reserved = torch.cuda.max_memory_reserved(out.device)
    else:
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            times.append((time.perf_counter() - start) * 1000)
        baseline = peak = reserved = None
    snapshot = out.detach().cpu().clone()
    return (dict(cuda_graph=gpu, raw_ms=times, median_ms=statistics.median(times), baseline_allocated_bytes=baseline,
                 peak_allocated_bytes=peak, peak_reserved_bytes=reserved), snapshot)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=("float16", "bfloat16", "float32", "float64"), default="bfloat16")
    p.add_argument("--mode", choices=("ragged", "uniform_flash"), default="ragged",
                   help="ragged uses masked SDPA auto dispatch; uniform_flash uses no mask and forces CUDA Flash SDPA")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--queries", type=int, default=8)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--kv-heads", type=int, default=4)
    p.add_argument("--local-kv-heads", type=int)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--page-size", type=int, default=16)
    p.add_argument("--pages", type=int, default=128)
    p.add_argument("--slots", type=int, default=128)
    p.add_argument("--local-length", type=int, default=128)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--seed", type=int, default=143)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    b, heads, queries, dim, hv = args.batch_size, args.heads, args.queries, args.head_dim, args.kv_heads
    hl = hv if args.local_kv_heads is None else args.local_kv_heads
    capacity = args.pages * args.page_size
    if (min(b, heads, queries, dim, hv, hl, args.pages, args.page_size, args.repeats) < 1 or
            not 0 <= args.slots <= capacity or args.local_length < 0 or args.warmup < 0 or heads % hv or heads % hl):
        p.error("invalid shape, GQA grouping, slot count or timing count")
    uniform = args.mode == "uniform_flash"
    if uniform and args.slots + args.local_length == 0:
        p.error("uniform_flash requires at least one key for the Flash SDPA comparison")
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    torch.set_num_threads(1)
    gpu = None
    if device.type == "cuda":
        torch.cuda.set_device(device)
        prop = torch.cuda.get_device_properties(device)
        gpu = dict(name=prop.name, capability=[prop.major, prop.minor], total_memory_bytes=prop.total_memory,
                   uuid=str(getattr(prop, "uuid", "unknown")))
    gen = torch.Generator(device=device).manual_seed(args.seed)
    def normal(*shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=gen)
    backing = normal(args.pages, 2, args.page_size, hv, dim)
    pk, pv = backing[:, 0], backing[:, 1]
    q = normal(b, queries, heads, dim).transpose(1, 2)
    lk, lv = (normal(b, args.local_length, hl, dim).transpose(1, 2) for _ in range(2))
    # All requests can reuse a common physical prefix; the remaining rows and
    # number of valid slots vary independently. Subset selection is not timed.
    rng = torch.Generator().manual_seed(args.seed + 1)
    pool = torch.randperm(capacity, generator=rng)
    common = args.slots // 2
    slots_cpu = torch.full((b, args.slots), -1, dtype=torch.int32)
    for i in range(b):
        count = args.slots if uniform else args.slots - i % max(1, args.slots // 4)
        slots_cpu[i, :common] = pool[:common]
        chosen = torch.randperm(capacity - common, generator=rng)[:count - common]
        slots_cpu[i, common:count] = pool[common:][chosen]
    slots = slots_cpu.to(device)
    visibility = None
    if not uniform:
        visibility = torch.ones((b, queries, args.local_length), dtype=torch.bool, device=device)
        # Every query can see all local noise slots at the end of the block.
        for i in range(b):
            visibility[i, :, :min(i, max(0, args.local_length - queries))] = False
    out = torch.empty(q.shape, device=device, dtype=dtype)
    report = dict(scope="paged_visual_kv_attention_primitive", mode=args.mode, device=str(device), gpu=gpu, torch=torch.__version__,
                  cuda_runtime=torch.version.cuda, dtype=args.dtype, seed=args.seed, warmup=args.warmup, repeats=args.repeats,
                  native_kv_storage_shared=(pk.untyped_storage().data_ptr() == pv.untyped_storage().data_ptr() ==
                                            backing.untyped_storage().data_ptr()),
                  shapes=dict(q=list(q.shape), pages=list(pk.shape), local=list(lk.shape), slots=list(slots.shape)),
                  valid_slots=(slots_cpu >= 0).sum(1).tolist(), shared_prefix_slots=common,
                  slot_sha256=hashlib.sha256(slots_cpu.numpy().tobytes()).hexdigest(),
                  source_sha256={s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in
                                 ("scripts/benchmark_shared_visual_kv.py", "vlm_dflash/serving/shared_visual_kv.py",
                                  "vlm_dflash/serving/_shared_visual_kv_triton.py")},
                  dram_read_bytes=None, dram_measurement="unmeasured", arms={})
    force_flash = uniform and gpu is not None
    try:
        ref_stats, ref = run_arm(lambda: materialized(q, pk, pv, slots, lk, lv, visibility, out,
                                                     force_cuda_flash=force_flash), out, args.warmup, args.repeats)
        ref_stats["status"] = "ok"
    except RuntimeError as exc:
        if not force_flash:
            raise
        ref_stats, ref = {"status": "unavailable", "reason": str(exc), "median_ms": None}, None
    if uniform:
        reference_kernel = "FLASH_ATTENTION" if force_flash else "cpu_unmasked_sdpa_oracle"
    else:
        reference_kernel = "cuda_masked_sdpa_auto_unprofiled" if gpu else "cpu_masked_sdpa_auto"
    ref_stats.update(requested_sdpa_backend="FLASH_ATTENTION" if uniform else "auto", attention_mask=not uniform,
                     kernel_backend=reference_kernel if ref is not None else "unavailable",
                     forced_cuda_flash_measured=force_flash and ref is not None)
    ref_stats["explicit_visual_gather_bytes"] = 2 * b * args.slots * hv * dim * q.element_size()
    report["arms"]["materialized"] = ref_stats
    stats, actual = run_arm(lambda: shared_visual_kv_attention(q, pk, pv, slots, lk, lv, local_visibility=visibility,
                                                               out=out), out, args.warmup, args.repeats)
    # CPU is the small gathered oracle; only the Triton kernel borrows pages directly.
    stats["implementation"] = "direct_paged_triton" if gpu else "cpu_reference"
    stats["explicit_visual_gather_bytes"] = 0 if gpu else None
    report["arms"]["borrowed"] = stats
    tol = {torch.float64: 1e-10, torch.float32: 1e-4, torch.float16: .005, torch.bfloat16: .035}[dtype]
    if ref is not None:
        finite = bool(torch.isfinite(actual).all() & torch.isfinite(ref).all())
        report["parity"] = dict(reference="materialized", status="compared", passed=finite and torch.allclose(actual, ref, atol=tol, rtol=tol),
                                max_absolute=float((actual.double() - ref.double()).abs().max()) if finite else None,
                                finite=finite, atol=tol, rtol=tol)
    else:
        report["parity"] = dict(reference=None, status="unassessed", passed=None, reason="forced CUDA Flash baseline unavailable")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)
    print(json.dumps({"parity": report["parity"], "median_ms": {k: v["median_ms"] for k, v in report["arms"].items()}}))
    if not report["parity"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
