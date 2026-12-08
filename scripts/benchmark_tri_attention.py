#!/usr/bin/env python3
"""Measure mask preparation, attention forward/backward and memory at fixed anchors.

Each arm uses identical post-RoPE-shaped Q/K/V, anchors, document IDs and upstream
gradients. NVTX ranges ``tri.forward`` / ``tri.backward`` (likewise for flex/dense)
identify measured launches. Optionally attach Nsight Compute raw CSV for an arm
with --ncu-csv ARM=FILE, using ncu --csv --page raw --print-units base. Collect
``dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum``.
Compare the scalar and grouped CUDA GQA forward paths with --arms tri tri_grouped.
Compare grouped exact tiling with --arms tri_grouped tri_grouped_64x32 tri_grouped_auto.
Compare context addressing with --arms tri tri_contiguous, or use
--arms tri_grouped tri_grouped_contiguous to hold grouped query tiling fixed.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import platform
import shutil
import statistics
import sys
import time
from contextlib import nullcontext
from importlib import metadata
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlm_dflash import runtime
from vlm_dflash.dflash.mask import create_dflash_block_mask, create_dflash_sdpa_mask
from vlm_dflash.dflash.tri_attention import build_tri_attention_spec, tri_attention, tri_attention_backend


COUNTERS = ("dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sectors_op_read.sum",
            "lts__t_sectors_op_write.sum", "lts__t_sector_hit_rate.pct")
CONTIGUOUS_ARMS = ("tri_contiguous", "tri_grouped_contiguous")
GROUPED_TILED_ARMS = {"tri_grouped_64x32": (64, 32), "tri_grouped_auto": "auto"}
GROUPED_ARMS = ("tri_grouped", "tri_grouped_contiguous", *GROUPED_TILED_ARMS)
TRI_ARMS = ("tri", "tri_owner", "tri_grouped", *GROUPED_TILED_ARMS, *CONTIGUOUS_ARMS)
ARMS = ("dense", "flex", "speculators", *TRI_ARMS)
LOCAL_SOURCES = ("scripts/benchmark_tri_attention.py", "vlm_dflash/dflash/mask.py", "vlm_dflash/dflash/tri_attention.py",
                 "vlm_dflash/dflash/_tri_attention_triton.py", "vlm_dflash/dflash/_tri_attention_owner.py")
SPECULATORS_COMMIT = "a6578f87a5dd5587a2c620d61863aa54063fd47f"
SPECULATORS_FILES = {
    "mask": ("src/speculators/models/dflash/attention.py", "166ddad80b67096f36bd490869cde2c650d5d35a5c3c4e7d940d561da8256bde"),
    "op": ("src/speculators/models/attention.py", "5f3a459b4c1bdbdcfe74f6ca0d38ac862386e99973470815b43af7adc820a9f6"),
}


def load_speculators(root, cuda):
    modules, digests = {}, {}
    for name in (["mask", "op"] if cuda else ["mask"]):
        relative, expected = SPECULATORS_FILES[name]
        path = root / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"expected unchanged Speculators v0.8.1 file {path} with SHA256 {expected}")
        key = "_vela_bench_speculators_v081_" + name
        loader = importlib.util.spec_from_file_location(key, path)
        module = importlib.util.module_from_spec(loader)
        sys.modules[key] = module
        loader.loader.exec_module(module)
        modules[name], digests[relative] = module, expected
    provenance = dict(version="v0.8.1", commit=SPECULATORS_COMMIT, root=str(root), sha256=digests)
    return modules, provenance


def capture_counters(path):
    if not path:
        return {"status": "unmeasured", "reason": "no Nsight Compute CSV supplied"}
    header = None
    kernels = []
    with path.open(newline="") as file:
        for row in csv.reader(file):
            if "Kernel Name" in row and any(c in row for c in COUNTERS):
                header = row
                continue
            if header is None or len(row) != len(header):
                continue
            values = dict(zip(header, row))
            if not values.get("ID", "").replace(",", "").isdigit():
                continue
            measured = {}
            for counter in COUNTERS:
                try:
                    measured[counter] = float(values[counter].replace(",", ""))
                except (KeyError, ValueError):
                    pass
            if measured:
                kernels.append({"id": values["ID"], "kernel": values["Kernel Name"], "metrics": measured})
    return {"status": "measured" if kernels else "unmeasured", "source": str(path),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "kernels": kernels}


def fixed_workload(args, device, dtype):
    bsz, seq, ndoc = args.batch_size, args.context, args.packed_docs
    image = torch.zeros((bsz, seq), dtype=torch.bool)
    docs = torch.empty((bsz, seq), dtype=torch.long)
    anchors = []
    # Pack real document intervals into each physical context row. Per-document
    # first visual span sits at the prefix. With >1 span some images arrive late.
    for doc in range(ndoc):
        beg, end = doc * seq // ndoc, (doc + 1) * seq // ndoc
        length = end - beg
        nvisual = round(length * args.visual_fraction)
        docs[:, beg:end] = doc
        for span in range(args.image_spans):
            text_before = span * (length - nvisual) // args.image_spans
            l = beg + text_before + span * nvisual // args.image_spans
            r = beg + text_before + (span + 1) * nvisual // args.image_spans
            image[:, l:r] = True
        count = (doc + 1) * args.anchors // ndoc - doc * args.anchors // ndoc
        first = min(length - 1, nvisual // args.image_spans)
        anchors.extend(beg + first + (length - 1 - first) * (i + 1) // count for i in range(count))
    anchors = torch.tensor(anchors).expand(bsz, -1).contiguous()
    keep = torch.ones_like(anchors, dtype=torch.bool)
    anchor_docs = docs.gather(1, anchors)
    routes = None
    if args.routed_k is not None:
        # Fixed, synthetic per-anchor routes benchmark the restricted operator.
        # Teacher probe extraction and route selection are separate workloads.
        route_gen = torch.Generator().manual_seed(args.seed + 1)
        routes = torch.full((*anchors.shape, args.routed_k), -1, dtype=torch.long)
        positions = torch.arange(seq)
        for b in range(bsz):
            for a in range(args.anchors):
                eligible = (image[b] & (docs[b] == anchor_docs[b, a]) & (positions < anchors[b, a])).nonzero().flatten()
                chosen = eligible[torch.randperm(len(eligible), generator=route_gen)[:args.routed_k]].sort().values
                routes[b, a, :len(chosen)] = chosen
    digest = hashlib.sha256(b"".join(t.numpy().tobytes() for t in (anchors, keep, docs, anchor_docs, image, routes)
                                     if t is not None)).hexdigest()
    data = {name: t.to(device) for name, t in dict(anchors=anchors, keep=keep, image=image).items()}
    physical_docs = docs.to(device)
    data.update(physical_docs=physical_docs, docs=physical_docs if ndoc > 1 else None,
                anchor_docs=anchor_docs.to(device) if ndoc > 1 else None,
                routes=routes.to(device) if routes is not None else None)
    spec = build_tri_attention_spec(anchors, keep, image, args.block_size, ctx_doc_id=docs if ndoc > 1 else None,
                                    anchor_doc_id=anchor_docs if ndoc > 1 else None, routed_visual_indices=routes)
    lower, upper, t_lower, t_upper = spec.segment_bounds.long().unbind(-1)
    pairs = dict(visual=int((upper - lower).sum()) * args.block_size,
                 text=int((t_upper - t_lower).sum()) * args.block_size,
                 noise=bsz * args.anchors * (args.block_size * (args.block_size + 1) // 2 if args.causal
                                              else args.block_size ** 2))
    gen = torch.Generator(device=device).manual_seed(args.seed)
    def projection(rows, heads):
        return torch.randn(bsz, rows, heads, args.head_dim, device=device, dtype=dtype,
                           generator=gen).transpose(1, 2).requires_grad_()
    rows = args.anchors * args.block_size
    q = projection(rows, args.heads)
    k, v = (projection(seq + rows, args.kv_heads) for _ in range(2))
    dy = projection(rows, args.heads).detach()
    workload = dict(batch=bsz, context=seq, anchors_per_row=args.anchors, block_size=args.block_size,
                    packed_docs_per_row=ndoc, image_tokens_per_row=image.sum(1).tolist(), image_spans=args.image_spans,
                    query_shape=list(q.shape), kv_shape=list(k.shape), causal=args.causal, seed=args.seed,
                    physical_anchor_positions=anchors[0].tolist(), metadata_sha256=digest,
                    layout="exact" if routes is None else "routed_visual_subset", routed_k=args.routed_k,
                    logical_pairs_per_query_head=pairs,
                    route_source=None if routes is None else "fixed seeded eligible visual rows; selection excluded",
                    generated_inputs="fixed synthetic projection tensors", forward_output_storage="contiguous_BQHD")
    return data, (q, k, v), dy, workload


def reference_route_visibility(data):
    # Dense membership is used only by the independent comparison arms.
    routes, image = data["routes"], data["image"]
    seq = image.size(1)
    table = torch.zeros((*routes.shape[:2], seq + 1), dtype=torch.bool, device=image.device)
    table.scatter_(2, torch.where(routes >= 0, routes, seq), True)
    return table[:, :, :seq] | ~image[:, None, :]


def make_prepare(arm, args, data, qkv, upstream=None):
    q, k, v = qkv
    a, keep, image = data["anchors"], data["keep"], data["image"]
    kw = dict(causal=args.causal, ctx_doc_id=data["docs"], anchor_doc_id=data["anchor_docs"])
    gqa = q.size(1) != k.size(1)
    if arm in TRI_ARMS:
        def prepare():
            mode = "kv_owner" if arm == "tri_owner" else "atomic"
            spec = build_tri_attention_spec(a, keep, image, args.block_size, routed_visual_indices=data["routes"],
                                            backward_mode=mode, contiguous_context=arm in CONTIGUOUS_ARMS, **kw)
            return lambda: tri_attention(q, k, v, spec, grouped_forward=arm in GROUPED_ARMS,
                                         forward_tile=GROUPED_TILED_ARMS.get(arm))
    elif arm == "speculators":
        from torch.nn.attention.flex_attention import create_block_mask, create_mask
        cuda = q.device.type == "cuda"
        build = torch.compile(create_block_mask) if cuda else create_mask
        forward = torch.compile(upstream["op"].flex_attention_forward, fullgraph=True) if cuda else None
        def prepare():
            mask_mod, q_len, kv_len = upstream["mask"].create_anchor_block_mask_mod(
                document_ids=data["physical_docs"][0], total_seq_len=args.context, anchor_positions=a[0],
                block_size=args.block_size, sliding_window=None)
            if (q_len, kv_len) != (q.size(2), k.size(2)):
                raise ValueError("upstream mask dimensions differ from the fixed workload")
            mask = build(mask_mod, B=None, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=q.device)
            if cuda:
                # Upstream returns [B,Q,H,D]. The transpose is a view for a common return contract.
                return lambda: forward(None, q, k, v, mask, scaling=q.size(-1) ** -0.5)[0].transpose(1, 2)
            return lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
    elif arm == "flex":
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        from vlm_dflash.dflash.mask import build_dflash_mask_mod
        from vlm_dflash.dflash.draft_model import training_flex_kernel_options
        options = training_flex_kernel_options(q.device, q.size(-1))
        compiled = torch.compile(flex_attention, fullgraph=True)
        if data["routes"] is not None:
            compile_routed_mask = torch.compile(create_block_mask, dynamic=True)
        def prepare():
            if data["routes"] is None:
                mask = create_dflash_block_mask(a, keep, args.context, args.block_size, q.device, **kw)
            else:
                allowed = reference_route_visibility(data)
                repo_mask = build_dflash_mask_mod(a, keep, args.context, args.block_size, a.size(1), **kw)
                def restricted_mask(b, h, qi, ki):
                    block = (qi // args.block_size).clamp(max=a.size(1) - 1)
                    visible = (ki >= args.context) | allowed[b, block, ki.clamp(max=args.context - 1)]
                    return repo_mask(b, h, qi, ki) & visible
                mask = compile_routed_mask(restricted_mask, B=q.size(0), H=None, Q_LEN=q.size(2),
                                           KV_LEN=k.size(2), device=q.device)
            return lambda: compiled(q, k, v, block_mask=mask, enable_gqa=gqa,
                                    kernel_options=options)
    else:
        def prepare():
            mask = create_dflash_sdpa_mask(a, keep, args.context, args.block_size, q.device, q.dtype, **kw)
            if data["routes"] is not None:
                allowed = reference_route_visibility(data).repeat_interleave(args.block_size, 1)
                mask[:, :, :, :args.context].masked_fill_(~allowed[:, None], -torch.inf)
            return lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
    return prepare


def observation(arm, prepare, qkv, dy, *, return_tensors=False, measured=True):
    device = dy.device
    cuda = device.type == "cuda"
    accelerated = device.type in ("cuda", "npu")
    if accelerated:
        runtime.synchronize(device)
        baseline = runtime.memory_allocated(device)
        runtime.reset_peak_memory_stats(device)
        events = [runtime.create_event(device) for _ in range(4)]
    def mark(i):
        if accelerated:
            events[i].record()
        return time.perf_counter()
    def label(stage):
        return torch.cuda.nvtx.range(f"{arm}.{stage}") if cuda and measured else nullcontext()
    t0 = mark(0)
    with label("prepare"):
        op = prepare()
    t1 = mark(1)
    with label("forward"):
        # All model attention paths feed a contiguous [B,Q,H,D] output to the
        # projection. Convert inside the timing. The last transpose is a view
        # so numerical comparisons and the shared upstream gradient stay BHQD.
        out = op().transpose(1, 2).contiguous().transpose(1, 2)
    t2 = mark(2)
    with label("backward"):
        grads = torch.autograd.grad(out, qkv, dy)
    t3 = mark(3)
    if accelerated:
        runtime.synchronize(device)
    wall = (time.perf_counter() - t0) * 1000
    delta = (lambda i, j: events[i].elapsed_time(events[j])) if accelerated else (
        lambda i, j: ([t0, t1, t2, t3][j] - [t0, t1, t2, t3][i]) * 1000)
    sample = dict(prepare_ms=delta(0, 1), forward_ms=delta(1, 2), backward_ms=delta(2, 3),
                  forward_backward_ms=delta(1, 3), prepare_forward_backward_ms=delta(0, 3), wall_ms=wall,
                  baseline_allocated_bytes=baseline if accelerated else None,
                  peak_allocated_bytes=runtime.max_memory_allocated(device) if accelerated else None,
                  peak_reserved_bytes=runtime.max_memory_reserved(device) if accelerated else None)
    tensors = {n: t.detach().cpu() for n, t in zip(("output", "dq", "dk", "dv"), (out, *grads))} if return_tensors else None
    return sample, tensors


def parity(reference, candidate, dtype):
    tol = {torch.float64: 1e-9, torch.float32: 1e-4, torch.float16: 0.01, torch.bfloat16: 0.04}[dtype]
    measurements = {}
    for name, t in candidate.items():
        a, b = t.double(), reference[name].double()
        if not bool(torch.isfinite(a).all() & torch.isfinite(b).all()):
            measurements[name] = dict(max_absolute=None, relative_l2=None, finite=False, passed=False)
            continue
        diff = a - b
        measurements[name] = dict(max_absolute=float(diff.abs().max()), finite=True,
                                  relative_l2=float(diff.norm() / b.norm().clamp_min(1e-30)),
                                  passed=torch.allclose(a, b, atol=tol, rtol=tol))
    return dict(passed=all(m["passed"] for m in measurements.values()), atol=tol, rtol=tol, tensors=measurements)


def parity_components(reference, arm, *, cuda, routed=False):
    """Identify which actual mask builders and operator implementations differ."""
    upstream_engine = "flex" if cuda else "sdpa"
    tri_forward = "tri_triton" if cuda else "tri_torch"
    tri_atomic = "tri_atomic" if cuda else "tri_autograd"
    components = {
        "dense": ("route_membership" if routed else "dense_mask", "sdpa", "sdpa"),
        "flex": ("route_membership" if routed else "flex_mask", "flex", "flex"),
        "speculators": ("speculators_mask", upstream_engine, upstream_engine),
        "tri": ("tri_spec", tri_forward, tri_atomic),
        "tri_owner": ("tri_spec", tri_forward, "tri_owner" if cuda else "tri_autograd"),
        "tri_grouped": ("tri_spec", "tri_triton_grouped" if cuda else tri_forward, tri_atomic),
        "tri_contiguous": ("tri_spec", "tri_triton_contiguous" if cuda else tri_forward, tri_atomic),
        "tri_grouped_contiguous": ("tri_spec", "tri_triton_grouped_contiguous" if cuda else tri_forward, tri_atomic),
        **{arm: ("tri_spec", arm if cuda else tri_forward, tri_atomic) for arm in GROUPED_TILED_ARMS},
    }
    return {part: left != right for part, left, right in
            zip(("mask", "forward", "backward"), components[reference], components[arm], strict=True)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32", "float64"], default="bfloat16")
    p.add_argument("--context", "--sequence", type=int, default=1024)
    p.add_argument("--anchors", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--block-size", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--packed-docs", type=int, default=2)
    p.add_argument("--visual-fraction", type=float, default=0.5)
    p.add_argument("--image-spans", type=int, default=1)
    p.add_argument("--causal", action="store_true")
    p.add_argument("--routed-k", type=int, help="benchmark fixed per-anchor restricted visual lists, including K=0")
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--speculators-root", type=Path, help="Speculators v0.8.1 checkout for its packed-mask baseline")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=754)
    p.add_argument("--ncu-csv", action="append", default=[], metavar="ARM=PATH")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.arms is None:
        args.arms = ["dense", "flex", "tri"] + (["speculators"] if args.speculators_root else [])
    if "speculators" in args.arms and args.speculators_root is None:
        p.error("the speculators arm requires --speculators-root pointing at a v0.8.1 checkout")
    if min(args.context, args.anchors, args.batch_size, args.block_size, args.heads, args.kv_heads,
           args.head_dim, args.packed_docs, args.image_spans, args.repeats) < 1 or args.warmup < 0:
        p.error("sizes and repeat counts must be positive, warmup must be nonnegative")
    if args.packed_docs > min(args.context, args.anchors) or not 0 <= args.visual_fraction <= 1 or args.heads % args.kv_heads:
        p.error("invalid document count, visual fraction or GQA head ratio")
    if args.routed_k is not None and args.routed_k < 0:
        p.error("--routed-k must be nonnegative")
    paths = {}
    for binding in args.ncu_csv:
        name, eq, path = binding.partition("=")
        if not eq or name not in args.arms or not Path(path).is_file():
            p.error("--ncu-csv requires a selected ARM=existing-raw-CSV")
        paths[name] = Path(path)
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    torch.set_num_threads(1)
    gpu = npu = None
    if device.type == "cuda":
        torch.cuda.set_device(device)
        prop = torch.cuda.get_device_properties(device)
        gpu = dict(name=prop.name, capability=[prop.major, prop.minor], total_memory_bytes=prop.total_memory,
                   multiprocessors=prop.multi_processor_count, uuid=str(getattr(prop, "uuid", "unknown")))
    elif device.type == "npu":
        device = runtime.ensure_runtime_device(device)
        npu = runtime.device_report(device)
    data, qkv, dy, workload = fixed_workload(args, device, dtype)
    report = dict(scope="attention operator and mask preparation", workload=workload, gpu=gpu, npu=npu,
                  device=str(device), dtype=args.dtype, torch=torch.__version__, cuda_runtime=torch.version.cuda,
                  python=platform.python_version(), platform=platform.platform(), cpu_threads=torch.get_num_threads(),
                  triton=metadata.version("triton") if device.type == "cuda" else None, ncu=shutil.which("ncu"),
                  timing_clock=("CUDA events" if gpu else "NPU events" if npu else "perf_counter"),
                  warmup=args.warmup, repeats=args.repeats,
                  source_sha256={path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in LOCAL_SOURCES},
                  independent_parity_scope="all measured comparison arms versus the first measured finite reference",
                  independent_parity_verified=False,
                  arms={}, counters={n: capture_counters(paths.get(n)) for n in args.arms})
    args.out.parent.mkdir(exist_ok=True, parents=True)
    def save():
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.out)
    reference = ref_name = None
    # Dense is the independent reference whenever selected; otherwise prefer Flex.
    for arm in (n for n in ARMS if n in args.arms):
        if arm == "flex" and device.type != "cuda":
            report["arms"][arm] = {"status": "unavailable", "reason": "benchmark requires compiled CUDA FlexAttention"}
            continue
        if arm == "speculators" and (args.batch_size != 1 or args.causal or args.routed_k is not None):
            report["arms"][arm] = {"status": "unavailable", "reason": "v0.8.1 full-attention mask requires a single "
                                   "packed row, bidirectional noise and unrestricted visual prefix"}
            continue
        if arm == "tri_owner" and args.block_size > 64:
            report["arms"][arm] = {"status": "unavailable", "reason": "KV owner supports block size <= 64"}
            continue
        if arm in CONTIGUOUS_ARMS and (gpu is None or args.routed_k is not None):
            report["arms"][arm] = {"status": "unavailable", "reason": "contiguous context requires CUDA and exact layout"}
            continue
        if arm in GROUPED_ARMS and (gpu is None or args.heads == args.kv_heads):
            report["arms"][arm] = {"status": "unavailable", "reason": "grouped forward requires CUDA with Hq > Hkv"}
            continue
        if arm in GROUPED_TILED_ARMS and args.routed_k is not None:
            report["arms"][arm] = {"status": "unavailable", "reason": "alternative grouped tiles require exact layout"}
            continue
        if arm == "tri_grouped_auto" and (gpu["capability"][0] < 8 or args.head_dim > 128
                                          or dtype not in (torch.float16, torch.bfloat16)):
            report["arms"][arm] = {"status": "unavailable", "reason": "autotuning requires fp16 or bf16 on Ampere or newer "
                                   "and head dimension <= 128"}
            continue
        gc.collect()
        if gpu:
            torch.cuda.empty_cache()
        elif npu:
            empty_cache = getattr(torch.npu, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
        result = report["arms"][arm] = {"status": "running"}
        save()
        try:
            upstream = None
            if arm == "speculators":
                upstream, result["upstream"] = load_speculators(args.speculators_root, gpu is not None)
                implementation = "upstream_mask_and_compiled_flex_wrapper" if gpu else "upstream_mask_cpu_sdpa_oracle"
            else:
                implementation = tri_attention_backend(qkv[0]) if arm in TRI_ARMS else arm
            if arm in TRI_ARMS:
                if gpu:
                    result["forward_mode"] = "grouped" if arm in GROUPED_ARMS else "scalar"
                    result["backward_mode"] = "kv_owner" if arm == "tri_owner" else "atomic"
                elif npu:
                    result["forward_mode"] = "npu_fused"
                    result["backward_mode"] = "npu_autograd"
                else:
                    result["forward_mode"] = "torch"
                    result["backward_mode"] = "torch_autograd"
                result["context_addressing"] = "contiguous_with_indexed_fallback" if arm in CONTIGUOUS_ARMS else "indexed"
                if arm in GROUPED_TILED_ARMS:
                    result["forward_tile"] = GROUPED_TILED_ARMS[arm]
            prepare = make_prepare(arm, args, data, qkv, upstream)
            cold, observed = observation(arm, prepare, qkv, dy, return_tensors=True, measured=False)
            result.update(cold_wall_ms=cold["wall_ms"], implementation=implementation)
            next_reference = None
            if reference is None:
                result["finite_output_and_gradients"] = all(bool(t.isfinite().all()) for t in observed.values())
                result["parity"] = dict(status="unassessed", reference=None, passed=None, tensors={},
                                        independent_components=None, independent_comparison=False,
                                        independent_parity_verified=False)
                if result["finite_output_and_gradients"]:
                    next_reference = observed
            else:
                different = parity_components(ref_name, arm, cuda=gpu is not None, routed=args.routed_k is not None)
                independent = all(different.values())
                checks = parity(reference, observed, dtype)
                result["finite_output_and_gradients"] = all(t["finite"] for t in checks["tensors"].values())
                result["parity"] = dict(status="independent_comparison" if independent else "shared_implementation",
                                        reference=ref_name, independent_components=different,
                                        independent_comparison=independent,
                                        independent_parity_verified=independent and checks["passed"], **checks)
            del observed
            for _ in range(args.warmup):
                observation(arm, prepare, qkv, dy, measured=False)
            raw = [observation(arm, prepare, qkv, dy)[0] for _ in range(args.repeats)]
            result.update(status="ok", raw=raw, median={k: statistics.median(r[k] for r in raw) for k in raw[0]
                                                       if raw[0][k] is not None})
            if next_reference is not None:
                ref_name, reference = arm, next_reference
            del prepare
        except (RuntimeError, ImportError, ValueError) as exc:
            result.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        save()
    measured = [r for r in report["arms"].values() if r["status"] == "ok"]
    report["complete"] = (bool(measured) and all(r["status"] in ("unavailable", "ok") for r in report["arms"].values())
                          and all(r["finite_output_and_gradients"] and r["parity"]["passed"] is not False for r in measured))
    compared = [r["parity"] for r in measured if r["parity"]["reference"] is not None]
    report["independent_parity_verified"] = (report["complete"] and bool(compared)
                                             and all(c["independent_parity_verified"] for c in compared))
    save()
    print(json.dumps({n: {"status": r["status"], "median": r.get("median"), "reason": r.get("reason")} for n, r in report["arms"].items()}))
    if not report["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
