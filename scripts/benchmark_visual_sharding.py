#!/usr/bin/env python3
"""Two-rank CPU/Gloo visual-sharded attention versus differentiable full-visual-K/V all-gather."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import statistics
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from torch import distributed as dist
from torch import multiprocessing as mp
from torch.distributed.nn import functional as dist_nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlm_dflash.dflash.visual_sharded_attention import visual_sharded_attention

ARMS = ("gather_kv", "shard_visual")
OUTPUTS = ("output", "query", "visual_key", "visual_value", "local_key", "local_value")
WORLD = 2


def expected_bytes(arm, visual_rows, qmax, heads, kv_heads, dim, itemsize, metadata_words):
    """Per-rank input bytes at the Python Gloo collective boundary, including root's self-scatter."""
    if arm == "gather_kv":
        width = (visual_rows + 1) // WORLD
        kv = 2 * kv_heads * width * dim * itemsize
        return 8 + width * 8 + kv, WORLD * kv
    q = heads * qmax * dim * itemsize
    peak = WORLD * heads * qmax * itemsize
    state = peak * (dim + 1)
    return metadata_words * 8 + q + qmax * 8 + peak + state, state + WORLD * q


def workload(args, rank, nvisual):
    rng = torch.Generator().manual_seed(args.seed + 29 * nvisual + rank)
    def normal(shape):
        return torch.randn(shape, dtype=getattr(torch, args.dtype), generator=rng).requires_grad_()
    rows = args.query_rows[rank]
    width = (nvisual + 1) // WORLD
    start, stop = rank * width, min((rank + 1) * width, nvisual)
    positions = 2 * torch.arange(start, stop) + 1
    q = normal((args.heads, rows, args.dim))
    vk, vv = [normal((args.kv_heads, len(positions), args.dim)) for _ in range(2)]
    lk, lv = [normal((args.kv_heads, args.text_rows + rows, args.dim)) for _ in range(2)]
    blocks = [(n + args.block_size - 1) // args.block_size for n in args.query_rows]
    owners = torch.arange(rows) // args.block_size
    block_ids = owners + sum(blocks[:rank])
    cutoffs = (2 * (nvisual + 1) * block_ids) // max(1, sum(blocks) - 1)
    text_positions = 2 * torch.linspace(0, nvisual + 1, args.text_rows).long()
    local_mask = torch.cat((text_positions[None] < cutoffs[:, None], owners[:, None] == owners[None]), 1)
    dy = normal(q.shape).detach()
    return (q, vk, vv, lk, lv), (cutoffs, positions, local_mask), dy


def gather_kv(inputs, metadata):
    q, vk, vv, lk, lv = inputs
    cutoffs, positions, local_mask = metadata
    length = positions.new_tensor([positions.numel()])
    lengths = [torch.empty_like(length) for _ in range(WORLD)]
    dist.all_gather(lengths, length)
    width = max(int(t) for t in lengths)
    padded = F.pad(torch.stack((vk, vv)), (0, 0, 0, width - len(positions)))
    combined = torch.cat(dist_nn.all_gather(padded), dim=2)
    # Preserve the int64 sentinel on PyTorch releases whose pad casts via float.
    local_positions = positions.new_full((width,), torch.iinfo(torch.long).max)
    local_positions[:len(positions)].copy_(positions)
    gathered = [torch.empty_like(local_positions) for _ in range(WORLD)]
    dist.all_gather(gathered, local_positions)
    mask = torch.cat((torch.cat(gathered)[None] < cutoffs[:, None], local_mask), dim=-1)
    key, value = torch.cat((combined[0], lk), 1), torch.cat((combined[1], lv), 1)
    return F.scaled_dot_product_attention(q[None], key[None], value[None], attn_mask=mask[None, None],
                                          enable_gqa=q.size(0) != key.size(0))[0]


def descriptor(t):
    return dict(shape=list(t.shape), dtype=str(t.dtype), bytes=t.nbytes)


@contextmanager
def record_collectives(phase, events):
    def wrap(name):
        original = getattr(dist, name)
        def call(*args, **kw):
            if name == "all_gather":
                outputs, sent = args[0], [args[1]]
            elif name == "scatter":
                outputs, sent = [args[0]], args[1] or []
            else:
                outputs, sent = [args[0]], [args[0]]
            events.append(dict(phase=phase, op=name, inputs=[descriptor(t) for t in sent],
                               outputs=[descriptor(t) for t in outputs], input_bytes=sum(t.nbytes for t in sent),
                               in_place=name == "all_reduce", reduction=str(kw.get("op", "")),
                               root=args[2] if name == "scatter" else None))
            return original(*args, **kw)
        return call
    with ExitStack() as stack:
        for name in ("all_gather", "all_reduce", "scatter"):
            stack.enter_context(patch.object(dist, name, wrap(name)))
        yield


def memory_replay(fn):
    """Sample process RSS separately from timed runs; ru_maxrss is the process-lifetime high-water mark."""
    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        process = None
    samples, stop = [], threading.Event()
    def sample():
        while not stop.wait(.0005):
            samples.append(process.memory_info().rss)
    if process is not None:
        samples.append(process.memory_info().rss)
        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
    try:
        result = fn()
    finally:
        stop.set()
        if process is not None:
            thread.join()
            samples.append(process.memory_info().rss)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result, dict(process_high_water_bytes=int(peak if sys.platform == "darwin" else 1024 * peak),
                        sampled_start_bytes=samples[0] if samples else None, sampled_peak_bytes=max(samples, default=None),
                        sampled_peak_over_start_bytes=max(samples) - samples[0] if samples else None)


def worker(rank, args, case_dir, arm, nvisual):
    case_dir = Path(case_dir)
    torch.set_num_threads(args.threads)
    dist.init_process_group("gloo", init_method=(case_dir / "rendezvous").as_uri(), rank=rank, world_size=WORLD)
    try:
        inputs, metadata, dy = workload(args, rank, nvisual)
        def forward():
            if arm == "gather_kv":
                return gather_kv(inputs, metadata)
            q, vk, vv, lk, lv = inputs
            cutoffs, positions, local_mask = metadata
            return visual_sharded_attention(q, cutoffs, vk, vv, positions, lk, lv, local_mask, chunk_rows=args.chunk_size)

        def backward(y):
            return torch.autograd.grad(y, inputs, grad_outputs=dy)

        observations = []
        for i in range(args.warmup + args.repeats):
            dist.barrier()
            start = time.perf_counter()
            y = forward()
            forward_s = time.perf_counter() - start
            dist.barrier()
            start = time.perf_counter()
            backward(y)
            backward_s = time.perf_counter() - start
            del y
            if i >= args.warmup:
                observations.append(dict(forward_ms=forward_s * 1000, backward_ms=backward_s * 1000))

        events = []
        dist.barrier()
        with record_collectives("forward", events):
            y, f_memory = memory_replay(forward)
        dist.barrier()
        with record_collectives("backward", events):
            grads, b_memory = memory_replay(lambda: backward(y))
        values = (y.detach(), *(g.detach() for g in grads))
        torch.save(dict(zip(OUTPUTS, values)), case_dir / f"values{rank}.pt")
        observed = [sum(e["input_bytes"] for e in events if e["phase"] == p) for p in ("forward", "backward")]
        count_words = events[0]["inputs"][0]["shape"][0]
        if count_words not in ((1,) if arm == "gather_kv" else (1, 2)):
            raise RuntimeError(f"unexpected count-collective shape: {events[0]}")
        expected = expected_bytes(arm, nvisual, max(args.query_rows), args.heads, args.kv_heads, args.dim,
                                  dy.element_size(), count_words)
        if observed != list(expected):
            raise RuntimeError(f"{arm} submitted {observed} collective input bytes per rank, expected {expected}")
        result = dict(rank=rank, windows=observations, collectives=events, observed_input_bytes=observed,
                      expected_input_bytes=expected, count_metadata_words=count_words, visual_rows_owned=inputs[1].size(1),
                      query_rows_owned=inputs[0].size(1), cutoffs=metadata[0].tolist(),
                      rss=dict(forward=f_memory, backward=b_memory))
        (case_dir / f"rank{rank}.json").write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


def summarize(ranks):
    critical = [dict(forward_ms=max(a["forward_ms"] for a in pair), backward_ms=max(a["backward_ms"] for a in pair))
                for pair in zip(*(r["windows"] for r in ranks))]
    return dict(ranks=ranks, critical_windows=critical,
                median_critical_forward_ms=statistics.median(v["forward_ms"] for v in critical),
                median_critical_backward_ms=statistics.median(v["backward_ms"] for v in critical))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lengths", nargs="+", type=int, default=[2048, 8192, 32768])
    p.add_argument("--query-rows", nargs=2, type=int, default=[8, 6])
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--dim", type=int, default=16)
    p.add_argument("--block-size", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=1024)
    p.add_argument("--text-rows", type=int, default=32)
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=419)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args(argv)
    if (min(*args.lengths, *args.query_rows, args.heads, args.kv_heads, args.dim, args.block_size, args.chunk_size,
            args.threads, args.repeats) < 1 or args.heads % args.kv_heads or min(args.text_rows, args.warmup) < 0
            or len(set(args.lengths)) != len(args.lengths)):
        p.error("lengths, query rows, heads, dimensions and repeats must be positive, with a valid GQA ratio")
    if not dist.is_available() or not dist.is_gloo_available():
        p.error("PyTorch with Gloo is required")
    if args.out.exists():
        p.error("choose a new JSON output path")
    cases = []
    with tempfile.TemporaryDirectory(prefix="vela-gloo-") as temporary:
        for nvisual in args.lengths:
            arms, directories = {}, {}
            for arm in ARMS:
                folder = Path(temporary) / f"{arm}-{nvisual}"
                folder.mkdir()
                mp.spawn(worker, args=(args, str(folder), arm, nvisual), nprocs=WORLD, join=True)
                arms[arm] = summarize([json.loads((folder / f"rank{r}.json").read_text()) for r in range(WORLD)])
                directories[arm] = folder
            parity = []
            for rank in range(WORLD):
                ref, candidate = (torch.load(directories[a] / f"values{rank}.pt", weights_only=True) for a in ARMS)
                errors = {}
                for name, baseline in ref.items():
                    value = candidate[name]
                    tolerance = (2e-4, 2e-5) if args.dtype == "float32" else (1e-9, 1e-10)
                    torch.testing.assert_close(value, baseline, rtol=tolerance[0], atol=tolerance[1], msg=name)
                    diff = value.double() - baseline.double()
                    norm = float(torch.linalg.vector_norm(baseline.double()))
                    errors[name] = dict(max_abs=float(diff.abs().max()), relative_l2=float(diff.norm()) / norm if norm else None)
                parity.append(errors)
            cases.append(dict(visual_rows=nvisual, arms=arms, parity=parity))
            print(f"Gloo visual rows {nvisual}: measured both arms and both ranks", flush=True)
    sources = [Path(__file__).resolve(), ROOT / "vlm_dflash/dflash/visual_sharded_attention.py"]
    report = dict(backend="gloo", world_size=WORLD, device="cpu", platform=platform.platform(),
                  torch=str(torch.__version__), settings={k:v for k,v in vars(args).items() if k != "out"}, cases=cases,
                  scope="Single synthetic multimodal request, deterministic interleaved visual/text coordinates, "
                        "per-block causal text cutoffs and private block-local noise. Fresh two-rank group per arm and shape.",
                  timing="Barrier before each forward/backward, excluded from timing. Critical phase time is max of "
                         "rank-local wall times. Inputs and upstream derivatives match between arms.",
                  communication="Observed Python Gloo collective input tensor sizes in a separate replay. All-reduce "
                                "counts the in-place input once. Scatter counts the complete root list including its "
                                "own chunk. These are submitted model/metadata bytes, not wire or link counters.",
                  memory="Per-rank RSS sampled every 0.5 ms during a separate replay after warmup and timing. "
                         "ru_maxrss is the OS process-lifetime high-water mark. CPU tensor-allocator peak unavailable.",
                  source_sha256={f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
