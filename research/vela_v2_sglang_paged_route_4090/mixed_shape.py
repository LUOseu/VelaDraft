"""Measure temporary allocations when a long visual request shares a batch with short inputs."""

import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace as NS
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vlm_dflash.serving._sglang_visual_route import NativeVisualRouter, VisualRoute


@torch.inference_mode()
def run():
    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(948)
    lengths = [37632, *([256] * 8), *([0] * 55)]
    width = max(lengths)
    key = torch.randn((width + 16, 8, 128), device=device, dtype=torch.bfloat16, generator=rng)
    table = (torch.arange(width, device=device, dtype=torch.int32) + 16).repeat(len(lengths) + 1, 1)
    pool = NS(get_kv_buffer=lambda _layer: (key, key), kv_cache_layout="nhd", size=width, page_size=16)
    runner = NS(token_to_kv_pool=pool, req_to_token_pool=NS(req_to_token=table))
    batch = NS(req_pool_indices=torch.arange(1, len(lengths) + 1, device=device),
               seq_lens=torch.tensor(lengths, device=device))
    requests = [
        NS(visual_positions=tuple(range(length)), route_positions=None,
           route_query=torch.randn((32, 128), device=device, dtype=key.dtype, generator=rng) if length else None)
        for length in lengths
    ]
    route = VisualRoute.parse("attention:32:0")
    eager = NativeVisualRouter(route, 0, "torch")
    paged = NativeVisualRouter(route, 0, "triton")
    eager.scale = paged.scale = 128 ** -0.5
    positions = [paged._positions(batch, row) for row in requests]
    budgets = [route.budget(n) for n in lengths]
    blank = torch.zeros_like(requests[0].route_query)
    queries = [r.route_query if r.route_query is not None else blank for r in requests]
    pages = paged._pages(runner)
    calls = {
        "torch": lambda: eager.select_batch(runner, batch, requests),
        "grouped": lambda: paged.select_batch(runner, batch, requests),
        "single_padded_group": lambda: paged._score_group(
            runner, pages, batch.req_pool_indices, batch.seq_lens, queries, positions, budgets,
        ),
    }
    expected = calls["torch"]()
    stats = {}
    for name, call in calls.items():
        equal = torch.equal(call(), expected)
        torch.cuda.synchronize()
        allocated_before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        measurements = []
        for _ in range(5):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            call()
            end.record()
            end.synchronize()
            measurements.append(start.elapsed_time(end))
        stats[name] = {"match_torch_positions": equal, "median_ms": median(measurements),
                       "peak_extra_allocated_bytes": torch.cuda.max_memory_allocated() - allocated_before}
    return {"device": torch.cuda.get_device_name(), "visual_lengths": lengths, "arms": stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False) + "\n")
