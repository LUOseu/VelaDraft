"""Time only shared-page attention in matched CUDA Graph replay windows."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from vlm_dflash.serving._shared_visual_kv_triton import paged_forward


@torch.inference_mode()
def run():
    torch.manual_seed(42)
    dtype = torch.bfloat16
    device = "cuda:0"
    launches = 64

    def normal(*shape):
        return torch.randn(shape, dtype=dtype, device=device)

    cases = []
    for batch, visual in ((1, 128), (2, 128), (1, 1024), (2, 1024)):
        q = normal(batch, 32, 8, 128)
        target = normal(2, batch * visual // 16, 16, 8, 128)
        local = normal(2, batch, 8, 256, 128)
        slots = torch.arange(batch * visual, dtype=torch.int64, device=device).view(batch, visual)
        valid = torch.ones(batch, dtype=torch.bool, device=device)
        graphs = {}
        out = torch.empty_like(q)
        for bias in (0., -4.):
            def launch():
                paged_forward(q, target[0], target[1], slots, local[0], local[1], None, valid, 128**-0.5, out, None, bias)

            launch()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(launches):
                    launch()
            graph.replay()
            graphs[bias] = graph
        torch.cuda.synchronize()
        windows = {bias: [] for bias in graphs}
        for bias in (0., -4., -4., 0.) * 4:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[bias].replay()
            end.record()
            end.synchronize()
            windows[bias].append(1000 * start.elapsed_time(end) / launches)
        cases.append({"batch": batch, "visual_tokens": visual, "kernel_us_windows": windows,
                      "kernel_us_median": {bias: median(values) for bias, values in windows.items()}})
    return {"device": torch.cuda.get_device_name(), "torch": str(torch.__version__), "dtype": str(dtype),
            "query_heads": 32, "kv_heads": 8, "query_tokens": 8, "local_tokens": 256, "head_size": 128,
            "launches_per_graph": launches, "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        json.dump(run(), stream, indent=2, allow_nan=False)
