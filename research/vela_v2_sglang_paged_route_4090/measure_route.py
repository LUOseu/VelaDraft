"""Measure stream time of full native visual routing batches on a real video."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_native_video_4090 import describe
from vlm_dflash.serving._sglang_visual_route import NativeVisualRouter
from vlm_dflash.serving.sglang_worker import _VelaWorker


_select_batch = NativeVisualRouter.select_batch
_stats = _VelaWorker.vela_runtime_stats
_events = defaultdict(list)


def _select(router, runner, batch, requests):
    start, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    result = _select_batch(router, runner, batch, requests)
    finish.record()
    _events[len(requests)].append((start, finish))
    return result


def _profile(worker):
    stats = _stats.fget(worker)
    by_batch = {}
    for size, events in _events.items():
        elapsed = [start.elapsed_time(finish) for start, finish in events if finish.query()]
        if elapsed:
            by_batch[size] = {"recorded": len(events), "completed": len(elapsed), "first_ms": elapsed[0],
                              "warm_median_ms": median(elapsed[1:]) if len(elapsed) > 1 else None}
    stats["visual_route_batch_profile"] = by_batch
    return stats


NativeVisualRouter.select_batch = _select
_VelaWorker.vela_runtime_stats = property(_profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "draft", "video", "engine-options", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--backend", choices=("torch", "triton"), required=True)
    args = parser.parse_args()
    args.arm = "borrowed"
    native_configuration = describe.bench.engine_configuration

    def configure(controls):
        controls.visual_route = "attention:32:33"
        controls.visual_route_backend = args.backend
        controls.target_graph = True
        return native_configuration(controls)

    with patch.object(describe.bench, "engine_configuration", configure):
        describe.run(args)


if __name__ == "__main__":
    main()
