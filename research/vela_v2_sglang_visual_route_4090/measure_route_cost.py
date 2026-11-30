"""Measure GPU stream time of live visual selection in a separate native run."""

from pathlib import Path
import statistics
import sys
from weakref import WeakKeyDictionary

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_visual_route_4090 import describe
from vlm_dflash.serving._sglang_visual_route import NativeVisualRouter
from vlm_dflash.serving.sglang_worker import _VelaWorker


_select = NativeVisualRouter.select
_stats = _VelaWorker.vela_runtime_stats
_events = []
_overlap = []
_changed = []
_previous = WeakKeyDictionary()


def select(router, runner, batch, row, request):
    start, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    result = _select(router, runner, batch, row, request)
    finish.record()
    _events.append((start, finish))
    fixed = request.route_positions[::router.route.stride]
    _overlap.append(torch.stack(((torch.isin(result, fixed) & (result >= 0)).sum(), (result >= 0).sum())))
    owner = batch.reqs[row]
    if owner in _previous:
        _changed.append((result != _previous[owner]).any())
    _previous[owner] = result
    return result


def stats(worker):
    native = _stats.fget(worker)
    elapsed = [start.elapsed_time(finish) for start, finish in _events if finish.query()]
    if elapsed:
        overlap, selected = torch.stack(_overlap).sum(0).tolist()
        native["visual_route_cuda_profile"] = {
            "recorded_calls": len(_events), "complete_calls": len(elapsed),
            "median_ms": statistics.median(elapsed), "sum_ms": sum(elapsed),
            "rows_overlapping_stride": overlap, "selected_rows": selected,
            "changed_routes": int(torch.stack(_changed).sum()) if _changed else 0,
            "consecutive_route_pairs": len(_changed),
        }
    return native


NativeVisualRouter.select = select
_VelaWorker.vela_runtime_stats = property(stats)


if __name__ == "__main__":
    describe.main()
