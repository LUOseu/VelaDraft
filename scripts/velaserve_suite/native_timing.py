"""Optional SGLang scheduler timing and CUDA prefill receipts."""

from collections import Counter, deque
from functools import wraps
import json
import os
from pathlib import Path


TIMING_ENV = "VELA_SUITE_NATIVE_TIMING_PATH"
PREFILL_ENV = "VELA_SUITE_NATIVE_TIMING_PREFILL"


def scheduler_times(time_stats):
    return {
        "clock": "sglang_scheduler_monotonic",
        "scheduled_s": time_stats.forward_entry_time,
        "first_token_s": time_stats.prefill_finished_time,
        "last_token_s": time_stats.completion_time,
    }


def install():
    """Install only in an instrumented, single-stream SGLang scheduler."""
    import torch

    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tp_worker import TpModelWorker

    output = os.environ.get(TIMING_ENV)
    if not output or getattr(Scheduler, "_vela_suite_native_timing", False):
        return
    Scheduler._vela_suite_native_timing = True
    path = Path(output)
    active = None
    nested = False
    pending = deque()
    prefill_batches = Counter()

    def flush(finished=()):
        rows = list(finished)
        while pending:
            ids, events = pending[0]
            if any(not end.query() for _, end in events):
                break
            pending.popleft()
            rows.append({"kind": "prefill", "ids": ids,
                         "cuda_ms": sum(start.elapsed_time(end) for start, end in events) if events else None})
        if rows:
            with path.open("a") as stream:
                stream.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)

    orig_target = TpModelWorker.forward_batch_generation
    orig_run = Scheduler.run_batch
    orig_result = Scheduler.process_batch_result

    @wraps(orig_target)
    def target(*args, **kwargs):
        nonlocal nested
        if active is None or nested or torch.cuda.is_current_stream_capturing():
            return orig_target(*args, **kwargs)
        nested = True
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        try:
            start.record()
            result = orig_target(*args, **kwargs)
            end.record()
            active.append((start, end))
            return result
        finally:
            nested = False

    @wraps(orig_run)
    def run(self, batch, *args, **kwargs):
        nonlocal active
        flush()
        # ForwardMode.EXTEND is the ordinary prefill path. Charging mixed
        # or speculative extends would include unrelated token work.
        if batch.forward_mode.name != "EXTEND":
            return orig_run(self, batch, *args, **kwargs)
        ids = [req.rid for req in batch.reqs]
        active = []
        try:
            result = orig_run(self, batch, *args, **kwargs)
            pending.append((ids, active))
            prefill_batches.update(ids)
            return result
        finally:
            active = None

    @wraps(orig_result)
    def process(self, batch, *args, **kwargs):
        requests = tuple(batch.reqs)
        result = orig_result(self, batch, *args, **kwargs)
        finished = [
            {"kind": "completion", "id": req.rid, "native_engine_timing": scheduler_times(req.time_stats),
             "prefill_batches": prefill_batches.pop(req.rid, 0)}
            for req in requests if req.finished()
        ]
        # The native result path has consumed sampled GPU outputs before
        # assigning the completion timestamps. Flush query-ready spans.
        flush(finished)
        return result

    if os.environ.get(PREFILL_ENV) == "1":
        TpModelWorker.forward_batch_generation = target
        Scheduler.run_batch = run
    Scheduler.process_batch_result = process


def read_receipt(path, requests):
    """Attach native timings and individually attributable CUDA prefill spans."""
    if path is None or not path.is_file():
        return
    rows = {row["id"]: row for row in requests}
    standalone = {}
    expected, observed = {}, Counter()
    unattributable = set()
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event["kind"] == "completion" and event["id"] in rows:
            rows[event["id"]]["native_engine_timing"] = event["native_engine_timing"]
            expected[event["id"]] = event.get("prefill_batches")
        elif event["kind"] == "prefill":
            ids = event["ids"]
            if len(ids) != 1 or event["cuda_ms"] is None:
                unattributable.update(ids)
            elif ids[0] in rows:
                observed[ids[0]] += 1
                standalone[ids[0]] = standalone.get(ids[0], 0.0) + event["cuda_ms"]
    for rid, elapsed in standalone.items():
        if rid not in unattributable and observed[rid] == expected.get(rid):
            rows[rid]["gpu_prefill_ms"] = elapsed
