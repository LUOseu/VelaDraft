"""Video decode stage instrumentation for the pinned SGLang process."""
import functools
import json
import os
import time
from collections import deque
from pathlib import Path

import torch


def install(vela_worker, accepted_text_kv):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    from vlm_dflash.serving._sglang_visual_route import NativeVisualRouter

    if getattr(Scheduler, "_vela_suite_decode_timing", False):
        return
    Scheduler._vela_suite_decode_timing = True
    output = Path(os.environ["VELA_SUITE_STAGE_PATH"])
    pending = deque()
    current = None
    nested = False
    detail_active = set()

    def wrap(cls, method, phase, *, detail=False):
        original = getattr(cls, method)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            nonlocal nested
            if current is None or (phase in detail_active if detail else nested) or torch.cuda.is_current_stream_capturing():
                return original(*args, **kwargs)
            if detail:
                detail_active.add(phase)
            else:
                nested = True
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            host_start = time.perf_counter_ns()
            start.record()
            try:
                return original(*args, **kwargs)
            finally:
                end.record()
                current["events"].append((phase, detail, start, end, (time.perf_counter_ns() - host_start) / 1e6))
                if detail:
                    detail_active.remove(phase)
                else:
                    nested = False

        setattr(cls, method, measured)

    def flush(force=False):
        rows = []
        while pending:
            row = pending[0]
            events = row["events"]
            if not force and any(not end.query() for _, _, _, end, _ in events):
                break
            pending.popleft()
            if force:
                for _, _, _, end, _ in events:
                    end.synchronize()
            row.pop("events")
            device, host, device_detail, host_detail = {}, {}, {}, {}
            for phase, detail, start, end, elapsed_host in events:
                cuda_times, wall_times = (device_detail, host_detail) if detail else (device, host)
                cuda_times[phase] = cuda_times.get(phase, 0.0) + start.elapsed_time(end)
                wall_times[phase] = wall_times.get(phase, 0.0) + elapsed_host
            row.update(cuda_event_ms=device, host_scope_ms=host, detail_cuda_event_ms=device_detail,
                       detail_host_scope_ms=host_detail,
                       residual_ms=row["scheduler_step_wall_ms"] - sum(device.values()))
            rows.append(row)
        if rows:
            with output.open("a") as file:
                for row in rows:
                    file.write(json.dumps(row) + "\n")

    wrap(TpModelWorker, "forward_batch_generation", "target")
    wrap(ModelRunner, "forward", "draft")
    for cls in (DFlashWorkerV2, vela_worker):
        name = "_greedy_sample_from_vocab_parallel_head"
        if name in cls.__dict__:
            wrap(cls, name, "lm_head", detail=True)
            wrap(cls, name, "draft")
    wrap(vela_worker, "_vela_propose", "draft")
    wrap(accepted_text_kv, "commit", "draft")
    wrap(accepted_text_kv, "_append", "commit_append", detail=True)
    wrap(accepted_text_kv, "proposal", "proposal_prepare", detail=True)
    wrap(vela_worker, "_vela_commit_route", "route")
    wrap(NativeVisualRouter, "select_batch", "route")
    from vlm_dflash.serving import _sglang_proposal_graph as proposal_graph

    wrap(proposal_graph.ProposalGraph, "stage", "proposal_graph_stage", detail=True)
    wrap(proposal_graph.ProposalGraph, "run", "proposal_graph_run", detail=True)
    original_run, original_result = Scheduler.run_batch, Scheduler.process_batch_result

    @functools.wraps(original_run)
    def run(self, batch, *args, **kwargs):
        nonlocal current
        if batch.forward_mode.is_decode():
            flush()
            current = {"ids": [req.rid for req in batch.reqs], "events": [], "start": time.perf_counter_ns()}
        return original_run(self, batch, *args, **kwargs)

    @functools.wraps(original_result)
    def process(self, batch, *args, **kwargs):
        nonlocal current
        result = original_result(self, batch, *args, **kwargs)
        if current is not None and batch.forward_mode.is_decode():
            current["step"] = batch.forward_iter
            if hasattr(self, "waiting_queue"):
                current["waiting_requests"] = len(self.waiting_queue)
            current["scheduler_step_wall_ms"] = (time.perf_counter_ns() - current.pop("start")) / 1e6
            pending.append(current)
            current = None
            if all(req.finished() for req in batch.reqs):
                flush(force=True)
        return result

    Scheduler.run_batch = run
    Scheduler.process_batch_result = process
