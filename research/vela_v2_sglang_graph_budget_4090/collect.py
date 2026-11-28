"""Profile eager Triton and steady compact graph target execution on live inputs."""

from collections import Counter
import json
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_calibrated_budget_4090 import calibrate
from scripts import benchmark_native_visual_sglang as bench
from vlm_dflash.serving._sglang_compact_verify_graph import (
    MAX_GRAPHS, CompactGraphConfig, CompactTargetGraphs, eager_compact_triton, validate_compact_triton,
)
from vlm_dflash.serving._sglang_verify_budget import NativeVerifyBudget, PackedRows, VerificationWidths, compact_forward_batch

BATCHES = CompactGraphConfig.parse(os.environ.get("VELA_PROFILE_GRAPH_BATCHES", "2,4,8"))
BUCKET = int(os.environ.get("VELA_PROFILE_CONTEXT_BUCKET_TOKENS", "512"))


def install(budget, worker, runner):
    if not isinstance(budget.policy, VerificationWidths) or budget.policy.widths((0, 4096), worker.block_size) != (
        worker.block_size, worker.block_size,
    ):
        raise ValueError("Graph calibration requires a full-width greedy rollout.")
    direct = runner.forward
    calibrate._install(budget, worker, runner)
    ordinary = runner.forward
    graphs = CompactTargetGraphs(BATCHES)
    counts = Counter()

    def profile(batch, *args, **kwargs):
        schedule = worker._vela_batch
        if schedule is None or not batch.forward_mode.is_target_verify():
            return ordinary(batch, *args, **kwargs)
        lengths = [worker._vela_text.requests[req].prefix_len for req in schedule.reqs]
        bound = (max(lengths) + BUCKET - 1) // BUCKET * BUCKET
        size, block = len(lengths), worker.block_size
        key = (size, bound)
        if (size <= max(BATCHES.batches) and counts[key] < 5
                and worker._can_skip_verify_logits(schedule, schedule.sampling_info)):
            validate_compact_triton(runner.attn_backend)
            counts[key] += 1

            def measure(mode, width, shape=None):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                if width == block:
                    output = direct(batch, *args, **kwargs)
                else:
                    layout = PackedRows.make((width,) * size, block, batch.input_ids.device)
                    compact = compact_forward_batch(batch, runner, layout)
                    if shape is None:
                        output = eager_compact_triton(direct, runner.attn_backend, compact, layout, *args, **kwargs)
                    else:
                        output = graphs.run(runner, direct, compact, layout, lengths, worker._vela_router, *args, **kwargs)
                    layout.restore(output.logits_output.hidden_states)
                end.record()
                end.synchronize()
                if (output.logits_output.next_token_logits.size(0) != width * size
                        or output.can_run_graph != (shape is not None)):
                    raise ValueError("Measured target geometry or execution differs from the requested one.")
                print("VELA_GRAPH_PROFILE " + json.dumps({
                    "mode": mode, "batch": size, "context_bound": bound, "max_prefix_tokens": max(lengths),
                    "drafted_slots": size * (width - 1), "target_rows": size * width,
                    "physical_rows": size * width if shape is None else shape[1],
                    "context_bucket_tokens": BUCKET, "milliseconds": start.elapsed_time(end), "sample": counts[key],
                }), flush=True)

            for width in sorted({n for n in (2, 3, 4, 6, block) if n <= block}):
                shape = BATCHES.key((width,) * size, block, runner.token_to_kv_pool.page_size)
                graph_mode = ("graph" if shape in graphs.entries else "capture") if shape is not None else None
                can_capture = shape is not None and (shape in graphs.entries or len(graphs.entries) < MAX_GRAPHS)
                if can_capture and counts[key] % 2 == 0:
                    measure(graph_mode, width, shape)
                measure("eager", width)
                if can_capture and counts[key] % 2:
                    measure(graph_mode, width, shape)
        return ordinary(batch, *args, **kwargs)

    runner.forward = profile


NativeVerifyBudget.install = install


if __name__ == "__main__":
    bench.main()
