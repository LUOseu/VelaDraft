"""Compare eager compact and graph outputs and inspect excluded real KV slots."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import benchmark_native_visual_sglang
from vlm_dflash.serving._sglang_compact_verify_graph import (
    _preplanned_metadata, eager_compact_triton, stage_compact_rows,
)
from vlm_dflash.serving._sglang_verify_budget import NativeVerifyBudget, PackedRows, compact_forward_batch
from vlm_dflash.serving.native_visual_kv import _sglang_pages


_install = NativeVerifyBudget.install


def same_bytes(expected, actual):
    return torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))


class ReplayIntervals:
    def __init__(self):
        self.started = 0

    def on_interval_start(self, interval):
        self.started += 1

    def on_interval_ready(self, interval):
        pass


def timed(call):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    result = call()
    end.record()
    return result, (start, end)


def milliseconds(events):
    return events[0].elapsed_time(events[1])


def install(budget, worker, runner):
    direct = runner.forward
    _install(budget, worker, runner)
    graphs = budget.graphs
    forward = runner.forward

    def compare(batch, *args, **kwargs):
        schedule = worker._vela_batch
        if (schedule is None or not batch.forward_mode.is_target_verify() or schedule.return_hidden_states
                or any(adapter is not None for adapter in (batch.lora_ids or ()))
                or not worker._can_skip_verify_logits(schedule, schedule.sampling_info)):
            return forward(batch, *args, **kwargs)
        block = worker.block_size
        widths = budget.policy.widths(
            [len(worker._vela_text.requests[r].visual_positions) for r in schedule.reqs], block,
        )
        pool = runner.token_to_kv_pool
        size = pool.page_size
        key = graphs.config.key(widths, block, size)
        if key is None:
            return forward(batch, *args, **kwargs)
        layout = PackedRows.make(widths, block, batch.input_ids.device)
        protected = batch.out_cache_loc.new_tensor([r * block + col
                                                   for r, width in enumerate(widths) for col in range(width, block)])
        slots = batch.out_cache_loc[protected]
        live = batch.out_cache_loc[layout.rows]
        protected_indices = (slots // size, slots % size)
        live_indices = (live // size, live % size)
        layers = range(pool.start_layer, pool.start_layer + pool.layer_num)
        buffers = [_sglang_pages(value, pool.kv_cache_layout, pool.size, size)
                   for layer in layers for value in pool.get_kv_buffer(layer)]
        protected_before = [value[protected_indices] for value in buffers]
        live_before = [value[live_indices] for value in buffers]
        compact = compact_forward_batch(batch, runner, layout)
        expected, eager_time = timed(
            lambda: eager_compact_triton(direct, runner.attn_backend, compact, layout, *args, **kwargs)
        )
        predictions = expected.logits_output.next_token_logits.argmax(-1)
        live_expected = [value[live_indices] for value in buffers]
        del expected
        entry = graphs.entries.get(key)
        if entry is not None:
            # Run the graph's exact physical shape eagerly on the same inputs.
            # This separates replay errors from BF16 kernel changes with shape.
            prefix_rows = sum(worker._vela_text.requests[req].prefix_len for req in schedule.reqs)
            backend = runner.attn_backend
            stage_compact_rows(entry.batch, compact, widths, entry.meta.qo_indptr, size)
            entry.meta.kv_indptr.copy_(backend.forward_metadata.kv_indptr)
            entry.meta.kv_indices[:prefix_rows].copy_(backend.forward_metadata.kv_indices[:prefix_rows])
            with _preplanned_metadata(backend, entry.batch, entry.meta):
                padded, padded_time = timed(lambda: direct(entry.batch, *args, **kwargs))
            padded_predictions = padded.logits_output.next_token_logits[:live.numel()].argmax(-1)
            padded_expected = [value[live_indices] for value in buffers]
            del padded
        for value, saved in zip(buffers, live_before, strict=True):
            value[live_indices] = saved
        timer = runner.device_timer
        observer = ReplayIntervals()
        with timer.capture(observer) if timer is not None else nullcontext():
            result, graph_time = timed(lambda: forward(batch, *args, **kwargs))
        if result.can_run_graph:
            actual = result.logits_output.next_token_logits.argmax(-1)
            live_actual = [value[live_indices] for value in buffers]
            matches = int((actual == predictions).sum())
            print("VELA_COMPACT_GRAPH_AUDIT " + json.dumps({
                "batch": batch.batch_size, "widths": widths, "bucket": key[1], "evaluated_rows": actual.numel(),
                "reused_graph": entry is not None,
                "kv_layers": len(layers),
                "same_top1_rows": matches,
                "same_padded_top1_rows": None if entry is None else int((actual == padded_predictions).sum()),
                "native_timer_intervals": None if timer is None else observer.started,
                "eager_target_ms": milliseconds(eager_time),
                "padded_eager_target_ms": None if entry is None else milliseconds(padded_time),
                "graph_target_ms": milliseconds(graph_time),
                "protected_real_slots": slots.numel(),
                "protected_slots_equal": all(same_bytes(saved, value[protected_indices])
                                             for saved, value in zip(protected_before, buffers, strict=True)),
                "live_slots_changed": any(not same_bytes(before, after)
                                         for before, after in zip(live_before, live_actual, strict=True)),
                "live_slots_equal": all(same_bytes(a, b) for a, b in zip(live_expected, live_actual, strict=True)),
                "padded_live_slots_equal": None if entry is None else all(
                    same_bytes(a, b) for a, b in zip(padded_expected, live_actual, strict=True)
                ),
                "live_slots_close": all(torch.allclose(a, b, atol=0.015625, rtol=0.015625)
                                        for a, b in zip(live_expected, live_actual, strict=True)),
            }), flush=True)
        return result

    runner.forward = compare


NativeVerifyBudget.install = install


if __name__ == "__main__":
    benchmark_native_visual_sglang.main()
