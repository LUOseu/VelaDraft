"""Compare target outputs on the same rows using dense and compact FlashInfer verification."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import benchmark_native_visual_sglang
from vlm_dflash.serving._sglang_verify_budget import NativeVerifyBudget


_install = NativeVerifyBudget.install


def install(budget, worker, runner):
    direct = runner.forward
    _install(budget, worker, runner)
    compact_forward = runner.forward

    def compare(batch, *args, **kwargs):
        schedule = worker._vela_batch
        if (schedule is None or not batch.forward_mode.is_target_verify()
                or any(adapter is not None for adapter in (batch.lora_ids or ()))
                or not worker._can_skip_verify_logits(schedule, schedule.sampling_info)):
            return compact_forward(batch, *args, **kwargs)
        block = worker.block_size
        widths = budget.policy.widths(
            [len(worker._vela_text.requests[req].visual_positions) for req in schedule.reqs], block,
        )
        if min(widths) == block:
            return compact_forward(batch, *args, **kwargs)
        start, split, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        start.record()
        dense = direct(replace(batch, forward_metadata_ready=False), *args, **kwargs)
        split.record()
        dense_top1 = dense.logits_output.next_token_logits.argmax(-1)
        del dense
        # Start the compact interval after materializing the dense comparison IDs.
        compact_start = torch.cuda.Event(enable_timing=True)
        compact_start.record()
        result = compact_forward(batch, *args, **kwargs)
        end.record()
        expected = dense_top1.index_select(0, budget.layout.rows)
        actual = result.logits_output.next_token_logits.argmax(-1)
        print("VELA_COMPACT_VERIFY_AUDIT " + json.dumps({
            "batch": batch.batch_size, "widths": widths, "dense_rows": dense_top1.numel(),
            "compact_rows": actual.numel(), "matching_top1_rows": int((actual == expected).sum()),
            "dense_ms": start.elapsed_time(split), "compact_ms": compact_start.elapsed_time(end),
        }), flush=True)
        return result

    runner.forward = compare


NativeVerifyBudget.install = install


if __name__ == "__main__":
    benchmark_native_visual_sglang.main()
