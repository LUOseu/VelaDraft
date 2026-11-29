"""Measure complete packed decode-replay forwards on live calibration clips."""

from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_calibrated_budget_4090 import calibrate
from research.vela_v2_sglang_video_budget_4090 import video_qa
from vlm_dflash.serving._sglang_compact_verify_graph import CompactGraphConfig, CompactTargetGraphs, eager_compact_triton
from vlm_dflash.serving._sglang_verify_budget import (
    NativeVerifyBudget, PackedRows, VerificationWidths, compact_forward_batch, replay_context_bucket,
)

BUCKET_TOKENS = 4096
TOTALS = {1: (0, 1, 3, 5, 7), 2: (0, 2, 6, 8, 10, 14)}
PROFILE_GRAPHS = os.environ.get("VELA_PROFILE_REPLAY_GRAPHS") == "1"
GRAPH_CONFIG = CompactGraphConfig((2,))


def width_patterns(batch, block):
    return [widths for widths in product(range(1, block + 1), repeat=batch)
            if sum(widths) - batch in TOTALS[batch]]


def install(budget, worker, runner):
    block = worker.block_size
    if (not isinstance(budget.policy, VerificationWidths) or budget.policy.widths((0, 4096), block) != (8, 8)
            or block != 8 or not budget.decode_replay):
        raise ValueError("Replay cost calibration requires a deterministic full-width DFlash rollout of width eight.")
    direct = runner.forward
    calibrate._install(budget, worker, runner)
    ordinary = runner.forward
    counts = Counter()
    graph_by_bucket = defaultdict(lambda: CompactTargetGraphs(GRAPH_CONFIG))

    def profile(batch, *args, **kwargs):
        schedule = worker._vela_batch
        if schedule is None or not batch.forward_mode.is_target_verify():
            return ordinary(batch, *args, **kwargs)
        lengths = tuple(worker._vela_text.requests[req].prefix_len for req in schedule.reqs)
        size = len(lengths)
        bucket = replay_context_bucket(lengths, BUCKET_TOKENS)
        if (size in TOTALS and counts[bucket] < 4 and not schedule.return_hidden_states
                and not any(adapter is not None for adapter in (batch.lora_ids or ()))
                and worker._can_skip_verify_logits(schedule, schedule.sampling_info)):
            counts[bucket] += 1
            shapes = width_patterns(size, block)
            if counts[bucket] % 2 == 0:
                shapes.reverse()
            replay = worker._vela_decode_replay

            def measure(widths, *, mode, graphs=None):
                before = replay.stats()["rows"]
                if PROFILE_GRAPHS:
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                else:
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                if min(widths) == block:
                    output = direct(replace(batch), *args, **kwargs)
                else:
                    layout = PackedRows.make(widths, block, batch.input_ids.device)
                    compact = compact_forward_batch(batch, runner, layout)
                    if graphs is None:
                        output = eager_compact_triton(direct, runner.attn_backend, compact, layout, *args, **kwargs)
                    else:
                        output = graphs.run(runner, direct, compact, layout, lengths, worker._vela_router, *args,
                                            decode_replay=replay, **kwargs)
                    layout.restore(output.logits_output.hidden_states)
                if PROFILE_GRAPHS:
                    torch.cuda.synchronize()
                    elapsed = 1000 * (time.perf_counter() - started)
                else:
                    end.record()
                    end.synchronize()
                    elapsed = start.elapsed_time(end)
                rows = sum(widths)
                replay_rows = replay.stats()["rows"] - before
                if (bool(output.can_run_graph) != (graphs is not None)
                        or output.logits_output.next_token_logits.size(0) != rows or replay_rows != rows):
                    raise RuntimeError("Measured target forward did not replay its declared physical rows.")
                print("VELA_REPLAY_PROFILE " + json.dumps({
                    "prefix_lengths": lengths, "context_bucket": bucket, "sample": counts[bucket], "widths": widths,
                    "target_rows": rows, "replayed_rows": replay_rows, "milliseconds": elapsed,
                    **({"mode": mode, "physical_rows": rows} if PROFILE_GRAPHS else {}),
                }, allow_nan=False), flush=True)

            for widths in shapes:
                key = GRAPH_CONFIG.key(widths, block, runner.token_to_kv_pool.page_size, exact_rows=True)
                graphs = graph_by_bucket[bucket] if PROFILE_GRAPHS and key is not None else None
                mode = "graph" if graphs is not None and key in graphs.entries else "capture"
                if graphs is not None and counts[bucket] % 2 == 0:
                    measure(widths, mode=mode, graphs=graphs)
                measure(widths, mode="eager")
                if graphs is not None and counts[bucket] % 2:
                    measure(widths, mode=mode, graphs=graphs)
            if counts[bucket] == 4 and bucket in graph_by_bucket:
                graph_by_bucket.pop(bucket).clear()
        # The real continuation rewrites native candidate slots before commit.
        return ordinary(batch, *args, **kwargs)

    runner.forward = profile


NativeVerifyBudget.install = install


def main():
    from sglang.srt.multimodal.processors import qwen_vl

    # The two pinned calibration MP4s have shorter durations than the holdout.
    # Keep their original pixels and timestamps, controlling only the number
    # sampled by the native Qwen processor through its nframes parameter.
    preprocess = qwen_vl.preprocess_video
    frame_counts = {1311: 128, 672: 256}

    async def select_frames(video, *, video_config):
        count = frame_counts.get(len(video))
        if count is None:
            raise ValueError("Unknown native decoder frame count in the replay calibration panel.")
        config = {key: value for key, value in video_config.items() if key not in {"fps", "min_frames", "max_frames"}}
        return await preprocess(video, video_config={**config, "nframes": count})

    with patch.object(qwen_vl, "preprocess_video", select_frames):
        video_qa.main()


if __name__ == "__main__":
    main()
