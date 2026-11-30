"""Record native survival features and target costs from calibration images."""

from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import benchmark_native_visual_sglang
from vlm_dflash.serving._sglang_verify_budget import NativeVerifyBudget, PackedRows, VerificationWidths, compact_forward_batch
from vlm_dflash.serving.sglang_worker import _VelaWorker


_init = NativeVerifyBudget.__init__
_install = NativeVerifyBudget.install
_accept = _VelaWorker._accept_block
_sampled = Counter()
_context_bucket = int(os.environ.get("VELA_PROFILE_CONTEXT_BUCKET_TOKENS", "512"))
if _context_bucket < 1:
    raise ValueError("The profiler context bucket must be positive.")


def init(self, policy, *args, **kwargs):
    _init(self, policy, *args, **kwargs)
    self.capture_features = True


def install(self, worker, runner):
    if (not isinstance(self.policy, VerificationWidths)
            or self.policy.widths((0, self.policy.visual_threshold), worker.block_size) != (worker.block_size,) * 2):
        raise ValueError("Native survival calibration requires a full-width rollout.")
    direct = runner.forward
    _install(self, worker, runner)
    ordinary = runner.forward

    def profile(batch, *args, **kwargs):
        schedule = worker._vela_batch
        if schedule is None or not batch.forward_mode.is_target_verify():
            return ordinary(batch, *args, **kwargs)
        lengths = [worker._vela_text.requests[req].prefix_len for req in schedule.reqs]
        bound = (max(lengths) + _context_bucket - 1) // _context_bucket * _context_bucket
        size = len(lengths)
        key = (size, bound)
        if (_sampled[key] < 3 and worker._can_skip_verify_logits(schedule, schedule.sampling_info)
                and not any(adapter is not None for adapter in (batch.lora_ids or ()))):
            _sampled[key] += 1
            block = worker.block_size
            for width in sorted({block, *range(2, block + 1, 2)}):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                if width == block:
                    current = replace(batch, forward_metadata_ready=False)
                else:
                    layout = PackedRows.make((width,) * size, block, batch.input_ids.device)
                    current = compact_forward_batch(batch, runner, layout)
                result = direct(current, *args, **kwargs)
                if width != block:
                    layout.restore(result.logits_output.hidden_states)
                end.record()
                end.synchronize()
                if result.logits_output.next_token_logits.size(0) != size * width:
                    raise RuntimeError("Native profiling forward did not use its declared width.")
                print("VELA_NATIVE_PROFILE " + json.dumps({
                    "batch": size, "context_bound": bound, "drafted_slots": size * (width - 1),
                    "target_rows": size * width, "milliseconds": start.elapsed_time(end),
                    "context_bucket_tokens": _context_bucket, "max_prefix_tokens": max(lengths),
                }), flush=True)
        # The official rollout still verifies the full block and supplies the
        # committed query after any diagnostic forwards populated the scratch.
        return ordinary(replace(batch, forward_metadata_ready=False), *args, **kwargs)

    runner.forward = profile


def accept(worker, *args, **kwargs):
    result = _accept(worker, *args, **kwargs)
    budget = worker._vela_verify_budget
    features = budget.features(worker._vela_router)
    accepted = result[0].tolist()
    if features is None or len(features) != len(accepted):
        raise RuntimeError("Missing aligned live native calibration features.")
    for (mass, margin), prefix in zip(features, accepted):
        print("VELA_NATIVE_OBSERVATION " + json.dumps({
            "prior_visual_mass": mass, "first_slot_margin": margin, "offered_width": worker.block_size - 1,
            "accepted_prefix": prefix,
        }, allow_nan=False), flush=True)
    return result


NativeVerifyBudget.__init__ = init
NativeVerifyBudget.install = install
_VelaWorker._accept_block = accept


if __name__ == "__main__":
    benchmark_native_visual_sglang.main()
