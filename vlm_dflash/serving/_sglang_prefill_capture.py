"""Compact Qwen3-VL prefill auxiliary snapshots before they are retained."""

from bisect import bisect_left
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import os

import torch


_active_prefill_capture = ContextVar("vela_text_only_prefill_capture", default=None)
TEXT_ONLY_PREFILL_ENV = "VELA_SGLANG_TEXT_ONLY_PREFILL"


def text_only_prefill_enabled(environment=os.environ):
    value = environment.get(TEXT_ONLY_PREFILL_ENV, "1")
    if value not in ("0", "1"):
        raise ValueError(f"{TEXT_ONLY_PREFILL_ENV} expects 0 or 1.")
    return value == "1"


def text_positions(start, end, visual_positions):
    first = bisect_left(visual_positions, start)
    last = bisect_left(visual_positions, end, lo=first)
    if first == last:
        return torch.arange(start, end, dtype=torch.long)
    visual = torch.tensor(visual_positions[first:last], dtype=torch.long)
    mask = torch.ones(end - start, dtype=torch.bool)
    mask[visual - start] = False
    return mask.nonzero().flatten() + start


@dataclass
class PrefillCapture:
    positions: tuple[torch.Tensor, ...]
    indices: torch.Tensor
    native_rows: int
    device_indices: dict = field(default_factory=dict, repr=False)

    @property
    def text_rows(self):
        return self.indices.numel()

    def select(self, hidden):
        if hidden.size(0) < self.native_rows:
            raise ValueError("Auxiliary hidden rows do not cover the scheduled VelaServe prefill.")
        device = hidden.device
        if device not in self.device_indices:
            self.device_indices[device] = self.indices.to(device, non_blocking=True)
        return hidden.index_select(0, self.device_indices[device])


def build_prefill_capture(starts, lengths, visual_positions):
    positions, indices = [], []
    offset = 0
    for start, length, visual in zip(starts, lengths, visual_positions, strict=True):
        rows = text_positions(start, start + length, visual)
        positions.append(rows)
        indices.append(rows + (offset - start))
        offset += length
    return PrefillCapture(tuple(positions), torch.cat(indices) if indices else torch.empty(0, dtype=torch.long), offset)


def active_prefill_capture():
    return _active_prefill_capture.get()


@contextmanager
def activate_prefill_capture(plan):
    token = _active_prefill_capture.set(plan)
    try:
        yield
    finally:
        _active_prefill_capture.reset(token)


def install_text_only_capture(capture_list_type, logits_processor):
    """Patch the pinned native capture and prune hooks with execution-local state."""
    if not getattr(capture_list_type.capture, "_vela_text_only", False):
        capture = capture_list_type.capture

        def capture_text(self, hidden, *, owned=False):
            plan = active_prefill_capture()
            if plan is None:
                capture(self, hidden, owned=owned)
            else:
                capture(self, plan.select(hidden), owned=True)

        capture_text._vela_text_only = True
        capture_list_type.capture = capture_text

    prune = logits_processor._get_pruned_states

    def prune_for_logits(hidden, before_norm, auxiliary, metadata):
        # Ordinary token selection indexes full sequence rows. Compact aux rows
        # are private to DFlash's FULL preparation and are packed by the pinned
        # logits processor after this call.
        if active_prefill_capture() is not None:
            auxiliary = None
        return prune(hidden, before_norm, auxiliary, metadata)

    logits_processor._get_pruned_states = prune_for_logits
