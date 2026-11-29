"""Byte-bounded host reuse of frozen native video teacher states."""

from collections import OrderedDict
from dataclasses import dataclass
from math import inf

import torch
from transformers.cache_utils import DynamicCache

from .branch_scoring import BranchTeacherState


def video_file_stamp(row):
    stamp = []
    for key in ("frames", "media_metadata", "capture_summary"):
        stat = row[key].stat()
        stamp.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(stamp)


def _host(tensor):
    return tensor.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)


@dataclass(frozen=True)
class CachedTeacherPrefill:
    stamp: tuple
    full_ids: torch.Tensor
    meta: dict
    hidden: tuple[torch.Tensor | None, ...]
    positions: torch.Tensor
    text_mask: torch.Tensor
    kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    priorities: torch.Tensor | None
    size_bytes: int

    def restore(self, model, device):
        kv = DynamicCache(ddp_cache_data=((key.to(device), value.to(device)) for key, value in self.kv))
        state = BranchTeacherState(
            tuple(tensor.to(device) if tensor is not None else None for tensor in self.hidden),
            self.positions.to(device), kv, self.text_mask.to(device), model, self.full_ids.to(device).unsqueeze(0),
        )
        priorities = self.priorities.to(device) if self.priorities is not None else None
        return state, priorities


class VideoTeacherPrefillCache:
    """Keep at most the requested bytes of CPU tensors in least-recently-used order."""

    def __init__(self, budget_bytes):
        self.budget_bytes = budget_bytes
        self.used_bytes = 0
        self.peak_bytes = 0
        self.evictions = 0
        self.entries = OrderedDict()

    def get(self, row):
        name = row["id"]
        entry = self.entries.get(name)
        if entry is not None:
            if entry.stamp != video_file_stamp(row):
                raise ValueError(f"Cached native video files changed for {name!r}.")
            self.entries.move_to_end(name)
        return entry

    def save(self, row, prepared, state, priorities, *, future_uses=None):
        stamp = prepared["cache_source_stamp"]
        name = row["id"]
        if stamp != video_file_stamp(row):
            raise ValueError(f"Native video files changed during prefill for {name!r}.")
        if future_uses is not None and name not in future_uses:
            return "no_reuse"
        kv = tuple((layer.keys, layer.values) for layer in state.past_key_values.layers)
        ids = prepared["full_ids"]
        mask = prepared["meta"]["loss_mask"]
        tensors = (*state.hidden_states, state.position_ids, state.text_mask, ids, mask, priorities,
                   *(tensor for pair in kv for tensor in pair))
        size = sum(t.numel() * t.element_size() for t in tensors if t is not None)
        if size > self.budget_bytes:
            return "oversize"
        existing = self.entries[name].size_bytes if name in self.entries else 0
        required = self.used_bytes - existing + size - self.budget_bytes
        victims = []
        if required > 0:
            candidates = [key for key in self.entries if key != name]
            if future_uses is not None:
                candidates = sorted(candidates, key=lambda key: future_uses.get(key, inf), reverse=True)
                candidates = [key for key in candidates if future_uses.get(key, inf) > future_uses[name]]
            for key in candidates:
                victims.append(key)
                required -= self.entries[key].size_bytes
                if required <= 0:
                    break
            if required > 0:
                return "protected"
        old = self.entries.pop(name, None)
        if old is not None:
            self.used_bytes -= old.size_bytes
            del old
        for key in victims:
            victim = self.entries.pop(key)
            self.used_bytes -= victim.size_bytes
            self.evictions += 1
            del victim
        entry = CachedTeacherPrefill(
            stamp, _host(ids), {**prepared["meta"], "loss_mask": _host(mask)},
            tuple(_host(t) if t is not None else None for t in state.hidden_states),
            _host(state.position_ids), _host(state.text_mask), tuple((_host(k), _host(v)) for k, v in kv),
            _host(priorities) if priorities is not None else None, size,
        )
        self.entries[name] = entry
        self.used_bytes += size
        self.peak_bytes = max(self.peak_bytes, self.used_bytes)
        return "stored"
