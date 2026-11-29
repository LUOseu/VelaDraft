"""Byte-bounded host reuse of frozen native video teacher states."""

from collections import OrderedDict
from dataclasses import dataclass
from math import inf
from pathlib import Path

import os

import torch
from transformers.cache_utils import DynamicCache

from .branch_scoring import BranchTeacherState
from ..utils import read_json, sha256_file, sha256_json, write_json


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


_REFERENCE_CACHE_FORMAT = "veladraft-qwen3vl-reference-prefill-v1"


@dataclass(frozen=True)
class CachedReferencePrefill:
    tensors: dict

    def prepared(self):
        ids = self.tensors["input_ids"][0]
        visual = ~self.tensors["text_mask"]
        return {"full_ids": ids, "meta": self.tensors["meta"],
                "inputs": {"mm_token_type_ids": visual}, "cached_prefill": self}

    def restore(self, model, device, *, non_blocking=False):
        data = self.tensors

        def move(tensor):
            return tensor.to(device, non_blocking=non_blocking) if tensor is not None else None

        state = BranchTeacherState(
            tuple(map(move, data["hidden"])), move(data["positions"]), None, move(data["text_mask"]),
            model, move(data["input_ids"]), move(data["visual_ranking"]),
            {layer: tuple(map(move, pair)) for layer, pair in data["native_visual_kv"].items()},
        )
        return state, None

    def pinned(self):
        data = self.tensors
        return CachedReferencePrefill({
            **{key: data[key].pin_memory() for key in ("positions", "text_mask", "input_ids", "visual_ranking")},
            "hidden": tuple(t.pin_memory() if t is not None else None for t in data["hidden"]),
            "native_visual_kv": {layer: tuple(t.pin_memory() for t in pair) for layer, pair in data["native_visual_kv"].items()},
        })


class ReferencePrefillCache:
    """A committed, content-verified Stage 1 store shared by all P0 arms."""

    def __init__(self, directory, identity, *, create=False):
        self.directory = Path(directory)
        self.identity = identity
        self.manifest_path = self.directory / "manifest.json"
        self.create = create
        self.verified = {}
        self.bytes_written = 0
        if create:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.data = self.directory / "rows"
            self.data.mkdir()
            self.rows = {}
        else:
            self.data = self.directory / "rows"
            manifest = read_json(self.manifest_path)
            if (manifest.get("format") != _REFERENCE_CACHE_FORMAT or manifest.get("identity") != identity
                    or manifest.get("committed") is not True):
                raise ValueError("Reference prefill cache does not match the frozen target and dataset.")
            self.rows = manifest["rows"]

    def save(self, key, prepared, state, native_layers, *, hidden_layer_ids):
        if not self.create or key in self.rows:
            raise ValueError(f"Duplicate or read-only reference cache entry: {key!r}.")
        selected = {layer + 1 for layer in hidden_layer_ids}
        visual = (~state.text_mask).nonzero().flatten()
        pages = {}
        for index in native_layers:
            layer = state.past_key_values.layers[index]
            pages[index] = tuple(_host(t.index_select(2, visual).transpose(1, 2)) for t in (layer.keys, layer.values))
        data = {
            "input_ids": _host(state.input_ids), "meta": {
                "loss_mask": _host(prepared["meta"]["loss_mask"]),
                **({"video_tokens": prepared["meta"]["video_tokens"]} if "video_tokens" in prepared["meta"] else {}),
            },
            "positions": _host(state.position_ids), "text_mask": _host(state.text_mask),
            "visual_ranking": _host(state.visual_ranking), "native_visual_kv": pages,
            "hidden": tuple(_host(t) if i in selected else None for i, t in enumerate(state.hidden_states)),
        }
        path = self.data / (sha256_json(key) + ".pt")
        torch.save(data, path)
        size = path.stat().st_size
        self.rows[key] = {"sha256": sha256_file(path), "bytes": size}
        self.bytes_written += size

    def commit(self, wall_seconds):
        if not self.create or not self.rows:
            raise ValueError("Only a nonempty reference cache being built can be committed.")
        temporary = self.directory / ".manifest.pending"
        write_json(temporary, {"format": _REFERENCE_CACHE_FORMAT, "identity": self.identity, "rows": self.rows,
                               "committed": True, "wall_seconds": wall_seconds, "bytes": self.bytes_written})
        os.replace(temporary, self.manifest_path)
        self.create = False

    def get(self, key):
        record = self.rows[key]
        path = self.data / (sha256_json(key) + ".pt")
        info = path.stat()
        stamp = (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if key in self.verified and self.verified[key] != stamp:
            raise ValueError(f"Reference cache contents changed during training for {key!r}.")
        if key not in self.verified:
            if info.st_size != record["bytes"] or sha256_file(path) != record["sha256"]:
                raise ValueError(f"Reference cache checksum mismatch for {key!r}.")
            self.verified[key] = stamp
        return CachedReferencePrefill(torch.load(path, map_location="cpu", mmap=True, weights_only=True))


class ReferencePrefillTransfer:
    """Overlap the next cached reference copy with the current draft update."""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.pending = None

    def stage(self, key, entry):
        if self.stream is None:
            return
        pinned = entry.pinned()
        with torch.cuda.stream(self.stream):
            state, _ = pinned.restore(self.model, self.device, non_blocking=True)
            event = self.stream.record_event()
        self.pending = key, entry, state, event

    def take(self, key):
        if self.pending is None or self.pending[0] != key:
            return None
        _, entry, state, event = self.pending
        self.pending = None
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(event)
        for tensor in (*state.hidden_states, state.position_ids, state.text_mask, state.input_ids, state.visual_ranking,
                       *(t for pair in state.native_visual_kv.values() for t in pair)):
            if tensor is not None:
                tensor.record_stream(stream)
        return entry, state
