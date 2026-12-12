"""Certify Qwen3-VL media before native tokenizer-to-scheduler transport."""

import asyncio
from contextvars import ContextVar, copy_context
from hashlib import sha256
import struct

import numpy as np
import torch


MM_IDENTITY_KEY = "_vela_verified_mm_sha256_v1"
_COUNT = struct.Struct(">I")
_DOMAIN = b"VelaServe Qwen3-VL MM identity v1\0"
_GEOMETRY = ("image_grid_thw", "video_grid_thw", "second_per_grid_ts", "video_timestamps")
_prepared = ContextVar("vela_pretransport_mm", default=None)


def _host(value):
    """Capture tensors on the producer stream before replacing them with IPC views."""
    if isinstance(value, torch.Tensor) and value.layout == torch.strided and not value.is_quantized:
        return value.detach().cpu()
    if isinstance(value, np.ndarray) and not value.dtype.hasobject and value.dtype.fields is None:
        return value
    if value is None or type(value) in (bool, bytes, str, int, float):
        return value
    if isinstance(value, (tuple, list)):
        return tuple(_host(part) for part in value)
    raise TypeError("Unsupported multimodal processor value.")


def _leaf(value):
    if isinstance(value, torch.Tensor) and value.device.type == "cpu":
        data = value.contiguous().reshape(-1).view(torch.uint8)
        return "torch", str(value.dtype), tuple(value.shape), sha256(memoryview(data.numpy())).digest()
    if isinstance(value, np.ndarray) and not value.dtype.hasobject and value.dtype.fields is None:
        data = np.ascontiguousarray(value).view(np.uint8).reshape(-1)
        return "numpy", value.dtype.str, value.shape, sha256(memoryview(data)).digest()
    if isinstance(value, tuple):
        return tuple(_leaf(part) for part in value)
    if value is None or type(value) in (bool, bytes, str, int, float):
        return type(value).__name__, value
    raise TypeError("Unverifiable multimodal processor value.")


def _capture(item):
    feature = item.feature
    embedding = item.precomputed_embeddings
    if (feature is None) == (embedding is None) or not item.offsets:
        raise ValueError("A multimodal item needs one concrete tensor representation and prompt offsets.")
    if not item.is_image() and not item.is_video():
        raise ValueError("Borrowed Qwen3-VL accepts image and video inputs.")
    offsets = tuple(tuple(span) for span in item.offsets)
    geometry = tuple(
        (key, _host(item.model_specific_data[key])) for key in _GEOMETRY if key in item.model_specific_data
    )
    return (str(item.modality), str(item.format), offsets, geometry, _host(feature), _host(embedding))


def _native_cpu_candidate(item):
    if any(getattr(item, field, None) is not None for field in ("hash", "identity", "pad_value", "pad_values")):
        return None
    if not callable(getattr(item, "set_hash", None)):
        return None
    if item.feature is not None and item.precomputed_embeddings is not None:
        return None
    field = "feature" if item.feature is not None else "precomputed_embeddings"
    value = getattr(item, field)
    if type(value) is torch.Tensor and value.device.type == "cpu":
        return field, value
    if type(value) is np.ndarray and not value.dtype.hasobject and value.dtype.fields is None:
        return field, value
    return None


def _native_cpu_hash_enabled():
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_mm

    # CUDA VMM can move CPU tensors onto the GPU after this hook.
    return (get_mm().mm_feature_transport in ("cpu", "cuda_ipc")
            and not envs.SGLANG_MM_SKIP_COMPUTE_HASH.get()
            and envs.SGLANG_MM_BUFFER_SIZE_MB.get() == 0)


def capture_before_mm_transport(original, processor, mm_items):
    """Observe final processor data before native CUDA IPC substitutes a proxy."""
    pending = _prepared.get()
    for item in mm_items:
        # PROCESSOR_OUTPUT and PRECOMPUTED_EMBEDDING can carry caller metadata.
        # Strip reserved markers even if this path falls outside tokenizer scope.
        item.model_specific_data.pop(MM_IDENTITY_KEY, None)
        if pending is not None:
            try:
                snapshot = _capture(item)
            except (TypeError, ValueError, RuntimeError, AttributeError):
                snapshot = None
            pending[id(item)] = (item, snapshot, _native_cpu_candidate(item) if snapshot is not None else None)
    return original(processor, mm_items)


async def preserve_mm_executor_context(original, executor, function, *args, **kwargs):
    if _prepared.get() is None:
        return await original(executor, function, *args, **kwargs)

    context = copy_context()

    def run(*work_args, **work_kwargs):
        return context.run(function, *work_args, **work_kwargs)

    return await original(executor, run, *args, **kwargs)


def _digest(parts, positions, delta):
    leaves = _leaf((parts, positions, delta))
    digest = sha256(_DOMAIN)
    digest.update(repr(leaves).encode("utf-8"))

    native_hashes = []
    for part, (_, _, _, _, feature, embedding) in zip(parts, leaves[0]):
        value = feature if part[4] is not None else embedding
        native_hashes.append(int.from_bytes(value[3][:8], byteorder="big")
                             if value and value[0] in ("torch", "numpy") else None)
    return _COUNT.pack(len(parts)) + digest.digest(), native_hashes


async def _await_hash(tokenizer, parts, positions, delta):
    # Do not enqueue arbitrarily many multi-megabyte hash jobs. A cancelled
    # caller retains its slot and tensor lifetimes until the reader stops.
    slots = getattr(tokenizer, "_vela_mm_identity_slots", None)
    if slots is None:
        slots = tokenizer._vela_mm_identity_slots = asyncio.Semaphore(2)
    async with slots:
        task = asyncio.create_task(asyncio.to_thread(_digest, parts, positions, delta))
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
            except Exception:
                break
        if cancelled:
            if not task.cancelled():
                task.exception()
            raise asyncio.CancelledError
        return task.result()


async def certify_tokenizer_media(original, tokenizer, obj):
    """Stamp only decoded, locally observed media before the scheduler send."""
    pending = {}
    scope = _prepared.set(pending)
    try:
        tokenized = await original(tokenizer, obj)
    finally:
        _prepared.reset(scope)
    media = getattr(tokenized, "mm_inputs", None)
    if media is None or not media.mm_items:
        return tokenized

    parts, native_candidates = [], []
    for item in media.mm_items:
        item.model_specific_data.pop(MM_IDENTITY_KEY, None)
        source = pending.get(id(item))
        part, candidate = source[1:] if source is not None and source[0] is item else (None, None)
        parts.append(part)
        native_candidates.append(candidate)
    if any(part is None for part in parts):
        return tokenized

    try:
        last = max(end for part in parts for _, end in part[2])
        positions = media.mrope_positions
        if (not isinstance(positions, torch.Tensor) or positions.ndim != 2
                or last < 0 or last >= positions.size(1)):
            return tokenized
        # Trailing questions differ between requests. Hash the common prompt
        # positions through the last media token and its consistent rope delta.
        digest, native_hashes = await _await_hash(
            tokenizer, tuple(parts), _host(positions[:, :last + 1]), _host(media.mrope_position_delta),
        )
    except (TypeError, ValueError, RuntimeError, AttributeError):
        return tokenized

    native_enabled = any(candidate is not None for candidate in native_candidates) and _native_cpu_hash_enabled()
    for item, candidate, native_hash in zip(media.mm_items, native_candidates, native_hashes):
        item.model_specific_data[MM_IDENTITY_KEY] = digest
        # SGLang hashes the same CPU bytes before deriving its pad sentinels.
        # This step precedes SHM wrapping; native CUDA IPC and lists keep their own hash path.
        if not native_enabled or candidate is None or native_hash is None:
            continue
        current = _native_cpu_candidate(item)
        if current is not None and current[0] == candidate[0] and current[1] is candidate[1]:
            item.set_hash(native_hash)
    return tokenized


def verified_mm_identity(media):
    """Read only the bounded tokenizer certificate, never payloads or caller hashes."""
    if media is None:
        return b""
    items = media.mm_items
    if not items:
        return None
    expected = _COUNT.pack(len(items))
    first = items[0].model_specific_data.get(MM_IDENTITY_KEY)
    if (type(first) is not bytes or len(first) != _COUNT.size + 32
            or not first.startswith(expected)):
        return None
    for item in items[1:]:
        marker = item.model_specific_data.get(MM_IDENTITY_KEY)
        if type(marker) is not bytes or marker != first:
            return None
    return first
