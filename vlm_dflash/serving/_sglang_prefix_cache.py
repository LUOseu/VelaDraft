"""A bounded side cache of draft text and visual envelope metadata for native RadixAttention."""

from array import array
from collections import OrderedDict
from dataclasses import dataclass, fields
from hashlib import sha256
from weakref import ref

import torch


PREFIX_ENTRIES_ENV = "VELA_SGLANG_PREFIX_CACHE_ENTRIES"
PREFIX_BYTES_ENV = "VELA_SGLANG_PREFIX_CACHE_BYTES"
_DEFAULT_BYTES = 256 * 1024 * 1024


def _hash_value(value):
    if isinstance(value, torch.Tensor) and value.layout == torch.strided:
        contiguous = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
        return (str(value.dtype), tuple(value.shape), sha256(memoryview(contiguous.numpy())).digest())
    if isinstance(value, (str, bytes, int, float, bool)) or value is None:
        return value
    if isinstance(value, (tuple, list)):
        return tuple(_hash_value(item) for item in value)
    raise TypeError("Unsupported multimodal identity field.")


def _media_key(media):
    if media is None:
        return ()
    identity = []
    for item in media.mm_items:
        digest = getattr(item, "identity", None)
        if not isinstance(digest, bytes) or len(digest) != 32:
            payload = getattr(item, "feature", None)
            if payload is None:
                payload = getattr(item, "precomputed_embeddings", None)
            if not isinstance(payload, (torch.Tensor, bytes)):
                return None
            digest = _hash_value(payload)
        elif not item.offsets:
            return None
        metadata = getattr(item, "model_specific_data", {})
        geometry = tuple(
            (name, _hash_value(metadata[name]))
            for name in ("image_grid_thw", "video_grid_thw", "second_per_grid_ts", "video_timestamps")
            if name in metadata
        )
        identity.append((str(getattr(item, "modality", "")), digest,
                         tuple(tuple(span) for span in (item.offsets or ())), geometry))
    return tuple(identity), _hash_value(getattr(media, "mrope_position_delta", None))


def _prefix_bytes(request, length):
    tokens = request.origin_input_ids
    if len(tokens) < length:
        tokens = tokens + request.output_ids
    if len(tokens) < length:
        return None
    prefix = tokens[:length]
    return prefix.tobytes() if isinstance(prefix, array) and prefix.typecode == "q" else array("q", prefix).tobytes()


def _common_pages(left, right, page_size):
    page_bytes = 8 * page_size
    lower, upper = 0, min(len(left), len(right)) // page_bytes + 1
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if left.startswith(right[:middle * page_bytes]):
            lower = middle
        else:
            upper = middle
    return lower * page_size


@dataclass(frozen=True)
class _PrefixSnapshot:
    length: int
    token_prefix: bytes
    chunks: tuple
    lease_owners: tuple
    visual_positions: tuple[int, ...]
    rope_delta: int
    selection: object | None
    frozen_pages: torch.Tensor | None
    text_tokens: int
    bytes: int

    def shares_visual_prefix(self, request):
        if not self.visual_positions:
            return False
        requested = _prefix_bytes(request, self.visual_positions[-1] + 1)
        return requested is not None and self.token_prefix.startswith(requested)


class _VelaPrefixCache:
    """Own immutable text-chunk leases and route metadata, while RadixAttention owns target KV."""

    def __init__(self, entries, max_bytes, max_text_tokens=None, *, static_route=False):
        if entries < 1 or max_bytes < 1:
            raise ValueError("VelaServe prefix limits must be positive.")
        self.entries, self.max_bytes, self.max_text_tokens = entries, max_bytes, max_text_tokens
        self.static_route = static_route
        self.snapshots = OrderedDict()
        self.bytes = self.text_tokens = self.hits = self.misses = self.evictions = 0

    @classmethod
    def from_environment(cls, environment, pool, *, static_route=False):
        entries = int(environment.get(PREFIX_ENTRIES_ENV, 0))
        if entries < 0:
            raise ValueError(f"{PREFIX_ENTRIES_ENV} must be nonnegative.")
        if not entries:
            return None
        return cls(entries, int(environment.get(PREFIX_BYTES_ENV, _DEFAULT_BYTES)),
                   None if pool is None else pool.capacity // 2, static_route=static_route)

    def prepare_request(self, request):
        """Bind the native radix namespace to the visual payload, once before admission."""
        # Native can opt a request out after its first probe. In particular
        # embedding overrides may share token IDs while producing different K/V.
        if getattr(request, "skip_radix_cache_insert", False):
            return False
        if hasattr(request, "_vela_prefix_identity_valid"):
            return request._vela_prefix_identity_valid
        try:
            media = _media_key(request.multimodal_inputs)
        except (TypeError, ValueError, RuntimeError):
            media = None
        if media is None:
            request.skip_radix_cache_insert = True
            request._vela_prefix_identity_valid = False
            return False
        if media:
            salt = (getattr(request, "cache_salt", None), media)
            request.cache_salt = "velaserve:" + sha256(repr(salt).encode()).hexdigest()
        request._vela_prefix_identity_valid = True
        return True

    def _key(self, request, length):
        if not self.prepare_request(request) or length <= 0:
            return None
        tokens = _prefix_bytes(request, length)
        if tokens is None:
            return None
        return (getattr(request, "extra_key", None), getattr(request, "cache_salt", None), tokens)

    def _remove(self, key):
        snapshot = self.snapshots.pop(key)
        self.bytes -= snapshot.bytes
        self.text_tokens -= snapshot.text_tokens

    def clear(self):
        self.snapshots.clear()
        self.bytes = self.text_tokens = 0

    def remember(self, request, entry):
        if entry.ar_hidden:
            return
        key = self._key(request, entry.prefix_len)
        if key is None:
            return
        visual_positions = entry.visual_positions
        if visual_positions and visual_positions[-1] >= entry.prefix_len:
            return
        selection = None if entry.page_route is None else entry.page_route.selection
        frozen_pages = entry.page_route.selected if self.static_route and selection is not None else None
        chunks = tuple(entry.chunks)
        lease_owners = tuple(entry.lease_owners)
        # Every tensor lease owns a token range; count ranges instead of the
        # shared backing pool, but include retained parents of partial views.
        chunk_bytes = sum(chunk.numel() * chunk.element_size() for chunk in chunks + lease_owners)
        chunk_tokens = sum(chunk.size(2) for chunk in chunks + lease_owners)
        summary_bytes = 0 if selection is None else sum(
            tensor.numel() * tensor.element_size()
            for tensor in (getattr(selection, field.name) for field in fields(selection))
        )
        if frozen_pages is not None:
            summary_bytes += frozen_pages.numel() * frozen_pages.element_size()
        footprint = chunk_bytes + summary_bytes + len(key[-1]) + 40 * len(visual_positions)
        if (footprint > self.max_bytes
                or (self.max_text_tokens is not None and chunk_tokens > self.max_text_tokens)):
            return
        if key in self.snapshots:
            self._remove(key)
        self.snapshots[key] = _PrefixSnapshot(
            entry.prefix_len, key[-1], chunks, lease_owners, visual_positions, entry.rope_delta,
            selection, frozen_pages, chunk_tokens, footprint,
        )
        self.bytes += footprint
        self.text_tokens += chunk_tokens
        while (len(self.snapshots) > self.entries or self.bytes > self.max_bytes
               or (self.max_text_tokens is not None and self.text_tokens > self.max_text_tokens)):
            self._remove(next(iter(self.snapshots)))
            self.evictions += 1

    def match(self, request, length, *, page_size):
        key = self._key(request, length)
        if key is None:
            return 0, None
        snapshot = self.snapshots.get(key)
        if snapshot is not None:
            self.snapshots.move_to_end(key)
            return length, snapshot
        best_length, best_key = 0, None
        namespace, salt, tokens = key
        # The native hit may stop in the middle of a previous prompt or may
        # contain later tokens than the last completed side snapshot.
        for existing in reversed(self.snapshots):
            if existing[:2] != (namespace, salt):
                continue
            previous = existing[2]
            if previous.startswith(tokens) or tokens.startswith(previous):
                candidate = min(length, len(previous) // 8)
                candidate -= candidate % page_size
            else:
                # A sibling question can differ after the same complete video.
                # Reuse the exact common pages while keeping the visual summary valid.
                if not self.snapshots[existing].shares_visual_prefix(request):
                    continue
                candidate = _common_pages(previous, tokens, page_size)
            if candidate > best_length:
                best_length, best_key = candidate, existing
                if candidate == length:
                    break
        if best_key is None:
            return 0, None
        snapshot = self.snapshots[best_key]
        self.snapshots.move_to_end(best_key)
        return best_length, snapshot

    def stats(self):
        return {
            "prefix_cache_entries": len(self.snapshots),
            "prefix_cache_bytes": self.bytes,
            "prefix_cache_hits": self.hits,
            "prefix_cache_misses": self.misses,
            "prefix_cache_evictions": self.evictions,
        }


def prepare_prefix_match(cache, original, request, tree, args, kwargs, rematch):
    prepared = cache.prepare_request(request)
    result = original(request, tree, *args, **kwargs)
    request._vela_prefix_restore = None
    request._vela_adopted_prefix = None
    if request.prefix_len:
        matched, snapshot = cache.match(request, request.prefix_len, page_size=tree.page_size) if prepared else (0, None)
        if matched != request.prefix_len:
            rematch(request, tree, request.full_untruncated_fill_ids, max_prefix_len=matched)
            request.kv.cache_protected_len = request.prefix_len
        if snapshot is not None and request.prefix_len == matched:
            request._vela_prefix_restore = (matched, ref(snapshot))
        else:
            cache.misses += 1
    return result


def retain_admitted_prefix(original, adder, request, *args, **kwargs):
    """Convert the transient probe into an owned ticket only for admitted rows."""
    ticket = getattr(request, "_vela_prefix_restore", None)
    if ticket is None:
        return original(adder, request, *args, **kwargs)
    length, weak_snapshot = ticket
    snapshot = weak_snapshot()
    previous = len(adder.can_run_list)
    # Prefix matching and admission are consecutive scheduler-thread calls.
    # Neither advances a model forward or inserts into the side cache.
    result = original(adder, request, *args, **kwargs)
    request._vela_prefix_restore = None
    if snapshot is not None and length == request.prefix_len and any(
        admitted is request for admitted in adder.can_run_list[previous:]
    ):
        request._vela_adopted_prefix = (length, snapshot)
    return result
