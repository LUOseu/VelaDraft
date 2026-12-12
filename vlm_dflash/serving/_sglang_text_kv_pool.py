"""Bounded resident storage for accepted SGLang draft text K/V."""

from collections import deque
from contextlib import contextmanager, nullcontext
from copy import copy
from weakref import finalize

import torch


TEXT_KV_POOL_ENV = "VELA_SGLANG_TEXT_KV_POOL_TOKENS"


def parse_text_kv_pool_tokens(value):
    if value is None:
        return None
    try:
        capacity = int(value)
        if capacity < 1:
            raise ValueError
    except ValueError as error:
        raise ValueError(f"{TEXT_KV_POOL_ENV} requires a positive token capacity.") from error
    return capacity


class TextKVPool:
    """Reuse resident ranges in release order and keep excess rows on the host.

    A returned tensor view owns its range until the request drops it. The
    non-overlapping SGLang worker reads and writes the ranges on one stream.
    """

    def __init__(self, capacity, *, layers, heads, head_dim):
        if min(capacity, layers, heads, head_dim) < 1:
            raise ValueError("Draft text K/V pool dimensions must be positive.")
        self.capacity = capacity
        self.layers = layers
        self.heads = heads
        self.head_dim = head_dim
        self.storage = None
        self.available_tokens = capacity
        self.spill_tokens = 0
        self.spilled_tokens_total = self.recovered_tokens_total = 0
        self._free = deque([(0, capacity)])
        self._leases = {}

    def shape(self, tokens):
        return self.layers, 2, tokens, self.heads, self.head_dim

    def initialize(self, *, device, dtype):
        device = torch.device(device)
        if self.storage is None:
            self.storage = torch.empty(self.shape(self.capacity), device=device, dtype=dtype)
        elif (self.storage.dtype != dtype or self.storage.device.type != device.type
                or (device.index is not None and self.storage.device.index != device.index)):
            raise ValueError("Draft text K/V projections must match the resident pool dtype and device.")

    def _release(self, lease_id, start, count):
        del self._leases[lease_id]
        if start is None:
            self.spill_tokens -= count
            return
        self.available_tokens += count
        if self._free:
            previous, width = self._free[-1]
            if previous + width == start or start + count == previous:
                self._free[-1] = min(previous, start), width + count
                return
        self._free.append((start, count))

    def _hold(self, tensor, start):
        lease = finalize(tensor, self._release, id(tensor), start, tensor.size(2))
        lease.atexit = False
        self._leases[id(tensor)] = lease

    def _allocate_into(self, chunks, count):
        while count and self._free:
            start, width = self._free[0]
            taken = min(count, width)
            chunk = self.storage.narrow(2, start, taken)
            self._hold(chunk, start)
            if taken == width:
                self._free.popleft()
            else:
                self._free[0] = start + taken, width - taken
            self.available_tokens -= taken
            count -= taken
            chunks.append(chunk)
        if count:
            chunk = self.storage.new_empty(self.shape(count), device="cpu")
            self._hold(chunk, None)
            self.spill_tokens += count
            chunks.append(chunk)
        return count

    @contextmanager
    def allocations(self, counts, *, like):
        """Lease ordered ranges for a batch append, rolling back on write failure."""
        counts = tuple(counts)
        self.initialize(device=like.device, dtype=like.dtype)
        if any(count < 1 for count in counts):
            raise ValueError("Every draft text K/V append needs at least one row.")
        groups = [[] for _ in counts]
        spilled = 0
        try:
            for chunks, count in zip(groups, counts, strict=True):
                spilled += self._allocate_into(chunks, count)
            yield groups
        except BaseException:
            for chunks in groups:
                for chunk in chunks:
                    self._leases[id(chunk)]()
            raise
        else:
            self.spilled_tokens_total += spilled

    @torch.inference_mode()
    def recover(self, chunks):
        """Move host chunks that fit back into the ring while keeping text order."""
        if not self.spill_tokens or not self.available_tokens:
            return
        storage_ptr = self.storage.untyped_storage().data_ptr()
        for index in range(len(chunks) - 1, -1, -1):
            if not self.available_tokens:
                break
            chunk = chunks[index]
            count = chunk.size(2)
            resident = chunk.device == self.storage.device and chunk.untyped_storage().data_ptr() == storage_ptr
            if count > self.available_tokens or resident:
                continue
            with self.allocations((count,), like=self.storage) as (recovered,):
                offset = 0
                for destination in recovered:
                    width = destination.size(2)
                    destination.copy_(chunk.narrow(2, offset, width))
                    offset += width
            chunks[index:index + 1] = recovered
            self.recovered_tokens_total += count

    def stats(self):
        row_bytes = 0 if self.storage is None else self.layers * 2 * self.heads * self.head_dim * self.storage.element_size()
        return {
            "text_kv_pool_capacity": self.capacity,
            "text_kv_pool_bytes": self.capacity * row_bytes,
            "text_kv_resident_tokens": self.capacity - self.available_tokens,
            "text_kv_spill_tokens": self.spill_tokens,
            "text_kv_spill_bytes": self.spill_tokens * row_bytes,
            "text_kv_spilled_tokens_total": self.spilled_tokens_total,
            "text_kv_recovered_tokens_total": self.recovered_tokens_total,
        }

    def slot_ids(self, chunks, *, lease_owners=()):
        """Return the resident slot map in accepted-token order."""
        slots = []
        for chunk in chunks:
            if (self.storage is None or chunk.device != self.storage.device
                    or chunk.untyped_storage().data_ptr() != self.storage.untyped_storage().data_ptr()):
                raise ValueError("Indexed text attention requires resident text K/V leases.")
            token_stride = self.storage.stride(2)
            start, remainder = divmod(chunk.storage_offset(), token_stride)
            if id(chunk) not in self._leases:
                end = start + chunk.size(2)
                if remainder or chunk.stride() != self.storage.stride() or not any(
                    id(owner) in self._leases and owner.device == chunk.device
                    and owner.untyped_storage().data_ptr() == chunk.untyped_storage().data_ptr()
                    and owner.storage_offset() // token_stride <= start
                    and end <= owner.storage_offset() // token_stride + owner.size(2)
                    for owner in lease_owners
                ):
                    raise ValueError("Indexed text attention requires a live parent for each leased view.")
            slots.extend(range(start, start + chunk.size(2)))
        return slots


def copy_text_chunks(chunks, destination, *, layer_index=None):
    if not chunks:
        return
    if layer_index is None:
        sources, token_dim = chunks, 2
    else:
        sources, token_dim = [chunk[layer_index] for chunk in chunks], 1
    if all(chunk.device == destination.device for chunk in sources):
        torch.cat(sources, dim=token_dim, out=destination)
        return
    offset = 0
    for chunk in sources:
        count = chunk.size(token_dim)
        destination.narrow(token_dim, offset, count).copy_(chunk)
        offset += count


def install_text_kv_pool_sizing(runner, pool, *, device, dtype, allocation_region=nullcontext):
    """Size the dense target pool for Vela's request-owned text K/V."""
    if getattr(runner, "token_to_kv_pool", None) is not None:
        raise ValueError("VelaServe text K/V pool sizing must run before target allocation.")
    initialize = runner.init_kv_cache_configurator

    def init_kv_cache_configurator(*args, **kwargs):
        initialize(*args, **kwargs)
        config = runner.kv_cache_configurator
        if (config.is_draft_worker or config.is_hybrid_swa or config.use_mla_backend
                or config.mambaish_config is not None or config.kv_shard_spec is not None):
            raise ValueError("VelaServe text K/V pool sizing requires the native dense target cache.")
        # Charge a bounded text pool when configured. Borrowed visual K/V
        # and request-owned text use no per-target-slot DFlash allocation.
        if pool is not None:
            with allocation_region():
                pool.initialize(device=device, dtype=dtype)
        config.spec_aux_config = copy(config.spec_aux_config)
        config.spec_aux_config.dflash_draft_num_layers = None
        config.dflash_draft_cell_size_per_token = None

    runner.init_kv_cache_configurator = init_kv_cache_configurator
