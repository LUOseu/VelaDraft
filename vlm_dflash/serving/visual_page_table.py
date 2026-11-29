"""Read-only bridge from request-local logical positions to a dense paged KV pool."""
from __future__ import annotations

import operator

import torch

from .shared_visual_kv import _resolved_visual_kv_attention


def _keep_first_visual_slots(slots):
    if slots.size(1) < 2:
        return slots
    ordered, order = slots.sort(dim=1, stable=True)
    duplicates = torch.zeros_like(ordered, dtype=torch.bool)
    duplicates[:, 1:] = (ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])
    return torch.empty_like(slots).scatter_(1, order, ordered.masked_fill(duplicates, -1))


def resolve_visual_slot_ids(visual_positions, block_table, cutoffs, *, block_size, num_pages, null_block_id=0,
                            null_block_count=1):
    """Map [B,K] original token positions using the scheduler's [B,M] block table.

    ``cutoffs[b]`` is the exclusive number of authorized prefix tokens for row b.
    The caller supplies the current table, cutoff and row order for the same
    request batch, layer/cache group and pool. One logical block occupies one
    ordinary physical page. ``null_block_id=0`` matches the vLLM runner's
    reserved padding block. ``null_block_count`` covers its consecutive
    kernel pages if the allocator's block is split. Pass None when page zero
    holds real data.

    Return int64 slot IDs in input order. Padding, future positions, missing
    blocks and out-of-pool pages become -1. If positions alias a physical row,
    only the first occurrence in that request is kept. Different requests may
    share a page when the scheduler explicitly maps both to it.
    """
    block_size, num_pages = operator.index(block_size), operator.index(num_pages)
    if block_size < 1 or num_pages < 0 or block_size * num_pages > torch.iinfo(torch.int64).max:
        raise ValueError("invalid native block size or page count for int64 slot addresses")
    if null_block_id is not None:
        null_block_id = operator.index(null_block_id)
        null_block_count = operator.index(null_block_count)
        if null_block_count < 1:
            raise ValueError("null_block_count must be positive")
    if (visual_positions.ndim != 2 or block_table.ndim != 2 or block_table.size(0) != visual_positions.size(0)
            or cutoffs.shape != (visual_positions.size(0),)):
        raise ValueError("expected visual_positions [B,K], native block_table [B,M] and exclusive cutoffs [B]")
    if any(t.dtype not in (torch.int32, torch.int64) or t.device != block_table.device
           for t in (visual_positions, block_table, cutoffs)):
        raise ValueError("positions, block table and cutoffs must be int32/int64 tensors on one device")
    if block_table.size(1) == 0 or num_pages == 0:
        return torch.full_like(visual_positions, -1, dtype=torch.long)
    pos = visual_positions.long()
    logical_block = pos.clamp_min(0) // block_size
    # gather(dim=1) preserves the batch row. Clamp only the lookup index; the
    # unmodified block index and exclusive cutoff decide authorization below.
    page = block_table.gather(1, logical_block.clamp_max(block_table.size(1) - 1)).long()
    visible = ((pos >= 0) & (pos < cutoffs[:, None]) & (logical_block < block_table.size(1))
               & (page >= 0) & (page < num_pages))
    if null_block_id is not None:
        visible = visible & ((page < null_block_id) | (page >= null_block_id + null_block_count))
    safe_page = torch.where(visible, page, 0)
    slots = torch.where(visible, safe_page * block_size + pos.remainder(block_size), -1)
    return _keep_first_visual_slots(slots)


def split_cache_pages(cache, *, layout):
    """Return strided [P,page,Hkv,D] K and V views. The layout comes from the owner.

    ``kv_first`` means [2,P,page,Hkv,D] and ``page_first`` means
    [P,2,page,Hkv,D], including the ambiguous case P=2. No data is copied.
    """
    if layout not in ("kv_first", "page_first"):
        raise ValueError("layout must be explicitly kv_first or page_first")
    axis = 0 if layout == "kv_first" else 1
    if (cache.layout != torch.strided or cache.ndim != 5 or cache.size(axis) != 2
            or min(cache.shape[2:]) < 1 or not cache.is_floating_point()):
        raise ValueError("expected dense floating cache storage matching the specified layout")
    return cache.select(axis, 0), cache.select(axis, 1)


def paged_visual_attention(query, cache, visual_positions, block_table, cutoffs, local_key, local_value, *,
                          layout, null_block_id=0, local_visibility=None, scale=None, out=None):
    """Read authorized visual positions through a native table plus a separate local KV stream.

    All caller-provided visual selections are logical token positions. The
    scheduler must keep the table and referenced cache pages live for this call.
    """
    key_pages, value_pages = split_cache_pages(cache, layout=layout)
    slots = resolve_visual_slot_ids(visual_positions, block_table, cutoffs, block_size=key_pages.size(1),
                                    num_pages=key_pages.size(0), null_block_id=null_block_id)
    return _resolved_visual_kv_attention(query, key_pages, value_pages, slots, local_key, local_value,
                                         local_visibility=local_visibility, scale=scale, out=out)
