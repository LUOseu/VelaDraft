"""Read-only visual K/V bindings for vLLM V1 and SGLang target workers."""

from __future__ import annotations

import operator
from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

import torch

from .shared_visual_kv import _resolved_visual_kv_attention, shared_visual_kv_attention
from .visual_page_table import (
    _keep_first_visual_slots,
    resolve_visual_slot_ids,
    split_cache_pages,
)

_INTEGER_DTYPES = (torch.int32, torch.int64)
_DENSE_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


@dataclass(frozen=True, eq=False)
class NativeVisualRound:
    """Borrowed page views and resolved slots for the active proposal round.

    The page-view tuple follows the draft's layer order. Keep the scheduler's
    page ownership and device residency valid through the last attention read.
    Bind a fresh round after the scheduler changes the row order or mapping.
    Slots produced by the request binders are read-only for that round.
    """

    pages: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    slots: torch.Tensor
    local_visibility: torch.Tensor | None = None
    active_widths: torch.Tensor | None = None
    _slots_resolved: bool = False
    materialize_reference: ClassVar[bool] = False

    def attend(
        self,
        layer_index,
        query,
        local_key,
        local_value,
        scale=None,
        *,
        local_visibility=None,
        visual_query=None,
        visual_lse_bias=None,
        return_components=False,
    ):
        """Implement DFlash's existing ``borrowed_visual_kv`` attention hook."""
        if not 0 <= layer_index < len(self.pages):
            raise IndexError("No target visual cache bound for this draft layer")
        key, value = self.pages[layer_index]
        attend = _resolved_visual_kv_attention if self._slots_resolved else shared_visual_kv_attention
        return attend(
            query,
            key,
            value,
            self.slots,
            local_key,
            local_value,
            local_visibility=self.local_visibility if local_visibility is None else local_visibility,
            scale=scale,
            active_widths=self.active_widths,
            visual_query=visual_query,
            visual_lse_bias=visual_lse_bias,
            return_components=return_components,
        )


def _authorized_cutoff(visual_positions, seq_lens, committed_lens, anchors):
    if visual_positions.ndim != 2 or visual_positions.dtype not in _INTEGER_DTYPES:
        raise ValueError("Use integer visual positions with shape [B, K].")
    if any(
        t.shape != (visual_positions.size(0),)
        or t.dtype not in _INTEGER_DTYPES
        or t.device != visual_positions.device
        for t in (seq_lens, committed_lens, anchors)
    ):
        raise ValueError(
            "Sequence, committed and anchor lengths must be integer [B] in active request order."
        )
    return torch.minimum(torch.minimum(seq_lens, committed_lens), anchors)


def _check_pages(pairs, device):
    if not pairs:
        raise ValueError("Bind at least one target attention layer.")
    for key, value in pairs:
        if (
            key.shape != value.shape
            or key.shape[:2] != pairs[0][0].shape[:2]
            or key.device != device
            or value.device != device
            or key.dtype != value.dtype
            or key.dtype not in _DENSE_DTYPES
            or min(key.shape[1:]) < 1
        ):
            raise ValueError(
                "Expected matching dense K/V page views and cache-group geometry on the request device."
            )


def borrow_vllm_v1_visual_round(
    target_layer_caches: Iterable[torch.Tensor],
    target_attention_metadata,
    target_block_table,
    visual_positions: torch.Tensor,
    *,
    committed_lens: torch.Tensor,
    anchor_positions: torch.Tensor,
    local_visibility: torch.Tensor | None = None,
) -> NativeVisualRound:
    """Bind vLLM 0.22.1 V1 full-attention FlashAttention K/V for one cache group.

    Pass the target layer ``Attention.kv_cache`` tensors in draft layer order,
    the current target ``FlashAttentionMetadata`` and the matching worker
    ``BlockTable``. Its active table uses kernel-block IDs and row order.
    ``committed_lens`` is the worker's post-rejection committed prefix and
    ``anchor_positions`` supplies the exclusive proposal cutoffs in that order.
    The caller supplies a single active, non-microbatched target group.
    Bind [B,Q,L] Boolean local visibility when local cache rows are padded.
    """
    if target_block_table.pcp_world_size != 1 or target_block_table.dcp_world_size != 1:
        raise ValueError(
            "This vLLM visual binding requires an unsharded cache without context parallelism."
        )
    cutoffs = _authorized_cutoff(
        visual_positions,
        target_attention_metadata.seq_lens,
        committed_lens,
        anchor_positions,
    )
    table = target_attention_metadata.block_table
    owned = target_block_table.get_device_tensor(visual_positions.size(0))
    if (
        table.shape != owned.shape
        or table.stride() != owned.stride()
        or table.device != owned.device
        or table.data_ptr() != owned.data_ptr()
    ):
        raise ValueError(
            "The target attention metadata must alias the current device table of its cache group."
        )
    pages = tuple(
        split_cache_pages(cache, layout="kv_first") for cache in target_layer_caches
    )
    _check_pages(pages, table.device)
    num_pages, page_size = pages[0][0].shape[:2]
    if page_size != target_block_table.block_size:
        raise ValueError(
            "vLLM's cache page size must match the worker's kernel block size."
        )
    slots = resolve_visual_slot_ids(
        visual_positions,
        table,
        cutoffs,
        block_size=page_size,
        num_pages=num_pages,
        null_block_count=target_block_table.blocks_per_kv_block,
    )
    return NativeVisualRound(pages, slots, local_visibility, _slots_resolved=True)


def _sglang_pages(buffer, layout, size, page_size):
    num_pages = size // page_size + 1
    if buffer.layout != torch.strided:
        raise ValueError("Use SGLang's dense strided MHA cache buffers.")
    if layout == "nhd":
        if buffer.ndim != 3 or buffer.size(0) != size + page_size:
            raise ValueError("Expected SGLang's NHD [slots, heads, dim] cache buffer.")
        return buffer[: num_pages * page_size].unflatten(0, (num_pages, page_size))
    if buffer.ndim != 4 or buffer.size(0) != num_pages or buffer.size(2) != page_size:
        raise ValueError(
            "Expected SGLang's HND [pages, heads, page_size, dim] cache buffer."
        )
    return buffer.transpose(1, 2)


def _sglang_slots(
    visual_positions, table, request_rows, cutoffs, *, page_size, num_pages
):
    if (
        table.ndim != 2
        or request_rows.shape != cutoffs.shape
        or any(
            t.dtype not in _INTEGER_DTYPES or t.device != visual_positions.device
            for t in (table, request_rows)
        )
    ):
        raise ValueError(
            "Expected SGLang's integer request-to-token table and active request pool indices."
        )
    if not table.numel():
        return torch.full_like(visual_positions, -1, dtype=torch.long)

    # Look up only O(B*K) metadata entries, instead of taking full token rows.
    rows = request_rows[:, None]
    positions = visual_positions
    safe_rows = rows.clamp(0, table.size(0) - 1).long()
    safe_positions = positions.clamp(0, table.size(1) - 1).long()
    slots = table[safe_rows, safe_positions].long()
    # Request row 0 and the entire first physical page are allocator padding.
    valid = (
        (rows > 0)
        & (rows < table.size(0))
        & (positions >= 0)
        & (positions < cutoffs[:, None])
        & (positions < table.size(1))
        & (slots >= page_size)
        & (slots < num_pages * page_size)
    )
    return _keep_first_visual_slots(slots.masked_fill(~valid, -1))


def borrow_sglang_visual_round(
    target_model_runner,
    batch,
    target_layer_ids: Iterable[int],
    visual_positions: torch.Tensor,
    *,
    committed_lens: torch.Tensor,
    anchor_positions: torch.Tensor,
    local_visibility: torch.Tensor | None = None,
) -> NativeVisualRound:
    """Bind SGLang 0.5.23's dense target MHA pool with direct token-slot IDs.

    ``batch`` carries ``req_pool_indices`` and device ``seq_lens`` in the
    target's active request order. The runner owns both pools; layer IDs are
    model-wide IDs in draft layer order. Use its committed prefix before verify
    positions are appended and pass the proposal anchor separately. Bind [B,Q,L]
    Boolean local visibility when local cache rows are padded.
    """
    pool = target_model_runner.token_to_kv_pool
    table = target_model_runner.req_to_token_pool.req_to_token
    translator = target_model_runner.kv_index_translator
    if (
        target_model_runner.is_draft_worker
        or translator.needs_read_translate
        or translator.req_to_token is not table
    ):
        raise ValueError(
            "Expected the SGLang target runner's direct request-to-token mapping."
        )
    layout = getattr(pool, "kv_cache_layout", None)
    if (
        layout not in ("nhd", "hnd")
        or pool.is_quantized_kv_cache
        or pool.dtype not in _DENSE_DTYPES
        or pool.store_dtype != pool.dtype
    ):
        raise ValueError(
            "Expected an unquantized, dense SGLang MHA pool with NHD or HND layout."
        )
    page_size, size = operator.index(pool.page_size), operator.index(pool.size)
    if page_size < 1 or size < 0:
        raise ValueError("Invalid SGLang token pool size or page size.")
    cutoffs = _authorized_cutoff(
        visual_positions, batch.seq_lens, committed_lens, anchor_positions
    )
    layer_ids = tuple(operator.index(layer_id) for layer_id in target_layer_ids)
    if any(
        not pool.start_layer <= layer_id < pool.start_layer + pool.layer_num
        for layer_id in layer_ids
    ):
        raise ValueError("A target layer ID is outside the SGLang runner's cache pool.")
    pages = tuple(
        tuple(
            _sglang_pages(t, layout, size, page_size)
            for t in pool.get_kv_buffer(layer_id)
        )
        for layer_id in layer_ids
    )
    _check_pages(pages, table.device)
    slots = _sglang_slots(
        visual_positions,
        table,
        batch.req_pool_indices,
        cutoffs,
        page_size=page_size,
        num_pages=pages[0][0].size(0),
    )
    return NativeVisualRound(pages, slots, local_visibility, _slots_resolved=True)
