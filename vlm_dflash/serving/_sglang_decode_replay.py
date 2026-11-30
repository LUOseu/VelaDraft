"""Replay causal verifier queries with the native deterministic decode kernel."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
import os

import torch

DECODE_REPLAY_ENV = "VELA_SGLANG_VERIFY_DECODE_REPLAY"


def decode_replay_requested():
    value = os.environ.get(DECODE_REPLAY_ENV, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{DECODE_REPLAY_ENV} expects 0 or 1.")
    return value == "1"


def replay_layout(prefix_indptr, width):
    prefix_lens = prefix_indptr[1:] - prefix_indptr[:-1]
    advance = torch.arange(1, width + 1, device=prefix_indptr.device, dtype=prefix_indptr.dtype)
    lengths = (prefix_lens[:, None] + advance).flatten()
    offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=lengths.dtype)))
    return lengths, offsets


def pack_replay_slots(prefix_indptr, prefix_slots, proposed_slots, *, width, max_context, query_offsets=None):
    import triton

    from ._sglang_decode_replay_triton import pack_rails

    if query_offsets is None:
        lengths, offsets = replay_layout(prefix_indptr, width)
        if proposed_slots.numel() != lengths.numel():
            raise ValueError("Expected one native candidate KV slot per verifier row.")
        row_requests = row_starts = prefix_indptr  # Unused in fixed-width Triton specialization.
    else:
        if (query_offsets.shape != prefix_indptr.shape or query_offsets.device != prefix_indptr.device
                or query_offsets.dtype != prefix_indptr.dtype or not query_offsets.is_contiguous()):
            raise ValueError("Expected contiguous query offsets matching the native prefix offsets.")
        widths = query_offsets[1:] - query_offsets[:-1]
        row_count = proposed_slots.numel()
        torch._assert_async((query_offsets[0] == 0) & (query_offsets[-1] == row_count)
                            & ((widths >= 1) & (widths <= width)).all(), "Invalid compact verifier query offsets.")
        rows = torch.arange(row_count, device=prefix_indptr.device, dtype=prefix_indptr.dtype)
        row_requests = torch.searchsorted(query_offsets[1:], rows, right=True, out_int32=True)
        row_starts = query_offsets
        req = row_requests.long()
        lengths = prefix_indptr[req + 1] - prefix_indptr[req] + rows - query_offsets[req] + 1
        offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=lengths.dtype)))
    torch._assert_async((lengths <= max_context).all(), "Verifier replay exceeds the prepared context capacity.")
    storage = prefix_slots.new_empty(lengths.numel() * max_context)
    tile = 256
    pack_rails[(lengths.numel(), triton.cdiv(max_context, tile))](
        prefix_indptr, prefix_slots, proposed_slots, row_requests, row_starts, offsets, storage,
        WIDTH=width, COMPACT=query_offsets is not None, TILE=tile,
    )
    return lengths, offsets, storage


def _ragged_layout(batch):
    return getattr(getattr(batch, "spec_info", None), "ragged_verify_layout", None)


def plan(backend, layer, batch, current, width, *, query_offsets=None, extra_context=0):
    ragged = _ragged_layout(batch)
    if query_offsets is None and ragged is not None:
        query_offsets = ragged.qo_indptr_device
    lengths, offsets, slots = pack_replay_slots(
        current.kv_indptr, current.kv_indices, batch.out_cache_loc,
        width=width, max_context=backend.max_context_len + extra_context, query_offsets=query_offsets,
    )
    splits = torch.empty_like(lengths)
    backend.get_num_kv_splits(splits, lengths)
    shape = (lengths.numel(), layer.tp_q_head_num, backend.max_kv_splits)
    return replace(
        current, kv_indptr=offsets, kv_indices=slots, num_kv_splits=splits,
        attn_logits=torch.empty((*shape, layer.v_head_dim), dtype=torch.float32, device=slots.device),
        attn_lse=torch.empty(shape, dtype=torch.float32, device=slots.device),
    )


class NativeDecodeReplay:
    """Reuse deterministic native decode for each causal verifier row."""

    def __init__(self):
        self._backend = None
        self._batches = Counter()
        self._rows = 0
        self._compact_batches = self._compact_rows = self._mixed_batches = 0
        self._graph_batches = self._graph_rows = self._graph_padded_rows = 0
        self._graph_layout = self._graph_plan = None

    def install(self, backend):
        if self._backend is backend and backend is not None:
            return
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

        if (self._backend is not None or type(backend) is not TritonAttnBackend or backend.is_draft_runner
                or not backend.enable_deterministic or backend.dcp_size != 1 or backend.use_mla):
            raise ValueError("Verifier decode replay requires one deterministic native Triton target backend.")
        self._backend = backend
        backend.forward_extend = partial(self.forward_extend, backend, backend.forward_extend)

    @contextmanager
    def compact_graph_forward(self, *, rows, padding_capacity):
        # Warmup and capture each build a fresh plan. The captured plan reads
        # staged query offsets and slots on every launch without host updates.
        self._graph_layout = (rows, padding_capacity)
        try:
            yield
        finally:
            self._graph_layout = self._graph_plan = None

    def _record(self, batch_size, rows, compact_widths=None):
        self._batches[batch_size] += 1
        self._rows += rows
        if compact_widths is not None:
            self._compact_batches += 1
            self._compact_rows += rows
            self._mixed_batches += int(len(set(compact_widths)) > 1)

    def record_compact_graph(self, *, widths, physical_rows):
        live_rows = sum(widths)
        self._record(len(widths), live_rows, widths)
        self._graph_batches += 1
        self._graph_rows += live_rows
        self._graph_padded_rows += physical_rows - live_rows

    def forward_extend(self, backend, extend, q, k, v, layer, forward_batch, save_kv_cache=True,
                       sinks=None, score_mod=None, aux_tensors=None):
        batch = forward_batch
        if not batch.forward_mode.is_target_verify():
            return extend(q, k, v, layer, batch, save_kv_cache, sinks, score_mod, aux_tensors)

        current = backend.forward_metadata
        width = current.max_extend_len
        ragged = _ragged_layout(batch)
        graph = self._graph_layout
        expected = batch.batch_size * width if ragged is None else ragged.total_verify_tokens
        if graph is not None:
            expected, padding_capacity = graph
        if (current.custom_mask is not None or not save_kv_cache or k is None or v is None
                or sinks is not None or score_mod is not None or aux_tensors is not None
                or (layer.sliding_window_size is not None and layer.sliding_window_size >= 0)
                or q.shape[0] != expected or ragged is not None and (
                    ragged.verify_lens_cpu is None or len(ragged.verify_lens_cpu) != batch.batch_size)):
            raise ValueError("Verifier decode replay requires a causal verifier batch with complete row metadata.")

        cached = self._graph_plan if graph is not None else getattr(batch, "_vela_decode_replay", None)
        if cached is None or cached[0] is not current:
            if graph is None:
                scratch = plan(backend, layer, batch, current, width)
                batch._vela_decode_replay = (current, scratch)
                self._record(batch.batch_size, q.shape[0], None if ragged is None else ragged.verify_lens_cpu)
            else:
                scratch = plan(backend, layer, batch, current, width, query_offsets=current.qo_indptr,
                               extra_context=padding_capacity)
                self._graph_plan = (current, scratch)
        else:
            scratch = cached[1]
        backend.forward_metadata = scratch
        try:
            return backend.forward_decode(q, k, v, layer, batch, save_kv_cache=True)
        finally:
            backend.forward_metadata = current

    def stats(self):
        result = {"batches": sum(self._batches.values()), "rows": self._rows,
                  "batches_by_request_count": dict(self._batches)}
        if self._compact_batches:
            result.update(compact_batches=self._compact_batches, compact_rows=self._compact_rows,
                          mixed_width_batches=self._mixed_batches)
        if self._graph_batches:
            result.update(graph_batches=self._graph_batches, graph_rows=self._graph_rows,
                          graph_padded_rows=self._graph_padded_rows)
        return result
