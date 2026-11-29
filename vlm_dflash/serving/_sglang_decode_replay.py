"""Replay all fixed-width verifier queries with the native deterministic decode kernel."""

from collections import Counter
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


def pack_replay_slots(prefix_indptr, prefix_slots, proposed_slots, *, width, max_context):
    import triton

    from ._sglang_decode_replay_triton import pack_rails

    lengths, offsets = replay_layout(prefix_indptr, width)
    if proposed_slots.numel() != lengths.numel():
        raise ValueError("Expected one native candidate KV slot per verifier row.")
    torch._assert_async((lengths <= max_context).all(), "Verifier replay exceeds the prepared context capacity.")
    storage = prefix_slots.new_empty(lengths.numel() * max_context)
    tile = 256
    pack_rails[(lengths.numel(), triton.cdiv(max_context, tile))](
        prefix_indptr, prefix_slots, proposed_slots, offsets, storage, WIDTH=width, TILE=tile,
    )
    return lengths, offsets, storage


def plan(backend, layer, batch, current, width):
    lengths, offsets, slots = pack_replay_slots(
        current.kv_indptr, current.kv_indices, batch.out_cache_loc,
        width=width, max_context=backend.max_context_len,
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

    def install(self, backend):
        if self._backend is backend and backend is not None:
            return
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

        if (self._backend is not None or type(backend) is not TritonAttnBackend or backend.is_draft_runner
                or not backend.enable_deterministic or backend.dcp_size != 1 or backend.use_mla):
            raise ValueError("Verifier decode replay requires one deterministic native Triton target backend.")
        self._backend = backend
        backend.forward_extend = partial(self.forward_extend, backend, backend.forward_extend)

    def forward_extend(self, backend, extend, q, k, v, layer, forward_batch, save_kv_cache=True,
                       sinks=None, score_mod=None, aux_tensors=None):
        batch = forward_batch
        if not batch.forward_mode.is_target_verify():
            return extend(q, k, v, layer, batch, save_kv_cache, sinks, score_mod, aux_tensors)

        current = backend.forward_metadata
        width = current.max_extend_len
        if (current.custom_mask is not None or not save_kv_cache or k is None or v is None
                or sinks is not None or score_mod is not None or aux_tensors is not None
                or (layer.sliding_window_size is not None and layer.sliding_window_size >= 0)
                or q.shape[0] != batch.batch_size * width):
            raise ValueError("Verifier decode replay requires a causal full-width verifier batch.")

        cached = getattr(batch, "_vela_decode_replay", None)
        if cached is None or cached[0] is not current:
            scratch = plan(backend, layer, batch, current, width)
            batch._vela_decode_replay = (current, scratch)
            self._batches[batch.batch_size] += 1
            self._rows += q.shape[0]
        else:
            scratch = cached[1]
        backend.forward_metadata = scratch
        try:
            return backend.forward_decode(q, k, v, layer, batch, save_kv_cache=True)
        finally:
            backend.forward_metadata = current

    def stats(self):
        return {"batches": sum(self._batches.values()), "rows": self._rows,
                "batches_by_request_count": dict(self._batches)}


