"""Connect VelaVerify to the pinned native Triton target-verify dispatcher."""

import os
from functools import partial

import torch


SPLITKV_ENV = "VELA_SGLANG_VERIFY_SPLITKV"


def splitkv_requested(environment=os.environ):
    value = environment.get(SPLITKV_ENV, "1")
    if value not in ("0", "1"):
        raise ValueError(f"{SPLITKV_ENV} expects 0 or 1.")
    return value == "1"


class VerifyScratch:
    """Own scratch used sequentially by layers on one non-overlapping backend."""

    def __init__(self):
        self._buffers = None
        self._captured = False
        self._retained = []

    @property
    def retained_graph_buffers(self):
        return len(self._retained)

    def reserve(self, part_entries, stat_entries, *, device, capturing):
        old = self._buffers
        if old is not None and old[0].device != torch.device(device):
            raise ValueError("A VelaVerify scratch owner cannot change devices.")
        fits = old is not None and old[0].numel() >= part_entries and old[1].numel() >= stat_entries
        if not fits:
            if capturing:
                raise RuntimeError("VelaVerify scratch requires a warmup of this shape before CUDA capture.")
            shape = (part_entries, stat_entries)
            if old is not None:
                shape = tuple(max(size, tensor.numel()) for size, tensor in zip(shape, old, strict=True))
            buffers = tuple(torch.empty(size, dtype=torch.float32, device=device) for size in shape)
            if self._captured:
                # External Triton pointers in older native or compact graphs
                # still reference this pair after eager warmup grows scratch.
                self._retained.append(old)
            self._buffers = buffers
            self._captured = False
        self._captured |= capturing
        return self._buffers


@torch.compiler.disable
def _verify(
    backend, kernel, q, k, v, out, k_buffer, v_buffer, qo_indptr, kv_indptr,
    kv_indices, custom_mask, causal, mask_indptr, max_extend_len, k_scale,
    v_scale, sm_scale, *, logit_cap=0.0, sliding_window_size=-1, sinks=None,
    window_kv_offsets=None, xai_temperature_len=-1, max_bs=None,
):
    # The native dispatcher has handled the cache write and verified the mode.
    if (
        not causal or custom_mask is not None or sinks is not None
        or sliding_window_size >= 0 or window_kv_offsets is not None
        or (xai_temperature_len or 0) > 0 or k_scale != 1.0 or v_scale != 1.0
        or q.dtype != torch.bfloat16 or k_buffer.dtype != q.dtype
        or v_buffer.dtype != q.dtype or out.shape != q.shape
        or k.shape != v.shape or k.shape[0] != q.shape[0]
        or not 1 <= max_extend_len <= 32 or not 1 <= q.shape[-1] <= 256
        or k.shape[1] < 1 or q.shape[1] % k.shape[1]
        or (q.shape[1] // k.shape[1]) * max_extend_len > 64
    ):
        return False
    batch = qo_indptr.numel() - 1
    if batch <= 0:
        return False
    # Captured buffers provide a static sizing hint. The kernel uses live
    # device offsets to determine the bounds of each split.
    max_kv_len = min(backend.max_context_len, kv_indices.numel() // batch + max_extend_len)
    kernel(
        q, k_buffer, v_buffer, out, qo_indptr, kv_indptr, kv_indices,
        max_width=max_extend_len, max_kv_len=max_kv_len, page_size=backend.page_size,
        kv_layout=backend.token_to_kv_pool.kv_cache_layout, k_extend=k, v_extend=v,
        sm_scale=sm_scale, logit_cap=logit_cap, scratch=backend._vela_verify_scratch,
    )
    backend.vela_splitkv_planned_layers += 1
    return True


def install_native_splitkv(backend, *, kernel=None):
    """Install before native graphs capture. Return whether the backend is enabled."""
    if getattr(backend, "_vela_verify_splitkv", False):
        return True
    if (
        type(backend).__name__ != "TritonAttnBackend"
        or torch.device(backend.device).type != "cuda" or torch.version.hip is not None
        or backend.enable_deterministic or backend.use_mla or backend.dcp_size != 1
        or backend.use_verify_shared_kv or backend.use_verify_splitkv
        or backend.token_to_kv_pool.kv_cache_layout not in ("nhd", "hnd")
    ):
        return False
    if kernel is None:
        from ._sglang_vela_verify_triton import verify_attention

        kernel = verify_attention
    backend._vela_verify_scratch = VerifyScratch()
    backend.verify_splitkv_fwd = partial(_verify, backend, kernel)
    backend.vela_splitkv_planned_layers = 0
    backend._vela_verify_splitkv = True
    backend.use_verify_splitkv = True
    return True
