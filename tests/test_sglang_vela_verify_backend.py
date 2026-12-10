from types import SimpleNamespace

import pytest
import torch

from vlm_dflash.serving._sglang_compact_verify_graph import validate_compact_triton
from vlm_dflash.serving._sglang_splitkv_verify import SPLITKV_ENV, install_native_splitkv, splitkv_requested


class TritonAttnBackend:
    device = "cuda"
    enable_deterministic = False
    use_mla = False
    dcp_size = 1
    sliding_window_size = None
    use_verify_shared_kv = False
    use_verify_splitkv = False
    page_size = 16
    max_context_len = 40960
    token_to_kv_pool = SimpleNamespace(kv_cache_layout="hnd")


@pytest.mark.parametrize("value, expected", [(None, True), ("0", False), ("1", True)])
def test_splitkv_environment(value, expected):
    assert splitkv_requested({} if value is None else {SPLITKV_ENV: value}) is expected


def test_splitkv_rejects_invalid_environment():
    with pytest.raises(ValueError, match=SPLITKV_ENV):
        splitkv_requested({SPLITKV_ENV: "yes"})


def test_native_dispatch_preserves_stock_causal_fallbacks_and_metadata():
    backend = TritonAttnBackend()
    calls = []

    def kernel(*args, **kwargs):
        calls.append((args, kwargs))

    assert install_native_splitkv(backend, kernel=kernel)
    installed = backend.verify_splitkv_fwd
    assert install_native_splitkv(backend, kernel=kernel)
    assert backend.verify_splitkv_fwd is installed
    validate_compact_triton(backend)
    q = torch.empty((15, 32, 128), dtype=torch.bfloat16)
    kv = torch.empty((15, 8, 128), dtype=torch.bfloat16)
    paged = torch.empty((4, 8, 16, 128), dtype=torch.bfloat16)
    qo = torch.tensor([0, 8, 12, 14, 15], dtype=torch.int32)
    ptr = torch.tensor([0, 4, 9, 15, 22], dtype=torch.int32)
    slots = torch.arange(22, dtype=torch.int64)
    args = (q, kv, kv, q, paged, paged, qo, ptr, slots, None, True, None, 8, 1., 1., 128**-0.5)
    assert installed(*args)
    passed, options = calls.pop()
    assert all(a is b for a, b in zip(passed, (q, paged, paged, q, qo, ptr, slots), strict=True))
    assert options["k_extend"] is kv and options["v_extend"] is kv
    assert (options["max_width"], options["page_size"], options["kv_layout"]) == (8, 16, "hnd")
    assert installed(*args, sliding_window_size=32) is False
    assert installed(*args, sinks=q) is False
    assert installed(*args, xai_temperature_len=64) is False
    assert installed(*(args[:12] + (32,) + args[13:])) is False
    assert installed(*(args[:10] + (False,) + args[11:])) is False
    assert installed(*(args[:9] + (qo,) + args[10:])) is False
    assert calls == []


def test_deterministic_and_flashinfer_backends_preserve_native_dispatch():
    triton = TritonAttnBackend()
    triton.enable_deterministic = True
    flashinfer = type("FlashInferAttnBackend", (), {})()
    assert not install_native_splitkv(triton)
    assert not install_native_splitkv(flashinfer)
    assert not triton.use_verify_splitkv
    assert not hasattr(flashinfer, "verify_splitkv_fwd")


def test_compact_guard_still_rejects_original_split_kernel():
    backend = TritonAttnBackend()
    backend.use_verify_splitkv = True
    with pytest.raises(ValueError, match="Compact Triton"):
        validate_compact_triton(backend)
