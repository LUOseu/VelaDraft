import pytest
import torch
from types import SimpleNamespace


def test_native_decode_replay_offsets_follow_each_causal_query():
    from vlm_dflash.serving._sglang_decode_replay import replay_layout

    pointers = torch.tensor([0, 2, 5], dtype=torch.int32)
    lengths, offsets = replay_layout(pointers, 2)
    assert lengths.dtype == offsets.dtype == torch.int32
    assert lengths.tolist() == [3, 4, 4, 5]
    assert offsets.tolist() == [0, 3, 7, 11, 16]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_decode_replay_packs_ragged_prefix_and_candidate_slots_on_device():
    pytest.importorskip("triton")
    from vlm_dflash.serving._sglang_decode_replay import pack_replay_slots

    pointers = torch.tensor([0, 2, 5], device="cuda", dtype=torch.int32)
    prefix = torch.tensor([10, 11, 20, 21, 22], device="cuda")
    candidates = torch.tensor([30, 31, 32, 33], device="cuda")
    lengths, offsets, packed = pack_replay_slots(pointers, prefix, candidates, width=2, max_context=6)
    assert lengths.tolist() == [3, 4, 4, 5]
    assert offsets.tolist() == [0, 3, 7, 11, 16]
    assert packed[:16].tolist() == [10, 11, 30, 10, 11, 30, 31, 20, 21, 22, 32, 20, 21, 22, 32, 33]
    lengths, offsets, packed = pack_replay_slots(
        pointers, prefix, candidates, width=3, max_context=6,
        query_offsets=torch.tensor([0, 1, 4], device="cuda", dtype=torch.int32),
    )
    assert lengths.tolist() == [3, 4, 5, 6]
    assert offsets.tolist() == [0, 3, 7, 12, 18]
    assert packed[:18].tolist() == [10, 11, 30, 20, 21, 22, 31, 20, 21, 22, 31, 32, 20, 21, 22, 31, 32, 33]


def test_production_replay_reuses_one_plan_and_restores_native_metadata(monkeypatch):
    from vlm_dflash.serving import _sglang_decode_replay as module

    replay = module.NativeDecodeReplay()
    original = SimpleNamespace(max_extend_len=2, custom_mask=None)
    planned = object()
    saved = []
    backend = SimpleNamespace(forward_metadata=original)
    batch = SimpleNamespace(batch_size=2, forward_mode=SimpleNamespace(is_target_verify=lambda: True))
    layer = SimpleNamespace(sliding_window_size=-1)
    query = torch.zeros(4, 2, 3)

    def make_plan(*args):
        saved.append(args)
        return planned

    def decode(q, k, v, actual_layer, actual_batch, save_kv_cache):
        assert backend.forward_metadata is planned and save_kv_cache
        assert actual_layer is layer and actual_batch is batch
        return q

    monkeypatch.setattr(module, "plan", make_plan)
    backend.forward_decode = decode
    extend = lambda *args: pytest.fail("Native extend was called in a supported verify replay.")
    for _ in range(3):
        assert replay.forward_extend(backend, extend, query, query, query, layer, batch) is query
        assert backend.forward_metadata is original
    assert len(saved) == 1
    assert replay.stats() == {"batches": 1, "rows": 4, "batches_by_request_count": {2: 1}}
    original.custom_mask = torch.ones(1, dtype=torch.bool)
    with pytest.raises(ValueError, match="causal"):
        replay.forward_extend(backend, extend, query, query, query, layer, batch)


def test_verify_replay_accepts_unequal_native_query_widths(monkeypatch):
    from vlm_dflash.serving import _sglang_decode_replay as module

    replay = module.NativeDecodeReplay()
    ragged = SimpleNamespace(verify_lens_cpu=(1, 3), total_verify_tokens=4,
                             qo_indptr_device=torch.tensor([0, 1, 4], dtype=torch.int32))
    native = SimpleNamespace(max_extend_len=3, custom_mask=None)
    scratch = object()
    calls = []
    batch = SimpleNamespace(batch_size=2, forward_mode=SimpleNamespace(is_target_verify=lambda: True),
                            spec_info=SimpleNamespace(ragged_verify_layout=ragged))
    backend = SimpleNamespace(forward_metadata=native, forward_decode=lambda *args, **kw: scratch)
    layer = SimpleNamespace(sliding_window_size=-1)
    query = torch.empty(4, 2, 3)
    def plan(*args):
        calls.append(args)
        return scratch

    monkeypatch.setattr(module, "plan", plan)
    for _ in range(2):
        assert replay.forward_extend(backend, None, query, query, query, layer, batch) is scratch
        assert backend.forward_metadata is native
    assert len(calls) == 1
    assert replay.stats() == {"batches": 1, "rows": 4, "batches_by_request_count": {2: 1},
                              "compact_batches": 1, "compact_rows": 4, "mixed_width_batches": 1}
