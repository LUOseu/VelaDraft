import pytest
import torch


def test_native_decode_replay_offsets_follow_each_causal_query():
    from research.vela_v2_sglang_batched_decode_replay_4090.replay import replay_layout

    pointers = torch.tensor([0, 2, 5], dtype=torch.int32)
    lengths, offsets = replay_layout(pointers, 2)
    assert lengths.dtype == offsets.dtype == torch.int32
    assert lengths.tolist() == [3, 4, 4, 5]
    assert offsets.tolist() == [0, 3, 7, 11, 16]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_decode_replay_packs_ragged_prefix_and_candidate_slots_on_device():
    pytest.importorskip("triton")
    from research.vela_v2_sglang_batched_decode_replay_4090.replay import pack_replay_slots

    pointers = torch.tensor([0, 2, 5], device="cuda", dtype=torch.int32)
    prefix = torch.tensor([10, 11, 20, 21, 22], device="cuda")
    candidates = torch.tensor([30, 31, 32, 33], device="cuda")
    lengths, offsets, packed = pack_replay_slots(pointers, prefix, candidates, width=2, max_context=6)
    assert lengths.tolist() == [3, 4, 4, 5]
    assert offsets.tolist() == [0, 3, 7, 11, 16]
    assert packed[:16].tolist() == [10, 11, 30, 10, 11, 30, 31, 20, 21, 22, 32, 20, 21, 22, 32, 33]
