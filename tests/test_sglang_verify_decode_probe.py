from types import SimpleNamespace

import pytest
import torch


def test_causal_replay_selects_only_the_chosen_requests_prefix():
    from research.vela_v2_sglang_verify_decode_probe_4090.probe import causal_slots, matching_row

    batch = SimpleNamespace(
        positions=torch.tensor([2, 3, 3, 4]), input_ids=torch.tensor([5, 6, 7, 8]),
        out_cache_loc=torch.tensor([30, 31, 32, 33]),
    )
    meta = SimpleNamespace(
        kv_indptr=torch.tensor([0, 2, 5]), kv_indices=torch.tensor([10, 11, 20, 21, 22]),
        qo_indptr=torch.tensor([0, 2, 4]), custom_mask=None, mask_indptr=None,
    )
    row = matching_row(batch, 3, 7)
    assert row == 2
    assert causal_slots(meta, batch, row, verify=True).tolist() == [20, 21, 22, 32]
    assert causal_slots(meta, batch, 3, verify=True).tolist() == [20, 21, 22, 32, 33]
    assert matching_row(batch, 3, 99) is None
    meta.custom_mask = torch.ones(18, dtype=torch.bool)
    meta.mask_indptr = torch.tensor([0, 8, 18])
    with pytest.raises(ValueError, match="noncausal"):
        causal_slots(meta, batch, row, verify=True)
    meta.custom_mask[12] = False
    assert causal_slots(meta, batch, row, verify=True).tolist() == [20, 21, 22, 32]
