import pytest
import torch

from vlm_dflash.serving._sglang_verify_budget import PackedRows, VerificationWidths, accept_verified_prefix


def test_width_policy_preserves_anchor_and_rejects_out_of_range_config():
    policy = VerificationWidths.parse("128:7:0")
    assert policy.widths([0, 127, 128, 400], 8) == (8, 8, 1, 1)
    with pytest.raises(ValueError, match="block"):
        policy.widths([0, 400], 4)
    with pytest.raises(ValueError):
        VerificationWidths.parse("128:-1:2")


def test_packed_greedy_stops_at_verified_cap_even_if_next_draft_matches():
    candidates = torch.tensor([[1, 2, 3, 4], [10, 11, 12, 13], [20, 21, 22, 23]])
    layout = PackedRows.make((1, 3, 4), 4, candidates.device)
    assert layout.rows.tolist() == [0, 4, 5, 6, 8, 9, 10, 11]
    target = torch.tensor([2, 11, 12, 13, 21, 99, 23, 24])
    accepted, bonus = accept_verified_prefix(candidates, target, layout)
    assert accepted.tolist() == [0, 2, 1]
    assert bonus.tolist() == [2, 13, 99]
    assert layout.committed_rows(accepted + 1).tolist() == [0, 3, 5]
    padded = layout.restore(target[:, None]).flatten()
    assert padded.tolist() == [2, 0, 0, 0, 11, 12, 13, 0, 21, 99, 23, 24]


def test_packed_rows_reject_missing_anchors_and_short_output():
    with pytest.raises(ValueError):
        PackedRows.make((2, 0), 8, "cpu")
    layout = PackedRows.make((2, 1), 8, "cpu")
    with pytest.raises(ValueError):
        layout.restore(torch.empty(2, 3))


def test_visual_router_reads_last_committed_query_in_packed_coordinates():
    from vlm_dflash.serving._sglang_visual_route import NativeVisualRouter, VisualRoute

    layout = PackedRows.make((1, 3, 4), 4, "cpu")
    router = NativeVisualRouter(VisualRoute.parse("attention:32:33"), 33)
    packed_queries = torch.arange(16.).view(8, 1, 2)
    router.pending = True, packed_queries
    got = router.take(torch.tensor([1, 3, 2]), 4, 3, packed=layout)
    assert torch.equal(got, packed_queries[[0, 3, 5]])
    assert router.pending is None
