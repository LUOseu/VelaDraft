import torch

from vlm_dflash.serving._sglang_visual_route import (
    committed_query_rows, select_visual_positions, VisualRoute,
)


def test_stride_and_attention_keep_identical_budget_and_input_order():
    positions = torch.tensor([3, 5, 8, 9, 12])
    keys = torch.tensor([0., 0., 4., 2., 4.]).view(-1, 1, 1)
    query = torch.ones(2, 1)
    assert VisualRoute.parse("stride:3").budget(5) == 2
    assert VisualRoute.parse("attention:3").budget(5) == 2
    assert select_visual_positions(query, keys, positions, 2, 1.).tolist() == [8, 12]
    assert select_visual_positions(query, keys, positions, 3, 1.).tolist() == [8, 9, 12]
    # A stale unmapped row carries no attention probability even with a high key.
    positions[4] = -1
    assert select_visual_positions(query, keys, positions, 3, 1.).tolist() == [3, 8, 9]


def test_prefill_tail_and_verify_tail_use_native_rows():
    assert committed_query_rows(torch.tensor([3, 5, 2]), None).tolist() == [2, 7, 9]
    assert committed_query_rows(torch.tensor([1, 2, 8]), 8).tolist() == [0, 9, 23]
