"""Logical visual positions resolve through the active request's native block table."""
import pytest
import torch


def test_request_local_lookup_exclusive_bounds_holes_and_duplicate_slots():
    from vlm_dflash.serving.visual_page_table import resolve_visual_slot_ids
    table = torch.tensor([[3, 0, 5, -1], [4, 1, 9, 2]], dtype=torch.int32)
    pos = torch.tensor([[0, 3, 4, 7, 8, 9, 10, 12, 99, -3, 3], [0, 3, 4, 7, 8, 9, 10, 12, 99, -3, 3]])
    orig = (table.clone(), pos.clone())
    got = resolve_visual_slot_ids(pos, table, torch.tensor([10, 16]), block_size=4, num_pages=8)
    assert got.tolist() == [[12, 15, -1, -1, 20, 21, -1, -1, -1, -1, -1],
                            [16, 19, 4, 7, -1, -1, -1, 8, -1, -1, -1]]
    assert got.dtype == torch.int64 and torch.equal(table, orig[0]) and torch.equal(pos, orig[1])
    zero = resolve_visual_slot_ids(pos[:, 2:3], table, torch.tensor([100, 0]), block_size=4, num_pages=8,
                                  null_block_id=None)
    assert zero.tolist() == [[0], [-1]]
    empty = resolve_visual_slot_ids(pos, table[:, :0], torch.tensor([100, 100]), block_size=4, num_pages=8)
    assert torch.all(empty == -1)


@pytest.mark.parametrize("layout,shape,axis", [("kv_first", (2, 2, 3, 1, 4), 0), ("page_first", (2, 2, 3, 1, 4), 1)])
def test_split_pages_requires_explicit_layout_and_preserves_storage(layout, shape, axis):
    from vlm_dflash.serving.visual_page_table import split_cache_pages
    # Both leading axes happen to be 2. Layout must come from the cache owner.
    base = torch.arange(2 * 2 * 3 * 1 * 8, dtype=torch.float32).reshape(*shape[:-1], 8)
    cache = base[..., ::2]
    k, v = split_cache_pages(cache, layout=layout)
    for i, view in enumerate((k, v)):
        expected = cache.select(axis, i)
        assert view.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
        assert view.data_ptr() == expected.data_ptr() and view.stride() == expected.stride()
        assert torch.equal(view, expected)
    with pytest.raises(ValueError, match="layout"):
        split_cache_pages(cache, layout="auto")


def test_no_data_supplied_physical_slot_can_select_another_requests_page():
    from vlm_dflash.serving.visual_page_table import paged_visual_attention
    cache = torch.zeros((7, 2, 2, 1, 4), dtype=torch.float64)
    for p in range(7):
        cache[p, 1].fill_(p)
    q = torch.zeros((2, 2, 1, 4), dtype=torch.float64)
    empty = torch.empty(2, 1, 0, 4, dtype=q.dtype)
    # Both requests present the same logical positions. 8 and 10 would be valid
    # physical addresses for pages 4 and 5 if untrusted positions were used raw.
    positions = torch.tensor([[0, 1, 8, 10], [0, 1, 8, 10]])
    table = torch.tensor([[3], [4]], dtype=torch.int32)
    cutoffs = torch.tensor([2, 2])
    def read():
        return paged_visual_attention(q, cache, positions, table, cutoffs, empty, empty, layout="page_first")
    before = read()
    torch.testing.assert_close(before[0], torch.full_like(before[0], 3.))
    torch.testing.assert_close(before[1], torch.full_like(before[1], 4.))
    cache[4:6, 1].add_(100.)
    after = read()
    torch.testing.assert_close(before[0], after[0])
    torch.testing.assert_close(after[1], torch.full_like(after[1], 104.))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA and Triton")
def test_graph_replay_observes_new_authoritative_tables_and_cutoffs():
    pytest.importorskip("triton")
    from vlm_dflash.serving.visual_page_table import paged_visual_attention
    cache = torch.zeros((2, 5, 4, 1, 32), device="cuda")
    cache[1] = torch.arange(5, device="cuda").view(-1, 1, 1, 1)
    q = torch.zeros((2, 2, 1, 32), device="cuda")
    local = q[:, :1, :0]
    positions = torch.tensor([[0, 3, 4], [1, 4, 5]], device="cuda")
    table = torch.tensor([[2, 1], [3, 4]], device="cuda", dtype=torch.int32)
    cutoff = torch.tensor([4, 4], device="cuda")
    out = torch.empty_like(q)
    def op():
        return paged_visual_attention(q, cache, positions, table, cutoff, local, local, layout="kv_first", out=out)
    op()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        op()
    table.copy_(torch.tensor([[4, 1], [2, 0]], device="cuda"))
    cutoff.copy_(torch.tensor([5, 0], device="cuda"))
    graph.replay()
    torch.testing.assert_close(out[0], torch.full_like(out[0], 3.))
    torch.testing.assert_close(out[1], torch.zeros_like(out[1]))
