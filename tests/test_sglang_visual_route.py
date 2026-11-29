from types import SimpleNamespace as NS

import pytest
import torch

from vlm_dflash.serving._sglang_visual_route import (
    committed_query_rows, NativeVisualRouter, select_visual_positions, VisualRoute,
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


def test_batch_route_ranks_each_request_with_its_own_budget():
    from vlm_dflash.serving._sglang_visual_route import rank_visual_batch

    logits = torch.tensor([[[1., 8., 2., 3.], [0., 4., 1., 2.]],
                           [[1., 0., 9., 8.], [1., 0., 9., 8.]],
                           [[0., 9., 2., 3.], [1., 3., 2., 1.]]])
    positions = torch.tensor([[3, 5, 8, 12], [2, 4, -1, -1], [-1, -1, -1, -1]])
    ranked = rank_visual_batch(logits, positions, torch.tensor([2, 1, 0]), 2)
    assert ranked.tolist() == [[5, 12], [2, -1], [-1, -1]]


def test_visual_groups_bound_padding_and_exclude_text_only_requests():
    from vlm_dflash.serving._sglang_visual_route import _visual_groups

    assert _visual_groups([12, 13, 15], 64) == [[0, 1, 2]]
    assert _visual_groups([3, 0, 32, 28, 16, 2], 48) == [[2], [3], [4], [0, 5]]


def test_fused_route_ambiguity_requires_a_valid_candidate_at_the_budget_boundary():
    from vlm_dflash.serving._sglang_visual_route import _ambiguous_boundary

    scores = torch.tensor([[.8, .1, .1, 0.], [.4, .4, -torch.inf, -torch.inf], [0., 0., 0., 0.]])
    assert not _ambiguous_boundary(scores, torch.tensor([1, 2, 4]))
    assert _ambiguous_boundary(scores, torch.tensor([2, 2, 4]))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("fused", [False, True])
def test_batched_router_resolves_mixed_requests_in_native_row_order(fused):
    rng = torch.Generator(device="cuda").manual_seed(570)
    key = torch.randn((144, 2, 32), dtype=torch.bfloat16, device="cuda", generator=rng)
    table = torch.arange(80, device="cuda").repeat(6, 1) + 16
    table[4, 18] = table[4, 3]
    table[4, 23] = 0
    pool = NS(get_kv_buffer=lambda _layer: (key, key), kv_cache_layout="nhd", size=128, page_size=16)
    runner = NS(token_to_kv_pool=pool, req_to_token_pool=NS(req_to_token=table))
    batch = NS(req_pool_indices=torch.tensor([4, 3, 5, 1], device="cuda"),
               seq_lens=torch.tensor([55, 5, 30, 4], device="cuda"))
    requests = [
        NS(visual_positions=tuple(range(length)), route_positions=None,
           route_query=torch.randn((4, 32), device="cuda", dtype=key.dtype, generator=rng) if length else None)
        for length in (60, 0, 3, 2)
    ]
    route = VisualRoute.parse("attention:3:0")
    eager = NativeVisualRouter(route, 0, "torch")
    triton = NativeVisualRouter(route, 0, "triton", fused=fused)
    eager.scale = triton.scale = 32 ** -0.5
    expected = eager.select_batch(runner, batch, requests)
    actual = triton.select_batch(runner, batch, requests)
    assert torch.equal(actual, expected)
    assert eager.calls == triton.calls == 3
    triton.measure_mass = True
    for request, context in zip(requests, (55, 5, 30, 4)):
        request.prefix_len = context
    with_mass = triton.select_batch(runner, batch, requests)
    assert torch.equal(with_mass, expected)
    dense_mass = []
    for row, pool_id, prefix in zip(requests, (4, 3, 5, 1), (55, 5, 30, 4)):
        if not row.visual_positions:
            dense_mass.append(key.new_zeros((), dtype=torch.float32))
            continue
        seen = set()
        positions = []
        for index, slot in enumerate(table[pool_id, :prefix].tolist()):
            if slot >= 16 and slot not in seen:
                positions.append(index)
                seen.add(slot)
        ids = torch.tensor(positions, device="cuda", dtype=torch.long)
        keys = key[table[pool_id, ids]].float().permute(1, 2, 0)
        probability = (row.route_query.float().view(2, 2, 32) @ keys * triton.scale).softmax(-1)
        dense_mass.append(probability[..., ids < len(row.visual_positions)].sum(-1).mean())
    torch.testing.assert_close(triton.batch_visual_mass, torch.stack(dense_mass), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")
def test_fused_route_skips_materialized_head_logits_when_the_cutoff_is_clear(monkeypatch):
    from vlm_dflash.serving import _sglang_visual_route_triton as kernel

    keys = torch.arange(128, dtype=torch.float32, device="cuda").view(128, 1, 1).expand(-1, 2, 8)
    slots = torch.arange(16, 112, device="cuda").view(1, -1)
    pool = NS(get_kv_buffer=lambda _layer: (keys, keys), kv_cache_layout="nhd", size=112, page_size=16)
    table = torch.cat((torch.zeros_like(slots), slots), dim=0)
    runner = NS(token_to_kv_pool=pool, req_to_token_pool=NS(req_to_token=table))
    batch = NS(req_pool_indices=slots.new_tensor([1]), seq_lens=slots.new_tensor([96]))
    request = NS(visual_positions=tuple(range(96)), route_positions=None, route_query=keys.new_ones((4, 8)))
    route = VisualRoute.parse("attention:4:0")
    dense = NativeVisualRouter(route, 0, "triton")
    fused = NativeVisualRouter(route, 0, "triton", fused=True)
    dense.scale = fused.scale = 1. / 96.
    expected = dense.select_batch(runner, batch, [request])

    def unexpected_logits(*_args):
        pytest.fail("clear fused route materialized the per-head logits")

    monkeypatch.setattr(kernel, "paged_visual_logits", unexpected_logits)
    selected = fused.select_batch(runner, batch, [request])
    assert torch.equal(selected, expected)
    assert selected.cpu().tolist() == [list(range(72, 96))]
    assert (fused.fused_groups, fused.fused_fallback_groups) == (1, 0)

    # Identical visual logits fall back to the established stable tie-break.
    monkeypatch.undo()
    request.route_query.zero_()
    selected = fused.select_batch(runner, batch, [request])
    assert selected.cpu().tolist() == [list(range(24))]
    assert (fused.fused_groups, fused.fused_fallback_groups) == (1, 1)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("layout", ["nhd", "hnd"])
def test_triton_route_logits_match_grouped_gathered_reference(layout):
    from vlm_dflash.serving._sglang_visual_route_triton import paged_visual_logits, paged_visual_scores

    rng = torch.Generator(device="cuda").manual_seed(11)
    if layout == "nhd":
        keys = torch.randn((12, 16, 2, 80), device="cuda", dtype=torch.bfloat16, generator=rng)
    else:
        keys = torch.randn((12, 2, 16, 80), device="cuda", dtype=torch.bfloat16, generator=rng).transpose(1, 2)
    q = torch.randn((3, 8, 80), device="cuda", dtype=torch.bfloat16, generator=rng)
    slots = torch.arange(48, device="cuda").repeat(3, 1) + torch.tensor([[16], [70], [123]], device="cuda")
    slots[0, -1] = -1
    slots[1, -9:] = -1
    slots[2].fill_(-1)
    scale = 80 ** -0.5
    actual = paged_visual_logits(q, keys, slots, scale)
    safe = slots.clamp_min(0)
    gathered = keys[safe // 16, safe % 16].float().permute(0, 2, 3, 1)
    expected = (q.float().reshape(3, 2, 4, 80) @ gathered).reshape(3, 8, 48) * scale
    expected = expected.masked_fill(slots[:, None, :] < 0, -torch.inf)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    expected_scores = expected.softmax(-1).nan_to_num_(0.).mean(1).masked_fill_(slots < 0, -torch.inf)
    scores = paged_visual_scores(q, keys, slots, scale)
    torch.testing.assert_close(scores, expected_scores, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture"),
)])
def test_graph_query_buffer_discards_padding_and_rejected_rows_across_replays(device):
    class Attention(torch.nn.Module):
        scaling = 0.5
        head_dim = 2
        tp_q_head_num = 1

        def forward(self, query, key, value, batch):
            return query

    attn = Attention()
    router = NativeVisualRouter(VisualRoute.parse("attention:32:0"), 0)
    verify = NS(is_target_verify=lambda: True)
    graph = NS(max_bs=4, bs=4, captured_req_width=3, ragged_verify_mode=False,
               enable_two_batch_overlap=False, enable_pdmux=False, raw_num_token=9)
    runner = NS(dtype=torch.float32, device=device, capture_head_hooks=[], capture_tail_hooks=[],
                decode_cuda_graph_runner=graph)
    graph.model_runner = runner
    graph_mode = True
    values = torch.arange(24., device=device).view(12, 2)
    replay = None

    def forward(batch):
        if graph_mode:
            if replay is None:
                router.graph_queries.copy_(values.unsqueeze(1))
            else:
                replay.replay()
        else:
            attn(values[:9], None, None, batch)
        return NS(can_run_graph=graph_mode)

    runner.forward = forward
    router.install(NS(attn=attn), target_runner=runner, block_size=3)
    padded = NS(forward_mode=verify, batch_size=4)
    def capture_forward():
        runner.capture_head_hooks[0](graph, padded)
        attn(values, None, None, padded)
        runner.capture_tail_hooks[0](graph, None, padded, 12)

    capture_forward()
    if device == "cuda":
        replay = torch.cuda.CUDAGraph()
        with torch.cuda.graph(replay):
            capture_forward()
    pointer = router.graph_queries.data_ptr()

    actual = NS(forward_mode=verify, batch_size=3)
    previous = None
    for replays in (1, 2):
        values.add_(100)
        runner.forward(actual)
        if previous is not None:
            torch.testing.assert_close(*previous)
        got = router.take(torch.tensor([1, 2, 3], device=device), 3, 3)
        torch.testing.assert_close(got[:, 0], values[[0, 4, 8]])
        previous = got, got.clone()
        assert router.graph_queries.data_ptr() == pointer and router.graph_forwards == replays
    graph_mode = False
    values.add_(100)
    runner.forward(actual)
    torch.testing.assert_close(router.take(torch.tensor([3, 2, 1], device=device), 3, 3)[:, 0], values[[2, 4, 6]])
    graph_mode = True
    graph.bs = 3
    with pytest.raises(RuntimeError, match="captured"):
        runner.forward(actual)
