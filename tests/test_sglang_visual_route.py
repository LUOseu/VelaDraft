from types import SimpleNamespace as NS

import pytest
import torch

from vlm_dflash.serving._sglang_visual_route import (
    committed_query_rows, NativeVisualRouter, PageRouteState, select_visual_positions, VisualRoute,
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


def test_compact_verify_graph_query_survives_native_routing_wrapper(monkeypatch):
    from vlm_dflash.serving._sglang_verify_budget import PackedRows

    router = NativeVisualRouter(VisualRoute.parse("page-summary:32"), 0)
    attention = torch.nn.Identity()
    attention.scaling, attention.head_dim, attention.tp_q_head_num = 1., 1, 1
    layout = PackedRows.make((4,) * 16, 8, "cpu")
    compact = torch.arange(64, dtype=torch.float32).view(-1, 1, 1)

    def compact_forward(_batch):
        router.pending = (True, compact)
        return NS(can_run_graph=True)

    runner = NS(forward=compact_forward, capture_head_hooks=[], capture_tail_hooks=[], decode_cuda_graph_runner=NS())
    router.install(NS(attn=attention), target_runner=runner, block_size=8, dual_graph=True)
    monkeypatch.setattr(router, "_publish_graph_query", lambda *_: setattr(router, "pending", (True, torch.zeros(128, 1, 1))))
    mode = NS(is_decode=lambda: False, is_target_verify=lambda: True)
    runner.forward(NS(forward_mode=mode, batch_size=16))
    got = router.take(torch.full((16,), 2), 8, 16, packed=layout)
    torch.testing.assert_close(got, compact[1::4])


def test_page_route_config_uses_stride_budget_and_validates_refresh_parameters():
    route = VisualRoute.parse("page-summary:32")
    assert route.budget(37_632) == 1_176
    assert route.layer is None
    assert (route.summary.page_size, route.summary.refresh_rounds, route.summary.sink_tokens) == (32, 8, 4)

    route = VisualRoute.parse("page-summary:32::64:4:-1")
    assert route.layer is None
    assert (route.summary.page_size, route.summary.refresh_rounds, route.summary.cosine_threshold) == (64, 4, -1)
    for invalid in ("page-summary:0", "page-summary:32:-1", "page-summary:32:1:16",
                    "page-summary:32:1:32:0", "page-summary:32:1:32:8:nan", "stride:32:1"):
        with pytest.raises(ValueError, match="VELA_SGLANG_VISUAL_ROUTE"):
            VisualRoute.parse(invalid)


@pytest.mark.parametrize(("route_setting", "refresh_rounds"), [
    ("page-summary:8:0:64", 1),
    ("page-summary:8:0:64:8:0.8:cooldown", 8),
])
def test_page_route_matches_dense_summaries_across_fragmented_hnd_pages_and_request_order(route_setting, refresh_rounds):
    from vlm_dflash.page_summary_route import VisualPageSummary

    queries = torch.Generator().manual_seed(42)
    physical_page_size, capacity = 4, 4400
    keys = torch.randn(capacity + physical_page_size, 2, 4, generator=queries, dtype=torch.bfloat16)
    pages = keys.unflatten(0, (-1, physical_page_size)).transpose(1, 2).contiguous()
    pool = NS(get_kv_buffer=lambda _layer: (pages, pages), kv_cache_layout="hnd",
              size=capacity, page_size=physical_page_size)
    tokens = torch.zeros(4, 4300, dtype=torch.long)
    long_positions = torch.arange(3, 4150)
    short_positions = 2 * torch.arange(1, 67)
    slots = torch.randperm(capacity, generator=queries) + physical_page_size
    tokens[1, long_positions] = slots[:long_positions.numel()]
    tokens[2, short_positions] = slots[-short_positions.numel():]
    tokens[1, long_positions[1]] = 0
    tokens[1, long_positions[-1]] = tokens[1, long_positions[0]]
    runner = NS(token_to_kv_pool=pool, req_to_token_pool=NS(req_to_token=tokens))
    batch = NS(req_pool_indices=torch.tensor([2, 3, 1]), seq_lens=torch.tensor([135, 4, 4151]))
    batch.reqs = [NS(origin_input_ids=range(length)) for length in batch.seq_lens.tolist()]
    requests = [NS(visual_positions=tuple(positions.tolist()), prefix_len=length, page_route=None)
                for positions, length in zip((short_positions, torch.empty(0), long_positions), batch.seq_lens.tolist())]
    route = VisualRoute.parse(route_setting)
    router = NativeVisualRouter(route, 0)
    router.scale = 0.5
    q = torch.randn(3, 4, 4, generator=queries, dtype=torch.bfloat16)
    router.prefill_page_summaries(runner, batch, requests, q)

    short_summary = VisualPageSummary.from_keys(keys[tokens[2, short_positions]], short_positions, page_size=64)
    visible = torch.cat((long_positions[:1], long_positions[2:-1]))
    long_summary = VisualPageSummary.from_keys(keys[tokens[1, visible]], visible, page_size=64)
    short_budget = route.budget(short_positions.numel())
    long_budget = route.budget(long_positions.numel())

    # The native scheduler can reorder entries between prefill and commits.
    for _ in range(refresh_rounds):
        router.commit_page_queries([requests[2], requests[0]], torch.stack((-q[2], q[0])), [2, 2])
    got = router.select_batch(runner, batch, requests)
    torch.testing.assert_close(got[0, :short_budget], short_summary.select(q[0], short_budget, scale=0.5))
    assert (got[0, short_budget:] == -1).all() and (got[1] == -1).all()
    torch.testing.assert_close(got[2], long_summary.select(-q[2], long_budget, scale=0.5))
    assert router.summary_builds == 2
    assert router.summary_key_rows == short_positions.numel() + visible.numel()
    assert router.calls == 3 and router.summary_refreshes["cosine"] == 1


def test_interval_only_route_ignores_rejections_and_query_changes_until_eighth_round(monkeypatch):
    route = VisualRoute.parse("page-summary:32:33:64:8:-1:interval")
    router = NativeVisualRouter(route, 33)
    state = NS(reference_query=torch.ones(1, 2), rounds_since_refresh=0)
    request = NS(page_route=state)
    query = -torch.ones(1, 1, 2)
    selected = []
    monkeypatch.setattr(router, "_select_page_route", lambda *_: selected.append(True))
    for _ in range(7):
        router.commit_page_queries([request], query, [1])
    assert not selected
    router.commit_page_queries([request], query, [1])
    assert len(selected) == 1
    assert router.summary_refreshes == {"interval": 1, "acceptance": 0, "cosine": 0}
    assert state.rounds_since_refresh == 0
    with pytest.raises(ValueError, match="VELA_SGLANG_VISUAL_ROUTE"):
        VisualRoute.parse("page-summary:32:33:64:8:0.4:interval")


def test_cooldown_page_route_config_requires_eight_rounds_and_an_explicit_drift_threshold():
    route = VisualRoute.parse("page-summary:32:33:64:8:0.8:cooldown")
    assert route.budget(37_632) == 1_176
    stats = NativeVisualRouter(route, 33).page_summary_stats()
    assert not stats["refresh_on_acceptance"]
    assert stats["cooldown_min_rounds"] == 8
    assert stats["cooldown_max_rounds"] == 16
    assert stats["cooldown_ema_alpha"] == 0.25
    for invalid in (
        "page-summary:32:cooldown", "page-summary:32:33:64:7:0.8:cooldown",
        "page-summary:32:33:64:8:-1:cooldown", "attention:32:33:cooldown",
        "page-summary:32:33:64:8:-1:interval:cooldown",
    ):
        with pytest.raises(ValueError, match="VELA_SGLANG_VISUAL_ROUTE"):
            VisualRoute.parse(invalid)


def test_cooldown_uses_smoothed_drift_after_eight_rounds_and_forces_at_sixteen(monkeypatch):
    router = NativeVisualRouter(VisualRoute.parse("page-summary:32:33:64:8:0.8:cooldown"), 33)
    steady_query = torch.tensor([[1.0, 0.0]])
    moved_query = torch.tensor([[0.0, 1.0]])
    stable = NS(page_route=PageRouteState(None, torch.tensor([1]), steady_query.clone()))
    moving = NS(page_route=PageRouteState(None, torch.tensor([2]), steady_query.clone()))
    unscored = NS(page_route=PageRouteState(None, torch.tensor([3]), None))
    refreshed = []
    monkeypatch.setattr(router, "_select_page_route", lambda state, query, _: refreshed.append((state, query.clone())))

    for _ in range(7):
        router.commit_page_queries([stable, moving, unscored],
                                   torch.stack((steady_query, steady_query, moved_query)), [1, 1, 1])
    router.commit_page_queries([moving, stable], torch.stack((moved_query, steady_query)), [1, 1])
    assert not refreshed
    torch.testing.assert_close(moving.page_route.ema_query, torch.tensor([[0.75, 0.25]]))
    router.commit_page_queries([stable, moving], torch.stack((steady_query, moved_query)), [1, 1])
    assert len(refreshed) == 1 and refreshed[0][0] is moving.page_route
    torch.testing.assert_close(refreshed[0][1], moved_query)
    assert moving.page_route.rounds_since_refresh == 0
    assert unscored.page_route.rounds_since_refresh == 0

    for _ in range(6):
        router.commit_page_queries([moving, stable], torch.stack((steady_query, steady_query)), [1, 1])
    assert len(refreshed) == 1
    router.commit_page_queries([stable, moving], torch.stack((steady_query, steady_query)), [1, 1])
    assert len(refreshed) == 2 and refreshed[1][0] is stable.page_route
    assert stable.page_route.rounds_since_refresh == 0
    router.commit_page_queries([moving], steady_query[None], [1])
    assert len(refreshed) == 3 and refreshed[2][0] is moving.page_route
    assert router.summary_refreshes == {"interval": 1, "acceptance": 0, "cosine": 2}


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
def test_cooldown_keeps_one_round_ema_and_reference_independent_of_reused_query_buffer(monkeypatch, device):
    router = NativeVisualRouter(VisualRoute.parse("page-summary:32:33:64:8:0.8:cooldown"), 33)
    reference = torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16, device=device)
    state = PageRouteState(None, torch.tensor([1], device=device), reference.clone())
    request = NS(visual_positions=(1, 2), page_route=state)
    refreshed = []
    monkeypatch.setattr(router, "_select_page_route", lambda *_: refreshed.append(True))
    queries = torch.tensor([[[0.0, 1.0]]], dtype=torch.bfloat16, device=device)
    router.commit_page_queries([request], queries, [1])
    queries.zero_()
    torch.testing.assert_close(state.ema_query, torch.tensor([[0.75, 0.25]], device=device))
    torch.testing.assert_close(state.reference_query, reference)

    # Exact AR does not consume a speculative round or override its cooldown.
    for _ in range(18):
        router.defer_page_queries([request], queries)
    router.select_batch(None, NS(seq_lens=torch.tensor([12], device=device)), [request])
    assert not refreshed and state.rounds_since_refresh == 1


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
@pytest.mark.parametrize("route", ["attention:32:0", "page-summary:32:0", "page-summary:32:0:64:8:0.8:cooldown"])
def test_graph_query_buffer_discards_padding_and_rejected_rows_across_replays(device, route):
    class Attention(torch.nn.Module):
        scaling = 0.5
        head_dim = 2
        tp_q_head_num = 1

        def forward(self, query, key, value, batch):
            return query

    attn = Attention()
    router = NativeVisualRouter(VisualRoute.parse(route), 0)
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


def test_exact_ar_graph_publishes_only_live_decode_queries():
    class Attention(torch.nn.Module):
        scaling = 0.5
        head_dim = 1
        tp_q_head_num = 1

        def forward(self, query, key, value, batch):
            return query

    attn = Attention()
    router = NativeVisualRouter(VisualRoute.parse("page-summary:32:0"), 0)
    decode = NS(is_decode=lambda: True, is_target_verify=lambda: False)
    verify = NS(is_decode=lambda: False, is_target_verify=lambda: True)
    graph = NS(max_bs=4, bs=4, captured_req_width=1, ragged_verify_mode=False,
               enable_two_batch_overlap=False, enable_pdmux=False, raw_num_token=3)
    runner = NS(dtype=torch.float32, device="cpu", capture_head_hooks=[], capture_tail_hooks=[],
                decode_cuda_graph_runner=graph)
    graph.model_runner = runner
    queries = torch.arange(4.).view(-1, 1)

    def replay(batch):
        router.graph_queries.copy_(queries.unsqueeze(1))
        return NS(can_run_graph=True)

    runner.forward = replay
    router.install(NS(attn=attn), target_runner=runner, block_size=8, exact_ar_graph=True)
    captured = NS(forward_mode=decode, batch_size=4)
    runner.capture_head_hooks[0](graph, captured)
    attn(queries, None, None, captured)
    runner.capture_tail_hooks[0](graph, None, captured, 4)
    assert router.graph_queries.shape == (4, 1, 1)

    queries.add_(100)
    runner.forward(NS(forward_mode=decode, batch_size=3))
    actual = router.take(torch.ones(3, dtype=torch.long), 1, 3)
    torch.testing.assert_close(actual, queries[:3, None])
    assert router.graph_forwards == router.graph_padded_forwards == 1

    # A speculative verification graph has a separate query-capture path.
    runner.forward(NS(forward_mode=verify, batch_size=3))
    assert router.pending is None
    assert router.graph_forwards == 1


def test_ar_defers_page_selection_until_proposal_resume(monkeypatch):
    from vlm_dflash.serving._sglang_visual_route import PageRouteState

    router = NativeVisualRouter(VisualRoute.parse("page-summary:32:33:64:8:-1:interval"), 33)
    state = PageRouteState(None, torch.tensor([1]), torch.tensor([[1.0]]))
    request = NS(visual_positions=(1, 2), page_route=state)
    selected = []
    monkeypatch.setattr(router, "_select_page_route", lambda _, query, __: selected.append(query.item()))
    graph_output = torch.tensor([[[5.0]]])
    router.defer_page_queries([request], graph_output)
    graph_output.fill_(7)
    router.defer_page_queries([request], graph_output)
    graph_output.zero_()
    assert not selected
    router.select_batch(None, NS(seq_lens=torch.tensor([12])), [request])
    router.select_batch(None, NS(seq_lens=torch.tensor([12])), [request])
    assert selected == [7.0]
    assert state.rounds_since_refresh == 0 and router.summary_refreshes["resume"] == 1


def test_ar_defers_initial_page_summary_until_first_proposal(monkeypatch):
    from vlm_dflash.serving._sglang_visual_route import PageRouteState

    router = NativeVisualRouter(VisualRoute.parse("page-summary:32:33:64:8:-1:interval"), 33)
    request = NS(visual_positions=(1, 2), page_route=None, route_query=None)
    observed = []

    def build(_, __, entries, queries):
        entry, = entries
        query, = queries
        observed.append(query.item())
        entry.page_route = PageRouteState(None, torch.tensor([1]), query)

    monkeypatch.setattr(router, "prefill_page_summaries", build)
    live_query = torch.tensor([[[5.0]]])
    router.defer_page_queries([request], live_query)
    live_query.fill_(7)
    router.defer_page_queries([request], live_query)
    live_query.zero_()
    assert request.page_route is None and not observed
    batch = NS(seq_lens=torch.tensor([12]))
    torch.testing.assert_close(router.select_batch(None, batch, [request]), torch.tensor([[1]]))
    assert observed == [7.0]
    assert request.route_query is None


def test_opt_in_route_digest_tracks_selected_positions_for_reporting(monkeypatch):
    from types import SimpleNamespace

    route = VisualRoute.parse("page-summary:32:0")
    router = NativeVisualRouter(route, 0, trace_selection=True)
    selection = [torch.tensor([1, 3])]
    monkeypatch.setattr(router, "select", lambda *args: selection[0])
    request = SimpleNamespace(visual_positions=(1, 3, 5), page_route=PageRouteState(None, None, None))
    batch = SimpleNamespace(seq_lens=torch.tensor([40]))
    assert torch.equal(router.select_batch(None, batch, [request]), selection[0][None])
    first = router.page_summary_stats()["selected_position_digests"]
    selection[0] = torch.tensor([1, 5])
    router.select_batch(None, batch, [request])
    assert router.page_summary_stats()["selected_position_digests"] != first
    assert "selected_position_digests" not in NativeVisualRouter(route, 0).page_summary_stats()
