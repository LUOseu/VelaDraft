"""Exercise the pinned worker hooks with CPU tensors and a stock-shaped handoff."""

import sys
from types import ModuleType
from types import SimpleNamespace as NS

import pytest
import torch
from torch.nn import functional as F

from vlm_dflash.serving.sglang_worker import (
    _AcceptedTextKV,
    _layer_mapping,
    _VelaWorker,
)


class _Request:
    def __init__(self, row, length, *, multimodal_inputs=None):
        self.rid = f"request-{row}"
        self.kv = NS(req_pool_idx=row)
        self.origin_input_ids = [0] * length
        self.multimodal_inputs = multimodal_inputs


class _RequestPool:
    def __init__(self, table):
        self.req_to_token = table
        self.free_slots = []

    def free(self, req):
        assert req.kv.req_pool_idx is not None
        self.free_slots.append(req.kv.req_pool_idx)
        req.kv.req_pool_idx = None


def _vision_request(row):
    mrope = torch.tensor([[0, 1, 1, 3, 4, 5], [0, 1, 2, 3, 4, 5], [0, 2, 1, 3, 4, 5]])
    media = NS(is_image=lambda: True, is_video=lambda: False, offsets=[(1, 2)])
    return _Request(
        row,
        6,
        multimodal_inputs=NS(
            mm_items=[media],
            mrope_positions=mrope,
            mrope_position_delta=torch.tensor([[-2]]),
        ),
    )


class _Draft:
    def __init__(self):
        self.projected_inputs = []
        self.attn = NS(forward=None)
        self.layers = [
            NS(
                self_attn=NS(
                    kv_proj_only=lambda hidden: (hidden.clone(), hidden + 100),
                    apply_k_norm=lambda x: x,
                    apply_k_rope=lambda pos, k: k + pos[:, None],
                    num_kv_heads=1,
                    head_dim=2,
                    num_heads=1,
                    scaling=0.5,
                    attn=self.attn,
                )
            )
        ]

    def project_target_hidden(self, hidden):
        self.projected_inputs.append(hidden[:, 0].tolist())
        return hidden

    def prepare_context_hidden_for_kv(self, layer, hidden):
        return hidden

    def __call__(self, input_ids, positions, forward_batch, input_embeds):
        self.positions = positions.clone()
        hidden = self.attn.forward(
            input_embeds, input_embeds, input_embeds, forward_batch
        )
        return NS(hidden_states=hidden)


def _hidden(rows, *, device="cpu", dtype=torch.float64):
    return torch.tensor(rows, dtype=dtype, device=device)[:, None].expand(-1, 2)


def _batch(reqs, lengths, *, prefixes=None, extends=False, device="cpu"):
    rows = torch.tensor([req.kv.req_pool_idx for req in reqs])
    return NS(
        reqs=reqs,
        req_pool_indices=rows.to(device),
        req_pool_indices_cpu=rows,
        seq_lens=torch.tensor(lengths, device=device),
        prefix_lens=prefixes,
        extend_lens=[length - start for length, start in zip(lengths, prefixes)]
        if prefixes is not None
        else None,
        forward_mode=NS(is_extend=lambda: extends, is_idle=lambda: False),
        is_extend_in_batch=False,
        sampling_info=NS(is_all_greedy=True),
    )


def _target_runner(*, device="cpu", dtype=torch.float64):
    table = torch.zeros((6, 16), dtype=torch.long)
    table[3, :8] = torch.tensor([4, 9, 13, 5, 6, 7, 18, 19])
    table[1, :5] = torch.tensor([12, 15, 16, 17, 21])
    table = table.to(device)
    keys = torch.zeros((24, 1, 2), dtype=dtype)
    values = torch.zeros_like(keys)
    keys[9, 0] = torch.tensor([0.6, 0.1])
    keys[13, 0] = torch.tensor([0.1, 0.5])
    values[9, 0] = torch.tensor([4.0, 2.0])
    values[13, 0] = torch.tensor([7.0, 6.0])
    keys, values = keys.to(device), values.to(device)
    return NS(
        dtype=dtype,
        is_draft_worker=False,
        req_to_token_pool=_RequestPool(table),
        kv_index_translator=NS(req_to_token=table, needs_read_translate=False),
        token_to_kv_pool=NS(
            page_size=4,
            size=20,
            start_layer=0,
            layer_num=1,
            dtype=keys.dtype,
            store_dtype=keys.dtype,
            kv_cache_layout="nhd",
            is_quantized_kv_cache=False,
            get_kv_buffer=lambda layer_index: (keys, values),
        ),
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available() or torch.version.hip is not None,
                reason="requires NVIDIA CUDA",
            ),
        ),
    ],
)
def test_chunked_prefill_and_verify_store_exactly_the_text_rows(device):
    draft = _Draft()
    cache = _AcceptedTextKV(draft)
    dtype = torch.float32 if device == "cuda" else torch.float64

    def hidden(rows):
        return _hidden(rows, device=device, dtype=dtype)

    vision, text = _vision_request(3), _Request(1, 2)
    cache.prefill(
        _batch([vision, text], [3, 2], prefixes=[0, 0]), hidden([0, 98, 99, 10, 11]), 5
    )
    cache.prefill(_batch([vision], [6], prefixes=[3]), hidden([3, 4, 5, 88]), 3)
    # The two target blocks are padded to the same width. Only the already
    # verified input prefix in each block becomes visible in the next proposal.
    cache.commit(
        [text, vision],
        hidden([12, 90, 91, 6, 7, 92]),
        torch.tensor([1, 2], device=device),
        3,
    )
    assert draft.projected_inputs == [[0, 10, 11], [3, 4, 5], [12, 6, 7]]
    assert cache.usage() == {
        "text_tokens": 9,
        "text_kv_bytes": 9 * 2 * 2 * dtype.itemsize,
    }

    target = _target_runner(device=device, dtype=dtype)
    round_ = cache.proposal(
        target, _batch([text, vision], [3, 8], device=device), (0,), 3
    )
    assert round_.borrowed.slots.tolist() == [[-1, -1], [9, 13]]
    key, value = target.token_to_kv_pool.get_kv_buffer(0)
    assert round_.borrowed.pages[0][0].data_ptr() == key.data_ptr()
    assert round_.borrowed.pages[0][1].data_ptr() == value.data_ptr()
    assert round_.rope_deltas.tolist() == [[0], [-2]]

    rng = torch.Generator(device=device).manual_seed(228)
    q, k, v = (
        torch.randn((6, 2), dtype=dtype, device=device, generator=rng) for _ in range(3)
    )
    output = round_.attend(0, q, k, v, draft.layers[0].self_attn)
    expected = []
    for row, (keys, values, visual_slots) in enumerate(
        (
            ([10, 12, 14], [110, 111, 112], []),
            ([0, 6, 8, 10, 10, 12], [100, 103, 104, 105, 106, 107], [9, 13]),
        )
    ):
        sl = slice(3 * row, 3 * (row + 1))
        all_k = torch.cat((hidden(keys), k[sl], key[visual_slots, 0]))
        all_v = torch.cat((hidden(values), v[sl], value[visual_slots, 0]))
        expected.append(F.scaled_dot_product_attention(q[sl], all_k, all_v, scale=0.5))
    tolerance = 1e-5 if device == "cuda" else 1e-12
    torch.testing.assert_close(
        output, torch.cat(expected), rtol=tolerance, atol=tolerance
    )


def test_request_reorder_prefix_checks_and_reuse_after_retraction():
    cache = _AcceptedTextKV(_Draft())
    req = _Request(1, 2)
    cache.prefill(_batch([req], [2], prefixes=[0]), _hidden([10, 11]), 2)
    with pytest.raises(ValueError, match="committed prefix"):
        cache.proposal(_target_runner(), _batch([req], [3]), (0,), 3)
    req.kv.req_pool_idx = None
    cache.release_inactive()
    assert cache.usage() == {"text_tokens": 0, "text_kv_bytes": 0}
    req.kv.req_pool_idx = 3
    with pytest.raises(ValueError, match="missing.*prefix"):
        cache.prefill(_batch([req], [2], prefixes=[1]), _hidden([11]), 1)
    cache.prefill(_batch([req], [2], prefixes=[0]), _hidden([10, 11]), 2)
    assert cache.usage()["text_tokens"] == 2


def test_text_pool_keeps_committed_rows_across_spill_retraction_and_retry(monkeypatch):
    from vlm_dflash.serving._sglang_proposal_graph import ProposalGraph, ProposalGraphConfig

    draft, target = _Draft(), _target_runner()
    worker = object.__new__(_VelaWorker)
    worker.draft_model, worker.draft_model_runner, worker.model_runner = draft, NS(), target
    monkeypatch.setenv("VELA_SGLANG_TEXT_KV_POOL_TOKENS", "5")
    worker._vela_configure((0,))
    worker.alloc_memory_pool(req_to_token_pool=target.req_to_token_pool)
    cache = worker._vela_text
    exact = _AcceptedTextKV(_Draft())
    vision, text = _vision_request(3), _Request(1, 2)
    prefill = _batch([vision, text], [6, 2], prefixes=[0, 0])
    context = _hidden([0, 98, 99, 3, 4, 5, 10, 11])
    for store in (cache, exact):
        store.prefill(prefill, context, 8)
    assert cache.usage()["text_kv_resident_tokens"] == 5
    assert cache.usage()["text_kv_spill_tokens"] == 1

    verify_hidden = _hidden([12, 90, 91, 6, 7, 92])
    counts = torch.tensor([1, 2])
    attention = draft.layers[0].self_attn
    project = attention.kv_proj_only

    def fail(_):
        raise RuntimeError("projection failed")

    monkeypatch.setattr(attention, "kv_proj_only", fail)
    with pytest.raises(RuntimeError, match="projection failed"):
        cache.commit([text, vision], verify_hidden, counts, 3)
    assert [cache.requests[req].prefix_len for req in (text, vision)] == [2, 6]
    assert cache.usage()["text_kv_spill_tokens"] == 1
    monkeypatch.setattr(attention, "kv_proj_only", project)
    for store in (cache, exact):
        store.commit([text, vision], verify_hidden, counts, 3)
    assert cache.usage()["text_tokens"] == 9
    assert cache.usage()["text_kv_spill_tokens"] == 4
    assert cache.usage()["text_kv_pool_bytes"] == 5 * 2 * 2 * 8
    assert draft.projected_inputs[-1] == [12, 6, 7]

    def check_proposal(requests, seq_lens):
        batch = _batch(requests, seq_lens)
        round_ = cache.proposal(target, batch, (0,), 3)
        reference = exact.proposal(target, batch, (0,), 3)
        embeds = _hidden(list(range(1, 1 + 3 * len(requests))))
        positions = torch.arange(embeds.size(0))
        config = ProposalGraphConfig((len(requests),), 8, 4)
        graph = ProposalGraph(config, round_, embeds, positions, draft)
        graph.stage(round_, embeds, positions)
        eager = reference.attend(0, embeds, embeds, embeds, attention)
        torch.testing.assert_close(round_.attend(0, embeds, embeds, embeds, attention), eager)
        for row, request in enumerate(reference.requests):
            staged = graph.local[:, row, :, :request.text_tokens]
            torch.testing.assert_close(staged, torch.cat(request.chunks, dim=2))

    check_proposal([text, vision], [3, 8])
    target.req_to_token_pool.free(vision)
    exact.release_inactive()
    assert cache.usage()["text_kv_resident_tokens"] == 1
    assert cache.usage()["text_kv_spill_tokens"] == 2
    check_proposal([text], [3])
    assert cache.usage()["text_kv_spill_tokens"] == 0
    assert cache.usage()["text_kv_recovered_tokens_total"] == 2

    vision.kv.req_pool_idx = 3
    positions = vision.multimodal_inputs.mrope_positions
    vision.multimodal_inputs.mrope_positions = torch.cat((positions, torch.arange(4, 6).expand(3, -1)), dim=1)
    retried = _batch([vision], [8], prefixes=[0])
    for store in (cache, exact):
        store.prefill(retried, _hidden([0, 98, 99, 3, 4, 5, 6, 7]), 8)
    check_proposal([vision, text], [8, 3])
    worker.note_request_finished(rid=vision.rid, natural_stop=True)
    assert cache.usage()["text_tokens"] == 3 and cache.usage()["text_kv_spill_tokens"] == 0
    worker.clear_cache_pool()
    assert cache.usage()["text_tokens"] == cache.usage()["text_kv_resident_tokens"] == 0
    assert cache.usage()["text_kv_pool_bytes"] == 5 * 2 * 2 * 8


@pytest.fixture
def native_worker(monkeypatch):
    import vlm_dflash.serving.sglang_worker as bridge

    monkeypatch.setattr(
        bridge,
        "_runner_output",
        lambda logits_output: NS(logits_output=logits_output, can_run_graph=False),
    )

    class Stock:
        def forward_batch_generation(self, batch, **kwargs):
            self.phases.append(
                "stock prefill" if batch.forward_mode.is_extend() else "stock draft"
            )
            if batch.forward_mode.is_extend():
                self._append_target_hidden_to_draft_kv_by_loc(
                    target_hidden=_hidden([0, 98, 99, 3, 4, 5]),
                    cache_loc=torch.arange(6),
                    positions=torch.arange(6),
                    extend_lens=torch.tensor([6]),
                )
                return "stock prefill result"
            proposal = self.draft_model_runner.forward(
                NS(
                    input_ids=torch.tensor([19, 0, 0]),
                    positions=torch.arange(6, 9),
                    input_embeds=_hidden([0.1, 0.2, 0.3]),
                )
            )
            assert proposal.logits_output.hidden_states.shape == (3, 2)
            assert proposal.can_run_graph is False
            self.phases.append("stock verify and accept")
            self._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=_hidden([6, 9, 8]),
                cache_loc=torch.tensor([21, 22, 23]),
                positions=torch.arange(6, 9),
                commit_lens=torch.tensor([1]),
            )
            return ("stock decode result", proposal.logits_output.hidden_states)

    class Worker(_VelaWorker, Stock):
        def __init__(self):
            self.phases = []
            self.block_size = 3
            self.model_runner = _target_runner()
            self.draft_model = _Draft()
            self.draft_model_runner = NS()
            self._vela_configure((0,))

    worker = Worker()
    worker.alloc_memory_pool(req_to_token_pool=worker.model_runner.req_to_token_pool)
    return worker


def test_native_worker_handoff_uses_proposal_and_stock_verify_result(native_worker):
    import vlm_dflash.serving.sglang_worker as bridge

    worker = native_worker
    assert worker.draft_model_runner.token_to_kv_pool is None
    assert (
        worker.draft_model_runner.kv_index_translator
        is worker.model_runner.kv_index_translator
    )
    vision = _vision_request(3)
    assert (
        worker.forward_batch_generation(
            _batch([vision], [6], prefixes=[0], extends=True)
        )
        == "stock prefill result"
    )
    result, first = worker.forward_batch_generation(_batch([vision], [6]))
    assert result == "stock decode result"
    assert first.isfinite().all()
    assert worker.draft_model.positions.tolist() == [4, 5, 6]
    assert worker.phases == ["stock prefill", "stock draft", "stock verify and accept"]
    assert worker.draft_model.projected_inputs == [[0, 3, 4, 5], [6]]
    assert worker.vela_cache_usage["text_tokens"] == 5
    assert worker.vela_cache_usage["text_kv_bytes"] == 5 * 2 * 2 * 8
    assert worker.vela_cache_usage["stock_draft_kv_pool_bytes"] == 0

    def internal_state(scheduler, request):
        return NS(internal_state={"native_value": 42})

    scheduler = NS(model_worker=worker)
    data = bridge._runtime_state(internal_state, scheduler, None).internal_state
    assert data["native_value"] == 42
    stats = data["velaserve"]
    assert stats["proposal_calls"] == stats["max_proposal_batch"] == 1
    assert stats["peak_proposal_borrowed_visual_tokens"] == 2
    assert stats["peak_proposal_text_tokens"] == 4
    assert stats["borrowed_pages_alias_target_storage"] is True
    assert stats["stock_draft_kv_pool_allocated"] is False
    assert stats["live_requests"] == 1

    worker.note_request_finished(rid=vision.rid, natural_stop=True)
    assert worker.vela_cache_usage["text_kv_bytes"] == 0
    released = bridge._runtime_state(internal_state, scheduler, None).internal_state["velaserve"]
    assert released["live_requests"] == 0 and released["text_kv_bytes"] == 0
    assert released["peak_proposal_borrowed_visual_tokens"] == 2
    scheduler.model_worker = object()
    assert bridge._runtime_state(internal_state, scheduler, None).internal_state == {"native_value": 42}


def test_pavb_worker_keeps_nonspatial_text_coordinates_and_native_visual_query(native_worker):
    worker = native_worker
    pavb = {"mode": "cross_head", "target_layer_ids": [0], "separate_query": True}
    worker.draft_model.config = NS(dflash_config={"pavb": pavb})
    worker._vela_configure((0,))
    vision = _vision_request(3)
    vision.multimodal_inputs.mrope_positions[:, 3:] -= 2

    worker.forward_batch_generation(_batch([vision], [6], prefixes=[0], extends=True))
    worker.forward_batch_generation(_batch([vision], [6]))

    assert worker.draft_model.positions.tolist() == [[6, 7, 8], [4, 5, 6]]
    chunks = worker._vela_text.requests[vision].chunks
    assert chunks[0][0, 0, :, 0, 0].tolist() == [0, 6, 8, 10]
    assert chunks[1][0, 0, :, 0, 0].tolist() == [12]
    assert worker.vela_runtime_stats["pavb"] == pavb
    assert worker.vela_cache_usage["draft_visual_kv_bytes"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA Graph")
def test_native_proposal_graph_rebinds_rows_and_growing_text(native_worker, monkeypatch):
    worker = native_worker
    monkeypatch.setenv("VELA_SGLANG_PROPOSAL_GRAPH_BATCHES", "2")
    monkeypatch.setenv("VELA_SGLANG_PROPOSAL_GRAPH_TEXT", "6")
    monkeypatch.setenv("VELA_SGLANG_PROPOSAL_GRAPH_VISUAL", "4")
    device, dtype = "cuda", torch.float32

    class DraftWithInPlaceResidual(_Draft):
        def __call__(self, input_ids, positions, forward_batch, input_embeds):
            result = super().__call__(input_ids, positions, forward_batch, input_embeds)
            input_embeds.add_(10)
            result.hidden_states = result.hidden_states + positions[:, None] * 0.02
            return result

    worker.draft_model = DraftWithInPlaceResidual()
    worker.model_runner = _target_runner(device=device, dtype=dtype)
    worker._vela_configure((0,))
    worker.alloc_memory_pool(req_to_token_pool=worker.model_runner.req_to_token_pool)
    cache = worker._vela_text
    vision, text = _vision_request(3), _Request(1, 2)

    def hidden(rows):
        return _hidden(rows, device=device, dtype=dtype)

    cache.prefill(
        _batch([vision, text], [6, 2], prefixes=[0, 0], device=device),
        hidden([0, 98, 99, 3, 4, 5, 10, 11]), 8,
    )

    def compare(requests, lengths):
        batch = _batch(requests, lengths, device=device)
        rows = len(requests) * 3
        inputs = NS(
            positions=torch.tensor(lengths, device=device)[:, None] + torch.arange(3, device=device),
            input_ids=torch.zeros(rows, device=device, dtype=torch.long),
            input_embeds=hidden([0.2, 0.3, 0.4, 0.6, 0.7, 0.8][:rows]).contiguous(),
        )
        round_ = cache.proposal(worker.model_runner, batch, (0,), 3)
        worker._vela_round = round_
        expected = worker.draft_model(
            inputs.input_ids, (inputs.positions + round_.rope_deltas).flatten(), inputs, inputs.input_embeds.clone(),
        ).hidden_states.clone()
        worker._vela_batch = batch
        actual = worker._vela_forward(inputs).logits_output.hidden_states
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return actual.clone()

    before = compare([vision, text], [6, 2])
    cache.commit([vision, text], hidden([6, 7, 91, 12, 92, 93]), torch.tensor([2, 1], device=device), 3)
    table = worker.model_runner.req_to_token_pool.req_to_token
    table[3, 1:3] = torch.tensor([18, 19], device=device)
    after = compare([text, vision], [3, 8])
    assert not torch.equal(before, after)
    stats = worker.vela_runtime_stats["proposal_graph"]
    assert (stats["captures"], stats["replays"], stats["eager_fallbacks"]) == (1, 2, 0)

    worker.model_runner = _target_runner(device=device, dtype=dtype)
    compare([text, vision], [3, 8])
    assert worker.vela_runtime_stats["proposal_graph"]["captures"] == 2
    cache.commit([vision, text], hidden([8, 91, 92, 13, 93, 94]), torch.tensor([1, 1], device=device), 3)
    compare([vision, text], [9, 4])
    stats = worker.vela_runtime_stats["proposal_graph"]
    assert (stats["replays"], stats["eager_fallbacks"]) == (3, 1)
    cache.release_finished(vision.rid)
    reused_row = _Request(3, 2)
    cache.prefill(_batch([reused_row], [2], prefixes=[0], device=device), hidden([31, 32]), 2)
    compare([reused_row, text], [2, 4])
    compare([text], [4])
    stats = worker.vela_runtime_stats["proposal_graph"]
    assert (stats["captures"], stats["replays"], stats["eager_fallbacks"]) == (2, 4, 2)
    worker.clear_cache_pool()
    stats = worker.vela_runtime_stats["proposal_graph"]
    assert stats["resident_batches"] == [] and stats["staging_bytes"] == 0


def test_proposal_graph_policy_requires_positive_unique_batch_sizes():
    from vlm_dflash.serving._sglang_proposal_graph import ProposalGraphConfig

    assert ProposalGraphConfig.from_environment({}) is None
    args = {"VELA_SGLANG_PROPOSAL_GRAPH_BATCHES": "2,1", "VELA_SGLANG_PROPOSAL_GRAPH_TEXT": "32"}
    graph = ProposalGraphConfig.from_environment(args)
    assert graph.batch_sizes == (1, 2) and graph.text_capacity == 32
    with pytest.raises(ValueError, match="VELA_SGLANG_PROPOSAL_GRAPH_BATCHES"):
        ProposalGraphConfig.from_environment({**args, "VELA_SGLANG_PROPOSAL_GRAPH_BATCHES": "2,2"})
    with pytest.raises(ValueError, match="VELA_SGLANG_PROPOSAL_GRAPH_TEXT"):
        ProposalGraphConfig.from_environment({**args, "VELA_SGLANG_PROPOSAL_GRAPH_TEXT": "-1"})


def test_native_request_pool_release_drops_text_before_another_forward(native_worker):
    worker = native_worker
    pool = worker.model_runner.req_to_token_pool
    free = pool.free
    worker.alloc_memory_pool(req_to_token_pool=pool)
    finished, live = _vision_request(3), _vision_request(1)
    for request in (finished, live):
        worker.forward_batch_generation(_batch([request], [6], prefixes=[0], extends=True))
    assert worker.vela_runtime_stats["live_requests"] == 2

    # Native SGLang prefill can return this row without a decode finish callback.
    pool.free(finished)
    assert finished.kv.req_pool_idx is None and pool.free_slots == [3]
    stats = worker.vela_runtime_stats
    assert stats["live_requests"] == 1 and stats["text_tokens"] == 4
    assert pool.free is free


def test_native_width_features_capture_first_slot_margin_across_head_chunks(native_worker):
    worker = native_worker
    worker.block_size = 4
    worker._vela_verify_budget = NS(active_features=True, first_slot_margins=None)
    hidden = torch.tensor([[1., 0.], [2., 1.], [2., 2.], [0., 1.], [3., 1.], [0., 4.], [1., 3.]])
    head = NS(weight=torch.tensor([[1., 3.], [2., 2.], [0., 0.]]))
    logits = hidden @ head.weight.T
    got = worker._greedy_sample_from_vocab_parallel_head(hidden_states=hidden, lm_head=head, chunk_size=4)
    assert torch.equal(got, logits.argmax(dim=-1))
    best = logits[::3].topk(2).values
    torch.testing.assert_close(worker._vela_verify_budget.first_slot_margins, best[:, 0] - best[:, 1])


def test_native_attention_route_uses_committed_query_hook(native_worker):
    from vlm_dflash.serving._sglang_visual_route import NativeVisualRouter, VisualRoute

    class RadixAttention(torch.nn.Module):
        head_dim = 2
        scaling = 0.5

        def forward(self, query, key, value, batch):
            return query

    worker = native_worker
    vision = _vision_request(3)
    cache = worker._vela_text
    radix = RadixAttention()
    route = VisualRoute.parse("attention:2:0")
    router = NativeVisualRouter(route, 0)
    router.install(NS(attn=radix))
    worker._vela_route, worker._vela_router = route, router
    worker._vela_batch = _batch([vision], [6], prefixes=[0], extends=True)
    prefill = NS(forward_mode=NS(is_target_verify=lambda: False, is_extend=lambda: True),
                 extend_seq_lens=torch.tensor([6]))
    queries = torch.tensor([[1., 0.]] * 5 + [[0., 1.]], dtype=torch.float64)
    radix(queries, None, None, prefill)
    worker._append_target_hidden_to_draft_kv_by_loc(
        target_hidden=_hidden([0, 98, 99, 3, 4, 5]), cache_loc=torch.arange(6), positions=torch.arange(6),
    )
    first = cache.proposal(worker.model_runner, _batch([vision], [6]), (0,), 3, route, router)
    assert first.borrowed.slots.tolist() == [[13]]

    worker._vela_batch = _batch([vision], [6])
    verify = NS(forward_mode=NS(is_target_verify=lambda: True))
    queries = torch.tensor([[1., 0.], [0., 1.], [0., 1.]], dtype=torch.float64)
    radix(queries, None, None, verify)
    worker._append_target_hidden_to_draft_kv_by_loc(
        target_hidden=_hidden([6, 88, 99]), cache_loc=torch.arange(3), positions=torch.arange(6, 9),
        commit_lens=torch.tensor([1]),
    )
    after = cache.proposal(worker.model_runner, _batch([vision], [7]), (0,), 3, route, router)
    assert after.borrowed.slots.tolist() == [[9]]
    assert router.pending is None and router.calls == 2
    worker.note_request_finished(rid=vision.rid, natural_stop=True)
    assert vision not in cache.requests


@pytest.mark.parametrize("measure_entropy", [False, True])
def test_native_page_route_builds_at_final_prefill_and_refreshes_committed_queries(
    native_worker, monkeypatch, measure_entropy,
):
    from vlm_dflash.serving._sglang_visual_route import ROUTE_ENV, NativeVisualRouter

    class RadixAttention(torch.nn.Module):
        head_dim = 2
        scaling = 0.5

        def forward(self, query, key, value, batch):
            return query

    worker = native_worker
    monkeypatch.setenv(ROUTE_ENV, "page-summary:8:0:32:3:0.8")
    worker._vela_configure((0,))
    route, cache = worker._vela_route, worker._vela_text
    runner = worker.model_runner
    slots = torch.arange(4, 132)
    runner.req_to_token_pool.req_to_token = torch.zeros(6, 128, dtype=torch.long)
    runner.req_to_token_pool.req_to_token[3] = slots
    runner.kv_index_translator.req_to_token = runner.req_to_token_pool.req_to_token
    keys = torch.zeros(132, 1, 2, dtype=torch.float64)
    keys[slots[1:5], 0, 0] = 1000.
    keys[slots[33:65], 0, 0] = -2.
    keys[slots[65:97], 0, 0] = 3.
    pool = runner.token_to_kv_pool
    pool.size = 128
    pool.get_kv_buffer = lambda _layer: (keys, keys)
    router = worker._vela_router = NativeVisualRouter(route, 0, measure_entropy=measure_entropy)
    radix = RadixAttention()
    router.install(NS(attn=radix))
    vision = _vision_request(3)
    vision.origin_input_ids = [0] * 98
    vision.multimodal_inputs.mm_items[0].offsets = [(1, 96)]
    vision.multimodal_inputs.mrope_positions = torch.arange(98).expand(3, -1)

    prefill = NS(is_target_verify=lambda: False, is_extend=lambda: True)
    verify = NS(is_target_verify=lambda: True)

    def extend(start, end, direction):
        worker._vela_batch = _batch([vision], [end], prefixes=[start], extends=True)
        radix(torch.tensor([[direction, 0.]]).expand(end - start, -1), None, None,
              NS(forward_mode=prefill, extend_seq_lens=torch.tensor([end - start])))
        worker._append_target_hidden_to_draft_kv_by_loc(
            target_hidden=_hidden(list(range(start, end))), cache_loc=slots[start:end],
            positions=torch.arange(start, end),
        )

    def commit(start, directions, count):
        worker._vela_batch = _batch([vision], [start])
        radix(torch.tensor([[direction, 0.] for direction in directions]), None, None, NS(forward_mode=verify))
        worker._append_target_hidden_to_draft_kv_by_loc(
            target_hidden=_hidden(list(range(start, start + 3))), cache_loc=slots[start:start + 3],
            positions=torch.arange(start, start + 3), commit_lens=torch.tensor([count]),
        )

    def proposed(prefix, salient):
        proposal = cache.proposal(runner, _batch([vision], [prefix]), (0,), 3, route, router)
        expected = sorted([1, 2, 3, 4, 28, 74, *salient])
        torch.testing.assert_close(proposal.borrowed.slots[0], slots[expected])

    extend(0, 97, 1.)
    assert router.calls == 0
    extend(97, 98, -1.)
    assert router.calls == 1
    state = cache.requests[vision].page_route
    first_entropy = state.entropy
    if measure_entropy:
        assert 0 < first_entropy < 1
    else:
        assert first_entropy is None
    proposed(98, range(33, 39))

    def unexpected_key_read(_runner):
        pytest.fail("decode routing read target KV pages after building the prefill summaries")

    monkeypatch.setattr(router, "_pages", unexpected_key_read)
    commit(98, [1., -1., 1.], 2)
    commit(100, [1., -2., 1.], 2)
    proposed(102, range(33, 39))
    assert router.calls == 1
    assert state.entropy == first_entropy
    commit(102, [1., -1., 1.], 2)
    assert router.calls == 2  # three committed rounds elapsed
    commit(104, [-1., 1., -1.], 2)
    proposed(106, range(65, 71))
    assert router.calls == 3  # the committed tail changed direction
    if measure_entropy:
        assert state.entropy != pytest.approx(first_entropy)
    commit(106, [1., -1., -1.], 1)
    proposed(107, range(65, 71))
    stats = worker.vela_runtime_stats["visual_route"]
    assert stats["scored_requests"] == 4
    assert stats["summary_builds"] == 1 and stats["summary_key_rows"] == 96
    assert stats["refreshes"] == {"interval": 1, "acceptance": 1, "cosine": 1}
    worker.note_request_finished(rid=vision.rid, natural_stop=True)
    assert vision not in cache.requests


def test_visual_stats_count_resolved_slots_before_reporting_storage_alias(native_worker):
    worker = native_worker
    vision = _vision_request(3)
    worker.forward_batch_generation(_batch([vision], [6], prefixes=[0], extends=True))
    visual_slots = worker.model_runner.req_to_token_pool.req_to_token[3, 1:3]
    rounds = [([0, 0], 0, None), ([9, 9], 1, True), ([9, 13], 2, True), ([0, 0], 2, True)]
    for prefix_len, (slots, peak, alias) in enumerate(rounds, start=6):
        visual_slots[:] = torch.tensor(slots)
        worker.forward_batch_generation(_batch([vision], [prefix_len]))
        stats = worker.vela_runtime_stats
        assert stats["peak_proposal_borrowed_visual_tokens"] == peak
        assert stats["borrowed_pages_alias_target_storage"] is alias


def test_opt_in_mapping_is_explicit_and_has_one_layer_per_entry():
    assert _layer_mapping("4, 8,12") == (4, 8, 12)
    for invalid in ("", "1,", "-2", "3,three"):
        with pytest.raises(ValueError, match="VELA_SGLANG_TARGET_LAYERS"):
            _layer_mapping(invalid)


def test_registered_factory_delegates_other_algorithms_and_checks_sglang_pin(
    monkeypatch,
):
    import vlm_dflash.serving.sglang_worker as bridge

    hooks = {}
    registry = ModuleType("sglang.srt.plugins.hook_registry")
    registry.HookRegistry = NS(
        register=lambda target, fn, kind: hooks.update({target: (fn, kind)})
    )
    registry.HookType = NS(AROUND="around")
    monkeypatch.setitem(sys.modules, registry.__name__, registry)

    class Stock:
        pass

    upstream = ModuleType("sglang.srt.speculative.dflash_worker_v2")
    upstream.DFlashWorkerV2 = Stock
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream)
    monkeypatch.delenv("VELA_SGLANG_TARGET_LAYERS", raising=False)
    monkeypatch.setenv("VELA_SGLANG_VERIFY_ROOFLINE_VISUAL_ENTROPY", "0")
    bridge.register_sglang_worker()
    assert hooks == {}
    monkeypatch.setenv("VELA_SGLANG_VERIFY_ROOFLINE_VISUAL_ENTROPY", "1")
    with pytest.raises(ValueError, match="requires borrowed DFlash"):
        bridge.register_sglang_worker()
    monkeypatch.setenv("VELA_SGLANG_VERIFY_ROOFLINE_VISUAL_ENTROPY", "0")
    monkeypatch.setenv("VELA_SGLANG_TARGET_LAYERS", "0")
    bridge.register_sglang_worker()
    select, around = hooks[
        "sglang.srt.speculative.spec_info.SpeculativeAlgorithm.create_worker"
    ]
    assert around == "around"
    assert "sglang.srt.managers.scheduler.validate_dflash_request" in hooks
    assert "sglang.srt.managers.scheduler.Scheduler.get_internal_state" in hooks

    dflash = NS(is_dflash=lambda: True)
    other = NS(is_dflash=lambda: False)

    def original(algorithm, server_args):
        return Stock if algorithm.is_dflash() else dict

    monkeypatch.setattr(bridge, "version", lambda _: "0.5.24")
    assert select(original, other, None) is dict
    with pytest.raises(ValueError, match="SGLang 0.5.23"):
        select(original, dflash, None)
    monkeypatch.setattr(bridge, "version", lambda _: "0.5.23")
    selected = select(original, dflash, None)
    assert issubclass(selected, Stock)
    assert issubclass(selected, _VelaWorker)


def test_qwen3_vl_capture_uses_native_before_layer_coordinates():
    from vlm_dflash.serving.sglang_worker import _wire_qwen3_vl_capture

    class NativeTarget:
        model = NS(layers=[None] * 6, layers_to_capture=[])

        def set_dflash_layers_to_capture(self, layer_ids):
            self.capture_aux_hidden_states = True
            self.model.set_dflash_layers_to_capture(
                [layer_id + 1 for layer_id in layer_ids]
            )

    target = NativeTarget()
    with pytest.raises(AttributeError, match="set_dflash_layers_to_capture"):
        target.set_dflash_layers_to_capture([1, 4])
    _wire_qwen3_vl_capture(target, [1, 4])
    target.set_dflash_layers_to_capture([1, 4])
    assert target.capture_aux_hidden_states is True
    assert target.model.layers_to_capture == [2, 5]
    with pytest.raises(ValueError, match="ordered.*capture"):
        _wire_qwen3_vl_capture(target, [4, 1])
    with pytest.raises(ValueError, match="capture"):
        _wire_qwen3_vl_capture(target, [4, 5])


def test_capture_only_control_keeps_the_native_proposal_worker(monkeypatch):
    import vlm_dflash.serving.sglang_worker as bridge

    hooks = {}
    registry = ModuleType("sglang.srt.plugins.hook_registry")
    registry.HookRegistry = NS(register=lambda target, fn, kind: hooks.update({target: fn}))
    registry.HookType = NS(AROUND="around")
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    monkeypatch.delenv("VELA_SGLANG_TARGET_LAYERS", raising=False)
    monkeypatch.setenv("VELA_SGLANG_CAPTURE_ONLY", "1")
    monkeypatch.setattr(bridge, "version", lambda _: "0.5.23")

    class Target:
        def __init__(self):
            self.model = NS(layers=[None] * 6)

    class Stock:
        def __init__(self, server_args, gpu_id, nccl_port, target_worker):
            self.model_runner = target_worker.model_runner

        def forward_batch_generation(self, batch):
            return batch

    native = ModuleType("sglang.srt.speculative.dflash_worker_v2")
    native.DFlashWorkerV2 = Stock
    qwen = ModuleType("sglang.srt.models.qwen3_vl")
    qwen.Qwen3VLForConditionalGeneration = Target
    monkeypatch.setitem(sys.modules, native.__name__, native)
    monkeypatch.setitem(sys.modules, qwen.__name__, qwen)
    bridge.register_sglang_worker()
    select = hooks["sglang.srt.speculative.spec_info.SpeculativeAlgorithm.create_worker"]
    assert "sglang.srt.managers.scheduler.validate_dflash_request" not in hooks
    selected = select(lambda *_: Stock, NS(is_dflash=lambda: True), None)
    assert issubclass(selected, Stock) and not issubclass(selected, _VelaWorker)
    target = Target()
    base = NS(model_runner=NS(model=target, spec_aux_config=NS(dflash_target_layer_ids=[1, 4])))
    worker = selected(None, 0, 0, base)
    target.model.set_dflash_layers_to_capture([2, 5])
    assert target.model.layers_to_capture == [2, 5]
    assert worker.forward_batch_generation("native proposal") == "native proposal"
    monkeypatch.setenv("VELA_SGLANG_TARGET_LAYERS", "1")
    with pytest.raises(ValueError, match="either VELA_SGLANG_TARGET_LAYERS"):
        bridge.register_sglang_worker()
