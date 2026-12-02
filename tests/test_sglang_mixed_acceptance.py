from types import SimpleNamespace as NS

import pytest
import torch

from vlm_dflash.serving import _sglang_verify_budget as verify
from vlm_dflash.serving import sglang_worker as bridge
from vlm_dflash.serving._sglang_compact_verify_graph import MAX_GRAPHS


def _budget(ridge="11", graph_config=None):
    return verify.NativeVerifyBudget(verify.verification_policy(None, None, ridge, mixed_ema=True), graph_config)


def _observe(state, *, offered, accepted, steps=1):
    for _ in range(steps):
        state.observe(offered=offered, accepted=accepted)


def test_mixed_acceptance_uses_request_history_and_keeps_the_anchor_for_k_zero():
    budget = _budget(graph_config=verify.CompactGraphConfig.parse("3"))
    high, low, cold = (verify.OnlineAcceptance() for _ in range(3))
    _observe(high, offered=7, accepted=5)
    _observe(low, offered=7, accepted=0)
    states = [high, low, cold]
    requests = [object() for _ in states]
    worker = NS(block_size=8, _vela_text=NS(requests={
        req: NS(acceptance=state) for req, state in zip(requests, states, strict=True)
    }))
    budget.plan_mixed_batch(worker, requests)
    assert budget.widths_for_batch(worker, requests) == (6, 1, 4)
    assert budget.graphs.key_for_rows(3, 11, 8, 16) == (3, 11)
    budget.record_mixed_acceptance(worker, requests, (6, 1, 3))
    assert low.ema == 0 and low.idle_rounds == 1
    assert cold.ema == 2 / 3

    budget.clear()
    _observe(low, offered=0, accepted=0, steps=7)
    budget.plan_mixed_batch(worker, requests[::-1])
    assert budget.widths_for_batch(worker, requests[::-1]) == (1, 4, 6)
    budget.record_mixed_acceptance(worker, requests[::-1], (1, 4, 5))
    assert low.ema == 0.25 and low.idle_rounds == 0
    assert budget.stats()["roofline"]["mixed_ema"]["probes"] == 1
    assert budget.stats()["roofline"]["mixed_ema"]["cohorts"] == {"3:0,3,5": 2}


def test_mixed_acceptance_keeps_full_width_below_ridge_and_can_run_all_ar():
    states = [verify.OnlineAcceptance() for _ in range(3)]
    requests = [object() for _ in states]
    worker = NS(block_size=8, _vela_text=NS(requests={
        req: NS(acceptance=state) for req, state in zip(requests, states, strict=True)
    }))
    full = _budget("24")
    full.plan_mixed_batch(worker, requests)
    assert full.planned_widths == (8, 8, 8)
    assert not full.use_exact_ar(3, 8)
    tight = _budget("2")
    tight.plan_mixed_batch(worker, requests)
    assert tight.planned_widths == (1, 1, 1)
    assert tight.use_exact_ar(3, 8)
    tight.clear()
    assert not tight.use_exact_ar(3, 8)


@pytest.mark.parametrize("batch", [16, 32])
@pytest.mark.parametrize("pool_state", ["disabled", "cold", "full", "warm"])
def test_guarded_mixed_acceptance_requires_a_resident_shape(batch, pool_state):
    config = None if pool_state == "disabled" else verify.CompactGraphConfig.parse("16,32")
    budget = _budget("64", config)
    pool = NS(page_size=16)
    requests = list(range(batch))
    states = [verify.OnlineAcceptance(ema=.9)] + [verify.OnlineAcceptance(ema=.1) for _ in requests[1:]]
    worker = NS(block_size=6, _vela_text=NS(requests={
        req: NS(acceptance=state) for req, state in zip(requests, states, strict=True)
    }))
    warm = pool_state == "warm"
    if budget.graphs is not None:
        budget.graphs.pool = pool
        if pool_state == "full":
            budget.graphs.entries.update({(16, 32 + row): object() for row in range(MAX_GRAPHS)})
        if warm:
            budget.graphs.entries[(batch, batch + 5)] = object()

    budget.plan_mixed_batch(worker, requests, pool=pool)

    assert budget.planned_widths == ((6 if warm else 1),) + (1,) * (batch - 1)
    assert budget.use_exact_ar(batch, 6) is not warm


@pytest.mark.parametrize("ema,warm_probe,offer", [(0., True, False), (.3, True, False),
                                                 (.9, True, False), (.9, False, False), (1., True, True)])
def test_guarded_probe_requires_an_affordable_warm_extension(ema, warm_probe, offer):
    batch = 16
    budget = _budget("64", verify.CompactGraphConfig.parse("16"))
    pool = NS(page_size=16)
    budget.graphs.pool = pool
    requests = list(range(batch))
    steady_drafts = 5 if ema >= .75 else 3 if ema >= .25 else 0
    if steady_drafts:
        budget.graphs.entries[(batch, batch + steady_drafts)] = object()
    if warm_probe:
        budget.graphs.entries[(batch, batch + steady_drafts + 3)] = object()
    states = [verify.OnlineAcceptance(ema=ema)] + [
        verify.OnlineAcceptance(ema=0., idle_rounds=8) for _ in requests[1:]
    ]
    worker = NS(block_size=6, _vela_text=NS(requests={
        req: NS(acceptance=state) for req, state in zip(requests, states, strict=True)
    }))

    budget.plan_mixed_batch(worker, requests, pool=pool)

    assert budget.planned_widths == (steady_drafts + 1, 4 if offer else 1) + (1,) * (batch - 2)


def test_k_zero_rows_skip_draft_backbone_and_vocabulary_projection(monkeypatch):
    class Stock:
        def _greedy_sample_from_vocab_parallel_head(self, *, hidden_states, lm_head, chunk_size):
            scored.append(hidden_states[:, 0].tolist())
            return hidden_states[:, 0].long()

    class Worker(bridge._VelaWorker, Stock):
        pass

    worker = object.__new__(Worker)
    worker.block_size = block = 8
    budget = worker._vela_verify_budget = _budget()
    budget.planned_widths = (6, 1, 4)
    worker._vela_route = worker._vela_router = worker._vela_pavb = None
    worker._vela_layers = (0,)
    worker._vela_proposals = worker._vela_max_batch = worker._vela_peak_text = 0
    requests = [NS(kv=NS(req_pool_idx=i)) for i in (8, 3, 5)]
    worker._vela_batch = NS(
        reqs=requests, seq_lens=torch.tensor([10, 20, 30]), req_pool_indices=torch.tensor([8, 3, 5]),
        req_pool_indices_cpu=torch.tensor([8, 3, 5]),
    )
    worker.model_runner = NS()
    active_text = (NS(text_tokens=10, visual_positions=()), NS(text_tokens=30, visual_positions=()))
    flushed = []
    worker._vela_text = NS(
        use_target_rope=False, flush_ar=lambda reqs: flushed.extend(reqs),
        proposal=lambda runner, batch, *args: NS(requests=active_text, rope_deltas=None),
    )
    forwarded, scored = [], []

    def propose(round_, batch, positions):
        assert round_.requests == active_text
        assert batch.batch_size == 2
        assert batch.req_pool_indices.tolist() == [8, 5]
        assert batch.seq_lens.tolist() == [10, 30]
        assert batch.seq_lens_cpu.tolist() == [18, 38]
        assert batch.seq_lens_sum == 56
        rows = list(range(8)) + list(range(16, 24))
        assert batch.input_ids.tolist() == rows
        assert positions.tolist() == [30 + row for row in rows]
        forwarded.extend(rows)
        return NS(hidden_states=batch.input_embeds + 1)

    worker._vela_propose = propose
    monkeypatch.setattr(bridge, "_runner_output", lambda logits_output: NS(logits_output=logits_output))
    ids = torch.arange(24)
    inputs = NS(
        batch_size=3, input_ids=ids, positions=ids + 30, input_embeds=ids[:, None].float(),
        seq_lens=worker._vela_batch.seq_lens, seq_lens_cpu=torch.tensor([18, 28, 38]), seq_lens_sum=84,
        req_pool_indices=worker._vela_batch.req_pool_indices, out_cache_loc=ids + 100,
        num_token_non_padded=None, global_num_token_non_padded=None, global_num_token_non_padded_cpu=24,
    )
    output = worker._vela_forward(inputs)
    hidden = output.logits_output.hidden_states.view(3, block, 1)[:, 1:].reshape(-1, 1)
    tokens = worker._greedy_sample_from_vocab_parallel_head(hidden_states=hidden, lm_head=NS()).view(3, 7)

    assert forwarded == list(range(8)) + list(range(16, 24))
    assert flushed == [requests[0], requests[2]]
    assert scored == [[2, 3, 4, 5, 6, 18, 19, 20]]
    assert tokens.tolist() == [[2, 3, 4, 5, 6, 0, 0], [0] * 7, [18, 19, 20, 0, 0, 0, 0]]
    assert worker._vela_max_batch == 2
    assert worker._vela_batch.req_pool_indices.tolist() == [8, 3, 5]
    assert budget.stats()["roofline"]["mixed_ema"]["forwarded_requests"] == 2


def test_mixed_commit_materializes_only_active_rows_and_resumes_deferred_kv():
    class Request:
        pass

    captured = []

    def project(rows):
        captured.append(rows[:, 0].tolist())
        return rows

    attention = NS(kv_proj_only=lambda x: (x, x), apply_k_norm=lambda x: x,
                   apply_k_rope=lambda pos, k: k + pos[:, None], num_kv_heads=1, head_dim=1)
    cache = bridge._AcceptedTextKV(NS(layers=[NS(self_attn=attention)], project_target_hidden=project,
                                      prepare_context_hidden_for_kv=lambda _, x: x))
    requests = [Request(), Request()]
    a, b = [bridge._RequestText((), 0, prefix_len=prefix) for prefix in (10, 20)]
    cache.requests.update(zip(requests, (a, b), strict=True))
    worker = object.__new__(bridge._VelaWorker)
    worker._vela_text = cache
    worker._vela_batch = NS(reqs=requests)
    worker.block_size = 8
    budget = worker._vela_verify_budget = _budget()
    budget.planned_widths = (4, 1)
    budget.layout = verify.PackedRows.make((4, 1), 8, "cpu")
    routes = []
    worker._vela_router = NS(
        route=NS(summary=object()),
        take=lambda *_, **__: torch.tensor([[23.], [31.]]),
        commit_page_queries=lambda entries, queries, counts: routes.append(("active", entries, queries.tolist(), counts)),
        defer_page_queries=lambda entries, queries: routes.append(("deferred", entries, queries.tolist())),
    )

    hidden = budget.layout.restore(torch.tensor([[1.], [2.], [3.], [4.], [9.]]))
    worker._append_target_hidden_to_draft_kv_by_loc(
        target_hidden=hidden, cache_loc=None, positions=None, commit_lens=torch.tensor([3, 1]),
    )
    hidden.zero_()
    assert captured == [[1., 2., 3.]]
    assert a.prefix_len == 13 and a.text_tokens == 3 and a.acceptance.ema == 2 / 3
    assert b.prefix_len == 21 and b.text_tokens == 0 and b.acceptance.idle_rounds == 1
    assert routes == [("deferred", [b], [[31.]]), ("active", [a], [[23.]], [3])]
    cache.flush_ar([requests[1]])
    assert captured == [[1., 2., 3.], [9.]]
    assert b.text_tokens == 1 and b.prefix_len == 21 and b.ar_hidden == []
    assert b.chunks[0][0, 0, 0, 0, 0].item() == 29

    requests[1].rid = "released"
    requests[0].rid = "active"
    worker.note_request_finished(rid="released", natural_stop=True)
    assert requests[1] not in cache.requests and cache.requests[requests[0]].acceptance.ema == 2 / 3
