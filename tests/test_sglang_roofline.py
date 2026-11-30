import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from vlm_dflash.serving import _sglang_verify_budget as verify
from vlm_dflash.serving._sglang_compact_verify_graph import CompactGraphConfig, MAX_GRAPHS


@pytest.mark.parametrize("batch,block,width", [(1, 8, 8), (16, 8, 8), (32, 8, 4), (64, 8, 3), (96, 2, 2)])
def test_roofline_widths_use_total_verification_rows(batch, block, width):
    budget = verify.NativeVerifyBudget(verify.verification_policy(None, None, "153"))
    worker = NS(block_size=block)
    assert budget.widths_for_batch(worker, [None] * batch) == (width,) * batch


def test_roofline_policy_is_explicit_and_exclusive():
    assert verify.verification_policy(None, None) is None
    for invalid in ("", "0", "-1", "A800", "1.5"):
        with pytest.raises(ValueError, match=verify.VERIFY_ROOFLINE_ENV):
            verify.verification_policy(None, None, invalid)
    for static, calibrated in (("8192:1:2", None), (None, "missing.json")):
        with pytest.raises(ValueError, match="one native"):
            verify.verification_policy(static, calibrated, "153")


def test_graph_roofline_prefers_exact_rows_and_falls_back_to_full_width():
    config = CompactGraphConfig.parse("17,48,64")
    budget = verify.NativeVerifyBudget(verify.verification_policy(None, None, "128"), config)
    worker = NS(block_size=8)
    pool = NS(page_size=16)
    assert budget.widths_for_batch(worker, [None] * 17, pool=pool) == (4,) * 17
    assert budget.graphs.key_for_rows(17, 68, 8, pool.page_size) == (17, 68)
    assert budget.widths_for_batch(worker, [None] * 18, pool=pool) == (8,) * 18
    assert budget.widths_for_batch(worker, [None] * 17) == (8,) * 17
    budget.graphs.pool = pool
    budget.graphs.entries.update({(99, i): object() for i in range(MAX_GRAPHS - 1)})
    budget.graphs.entries[48, 192] = object()
    assert budget.widths_for_batch(worker, [None] * 48, pool=pool) == (4,) * 48
    assert budget.widths_for_batch(worker, [None] * 64, pool=pool) == (8,) * 64


@pytest.mark.parametrize("block_size", [4, 8])
def test_entropy_assigns_spare_rows_to_scored_requests_and_reuses_the_graph_shape(block_size):
    config = CompactGraphConfig.parse("4")
    policy = verify.verification_policy(None, None, "14", visual_entropy=True)
    budget = verify.NativeVerifyBudget(policy, config)
    requests = [object() for _ in range(4)]
    states = {req: NS(page_route=NS(entropy=value))
              for req, value in zip(requests, (0.9, 0.2, 0.6, float("nan")), strict=True)}
    worker = NS(block_size=block_size, _vela_text=NS(requests=states))
    pool = NS(page_size=16)
    assert budget.widths_for_batch(worker, requests, pool=pool) == (4, 3, 4, 3)
    reversed_batch = requests[::-1]
    assert budget.widths_for_batch(worker, reversed_batch, pool=pool) == (3, 4, 3, 4)
    assert budget.graphs.key_for_rows(4, 14, block_size, 16) == (4, 14)
    states[requests[0]].page_route = None
    states[requests[2]].page_route.entropy = 0.
    assert budget.widths_for_batch(worker, requests, pool=pool) == (3,) * 4
    assert budget.stats()["roofline"]["decisions"]["entropy_mixed"] == 2


@pytest.mark.parametrize(("graph_mode", "mode"),
                         [(False, "short"), (True, "short"), (False, "entropy"), (True, "entropy"), (True, "full")])
def test_roofline_worker_packs_real_rows_and_accepts_only_verified_prefix(monkeypatch, graph_mode, mode):
    config = CompactGraphConfig.parse("32") if graph_mode else None
    ridge = {"short": "153", "entropy": "103", "full": "256"}[mode]
    policy = verify.verification_policy(None, None, ridge, visual_entropy=mode == "entropy")
    budget = verify.NativeVerifyBudget(policy, config)
    widths = {"short": (4,) * 32, "entropy": (3,) * 25 + (4,) * 7, "full": (8,) * 32}[mode]
    processor = NS(defer_verify_gather=True, is_deferred_shard=lambda _: False, deferred_argmax=lambda _: None)
    requests = [object() for _ in range(32)]
    schedule = NS(return_hidden_states=False, sampling_info=None, reqs=requests)
    worker = NS(block_size=8, _vela_batch=schedule, _target_logits_processor=processor,
                _can_skip_verify_logits=lambda *_: True, _vela_router=None,
                _vela_text=NS(requests={
                    request: NS(prefix_len=31, page_route=NS(entropy=(row + 1) / 32))
                    for row, request in enumerate(requests)
                }))
    candidates = torch.arange(32 * 8).reshape(32, 8)
    target_top1 = candidates.flatten() + 1
    target_top1[8 + 2] = 0
    forwarded = []
    physical_slots = torch.arange(1000, 1000 + candidates.numel())

    @dataclass
    class VerifySpec:
        draft_token: torch.Tensor
        positions: torch.Tensor
        ragged_verify_layout: object = None
        kv_loc_cols: torch.Tensor = None

    @dataclass
    class Batch:
        input_ids: torch.Tensor
        positions: torch.Tensor
        mrope_positions: torch.Tensor
        spec_info: VerifySpec
        kv_loc_plan: object
        forward_mode: object
        lora_ids: object = None
        batch_size: int = 32
        forward_metadata_ready: bool = True
        can_run_decode_cuda_graph: bool = True
        num_token_non_padded: object = None
        global_num_token_non_padded: object = None
        global_num_token_non_padded_cpu: int = 256

    def bind(batch, translator, *, cols):
        batch.out_cache_loc = physical_slots.index_select(0, cols)

    class RaggedVerifyLayout:
        @staticmethod
        def from_verify_lens(*, verify_lens_cpu, **_):
            return verify_lens_cpu

    ragged = ModuleType("sglang.srt.speculative.ragged_verify")
    ragged.RaggedVerifyLayout = RaggedVerifyLayout
    monkeypatch.setitem(sys.modules, ragged.__name__, ragged)

    def forward(batch):
        rows = batch.input_ids
        assert torch.equal(batch.out_cache_loc, physical_slots[rows])
        assert torch.equal(batch.positions, rows + 100)
        assert torch.equal(batch.mrope_positions, torch.stack([rows + offset for offset in (100, 200, 300)]))
        assert batch.spec_info.ragged_verify_layout == widths
        assert batch.global_num_token_non_padded_cpu == sum(widths)
        assert not batch.can_run_decode_cuda_graph
        forwarded.append(rows.tolist())
        return NS(can_run_graph=False, logits_output=NS(
            next_token_logits=torch.nn.functional.one_hot(target_top1[rows].clamp_max(255), 256),
            hidden_states=rows[:, None],
        ))

    def graph_run(runner, eager, packed, layout, prefix, router, **kwargs):
        assert prefix == [31] * 32
        budget.graphs.captures += 1
        budget.graphs.replays += 1
        output = eager(packed)
        output.can_run_graph = True
        return output

    runner = NS(forward=forward, token_to_kv_pool=NS(page_size=16), attn_backend=NS(), kv_index_translator=NS())
    if graph_mode:
        monkeypatch.setattr(budget.graphs, "run", graph_run)
    budget.install(worker, runner)
    dense = candidates.flatten()
    batch = Batch(input_ids=dense, positions=dense + 100,
                  mrope_positions=torch.stack([dense + offset for offset in (100, 200, 300)]),
                  spec_info=VerifySpec(dense, dense + 100), kv_loc_plan=NS(bind=bind),
                  forward_mode=NS(is_target_verify=lambda: True))
    batch.out_cache_loc = physical_slots
    output = runner.forward(batch)
    rows = torch.cat([row[:width] for row, width in zip(candidates, widths, strict=True)])
    assert forwarded == [rows.tolist()]
    logits = output.logits_output.next_token_logits
    if mode == "full":
        from vlm_dflash.serving.sglang_worker import _VelaWorker

        assert budget.layout is None and not processor.is_deferred_shard(logits)
        native_result = object()

        class Stock:
            def _accept_block(self, **kwargs):
                assert kwargs["next_token_logits"] is logits
                return native_result

        class Worker(_VelaWorker, Stock):
            pass

        native_worker = object.__new__(Worker)
        native_worker._vela_verify_budget = budget
        assert native_worker._accept_block(candidates=candidates, next_token_logits=logits, sampling_info=None,
                                          draft_input=None, prefix_lens=None, bs=32) is native_result
        predicted = logits.argmax(-1)
        layout = verify.PackedRows.make(widths, 8, logits.device)
    else:
        assert processor.is_deferred_shard(logits)
        predicted = processor.deferred_argmax(logits)
        layout = budget.layout
    accepted, bonus = verify.accept_verified_prefix(candidates, predicted, layout)
    expected_accepted = [width - 1 for width in widths]
    expected_accepted[1] = 2
    assert accepted.tolist() == expected_accepted
    assert bonus.tolist() == [min(255, width + row * 8) if row != 1 else 0 for row, width in enumerate(widths)]
    assert output.logits_output.hidden_states.shape == (32 * 8, 1)
    assert torch.equal(output.logits_output.hidden_states.flatten().index_select(0, rows), rows)
    stats = budget.stats()
    assert stats["target_rows"] == sum(widths) and stats["rectangular_rows"] == 256
    assert stats["draft_width_histogram"] == {"short": {3: 32}, "entropy": {2: 25, 3: 7}, "full": {7: 32}}[mode]
    assert stats["compacted_batches"] == int(mode != "full")
    assert stats["graph_budget_modes"] == ({"capture": 1} if graph_mode else {})
    assert output.can_run_graph == graph_mode
