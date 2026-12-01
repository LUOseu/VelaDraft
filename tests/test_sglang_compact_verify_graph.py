from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest
import torch

from vlm_dflash.serving._sglang_compact_verify_graph import (
    CompactGraphConfig, CompactTargetGraph, CompactTargetGraphs, eager_compact_triton, stage_compact_rows,
)
from vlm_dflash.serving._sglang_verify_budget import PackedRows


def test_compact_bucket_reuses_row_capacity_for_mixed_widths():
    config = CompactGraphConfig.parse("2,8")
    assert config.key((3, 6), 8, 16) is None
    assert config.key((1, 6), 8, 16) == (2, 8)
    assert config.key((4, 3), 8, 16) == (2, 8)
    assert config.key((3, 6, 2), 8, 16) is None
    assert config.key((1, 6), 8, 4) == (2, 8)
    assert CompactGraphConfig.parse(None) is None
    with pytest.raises(ValueError, match="batch"):
        CompactGraphConfig.parse("2,2")


def test_stage_compact_rows_clears_stale_indices_and_gives_padding_unique_sink_slots(monkeypatch):
    captured = NS(
        input_ids=torch.full((8,), 999), positions=torch.full((8,), 999),
        mrope_positions=torch.full((3, 8), 999), out_cache_loc=torch.full((8,), 999),
        req_pool_indices=torch.full((2,), 999), seq_lens=torch.full((2,), 999),
    )
    previous = torch.arange(8, dtype=torch.long)
    exact_indptr = torch.tensor([0, 3, 8], dtype=torch.int32)
    runtime = NS(
        input_ids=previous + 100, positions=previous + 40,
        mrope_positions=(previous + 12).expand(3, 8),
        out_cache_loc=previous + 50, req_pool_indices=torch.tensor([8, 3]), seq_lens=torch.tensor([31, 19]),
        spec_info=NS(ragged_verify_layout=NS(qo_indptr_device=exact_indptr)),
    )
    offsets = torch.zeros(3, dtype=torch.int32)
    new_tensor = torch.Tensor.new_tensor

    def no_host_offsets(tensor, *args, **kwargs):
        assert tensor is not offsets, "graph staging must reuse the current batch's offsets"
        return new_tensor(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "new_tensor", no_host_offsets)
    stage_compact_rows(captured, runtime, (3, 5), offsets, 16)
    assert offsets.tolist() == [0, 3, 8]
    assert captured.out_cache_loc.tolist() == [50, 51, 52, 53, 54, 55, 56, 57]
    padded_indptr = torch.tensor([0, 2, 5], dtype=torch.int32)
    runtime = NS(
        input_ids=torch.tensor([1, 2, 3, 4, 5]), positions=torch.tensor([70, 71, 72, 33, 34]),
        mrope_positions=torch.ones((3, 5), dtype=torch.long),
        out_cache_loc=torch.tensor([70, 72, 83, 98, 99]),
        req_pool_indices=torch.tensor([3, 8]), seq_lens=torch.tensor([70, 33]),
        spec_info=NS(ragged_verify_layout=NS(qo_indptr_device=padded_indptr)),
    )
    stage_compact_rows(captured, runtime, (2, 3), offsets, 16)
    assert offsets.tolist() == [0, 2, 8]
    assert padded_indptr.tolist() == [0, 2, 5]
    assert captured.out_cache_loc.tolist() == [70, 72, 83, 98, 99, 0, 1, 2]
    assert captured.input_ids.tolist() == [1, 2, 3, 4, 5, 0, 0, 0]
    assert captured.mrope_positions[:, 5:].count_nonzero().item() == 0
    assert captured.req_pool_indices.tolist() == [3, 8]
    with pytest.raises(ValueError, match="sink"):
        stage_compact_rows(captured, runtime, (3, 2), offsets, 2)


def test_compact_eager_preserves_offsets_through_native_target_verify_replan():
    @dataclass
    class Metadata:
        qo_indptr: torch.Tensor
        max_extend_len: int

    original = Metadata(torch.tensor([0, 4, 8]), 4)

    class Backend:
        forward_metadata = original

        def init_forward_metadata(self, batch):
            self.forward_metadata = original

    backend = Backend()
    offsets = torch.tensor([0, 2, 5])
    spec = NS(ragged_verify_layout=NS(qo_indptr_device=offsets))
    batch = NS(spec_info=spec, mark_forward_metadata_ready=lambda: None)

    def forward(batch):
        # EagerRunner takes a shallow view of the input, and replans all
        # target-verification batches regardless of forward_metadata_ready.
        backend.init_forward_metadata(NS(spec_info=batch.spec_info))
        return backend.forward_metadata.qo_indptr

    assert eager_compact_triton(forward, backend, batch, NS(widths=(2, 3))) is offsets
    assert backend.forward_metadata is original
    backend.init_forward_metadata(NS(spec_info=None))
    assert backend.forward_metadata is original


@pytest.mark.parametrize("capture_fails", [False, True])
def test_native_device_timer_wraps_only_live_replays(capture_fails):
    trace = []

    class Timer:
        @contextmanager
        def wrap(self, *, metadata):
            trace.append(metadata)
            yield
            trace.append("timed end")

    timer = Timer()
    entry = object.__new__(CompactTargetGraph)
    entry.runner = NS(device_timer=timer)
    entry.backend = NS(forward_metadata="dense", init_forward_metadata=lambda _: None)
    entry.batch = NS(spec_info=object())
    entry.meta = "compact"
    entry.graph = None

    def capture(forward, router):
        assert entry.runner.device_timer is None
        assert entry.backend.forward_metadata == "compact"
        trace.append("capture")
        if capture_fails:
            raise RuntimeError("capture failed")
        entry.graph = NS(replay=lambda: trace.append("replay"))

    entry._capture = capture
    if capture_fails:
        with pytest.raises(RuntimeError, match="capture failed"):
            entry._launch(None, None)
        assert trace == ["capture"]
    else:
        entry._launch(None, None)
        entry._launch(None, None)
        interval = [{"category": "target_verify"}, "replay", "timed end"]
        assert trace == ["capture", *interval, *interval]
    assert entry.runner.device_timer is timer
    assert entry.backend.forward_metadata == "dense"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Graph")
@pytest.mark.parametrize(("first", "second"), [((4, 4), (4, 4)), ((3, 4), (4, 3))], ids=("full", "mixed"))
def test_exact_target_graph_rebinds_requests_slots_and_prefix_offsets(first, second):
    @dataclass
    class Metadata:
        qo_indptr: torch.Tensor
        kv_indptr: torch.Tensor
        kv_indices: torch.Tensor
        max_extend_len: int = 4

    @dataclass
    class Spec:
        draft_token: torch.Tensor
        positions: torch.Tensor
        ragged_verify_layout: object = None
        kv_loc_cols: object = None
        kv_loc_plan: object = None

    @dataclass
    class Batch:
        input_ids: torch.Tensor
        positions: torch.Tensor
        mrope_positions: torch.Tensor
        out_cache_loc: torch.Tensor
        req_pool_indices: torch.Tensor
        seq_lens: torch.Tensor
        spec_info: Spec
        batch_size: int = 2
        mm_inputs: object = None
        seq_lens_cpu: object = None
        num_token_non_padded: object = None
        global_num_token_non_padded: object = None
        global_num_token_non_padded_cpu: int = 0

        def mark_forward_metadata_ready(self):
            pass

    @dataclass
    class Logits:
        next_token_logits: torch.Tensor
        hidden_states: torch.Tensor

    @dataclass
    class Output:
        can_run_graph: bool
        logits_output: Logits

    def tensor(values):
        return torch.tensor(values, dtype=torch.long, device="cuda")

    def plan(*, write_slots, **_):
        return NS(bind=lambda batch, _: setattr(batch, "out_cache_loc", write_slots))

    backend = NS(max_context_len=16, forward_metadata=None, init_forward_metadata=lambda _: None)
    runner = NS(attn_backend=backend, token_to_kv_pool=NS(page_size=16), device_timer=None,
                kv_index_translator=NS(plan=plan))
    graphs = CompactTargetGraphs(CompactGraphConfig.parse("2"), exact_rows=True, allow_full_width=True)

    def forward(batch):
        backend.init_forward_metadata(batch)
        metadata = backend.forward_metadata
        query = torch.arange(batch.input_ids.numel(), device="cuda")
        request = (query >= metadata.qo_indptr[1]).long()
        prefix_slot = metadata.kv_indices[metadata.kv_indptr[request]]
        output = torch.stack((batch.input_ids, batch.positions, *batch.mrope_positions, batch.out_cache_loc,
                              batch.req_pool_indices[request], batch.seq_lens[request], prefix_slot))
        output = output.transpose(0, 1)
        return Output(False, Logits(output, output))

    for widths, prefix_lengths, request_ids, offset in (
        (first, (2, 3), (5, 7), 0),
        (second, (4, 1), (7, 5), 100),
    ):
        layout = PackedRows.make(widths, 4, "cuda")
        rows = torch.arange(sum(widths), device="cuda") + offset
        positions = rows + 15
        mrope = torch.stack((positions, positions + 1, positions + 2))
        cache_loc = rows + 50
        seq_lens = tuple(p + w for p, w in zip(prefix_lengths, widths, strict=True))
        kv_indices = tensor(range(offset + 1000, offset + 1005))
        backend.forward_metadata = Metadata(tensor((0, 4, 8)), tensor((0, prefix_lengths[0], 5)), kv_indices)
        ragged = NS(qo_indptr_device=torch.tensor((0, widths[0], sum(widths)), dtype=torch.int32, device="cuda"))
        batch = Batch(rows, positions, mrope, cache_loc, tensor(request_ids), tensor(seq_lens),
                      Spec(rows, positions, ragged_verify_layout=ragged))
        output = graphs.run(runner, forward, batch, layout, prefix_lengths, None)
        owners = tensor([0] * widths[0] + [1] * widths[1])
        expected = torch.stack((rows, positions, *mrope, cache_loc, tensor(request_ids)[owners],
                                tensor(seq_lens)[owners], kv_indices[tensor((0, prefix_lengths[0]))[owners]])).T
        assert output.can_run_graph
        torch.testing.assert_close(output.logits_output.next_token_logits, expected, rtol=0, atol=0)
    assert graphs.captures == 1 and graphs.replays == 2 and graphs.padded_rows == 0
    assert graphs.layout_changes == int(first != second)
