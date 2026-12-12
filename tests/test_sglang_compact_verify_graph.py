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


@pytest.mark.parametrize("prefix_length", (16384, 32768))
def test_compact_graph_replans_token_slots_after_a_native_graph_preload(monkeypatch, prefix_length):
    @dataclass
    class Metadata:
        qo_indptr: torch.Tensor
        kv_indptr: torch.Tensor
        kv_indices: torch.Tensor
        max_extend_len: int = 8

    class Backend:
        # SGLang's full-width graph preload refreshes a separate graph buffer.
        # forward_metadata itself still points at the last eager prefill.
        forward_metadata = Metadata(torch.tensor([0, 4096]), torch.tensor([0, 4096]), torch.arange(4096))

        def init_forward_metadata(self, batch):
            assert batch is active
            self.forward_metadata = Metadata(
                torch.tensor([0, 8]), torch.tensor([0, prefix_length]), 100 + torch.arange(prefix_length),
            )

    backend = Backend()
    stale = backend.forward_metadata
    layout = PackedRows.make((4,), 8, "cpu")
    offsets = torch.tensor([0, 4])
    active = NS(
        input_ids=torch.arange(4), positions=prefix_length + torch.arange(4),
        out_cache_loc=200 + torch.arange(4), mrope_positions=torch.arange(4).repeat(3, 1),
        req_pool_indices=torch.tensor([1]), seq_lens=torch.tensor([prefix_length]),
        spec_info=NS(ragged_verify_layout=NS(qo_indptr_device=offsets)),
    )
    graph = object.__new__(CompactTargetGraph)
    graph.backend = backend
    graph.page_size = 16
    graph.decode_replay = None
    graph.last_widths = None
    graph.meta = Metadata(torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long),
                          torch.empty(40960, dtype=torch.long))
    graph.batch = NS(**vars(active))
    graph.output = None

    @dataclass
    class Logits:
        next_token_logits: torch.Tensor
        hidden_states: torch.Tensor

    @dataclass
    class Output:
        can_run_graph: bool
        logits_output: object

    def capture(self, _forward, _router, *args, **kwargs):
        assert self.meta.qo_indptr.tolist() == [0, 4]
        assert self.meta.kv_indptr.tolist() == [0, prefix_length]
        assert self.meta.kv_indices[prefix_length - 1].item() == prefix_length + 99
        view = self.meta.kv_indices[prefix_length - 4:prefix_length]
        self.output = Output(False, Logits(view, view))

    monkeypatch.setattr(CompactTargetGraph, "_launch", capture)
    pool = NS(page_size=16)
    graphs = CompactTargetGraphs(CompactGraphConfig.parse("1"), exact_rows=True, fixed_widths=(4,))
    graphs.pool = pool
    graphs.entries[(1, 4)] = graph
    output = graphs.run(NS(token_to_kv_pool=pool, attn_backend=backend), None, active, layout, (prefix_length,), None)
    assert output.can_run_graph and backend.forward_metadata is stale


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
@pytest.mark.parametrize(
    ("first", "second", "long_verify"),
    [((4, 4), (4, 4), False), ((3, 4), (4, 3), False), ((4, 4), (4, 4), True)],
    ids=("full", "mixed", "vela-page16-16k-to-32k"),
)
def test_exact_target_graph_rebinds_requests_slots_and_prefix_offsets(first, second, long_verify):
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

    def init_metadata(batch):
        assert batch is active
        backend.forward_metadata = fresh

    backend = NS(max_context_len=40960 if long_verify else 16, forward_metadata=None,
                 init_forward_metadata=init_metadata)
    runner = NS(attn_backend=backend, token_to_kv_pool=NS(page_size=16), device_timer=None,
                kv_index_translator=NS(plan=plan))
    graphs = CompactTargetGraphs(CompactGraphConfig.parse("2"), exact_rows=True, allow_full_width=True)

    if long_verify:
        pytest.importorskip("triton")
        from vlm_dflash.serving._sglang_vela_verify_triton import verify_attention

        rng = torch.Generator(device="cuda").manual_seed(16)

        def bf16_noise(*shape):
            return torch.randn(shape, generator=rng, device="cuda", dtype=torch.bfloat16)

        # Resident page-major storage and separately projected candidate K/V.
        keys = bf16_noise(2304, 16, 2, 64)
        values = bf16_noise(*keys.shape).mul_(0.25)
        query = bf16_noise(8, 8, 64)
        k_extend = bf16_noise(8, 2, 64)
        v_extend = bf16_noise(8, 2, 64).mul_(0.25)

    def forward(batch):
        backend.init_forward_metadata(batch)
        metadata = backend.forward_metadata
        if long_verify:
            output = torch.empty_like(query)
            verify_attention(query, keys, values, output, metadata.qo_indptr, metadata.kv_indptr, metadata.kv_indices,
                             max_width=4, max_kv_len=40960, page_size=16, k_extend=k_extend, v_extend=v_extend)
            return Output(False, Logits(output, output))
        query_rows = torch.arange(batch.input_ids.numel(), device="cuda")
        request = (query_rows >= metadata.qo_indptr[1]).long()
        prefix_slot = metadata.kv_indices[metadata.kv_indptr[request]]
        output = torch.stack((batch.input_ids, batch.positions, *batch.mrope_positions, batch.out_cache_loc,
                              batch.req_pool_indices[request], batch.seq_lens[request], prefix_slot))
        output = output.transpose(0, 1)
        return Output(False, Logits(output, output))

    first_prefixes, second_prefixes = ((16384, 96), (32768, 32)) if long_verify else ((2, 3), (4, 1))
    for widths, prefix_lengths, request_ids, offset in (
        (first, first_prefixes, (5, 7), 0),
        (second, second_prefixes, (7, 5), 100),
    ):
        layout = PackedRows.make(widths, 4, "cuda")
        rows = torch.arange(sum(widths), device="cuda") + offset
        positions = rows + 15
        mrope = torch.stack((positions, positions + 1, positions + 2))
        cache_loc = rows + 50
        seq_lens = prefix_lengths
        prefix_ptr = tensor((0, prefix_lengths[0], sum(prefix_lengths)))
        kv_indices = offset + 1000 + torch.arange(sum(prefix_lengths), device="cuda")
        fresh = Metadata(tensor((0, 4, 8)), prefix_ptr, kv_indices)
        stale = Metadata(tensor((0, 3, 6)), tensor((0, 1, 2)), tensor((1, 2)))
        backend.forward_metadata = stale
        ragged = NS(qo_indptr_device=torch.tensor((0, widths[0], sum(widths)), dtype=torch.int32, device="cuda"))
        active = Batch(rows, positions, mrope, cache_loc, tensor(request_ids), tensor(seq_lens),
                      Spec(rows, positions, ragged_verify_layout=ragged))
        output = graphs.run(runner, forward, active, layout, prefix_lengths, None)
        assert output.can_run_graph
        assert backend.forward_metadata is stale
        if long_verify:
            expected = []
            for row, slots in enumerate(kv_indices.split(prefix_lengths)):
                candidates = slice(row * 4, (row + 1) * 4)
                k = torch.cat((keys.flatten(0, 1)[slots], k_extend[candidates])).float().repeat_interleave(4, dim=1)
                v = torch.cat((values.flatten(0, 1)[slots], v_extend[candidates])).float().repeat_interleave(4, dim=1)
                scores = torch.einsum("qhd,khd->hqk", query[candidates].float(), k) / 8
                ids = torch.arange(4, device="cuda")
                scores[..., -4:] = scores[..., -4:].masked_fill(ids[None, :] > ids[:, None], -torch.inf)
                expected.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v))
            torch.testing.assert_close(output.logits_output.next_token_logits.float(), torch.cat(expected), rtol=0, atol=3e-3)
        else:
            owners = tensor([0] * widths[0] + [1] * widths[1])
            expected = torch.stack((rows, positions, *mrope, cache_loc, tensor(request_ids)[owners],
                                    tensor(seq_lens)[owners], kv_indices[prefix_ptr[:-1][owners]])).T
            torch.testing.assert_close(output.logits_output.next_token_logits, expected, rtol=0, atol=0)
    assert graphs.captures == 1 and graphs.replays == 2 and graphs.padded_rows == 0
    assert graphs.layout_changes == int(first != second)
