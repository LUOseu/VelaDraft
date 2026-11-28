from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest
import torch

from vlm_dflash.serving._sglang_compact_verify_graph import (
    CompactGraphConfig, CompactTargetGraph, eager_compact_triton, stage_compact_rows,
)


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


def test_stage_compact_rows_clears_stale_indices_and_gives_padding_unique_sink_slots():
    captured = NS(
        input_ids=torch.full((8,), 999), positions=torch.full((8,), 999),
        mrope_positions=torch.full((3, 8), 999), out_cache_loc=torch.full((8,), 999),
        req_pool_indices=torch.full((2,), 999), seq_lens=torch.full((2,), 999),
    )
    previous = torch.arange(7, dtype=torch.long)
    runtime = NS(
        input_ids=previous + 100, positions=previous + 40,
        mrope_positions=(previous + 12).expand(3, 7),
        out_cache_loc=previous + 50, req_pool_indices=torch.tensor([8, 3]), seq_lens=torch.tensor([31, 19]),
    )
    offsets = torch.zeros(3, dtype=torch.int32)
    stage_compact_rows(captured, runtime, (3, 4), offsets, 16)
    assert offsets.tolist() == [0, 3, 8]
    assert captured.out_cache_loc.tolist() == [50, 51, 52, 53, 54, 55, 56, 0]
    runtime = NS(
        input_ids=torch.tensor([1, 2, 3, 4, 5]), positions=torch.tensor([70, 71, 72, 33, 34]),
        mrope_positions=torch.ones((3, 5), dtype=torch.long),
        out_cache_loc=torch.tensor([70, 72, 83, 98, 99]),
        req_pool_indices=torch.tensor([3, 8]), seq_lens=torch.tensor([70, 33]),
    )
    stage_compact_rows(captured, runtime, (2, 3), offsets, 16)
    assert offsets.tolist() == [0, 2, 8]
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
