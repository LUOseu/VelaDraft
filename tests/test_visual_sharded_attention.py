from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import distributed as dist
from torch import multiprocessing as mp


def _dense(q, k, v, visibility):
    groups = q.size(0) // k.size(0)
    scores = (q @ k.repeat_interleave(groups, dim=0).transpose(-1, -2)) / q.size(-1) ** 0.5
    scores = scores.masked_fill(~visibility.unsqueeze(0), -torch.inf)
    visible = visibility.any(-1)
    scores = scores.masked_fill(~visible[None, :, None], 0)
    return (scores.softmax(-1) @ v.repeat_interleave(groups, dim=0)).masked_fill(~visible[None, :, None], 0)


def _distributed_case(rank, port_path, empty):
    from vlm_dflash.dflash.visual_sharded_attention import visual_sharded_attention

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + port_path, rank=rank, world_size=2, timeout=timedelta(seconds=8)
    )
    try:
        rng = torch.Generator().manual_seed(219)
        make = lambda shape: torch.randn(shape, dtype=torch.float64, generator=rng).requires_grad_()
        qs = [make((4, q, 5)) for q in (4, 0 if empty else 3)]
        ks = [make((2, v, 5)) for v in (3, 0 if empty else 4)]
        vs = [make((2, v, 5)) for v in (3, 0 if empty else 4)]
        lk = [make((2, 6, 5)) for _ in range(2)]
        lv = [make((2, 6, 5)) for _ in range(2)]
        orig = [torch.tensor([1, 3, 4]), torch.tensor([6, 7, 9, 10])]
        cutoff = [torch.tensor([0, 3, 8, 17]), torch.tensor([4, 5, 9])]
        visibility = [
            torch.tensor(
                [
                    [False, False, False, False, False, False],
                    [True, True, False, False, True, True],
                    [True, False, True, False, True, True],
                    [True, True, True, True, True, True],
                ]
            ),
            torch.tensor(
                [
                    [True, False, True, True, True, False],
                    [True, True, True, False, True, False],
                    [True, True, True, True, True, True],
                ]
            ),
        ]
        if empty:
            qs[1] = qs[1].detach()
            orig[1] = orig[1][:0]
            cutoff[1] = cutoff[1][:0]
            visibility[1] = visibility[1][:0]
        dy = [make(q.shape).detach() for q in qs]
        events = []
        native_gather, native_reduce, native_einsum = dist.all_gather, dist.all_reduce, torch.einsum

        class TracedWork:
            def __init__(self, work, name):
                self.work = work
                self.name = name

            def wait(self):
                events.append(f"wait_{self.name}")
                return self.work.wait()

        def gather(outputs, payload, **kwargs):
            work = native_gather(outputs, payload, **kwargs)
            if kwargs.get("async_op"):
                name = "queries" if payload.ndim == 3 else "cutoffs"
                events.append(f"launch_{name}")
                return TracedWork(work, name)
            return work

        def reduce(payload, **kwargs):
            work = native_reduce(payload, **kwargs)
            if kwargs.get("async_op") and kwargs["op"] == dist.ReduceOp.MAX:
                events.append("launch_peak")
                return TracedWork(work, "peak")
            return work

        def einsum(equation, *operands):
            if operands[1].size(1) == lk[rank].size(1):
                # Every visual chunk has at most two keys, while private K/V has six.
                events.append("private_scores" if equation == "whgqd,hkd->whgqk" else "private_values")
            return native_einsum(equation, *operands)

        with (
            patch.object(dist, "all_gather", gather),
            patch.object(dist, "all_reduce", reduce),
            patch.object(torch, "einsum", einsum),
        ):
            got = visual_sharded_attention(
                qs[rank], cutoff[rank], ks[rank], vs[rank], orig[rank], lk[rank], lv[rank], visibility[rank],
                chunk_rows=2,
            )
        assert events[:3] == ["launch_queries", "launch_cutoffs", "private_scores"]
        assert set(events[3:5]) == {"wait_queries", "wait_cutoffs"}
        assert events[5:] == ["launch_peak", "private_values", "wait_peak"]
        expected = [
            _dense(
                qs[r],
                torch.cat((*ks, lk[r]), dim=1),
                torch.cat((*vs, lv[r]), dim=1),
                torch.cat((torch.cat(orig)[None] < cutoff[r][:, None], visibility[r]), dim=1),
            )
            for r in range(2)
        ]
        torch.testing.assert_close(got, expected[rank], rtol=1e-10, atol=1e-10)
        inputs = [p[rank] for p in (qs, ks, vs, lk, lv) if p[rank].requires_grad]
        ref = torch.autograd.grad(sum((x * g).sum() for x, g in zip(expected, dy)), inputs)
        actual = torch.autograd.grad((got * dy[rank]).sum(), inputs)
        for a, b in zip(actual, ref, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.parametrize("empty", [False, True], ids=["ragged", "idle"])
def test_visual_sharded_operator_matches_dense_forward_and_full_backward(tmp_path, empty):
    mp.spawn(_distributed_case, args=(str(Path(tmp_path) / "rendezvous"), empty), nprocs=2, join=True)
