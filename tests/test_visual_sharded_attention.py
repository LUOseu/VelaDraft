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


def _distributed_case(rank, port_path, empty, device_type="cpu"):
    from vlm_dflash.dflash.visual_sharded_attention import visual_sharded_attention

    torch.set_num_threads(1)
    device = torch.device(device_type, rank) if device_type == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dtype = torch.float32 if device.type == "cuda" else torch.float64
    dist.init_process_group(
        "nccl" if device.type == "cuda" else "gloo", init_method="file://" + port_path, rank=rank, world_size=2,
        timeout=timedelta(seconds=60 if device.type == "cuda" else 8),
    )
    try:
        rng = torch.Generator(device=device).manual_seed(219)
        make = lambda shape: torch.randn(shape, dtype=dtype, device=device, generator=rng).requires_grad_()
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
        orig, cutoff, visibility = ([x.to(device) for x in items] for items in (orig, cutoff, visibility))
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
                chunk_rows=2, fused_visual=device.type == "cuda",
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
        atol, rtol = (2e-5, 2e-5) if device.type == "cuda" else (1e-10, 1e-9)
        torch.testing.assert_close(got, expected[rank], rtol=rtol, atol=atol)
        inputs = [p[rank] for p in (qs, ks, vs, lk, lv) if p[rank].requires_grad]
        ref = torch.autograd.grad(sum((x * g).sum() for x, g in zip(expected, dy)), inputs)
        actual = torch.autograd.grad((got * dy[rank]).sum(), inputs)
        for a, b in zip(actual, ref, strict=True):
            torch.testing.assert_close(a, b, rtol=rtol, atol=atol)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.parametrize("empty", [False, True], ids=["ragged", "idle"])
def test_visual_sharded_operator_matches_dense_forward_and_full_backward(tmp_path, empty):
    mp.spawn(_distributed_case, args=(str(Path(tmp_path) / "rendezvous"), empty), nprocs=2, join=True)


@pytest.mark.skipif(not dist.is_nccl_available() or torch.cuda.device_count() < 2, reason="Requires two CUDA ranks")
@pytest.mark.parametrize("empty", [False, True], ids=["ragged", "idle"])
def test_fused_visual_sharded_operator_matches_dense_on_two_nccl_ranks(tmp_path, empty):
    pytest.importorskip("triton")
    mp.spawn(_distributed_case, args=(str(Path(tmp_path) / "rendezvous"), empty, "cuda"), nprocs=2, join=True)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA and Triton"))])
@pytest.mark.parametrize("visual_trainable", [False, True])
@pytest.mark.parametrize("empty", [False, True], ids=["unsorted", "empty_shard"])
def test_fused_visual_state_matches_full_attention_with_unsorted_positions(device, visual_trainable, empty):
    from vlm_dflash.dflash.visual_sharded_attention import visual_sharded_attention

    if device == "cuda":
        pytest.importorskip("triton")
    dtype = torch.float32 if device == "cuda" else torch.float64
    rng = torch.Generator(device=device).manual_seed(108)

    def make(shape, requires_grad=True):
        return torch.randn(shape, dtype=dtype, device=device, generator=rng).requires_grad_(requires_grad)

    cutoffs = torch.tensor([0, 19, 2, 7, 14], device=device)
    pos = torch.tensor([13, 1, 8, 7, 4, 2, 5, 3, 9], device=device)
    if empty:
        pos = pos[:0]
    local_mask = torch.arange(7, device=device)[None, :] < torch.arange(5, device=device)[:, None] * 2
    q = make((6, 5, 32))
    vk, vv = (make((2, pos.numel(), 32), visual_trainable) for _ in range(2))
    lk, lv = (make((2, 7, 32)) for _ in range(2))
    actual = visual_sharded_attention(q, cutoffs, vk, vv, pos, lk, lv, local_mask, fused_visual=True)
    expected = _dense(q, torch.cat((vk, lk), dim=1), torch.cat((vv, lv), dim=1),
                      torch.cat((pos[None, :] < cutoffs[:, None], local_mask), dim=1))
    inputs = tuple(t for t in (q, vk, vv, lk, lv) if t.requires_grad)
    dy = make(q.shape, False)
    got, want = torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(expected, inputs, dy)
    tol = 2e-5 if device == "cuda" else 1e-10
    for value, reference in zip((actual, *got), (expected, *want), strict=True):
        torch.testing.assert_close(value, reference, atol=tol, rtol=tol)
