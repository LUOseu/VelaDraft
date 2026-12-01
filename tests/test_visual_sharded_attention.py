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


def _distributed_case(rank, port_path, empty, device_type="cpu", bf16=False):
    from vlm_dflash.dflash.visual_sharded_attention import visual_sharded_attention

    torch.set_num_threads(1)
    device = torch.device(device_type, rank) if device_type == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dtype = torch.bfloat16 if bf16 else torch.float32 if device.type == "cuda" else torch.float64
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
        rq, rk, rv, rlk, rlv = ([t.float() for t in items] if bf16 else items for items in (qs, ks, vs, lk, lv))
        expected = [
            _dense(
                rq[r],
                torch.cat((*rk, rlk[r]), dim=1),
                torch.cat((*rv, rlv[r]), dim=1),
                torch.cat((torch.cat(orig)[None] < cutoff[r][:, None], visibility[r]), dim=1),
            ).to(dtype)
            for r in range(2)
        ]
        atol, rtol = (7e-3, 1e-2) if bf16 else (2e-5, 2e-5) if device.type == "cuda" else (1e-10, 1e-9)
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


def _distributed_pavb_case(rank, rendezvous):
    from vlm_dflash.dflash.visual_sharded_attention import visual_sharded_attention

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=12))
    try:
        rng = torch.Generator().manual_seed(101)

        def make(shape, trainable=True):
            return torch.randn(shape, dtype=torch.float64, generator=rng).requires_grad_(trainable)

        q = [make((4, 2, 8)), make((4, 3, 8))]
        visual_q = [make(t.shape) for t in q]
        vk = [make((2, 2, 8), False) for _ in q]
        vv = [make((2, 2, 8), False) for _ in q]
        lk = [make((2, 3, 8)) for _ in q]
        lv = [make((2, 3, 8)) for _ in q]
        pos = [torch.tensor([3, 5]), torch.tensor([4, 7])]
        cut = [torch.tensor([0, 6]), torch.tensor([5, 7, 8])]
        mask = [torch.arange(3)[None, :] < c[:, None] for c in cut]
        expected = []
        keys = torch.cat(vk, dim=1).repeat_interleave(2, dim=0)
        values = torch.cat(vv, dim=1).repeat_interleave(2, dim=0)
        for idx in range(2):
            visual_scores = (visual_q[idx] @ keys.transpose(-1, -2)) / 8**0.5
            local_scores = (q[idx] @ lk[idx].repeat_interleave(2, dim=0).transpose(-1, -2)) / 8**0.5
            visible = torch.cat((torch.cat(pos)[None] < cut[idx][:, None], mask[idx]), dim=1)
            scores = torch.cat((visual_scores, local_scores), dim=-1)
            scores = scores.masked_fill(~visible, -torch.inf).masked_fill(~visible.any(-1)[:, None], 0.)
            visual_prob, local_prob = (scores.softmax(-1) * visible).split((4, 3), dim=-1)
            expected.append((local_prob @ lv[idx].repeat_interleave(2, dim=0), visual_prob @ values))
        local, visual = visual_sharded_attention(
            q[rank], cut[rank], vk[rank], vv[rank], pos[rank], lk[rank], lv[rank], mask[rank], chunk_rows=1,
            visual_query=visual_q[rank], return_components=True,
        )
        torch.testing.assert_close((local, visual), expected[rank], atol=1e-10, rtol=1e-9)
        inputs = [part[rank] for part in (q, visual_q, lk, lv)]
        expected_grads = torch.autograd.grad(sum((a + 1.7 * b).square().sum() for a, b in expected), inputs)
        actual_grads = torch.autograd.grad((local + 1.7 * visual).square().sum(), inputs)
        torch.testing.assert_close(actual_grads, expected_grads, atol=1e-10, rtol=1e-9)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
def test_visual_sharded_separate_queries_and_outputs_keep_joint_gradients(tmp_path):
    mp.spawn(_distributed_pavb_case, args=(str(tmp_path / "pavb-rendezvous"),), nprocs=2, join=True)


@pytest.mark.skipif(not dist.is_nccl_available() or torch.cuda.device_count() < 2, reason="Requires two CUDA ranks")
@pytest.mark.parametrize("empty", [False, True], ids=["ragged", "idle"])
@pytest.mark.parametrize("bf16", [False, True], ids=["fp32", "bf16"])
def test_fused_visual_sharded_operator_matches_dense_on_two_nccl_ranks(tmp_path, empty, bf16):
    pytest.importorskip("triton")
    if bf16 and any(torch.cuda.get_device_capability(rank)[0] < 8 for rank in range(2)):
        pytest.skip("Requires native BF16 on both CUDA devices")
    mp.spawn(_distributed_case, args=(str(Path(tmp_path) / "rendezvous"), empty, "cuda", bf16), nprocs=2, join=True)


_CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA and Triton")


@pytest.mark.parametrize(("device", "dtype"), [
    pytest.param("cpu", torch.float64, id="cpu-fp64"),
    pytest.param("cpu", torch.bfloat16, id="cpu-bf16"),
    pytest.param("cuda", torch.float32, marks=_CUDA_REQUIRED, id="cuda-fp32"),
    pytest.param("cuda", torch.bfloat16, marks=_CUDA_REQUIRED, id="cuda-bf16"),
])
@pytest.mark.parametrize("visual_trainable", [False, True])
@pytest.mark.parametrize("empty", [False, True], ids=["unsorted", "empty_shard"])
def test_fused_visual_state_matches_full_attention_with_unsorted_positions(device, dtype, visual_trainable, empty):
    from vlm_dflash.dflash.visual_sharded_attention import visual_sharded_attention

    if device == "cuda":
        pytest.importorskip("triton")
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
    rq, rvk, rvv, rlk, rlv = (t.float() if dtype == torch.bfloat16 else t for t in (q, vk, vv, lk, lv))
    expected = _dense(rq, torch.cat((rvk, rlk), dim=1), torch.cat((rvv, rlv), dim=1),
                      torch.cat((pos[None, :] < cutoffs[:, None], local_mask), dim=1)).to(dtype)
    inputs = tuple(t for t in (q, vk, vv, lk, lv) if t.requires_grad)
    dy = make(q.shape, False)
    got, want = torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(expected, inputs, dy)
    tol = 1e-2 if dtype == torch.bfloat16 else 2e-5 if device == "cuda" else 1e-10
    for value, reference in zip((actual, *got), (expected, *want), strict=True):
        torch.testing.assert_close(value, reference, atol=tol, rtol=tol)


@_CUDA_REQUIRED
@pytest.mark.parametrize("gradients", ["qkv", "q", "k", "v"])
def test_bf16_visual_shard_state_matches_fp32_output_lse_and_gradients(gradients):
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires native BF16")
    from vlm_dflash.dflash._visual_sharded_triton import cuda_visual_shard_state
    from vlm_dflash.dflash.visual_sharded_attention import _attention_state

    rng = torch.Generator(device="cuda").manual_seed(171)
    q = torch.randn((1, 32, 11, 128), device="cuda", generator=rng).bfloat16()
    k = torch.randn((8, 137, 128), device="cuda", generator=rng).bfloat16()
    v = torch.randn(k.shape, device="cuda", generator=rng).bfloat16()
    positions = torch.randperm(k.size(1), device="cuda", generator=rng) * 3
    cutoffs = torch.tensor([[0, 1, 211, 22, 71, 364, 151, 18, 204, 400, 99]], device="cuda")
    scale = q.size(-1) ** -0.5
    for name, tensor in zip("qkv", (q, k, v), strict=True):
        tensor.requires_grad_(name in gradients)
    inputs = tuple(t for t in (q, k, v) if t.requires_grad)
    actual = cuda_visual_shard_state(q, k, v, cutoffs, positions, scale)
    expected = _attention_state(q.float(), k.float(), v.float(), positions < cutoffs[..., None], scale)
    upstream = tuple(torch.randn(t.shape, device="cuda", generator=rng) for t in expected)
    got = torch.autograd.grad(actual, inputs, upstream)
    # The dense LSE does not require grad when V is the only trainable input.
    differentiable = [(output, gradient) for output, gradient in zip(expected, upstream, strict=True)
                      if output.requires_grad]
    outputs, gradients_out = zip(*differentiable, strict=True)
    want = torch.autograd.grad(outputs, inputs, gradients_out)
    assert actual[0].dtype == actual[1].dtype == torch.float32
    torch.testing.assert_close(actual[1], expected[1], atol=2e-5, rtol=2e-5)
    assert torch.count_nonzero(actual[0][..., 0, :]) == 0
    for result, reference in zip((actual[0], *got), (expected[0], *want), strict=True):
        assert torch.isfinite(result).all()
        relative_l2 = torch.linalg.vector_norm((result - reference).float()) / reference.float().norm()
        assert relative_l2 < 0.008


def _kv_exchange_subgroup_case(rank, rendezvous):
    from vlm_dflash.dflash.visual_sharded_attention import visual_sharded_attention

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=12))
    try:
        group = dist.new_group([0, 1])
        generator = torch.Generator().manual_seed(731)

        def tensor(heads, rows):
            return torch.randn(heads, rows, 8, dtype=torch.float64, generator=generator).requires_grad_()

        # Rank 0 has all queries and no visual rows. Rank 1 has no queries but
        # owns the keys and must receive the derivative from rank 0.
        q = [tensor(4, 3), tensor(4, 0)]
        k, v = ([tensor(2, 0), tensor(2, 3)] for _ in range(2))
        local_k, local_v = ([tensor(2, 2), tensor(2, 2)] for _ in range(2))
        positions = [torch.empty(0, dtype=torch.long), torch.tensor([5, 1, 3])]
        cutoff = [torch.tensor([0, 3, 9]), torch.empty(0, dtype=torch.long)]
        mask = [torch.tensor([[False, False], [True, False], [True, True]]), torch.empty(0, 2, dtype=torch.bool)]
        inputs = (q, k, v, local_k, local_v)
        expected = [_dense(q[i], torch.cat((*k, local_k[i]), 1), torch.cat((*v, local_v[i]), 1),
                           torch.cat((torch.cat(positions)[None] < cutoff[i][:, None], mask[i]), -1))
                    for i in range(2)]
        actual = visual_sharded_attention(q[rank], cutoff[rank], k[rank], v[rank], positions[rank],
                                          local_k[rank], local_v[rank], mask[rank], group=group,
                                          exchange="kv")
        local_inputs = [x[rank] for x in inputs]
        reference_loss = sum(x.square().sum() for x in expected)
        local_loss = actual.square().sum()
        want_grads = torch.autograd.grad(reference_loss, local_inputs, retain_graph=True)
        got_grads = torch.autograd.grad(local_loss, local_inputs, retain_graph=True)
        torch.testing.assert_close(actual, expected[rank], atol=1e-10, rtol=1e-9)
        torch.testing.assert_close(got_grads, want_grads, atol=1e-10, rtol=1e-9)
        # Restrict what each rank differentiates. The rank asking only for
        # dQ must still send the visual gradient to the KV owner's backward.
        one_input = local_inputs[rank]
        got, = torch.autograd.grad(local_loss, one_input)
        want, = torch.autograd.grad(reference_loss, one_input)
        torch.testing.assert_close(got, want, atol=1e-10, rtol=1e-9)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo")
def test_kv_exchange_retains_remote_gradients_on_idle_query_rank(tmp_path):
    mp.spawn(_kv_exchange_subgroup_case, args=(str(tmp_path / "gloo"),), nprocs=2, join=True)
