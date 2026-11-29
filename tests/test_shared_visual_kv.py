"""Serving primitive on borrowed native target pages and separate local draft KV."""
from __future__ import annotations

import pytest
import torch


def case(device, dtype):
    gen = torch.Generator(device=device).manual_seed(271)
    def normal(*shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=gen)
    # K and V are disjoint views of one native allocation, with a stride between pages.
    store = normal(4, 2, 3, 2, 32)
    q = normal(3, 3, 6, 32).transpose(1, 2)
    lk, lv = (normal(3, 5, 3, 32).transpose(1, 2) for _ in range(2))
    slots = torch.tensor([[6, -1, 1, 8], [-1, -1, -1, -1], [1, 9, -1, -1]], device=device)
    vis = torch.ones((3, 3, 5), dtype=torch.bool, device=device)
    vis[0, 0, :2] = False
    vis[1, 1] = False
    vis[2, :, 3:] = False
    return store, q, lk, lv, slots, vis


def independent(q, pk, pv, slots, lk, lv, vis, scale=None, visual_logit_bias=0.):
    # Dense oracle materializes each request's borrowed rows and expands both
    # GQA groups independently. Every query normalizes over the concatenation.
    outs = []
    for b in range(q.shape[0]):
        ids = slots[b][slots[b] >= 0].long()
        gather_k, gather_v = (t[ids // pk.size(1), ids % pk.size(1)].transpose(0, 1) for t in (pk, pv))
        k, v = (torch.cat((borrowed.repeat_interleave(q.size(1) // borrowed.size(0), 0),
                           local[b].repeat_interleave(q.size(1) // local.size(1), 0)), 1).double()
                for borrowed, local in ((gather_k, lk), (gather_v, lv)))
        allowed = torch.cat((torch.ones(q.size(2), len(ids), device=q.device, dtype=torch.bool), vis[b]), -1)
        scores = q[b].double() @ k.transpose(1, 2) * (q.size(-1) ** -0.5 if scale is None else scale)
        scores[..., :len(ids)] += visual_logit_bias
        probs = scores.masked_fill(~allowed, -torch.inf).softmax(-1).nan_to_num(0.)
        outs.append(probs @ v)
    return torch.stack(outs).to(q.dtype)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_visual_logit_bias_matches_dense_and_leaves_text_only_requests_unchanged(device):
    from vlm_dflash.serving.shared_visual_kv import shared_visual_kv_attention

    dtype = torch.bfloat16 if device == "cuda" else torch.float64
    store, q, lk, lv, slots, visibility = case(device, dtype)
    original = store.clone()
    pk, pv = store[:, 0], store[:, 1]
    inputs = (q, pk, pv, slots, lk, lv)
    default = shared_visual_kv_attention(*inputs, local_visibility=visibility)
    tol = 0.025 if device == "cuda" else 1e-8
    for bias in (-1.75, 2.5):
        actual = shared_visual_kv_attention(*inputs, local_visibility=visibility, visual_logit_bias=bias)
        dense = independent(*inputs, visibility, visual_logit_bias=bias)
        torch.testing.assert_close(actual, dense, atol=tol, rtol=tol)
        torch.testing.assert_close(actual[1], default[1], atol=0, rtol=0)
        assert not torch.equal(actual[0], default[0])
    torch.testing.assert_close(store, original, atol=0, rtol=0)
    with pytest.raises(ValueError, match="finite host scalar"):
        shared_visual_kv_attention(*inputs, visual_logit_bias=float("inf"))


def test_borrowed_pages_gqa_ragged_and_local_visibility():
    from vlm_dflash.serving.shared_visual_kv import shared_visual_kv_attention
    store, q, lk, lv, slots, vis = case("cpu", torch.float64)
    before = store.clone()
    pk, pv = store[:, 0], store[:, 1]
    assert pk.untyped_storage().data_ptr() == pv.untyped_storage().data_ptr() == store.untyped_storage().data_ptr()
    out = torch.empty(q.shape, dtype=q.dtype)
    got = shared_visual_kv_attention(q, pk, pv, slots, lk, lv, local_visibility=vis, scale=.19, out=out)
    assert got.data_ptr() == out.data_ptr()
    torch.testing.assert_close(got, independent(q, pk, pv, slots, lk, lv, vis, .19))
    assert torch.count_nonzero(got[1, :, 1]) == 0
    torch.testing.assert_close(store, before, rtol=0, atol=0)
    # Mutating the backing store through the native page owner changes the next read.
    store[0, 1, 1].add_(7)
    new = shared_visual_kv_attention(q, pk, pv, slots, lk, lv, local_visibility=vis, scale=.19)
    torch.testing.assert_close(new, independent(q, pk, pv, slots, lk, lv, vis, .19))
    assert not torch.equal(got[0], new[0])
    unmasked = shared_visual_kv_attention(q, pk, pv, slots, lk, lv)
    torch.testing.assert_close(unmasked, independent(q, pk, pv, slots, lk, lv, torch.ones_like(vis)))


def test_entire_attention_empty():
    from vlm_dflash.serving.shared_visual_kv import shared_visual_kv_attention
    store, q, lk, lv, slots, _ = case("cpu", torch.float64)
    out = shared_visual_kv_attention(q, store[:0, 0], store[:0, 1], slots[:, :0], lk[:, :, :0], lv[:, :, :0])
    assert torch.equal(out, torch.zeros_like(q))


@pytest.mark.parametrize("bad", [[-2, -1, 1, 2], [12, -1, 2, 1], [4, -1, 2, 4]])
def test_malformed_borrowed_slots_rejected_in_eager(bad):
    from vlm_dflash.serving.shared_visual_kv import shared_visual_kv_attention
    store, q, lk, lv, slots, _ = case("cpu", torch.float64)
    slots[1] = torch.tensor(bad)
    with pytest.raises(ValueError, match="slot"):
        shared_visual_kv_attention(q, store[:, 0], store[:, 1], slots, lk, lv)


def test_output_cannot_overwrite_target_pages():
    from vlm_dflash.serving.shared_visual_kv import shared_visual_kv_attention
    store, q, lk, lv, slots, _ = case("cpu", torch.float64)
    q = q[:1, :, :1]
    slots, lk, lv = slots[:1], lk[:1], lv[:1]
    out_alias = store.view(-1)[:q.numel()].view(q.shape)
    with pytest.raises(ValueError, match="alias"):
        shared_visual_kv_attention(q, store[:, 0], store[:, 1], slots, lk, lv, out=out_alias)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA and Triton")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_graph_reuses_target_pages_and_accepts_new_visual_lists(dtype):
    pytest.importorskip("triton")
    from vlm_dflash.serving.shared_visual_kv import shared_visual_kv_attention
    store, q, lk, lv, slots, vis = case("cuda", dtype)
    pk, pv = store[:, 0], store[:, 1]
    native_ptr = store.untyped_storage().data_ptr()
    out = torch.empty(q.shape, device=q.device, dtype=dtype)
    bias = -1.25 if dtype == torch.bfloat16 else 0.
    def op():
        return shared_visual_kv_attention(q, pk, pv, slots, lk, lv, local_visibility=vis, out=out, visual_logit_bias=bias)
    op()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op()
    assert captured.data_ptr() == out.data_ptr()
    for i in range(2):
        if i:
            slots.copy_(torch.tensor([[-1, 4, 9, 0], [11, -1, -1, -1], [-1] * 4], device=q.device))
            store[3, 1, 2].add_(4)
            vis[1, 0] = False
        graph.replay()
        ref = independent(q.cpu(), pk.cpu(), pv.cpu(), slots.cpu(), lk.cpu(), lv.cpu(), vis.cpu(), visual_logit_bias=bias)
        tol = .025 if dtype == torch.bfloat16 else 3e-5
        torch.testing.assert_close(out.cpu(), ref, atol=tol, rtol=tol)
    assert pk.untyped_storage().data_ptr() == pv.untyped_storage().data_ptr() == native_ptr
    slots[0, 0] = store.size(0) * store.size(2)  # invalid on replay, independent requests still run
    graph.replay()
    assert torch.count_nonzero(out[0]).item() == 0
    assert torch.count_nonzero(out[1]).item() > 0
    with pytest.raises(ValueError, match="slot"):
        op()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA and Triton")
def test_cuda_graph_replay_preserves_the_effective_visual_and_local_widths():
    pytest.importorskip("triton")
    from vlm_dflash.serving.shared_visual_kv import shared_visual_kv_attention

    _, q, _, _, _, _ = case("cuda", torch.bfloat16)
    rng = torch.Generator(device=q.device).manual_seed(729)
    store = torch.randn((32, 2, 4, 2, 32), device=q.device, dtype=q.dtype, generator=rng)
    lk, lv = (torch.randn((3, 3, 75, 32), device=q.device, dtype=q.dtype, generator=rng) for _ in range(2))
    slots = torch.arange(75, device=q.device).repeat(3, 1)
    slots[1, 14:] = -1
    vis = torch.ones((3, 3, 75), dtype=torch.bool, device=q.device)
    vis[1, 1] = False
    pk, pv = store[:, 0], store[:, 1]
    widths = torch.tensor([65, 67], device=q.device, dtype=torch.int32)

    def run():
        return shared_visual_kv_attention(
            q, pk, pv, slots, lk, lv, local_visibility=vis, active_widths=widths,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run()
    for visual, local in ((65, 67), (17, 31), (0, 1)):
        widths.copy_(torch.tensor([visual, local], device=q.device))
        slots[:, visual:] = 999  # Capacity outside the active width is irrelevant.
        graph.replay()
        expected = shared_visual_kv_attention(
            q, pk, pv, slots[:, :visual], lk[:, :, :local], lv[:, :, :local],
            local_visibility=vis[:, :, :local],
        )
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA and Triton")
@pytest.mark.parametrize(("splits", "stages"), [(2, 1), (4, 2), (8, 3)])
def test_cuda_split_kv_respects_attention_widths_and_empty_partitions(splits, stages, monkeypatch):
    pytest.importorskip("triton")
    from vlm_dflash.serving import _shared_visual_kv_triton as kernel
    from vlm_dflash.serving.shared_visual_kv import _resolved_visual_kv_attention

    rng = torch.Generator(device="cuda").manual_seed(721)
    store = torch.randn((26, 2, 8, 2, 48), device="cuda", dtype=torch.bfloat16, generator=rng)
    q = torch.randn((2, 6, 5, 48), device="cuda", dtype=store.dtype, generator=rng)
    lk, lv = (torch.randn((2, 3, 74, 48), device="cuda", dtype=store.dtype, generator=rng) for _ in range(2))
    slots = torch.randperm(208, device="cuda", generator=rng)[:194].repeat(2, 1)
    slots[1].fill_(-1)
    visibility = torch.ones((2, 5, 74), device="cuda", dtype=torch.bool)
    visibility[1, 0] = False
    widths = torch.tensor([153, 74], device="cuda", dtype=torch.int32)
    pk, pv = store[:, 0], store[:, 1]
    monkeypatch.setattr(kernel, "_configured_launch", lambda: (splits, stages))

    def run():
        return _resolved_visual_kv_attention(
            q, pk, pv, slots, lk, lv, local_visibility=visibility, active_widths=widths, visual_logit_bias=1.5,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for visual, local in ((153, 74), (76, 31), (1, 0), (0, 0)):
        widths.copy_(torch.tensor([visual, local], device="cuda"))
        graph.replay()
        expected = independent(
            q, pk, pv, slots[:, :visual], lk[:, :, :local], lv[:, :, :local],
            visibility[:, :, :local], visual_logit_bias=1.5,
        )
        torch.testing.assert_close(captured, expected, atol=0.02, rtol=0.015)
        assert torch.count_nonzero(captured[1, :, 0]).item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA and Triton")
def test_cuda_decode_multi_tile_gqa_without_tensor_page_gather():
    pytest.importorskip("triton")
    from torch.utils._python_dispatch import TorchDispatchMode
    from vlm_dflash.serving.shared_visual_kv import shared_visual_kv_attention

    gen = torch.Generator(device="cuda").manual_seed(319)
    def make(*shape):
        return torch.randn(shape, device="cuda", generator=gen)
    store = make(16, 2, 8, 2, 48)
    q = make(2, 8, 1, 48)
    lk, lv = make(2, 2, 78, 48), make(2, 2, 78, 48)
    slots = torch.stack([torch.randperm(128, device="cuda", generator=gen)[:73] for _ in range(2)]).int()
    slots[1, 19:] = -1
    pk, pv = store[:, 0], store[:, 1]
    original = store.cpu()
    native = store.untyped_storage().data_ptr()
    class NoTensorPageGather(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if (args and isinstance(args[0], torch.Tensor) and args[0].untyped_storage().data_ptr() == native
                    and func.overloadpacket in (torch.ops.aten.index, torch.ops.aten.index_select, torch.ops.aten.gather,
                                                torch.ops.aten.clone, torch.ops.aten._to_copy)):
                raise AssertionError(f"borrowed pages materialized through {func}")
            return func(*args, **(kwargs or {}))
    with NoTensorPageGather():
        actual = shared_visual_kv_attention(q, pk, pv, slots, lk, lv)
    torch.testing.assert_close(store.cpu(), original, atol=0., rtol=0.)
    visibility = torch.ones(2, 1, 78, dtype=torch.bool)
    expected = independent(q.cpu(), pk.cpu(), pv.cpu(), slots.cpu(), lk.cpu(), lv.cpu(), visibility)
    torch.testing.assert_close(actual.cpu(), expected, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("mode", ["ragged", "uniform_flash"])
def test_serving_primitive_benchmark_identifies_storage_and_comparator(tmp_path, mode):
    import json
    from pathlib import Path
    import subprocess
    import sys

    out = tmp_path / "m2.json"
    script = Path(__file__).resolve().parents[1] / "scripts/benchmark_shared_visual_kv.py"
    mode_args = [] if mode == "ragged" else ["--mode", mode]
    subprocess.run([sys.executable, str(script), *mode_args, "--device", "cpu", "--dtype", "float64", "--batch-size", "2",
                    "--queries", "3", "--heads", "6", "--kv-heads", "2", "--local-kv-heads", "3", "--head-dim", "7",
                    "--pages", "6", "--page-size", "4", "--slots", "8", "--local-length", "9", "--warmup", "1",
                    "--repeats", "2", "--out", str(out)], check=True)
    record = json.loads(out.read_text())
    assert record["scope"] == "paged_visual_kv_attention_primitive"
    assert record["native_kv_storage_shared"] and record["parity"]["passed"]
    assert record["arms"]["materialized"]["explicit_visual_gather_bytes"] > 0
    assert not record["arms"]["borrowed"]["cuda_graph"]
    assert record["arms"]["borrowed"]["peak_allocated_bytes"] is None
    assert record["mode"] == mode
    reference = record["arms"]["materialized"]
    assert reference["attention_mask"] == (mode == "ragged")
    assert not reference["forced_cuda_flash_measured"]
    if mode == "uniform_flash":
        assert record["valid_slots"] == [8, 8]
        assert reference["requested_sdpa_backend"] == "FLASH_ATTENTION"
        assert reference["kernel_backend"] == "cpu_unmasked_sdpa_oracle"
    else:
        assert record["valid_slots"] == [8, 7]
        assert reference["requested_sdpa_backend"] == "auto"


def test_uniform_comparator_requests_only_flash_and_passes_no_mask(monkeypatch):
    from scripts.benchmark_shared_visual_kv import materialized

    store, q, lk, lv, slots, _ = case("cpu", torch.float32)
    slots = torch.tensor([[0, 1], [2, 3], [4, 5]])
    def inspect_sdpa(query, key, value, *, attn_mask, enable_gqa):
        assert attn_mask is None
        assert torch.backends.cuda.flash_sdp_enabled()
        assert not torch.backends.cuda.math_sdp_enabled()
        assert not torch.backends.cuda.mem_efficient_sdp_enabled()
        assert not torch.backends.cuda.cudnn_sdp_enabled()
        assert key.size(2) == value.size(2) == slots.size(1) + lk.size(2)
        return torch.zeros_like(query)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", inspect_sdpa)
    materialized(q, store[:, 0], store[:, 1], slots, lk, lv, None, torch.empty_like(q), force_cuda_flash=True)
