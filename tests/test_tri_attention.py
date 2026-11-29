"""Three-segment attention against the repository's independent dense mask."""
from __future__ import annotations

import pytest
import torch

from vlm_dflash.dflash.mask import create_dflash_sdpa_mask


def dense_reference(q, k, v, anchors, keep, image_mask, block_size, *, causal, docs, anchor_docs, scale):
    mask = create_dflash_sdpa_mask(
        anchors, keep, image_mask.size(1), block_size, q.device, q.dtype, causal, docs, anchor_docs
    )
    # Independent dense GQA oracle. The candidate never expands K or V across query heads.
    repeats = q.size(1) // k.size(1)
    scores = (q @ k.repeat_interleave(repeats, 1).transpose(-1, -2)) * scale + mask
    return scores.softmax(-1) @ v.repeat_interleave(repeats, 1)


def metadata(device, context_len, block_size=3):
    anchors = torch.tensor([[0, 4, 7, context_len], [3, context_len, 2, 5]], device=device)
    keep = torch.tensor([[True, True, False, True], [False, True, True, True]], device=device)
    pos = torch.arange(context_len, device=device)
    # Repeated, unsorted document IDs exercise exact equality (the last ID is absent).
    docs = torch.stack(((pos // 2) % 3 - 1, pos % 2 + 5))
    anchor_docs = torch.tensor([[0, -1, 0, 1], [5, 6, 5, 14]], device=device)
    return anchors, keep, docs, anchor_docs


def visual_rows(layout, device, context_len):
    pos = torch.arange(context_len, device=device)
    if layout == "empty":
        return torch.zeros(2, context_len, device=device, dtype=torch.bool)
    if layout == "all":
        return torch.ones(2, context_len, device=device, dtype=torch.bool)
    if layout == "single":
        return torch.stack((pos == 2, (pos >= 3) & (pos < 7)))
    return torch.stack(((pos % 3 == 1) | (pos >= context_len - 2), (pos == 1) | (pos % 4 == 3)))


def contiguous_context_metadata(device):
    pos = torch.arange(96, device=device).unsqueeze(0)
    image = ((pos >= 5) & (pos < 17)) | ((pos >= 48) & (pos < 58)) | ((pos >= 68) & (pos < 79))
    anchors = torch.tensor([[0, 10, 24, 43, 54, 72, 85, 96]], device=device)
    keep = torch.tensor([[True, True, True, False, True, True, True, True]], device=device)
    return anchors, keep, image, torch.where(pos < 44, 7, -3), torch.where(anchors < 44, 7, -3)


@pytest.mark.parametrize("packed", [False, True])
def test_contiguous_context_proof_covers_split_text_and_rejects_three_runs(packed):
    from vlm_dflash.dflash.tri_attention import build_tri_attention_spec

    a, keep, image, docs, anchor_docs = contiguous_context_metadata("cpu")
    kw = dict(causal=True, ctx_doc_id=docs if packed else None, anchor_doc_id=anchor_docs if packed else None)
    indexed = build_tri_attention_spec(a, keep, image, 8, **kw)
    direct = build_tri_attention_spec(a, keep, image, 8, contiguous_context=True, **kw)
    assert indexed.context_run_ends is None
    torch.testing.assert_close(direct.context_indices, indexed.context_indices)
    torch.testing.assert_close(direct.segment_bounds, indexed.segment_bounds)
    physical, ends = direct.context_indices[0].tolist(), direct.context_run_ends[0].tolist()
    for start, end in enumerate(ends):
        assert physical[start:end] == list(range(physical[start], physical[start] + end - start))
        assert start < end <= len(physical)
        if end < len(physical):
            assert physical[end] != physical[end - 1] + 1

    lo, hi = direct.segment_bounds[0, 2, 2:].tolist()
    assert physical[lo:hi] == [*range(5), *range(17, 24)]
    assert ends[lo] == lo + 5 and ends[ends[lo]] >= hi
    lo, hi = direct.segment_bounds[0, -1, 2:].tolist()
    assert ends[ends[lo]] < hi


def test_contiguous_context_uses_indexed_metadata_for_routed_and_zero_context():
    from vlm_dflash.dflash.tri_attention import build_tri_attention_spec

    a, keep, image, docs, anchor_docs = contiguous_context_metadata("cpu")
    routes = torch.full((*a.shape, 2), -1, dtype=torch.int64)
    routes[..., 0] = 5
    kw = dict(ctx_doc_id=docs, anchor_doc_id=anchor_docs, routed_visual_indices=routes)
    routed = build_tri_attention_spec(a, keep, image, 8, contiguous_context=True, **kw)
    indexed = build_tri_attention_spec(a, keep, image, 8, **kw)
    assert routed.context_run_ends is None
    torch.testing.assert_close(routed.routed_visual_indices, indexed.routed_visual_indices)
    torch.testing.assert_close(routed.segment_bounds, indexed.segment_bounds)
    empty = build_tri_attention_spec(a, keep, image[:, :0], 8, contiguous_context=True)
    assert empty.context_run_ends is None


def test_contiguous_context_opt_in_changes_training_plan_and_validates_backend():
    from vlm_dflash.config import validate_runtime_config
    from vlm_dflash.training_plan import training_plan_digest

    base = {"drafter": {"attention_backend": "vela_attn"}}
    enabled = {"drafter": {**base["drafter"], "vela_contiguous_context": True}}
    disabled = {"drafter": {**base["drafter"], "vela_contiguous_context": False}}
    validate_runtime_config(enabled)
    assert training_plan_digest(base, "dflash") != training_plan_digest(enabled, "dflash")
    assert training_plan_digest(base, "dflash") == training_plan_digest(disabled, "dflash")
    with pytest.raises(ValueError, match="vela_contiguous_context"):
        validate_runtime_config({"drafter": {"attention_backend": "sdpa", "vela_contiguous_context": True}})


def test_contiguous_context_factory_forwards_switch_to_training_mask():
    from tests.test_trainer_smoke import _tiny_module
    from vlm_dflash.dflash.factory import build_trainer_module

    original = _tiny_module()
    cfg = {"drafter": {"attention_backend": "vela_attn", "vela_contiguous_context": True,
                       "mask_token_id": 255, "block_size": 8}}
    module = build_trainer_module(original.draft_model.config, {}, cfg, original.embed_tokens.weight.detach())
    a, keep, image, docs, anchor_docs = contiguous_context_metadata("cpu")
    noise = torch.empty(1, a.numel() * module.block_size, 64)
    spec = module._make_attention_mask(a, keep, image.size(1), noise, True, docs, anchor_docs, image_mask=image)
    assert module.execution_switches()["vela_contiguous_context"]
    assert spec.context_run_ends is not None


def run_parity(device, dtype, layout, causal, packed, context_len=11, block_size=3, dim=7, backward_mode="atomic",
               grouped_forward=False):
    from vlm_dflash.dflash.tri_attention import build_tri_attention_spec, tri_attention

    anchors, keep, docs, anchor_docs = metadata(device, context_len)
    if not packed:
        docs = anchor_docs = None
    image_mask = visual_rows(layout, device, context_len)
    spec = build_tri_attention_spec(anchors, keep, image_mask, block_size, causal=causal,
                                    ctx_doc_id=docs, anchor_doc_id=anchor_docs, backward_mode=backward_mode)
    gen = torch.Generator(device=device).manual_seed(834)
    def inputs(heads, rows):
        # Post-projection tensors can have noncontiguous head/token strides.
        x = torch.randn((2, rows, heads, dim), device=device, dtype=dtype, generator=gen)
        return x.transpose(1, 2).requires_grad_()

    q = inputs(6, anchors.size(1) * block_size)
    k, v = (inputs(2, context_len + q.size(2)) for _ in range(2))
    scale = 0.37
    out = tri_attention(q, k, v, spec, scale=scale, grouped_forward=grouped_forward)
    weight = inputs(q.size(1), q.size(2)).detach()
    grads = torch.autograd.grad(out, (q, k, v), weight)
    acc = torch.float64 if dtype == torch.float64 else torch.float32
    q0, k0, v0 = [t.detach().to(acc).requires_grad_() for t in (q, k, v)]
    ref = dense_reference(q0, k0, v0, anchors, keep, image_mask, block_size,
                          causal=causal, docs=docs, anchor_docs=anchor_docs, scale=scale)
    grad_ref = torch.autograd.grad(ref, (q0, k0, v0), weight.to(acc))
    tol = {torch.float64: (1e-11, 1e-11), torch.float32: (3e-5, 3e-5),
           torch.float16: (4e-3, 8e-3), torch.bfloat16: (3e-2, 4e-2)}[dtype]
    for actual, expected in zip((out, *grads), (ref, *grad_ref), strict=True):
        assert actual.dtype == dtype
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.to(acc), expected, atol=tol[0], rtol=tol[1])


@pytest.mark.parametrize("layout", ["empty", "single", "multiple", "all"])
@pytest.mark.parametrize("causal,packed", [(False, False), (True, False), (False, True), (True, True)])
def test_segmented_output_and_all_gqa_gradients(layout, causal, packed):
    run_parity(torch.device("cpu"), torch.float64, layout, causal, packed)


def test_noise_only_zero_context():
    run_parity(torch.device("cpu"), torch.float64, "empty", True, True, context_len=0)


def test_grouped_forward_option_preserves_cpu_output_and_gradients():
    run_parity(torch.device("cpu"), torch.float64, "multiple", True, True, grouped_forward=True)


@pytest.mark.parametrize("forward_tile", [(32, 64), (64, 32), (64, 64), "auto"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA and Triton"))])
def test_grouped_forward_shares_visual_tiles_across_anchors(forward_tile, device):
    from vlm_dflash.dflash.tri_attention import build_tri_attention_spec, tri_attention

    if device == "cuda":
        pytest.importorskip("triton")
    dtype = torch.float64 if device == "cpu" else torch.float16
    rng = torch.Generator(device=device).manual_seed(791)
    anchors, keep, docs, ids = metadata(device, 97)
    image = (torch.arange(97, device=device) % 16 < 12).expand(anchors.size(0), -1)
    spec = build_tri_attention_spec(anchors, keep, image, 8, causal=True, ctx_doc_id=docs, anchor_doc_id=ids,
                                    contiguous_context=True, backward_mode="kv_owner")
    q = torch.randn(spec.batch_size, 8, spec.query_len, 32, generator=rng, device=device, dtype=dtype).requires_grad_()
    kv = [torch.randn(spec.batch_size, 2, spec.ctx_len + spec.query_len, 32, generator=rng,
                      device=device, dtype=dtype).requires_grad_() for _ in range(2)]
    ref = dense_reference(q, *kv, anchors, keep, image, 8, causal=True, docs=docs, anchor_docs=ids, scale=32 ** -0.5)
    actual = tri_attention(q, *kv, spec, grouped_forward=True, forward_tile=forward_tile)
    dy = torch.randn(q.shape, generator=rng, device=device, dtype=dtype)
    want = torch.autograd.grad(ref, (q, *kv), dy)
    got = torch.autograd.grad(actual, (q, *kv), dy)
    tol = 1e-11 if device == "cpu" else 8e-3
    for output, reference in zip((actual, *got), (ref, *want), strict=True):
        torch.testing.assert_close(output, reference, atol=tol, rtol=tol)


@pytest.mark.parametrize("packed", [True, False])
def test_segment_indices_preserve_original_modalities_prefix_and_document(packed):
    from vlm_dflash.dflash.tri_attention import build_tri_attention_spec

    anchors, keep, docs, anchor_docs = metadata("cpu", 11)
    image = visual_rows("multiple", "cpu", 11)
    spec = build_tri_attention_spec(anchors, keep, image, 3, ctx_doc_id=docs if packed else None,
                                    anchor_doc_id=anchor_docs if packed else None)
    assert spec.context_indices.numel() == image.numel()
    assert spec.segment_bounds.shape == (*anchors.shape, 4)
    for b in range(len(anchors)):
        for a in range(anchors.size(1)):
            vl, vh, tl, th = spec.segment_bounds[b, a].tolist()
            visible = (torch.arange(image.size(1)) < anchors[b, a]) & keep[b, a]
            if packed:
                visible &= docs[b] == anchor_docs[b, a]
            for low, high, modality in [(vl, vh, image[b]), (tl, th, ~image[b])]:
                actual = spec.context_indices[b, low:high].long()
                expected = (visible & modality).nonzero().flatten()
                torch.testing.assert_close(actual, expected)


def test_future_image_and_other_blocks_do_not_affect_early_anchor():
    from vlm_dflash.dflash.tri_attention import build_tri_attention_spec, tri_attention

    a = torch.tensor([[2, 7]])
    image = torch.tensor([[False, True, True, False, False, True, True, False]])
    size = 2
    spec = build_tri_attention_spec(a, torch.ones_like(a, dtype=torch.bool), image, size)
    q = torch.arange(16, dtype=torch.float64).reshape(1, 2, 4, 2) / 10
    k = torch.randn(1, 1, 12, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    v = k.detach().clone().requires_grad_()
    out = tri_attention(q, k, v, spec)[:, :, :size]
    grad, = torch.autograd.grad(out.sum(), (v,))
    assert torch.count_nonzero(grad[:, :, 2:8]) == 0
    assert torch.count_nonzero(grad[:, :, 10:]) == 0
    assert torch.count_nonzero(grad[:, :, 1]) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("grouped_forward", [False, True])
@pytest.mark.parametrize("dtype,causal,packed", [(torch.float32, False, True), (torch.float16, True, True),
                                                  (torch.bfloat16, False, False)])
def test_cuda_forward_backward_odd_tiles_and_gqa(dtype, causal, packed, grouped_forward):
    pytest.importorskip("triton")
    run_parity(torch.device("cuda"), dtype, "multiple", causal, packed, context_len=89, block_size=11, dim=48,
               grouped_forward=grouped_forward)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("grouped_forward,backward_mode", [(False, "atomic"), (True, "atomic"), (True, "kv_owner")])
def test_cuda_contiguous_context_matches_dense_after_graph_replay(grouped_forward, backward_mode):
    pytest.importorskip("triton")
    from vlm_dflash.dflash.tri_attention import build_tri_attention_spec, tri_attention

    device = torch.device("cuda")
    a, keep, image, docs, anchor_docs = contiguous_context_metadata(device)
    seq, block, dim = image.size(1), 11, 32
    rows = a.size(1) * block
    gen = torch.Generator(device=device).manual_seed(691)

    def projection(heads, tokens):
        return torch.randn(1, tokens, heads, dim, device=device, generator=gen).transpose(1, 2).requires_grad_()

    q, k, v = projection(6, rows), projection(2, seq + rows), projection(2, seq + rows)
    dy = projection(6, rows).detach()

    def op():
        spec = build_tri_attention_spec(a, keep, image, block, causal=True, ctx_doc_id=docs,
                                        anchor_doc_id=anchor_docs, backward_mode=backward_mode,
                                        contiguous_context=True)
        output = tri_attention(q, k, v, spec, grouped_forward=grouped_forward)
        return (output, *torch.autograd.grad(output, (q, k, v), dy))

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        op()
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = op()

    for replay in range(2):
        if replay:
            a.add_(1).clamp_(max=seq)
            image.copy_(torch.arange(seq, device=device) % 3 == 0)
        graph.replay()
        ref = dense_reference(q, k, v, a, keep, image, block, causal=True, docs=docs,
                              anchor_docs=anchor_docs, scale=dim ** -0.5)
        grad_ref = torch.autograd.grad(ref, (q, k, v), dy)
        for actual, expected in zip(captured, (ref, *grad_ref), strict=True):
            torch.testing.assert_close(actual, expected, atol=4e-5, rtol=4e-5)


def test_benchmark_cpu_paired_arms_record_actual_counts_and_unmeasured_gpu(tmp_path):
    import json
    from pathlib import Path
    import subprocess
    import sys

    output = tmp_path / "tri.json"
    script = Path(__file__).resolve().parents[1] / "scripts/benchmark_tri_attention.py"
    subprocess.run([sys.executable, str(script), "--device", "cpu", "--dtype", "float64", "--context", "24",
                    "--anchors", "4", "--heads", "4", "--kv-heads", "2", "--head-dim", "7", "--block-size", "3",
                    "--packed-docs", "2", "--arms", "dense", "tri", "flex", "--warmup", "1", "--repeats", "1",
                    "--out", str(output)], check=True)
    report = json.loads(output.read_text())
    assert report["workload"]["packed_docs_per_row"] == 2
    assert report["workload"]["anchors_per_row"] == 4
    assert report["workload"]["forward_output_storage"] == "contiguous_BQHD"
    assert report["arms"]["tri"]["parity"]["passed"]
    assert report["independent_parity_verified"]
    assert report["arms"]["dense"]["parity"]["reference"] is None
    assert report["arms"]["dense"]["parity"]["passed"] is None
    assert set(report["arms"]["tri"]["parity"]["tensors"]) == {"output", "dq", "dk", "dv"}
    assert report["arms"]["tri"]["raw"][0]["backward_ms"] > 0
    assert report["arms"]["tri"]["raw"][0]["peak_allocated_bytes"] is None
    assert report["arms"]["flex"]["status"] == "unavailable"
    assert report["counters"]["tri"]["status"] == "unmeasured"


@pytest.mark.parametrize("backward_mode", ["atomic", "kv_owner"])
@pytest.mark.parametrize("width", [0, 5])
@pytest.mark.parametrize("grouped_forward", [False, True])
@pytest.mark.parametrize("device_name", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA and Triton"))])
def test_routed_visual_matches_sparse_dense_oracle_and_all_gradients(width, device_name, grouped_forward, backward_mode):
    from vlm_dflash.dflash.tri_attention import build_tri_attention_spec, tri_attention

    device = torch.device(device_name)
    if device.type == "cuda":
        pytest.importorskip("triton")
    dtype = torch.float64 if device.type == "cpu" else torch.float32
    anchors = torch.tensor([[6, 10, 2]], device=device)
    keep = torch.tensor([[True, True, False]], device=device)
    docs = torch.tensor([[0, 1, 0, 0, 1, 0, 1, 1, 0, 1]], device=device)
    anchor_docs = torch.tensor([[0, 1, 0]], device=device)
    image = torch.tensor([[True, True, True, False, True, True, True, False, True, False]], device=device)
    route = torch.tensor([[[5, 5, 1, 8, 3], [4, -1, 10, 7, 8], [0, 0, 1, 2, 3]]], device=device)[:, :, :width]
    size = 9
    spec = build_tri_attention_spec(anchors, keep, image, size, ctx_doc_id=docs, anchor_doc_id=anchor_docs,
                                    causal=True, routed_visual_indices=route, backward_mode=backward_mode)
    rows = size * anchors.size(1)
    gen = torch.Generator(device=device).manual_seed(47)
    def t(n, h):
        return torch.randn(1, n, h, 32, generator=gen, device=device, dtype=dtype).transpose(1, 2).requires_grad_()
    group = 3
    q, k, v = t(rows, 2 * group), t(10 + rows, 2), t(10 + rows, 2)
    mask = create_dflash_sdpa_mask(anchors, keep, 10, size, device, dtype, True, docs, anchor_docs)
    for a in range(anchors.size(1)):
        excluded = image[0] & ~(route[0, a, :, None] == torch.arange(10, device=device)).any(0)
        mask[0, 0, a * size:(a + 1) * size, :10].masked_fill_(excluded, -torch.inf)
    logits = q @ k.repeat_interleave(group, 1).transpose(-1, -2)
    ref = (logits / 32 ** 0.5 + mask).softmax(-1) @ v.repeat_interleave(group, 1)
    dy = t(rows, q.size(1)).detach()
    actual = tri_attention(q, k, v, spec, grouped_forward=grouped_forward)
    grads = torch.autograd.grad(actual, (q, k, v), dy)
    expected = torch.autograd.grad(ref, (q, k, v), dy)
    for a, b in zip((actual, *grads), (ref, *expected), strict=True):
        tol = 1e-11 if device.type == "cpu" else 3e-5
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)
    assert spec.routed_visual_indices.shape == route.shape
    assert spec.routed_visual_indices.numel() == anchors.numel() * width


def test_routed_benchmark_compares_the_same_restricted_layout(tmp_path):
    import json
    from pathlib import Path
    import subprocess
    import sys

    output = tmp_path / "routed.json"
    script = Path(__file__).resolve().parents[1] / "scripts/benchmark_tri_attention.py"
    subprocess.run([sys.executable, str(script), "--device", "cpu", "--dtype", "float64", "--context", "24",
                    "--anchors", "4", "--heads", "4", "--kv-heads", "2", "--head-dim", "7", "--block-size", "3",
                    "--packed-docs", "2", "--arms", "dense", "tri", "tri_owner", "--routed-k", "1", "--warmup", "0",
                    "--repeats", "1",
                    "--out", str(output)], check=True)
    report = json.loads(output.read_text())
    assert report["workload"]["layout"] == "routed_visual_subset"
    assert report["workload"]["routed_k"] == 1
    assert report["workload"]["logical_pairs_per_query_head"]["visual"] <= 12
    assert report["arms"]["tri"]["parity"]["reference"] == "dense"
    assert report["arms"]["tri"]["parity"]["passed"]
    assert report["arms"]["tri_owner"]["parity"]["reference"] == "dense"
    assert report["arms"]["tri_owner"]["parity"]["passed"]


def test_pinned_speculators_packed_mask_matches_dense_and_tri(tmp_path):
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    root = os.environ.get("VELADRAFT_SPECULATORS_ROOT")
    if not root:
        pytest.skip("set VELADRAFT_SPECULATORS_ROOT to a Speculators v0.8.1 checkout")
    output = tmp_path / "speculators.json"
    script = Path(__file__).resolve().parents[1] / "scripts/benchmark_tri_attention.py"
    subprocess.run([sys.executable, str(script), "--device", "cpu", "--dtype", "float64", "--context", "37",
                    "--anchors", "7", "--heads", "4", "--kv-heads", "2", "--head-dim", "7", "--block-size", "3",
                    "--packed-docs", "3", "--image-spans", "2", "--arms", "dense", "speculators", "tri",
                    "--speculators-root", root, "--warmup", "0", "--repeats", "1", "--out", str(output)], check=True)
    report = json.loads(output.read_text())
    arm = report["arms"]["speculators"]
    assert arm["implementation"] == "upstream_mask_cpu_sdpa_oracle"
    assert arm["upstream"]["commit"] == "a6578f87a5dd5587a2c620d61863aa54063fd47f"
    assert arm["parity"]["reference"] == "dense"
    assert arm["parity"]["passed"] and report["arms"]["tri"]["parity"]["passed"]
    assert set(arm["parity"]["tensors"]) == {"output", "dq", "dk", "dv"}


def test_owner_prefix_metadata_and_block_size_guard():
    from vlm_dflash.dflash.tri_attention import build_tri_attention_spec

    a, keep, docs, ids = metadata("cpu", 11)
    image = visual_rows("multiple", "cpu", 11)
    spec = build_tri_attention_spec(a, keep, image, 3, ctx_doc_id=docs, anchor_doc_id=ids, backward_mode="kv_owner")
    for b in range(2):
        for n in range(a.size(1)):
            lo, hi = spec.prefix_bounds[b, n].tolist()
            pos = torch.arange(11)
            actual = (pos >= lo) & (pos < hi) & (docs[b] == ids[b, n])
            expected = (pos < a[b, n]) & (docs[b] == ids[b, n]) & keep[b, n]
            torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="block size"):
        build_tri_attention_spec(a, keep, image, 65, backward_mode="kv_owner")


@pytest.mark.parametrize("mode", ["atomic", "kv_owner"])
@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA and Triton"))])
def test_frozen_visual_kv_preserves_query_text_and_noise_gradients(mode, routed, device):
    from vlm_dflash.dflash.tri_attention import build_tri_attention_spec, tri_attention

    if device == "cuda":
        pytest.importorskip("triton")
    dtype = torch.float64 if device == "cpu" else torch.float32
    anchors, keep, docs, ids = metadata(device, 11)
    image = visual_rows("multiple", device, 11)
    route = torch.arange(11, device=device).view(1, 1, -1).expand(*anchors.shape, -1) if routed else None
    spec = build_tri_attention_spec(anchors, keep, image, 3, causal=True, ctx_doc_id=docs, anchor_doc_id=ids,
                                    routed_visual_indices=route, backward_mode=mode)
    rng = torch.Generator(device=device).manual_seed(51)
    q = torch.randn(spec.batch_size, 6, spec.query_len, 32, generator=rng, device=device, dtype=dtype).requires_grad_()
    kv = [torch.randn(spec.batch_size, 2, spec.ctx_len + spec.query_len, 32, generator=rng,
                      device=device, dtype=dtype).requires_grad_() for _ in range(2)]
    frozen = torch.nn.functional.pad(image, (0, spec.query_len))[:, None, :, None]
    expected = dense_reference(q, *(torch.where(frozen, t.detach(), t) for t in kv), anchors, keep, image, 3,
                               causal=True, docs=docs, anchor_docs=ids, scale=32 ** -0.5)
    actual = tri_attention(q, *kv, spec, grouped_forward=True, frozen_visual_kv=True)
    upstream = torch.randn(q.shape, generator=rng, device=device, dtype=dtype)
    want = torch.autograd.grad(expected, (q, *kv), upstream)
    got = torch.autograd.grad(actual, (q, *kv), upstream)
    tol = 1e-11 if device == "cpu" else 4e-5
    for value, reference in zip((actual, *got), (expected, *want), strict=True):
        torch.testing.assert_close(value, reference, atol=tol, rtol=tol)

    actual = tri_attention(q, kv[0].detach(), kv[1], spec, grouped_forward=True)
    expected = dense_reference(q, kv[0].detach(), kv[1], anchors, keep, image, 3, causal=True,
                               docs=docs, anchor_docs=ids, scale=32 ** -0.5)
    want = torch.autograd.grad(expected, (q, kv[1]), upstream)
    got = torch.autograd.grad(actual, (q, kv[1]), upstream)
    for value, reference in zip(got, want, strict=True):
        torch.testing.assert_close(value, reference, atol=tol, rtol=tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("grouped_forward", [False, True])
@pytest.mark.parametrize("dtype,causal,packed", [(torch.float32, True, True), (torch.float16, False, False),
                                                  (torch.bfloat16, False, True)])
def test_cuda_kv_owner_all_gradients(dtype, causal, packed, grouped_forward):
    pytest.importorskip("triton")
    run_parity(torch.device("cuda"), dtype, "multiple", causal, packed, context_len=89, block_size=11, dim=48,
               backward_mode="kv_owner", grouped_forward=grouped_forward)


@pytest.mark.parametrize("arms", [("tri",), ("tri", "tri_owner"), ("tri", "tri_grouped"),
                                  ("tri", "tri_contiguous", "tri_grouped_contiguous")])
def test_m1_timing_without_independent_reference(tmp_path, arms):
    import hashlib
    import json
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "timing.json"
    subprocess.run([sys.executable, str(root / "scripts/benchmark_tri_attention.py"), "--device", "cpu",
                    "--dtype", "float64", "--context", "12", "--anchors", "2", "--heads", "2", "--kv-heads", "1",
                    "--head-dim", "4", "--block-size", "2", "--warmup", "0", "--repeats", "1", "--arms", *arms,
                    "--out", str(output)], check=True)
    report = json.loads(output.read_text())
    assert report["complete"] and not report["independent_parity_verified"]
    assert report["arms"]["tri"]["median"]["forward_backward_ms"] > 0
    first = report["arms"]["tri"]["parity"]
    assert first["status"] == "unassessed" and first["reference"] is None and first["passed"] is None
    assert first["tensors"] == {} and not first["independent_parity_verified"]
    if "tri_owner" in arms:
        pair = report["arms"]["tri_owner"]["parity"]
        assert pair["reference"] == "tri" and pair["status"] == "shared_implementation"
        assert not pair["independent_comparison"] and not pair["independent_parity_verified"]
        assert pair["independent_components"] == {"mask": False, "forward": False, "backward": False}
    if "tri_grouped" in arms:
        assert report["arms"]["tri_grouped"]["status"] == "unavailable"
        assert "CUDA" in report["arms"]["tri_grouped"]["reason"]
    for arm in ("tri_contiguous", "tri_grouped_contiguous"):
        if arm in arms:
            assert report["arms"][arm]["status"] == "unavailable"
            assert "CUDA" in report["arms"][arm]["reason"]
    for filename in ("scripts/benchmark_tri_attention.py", "vlm_dflash/dflash/mask.py", "vlm_dflash/dflash/tri_attention.py",
                     "vlm_dflash/dflash/_tri_attention_triton.py", "vlm_dflash/dflash/_tri_attention_owner.py"):
        assert report["source_sha256"][filename] == hashlib.sha256((root / filename).read_bytes()).hexdigest()


def test_m1_gpu_backward_comparison_identifies_shared_forward_without_gpu():
    from scripts.benchmark_tri_attention import parity_components

    assert parity_components("tri", "tri_owner", cuda=True) == {"mask": False, "forward": False, "backward": True}
    assert parity_components("flex", "speculators", cuda=True) == {"mask": True, "forward": False, "backward": False}


@pytest.mark.parametrize("reference,arm", [("tri", "tri_grouped"), ("tri_grouped", "tri_grouped_64x32"),
                                           ("tri_grouped", "tri_grouped_auto")])
def test_m1_gpu_grouped_comparison_identifies_shared_mask_and_backward_without_gpu(reference, arm):
    from scripts.benchmark_tri_attention import parity_components

    assert parity_components(reference, arm, cuda=True) == {"mask": False, "forward": True, "backward": False}


@pytest.mark.parametrize("arm,reference", [("tri_contiguous", "tri"), ("tri_grouped_contiguous", "tri_grouped")])
def test_m1_gpu_contiguous_comparison_identifies_shared_mask_and_backward_without_gpu(arm, reference):
    from scripts.benchmark_tri_attention import parity_components

    assert parity_components(reference, arm, cuda=True) == {"mask": False, "forward": True, "backward": False}


def test_ragged_kernel_parameters_are_runtime_on_cpu_ci():
    """Catch accidentally specializing batch geometry even on hosts without Triton."""
    import ast
    from pathlib import Path

    package = Path(__file__).resolve().parents[1] / "vlm_dflash/dflash"
    runtime = {"N", "S", "QB", "QH", "QT", "KB", "KH", "KT", "VB", "VH", "VT", "OB", "OH", "OT"}
    for filename in ("_tri_attention_triton.py", "_tri_attention_owner.py"):
        for node in ast.parse((package / filename).read_text()).body:
            if isinstance(node, ast.FunctionDef):
                specialized = {arg.arg for arg in node.args.args if isinstance(arg.annotation, ast.Attribute)
                               and arg.annotation.attr == "constexpr"}
                assert not (runtime & specialized), f"{node.name} specializes {runtime & specialized}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize("mode,grouped_forward", [("atomic", False), ("kv_owner", False), ("atomic", True)])
def test_cuda_ragged_lengths_reuse_kernel_specialization(mode, grouped_forward):
    """Vary S, anchor count, batch, and outer tensor strides with a fixed attention model."""
    pytest.importorskip("triton")
    from vlm_dflash.dflash._tri_attention_triton import _backward, _forward
    from vlm_dflash.dflash._tri_attention_owner import _context_kv, _query_and_noise
    from vlm_dflash.dflash.tri_attention import build_tri_attention_spec, tri_attention

    device = torch.device("cuda", torch.cuda.current_device())
    kernels = [_forward, _backward] if mode == "atomic" else [_forward, _query_and_noise, _context_kv]
    def cache_size(kernel):
        # Inspect only a previously launched kernel's in-process specialization cache.
        # Keep the functional assertions on Triton releases with another cache layout.
        entry = getattr(kernel, "device_caches", {}).get(device.index)
        cache = entry[0] if isinstance(entry, tuple) and entry else getattr(kernel, "cache", {}).get(device.index)
        return len(cache) if isinstance(cache, dict) else None

    warm_sizes = None
    gen = torch.Generator(device=device).manual_seed(161)
    block, dim, heads, kv_heads = 8, 32, 4, 2
    for batch, seq, anchors in ((2, 65, 1), (1, 80, 16), (3, 131, 7), (2, 176, 5)):
        positions = torch.arange(seq, device=device)
        image = (positions % 7 < 3).expand(batch, -1).contiguous()
        docs = (positions >= seq // 2).long().expand(batch, -1).contiguous()
        a = ((torch.arange(anchors, device=device) + 1) * (seq - 1) // anchors).expand(batch, -1).contiguous()
        keep = torch.ones_like(a, dtype=torch.bool)
        anchor_docs = docs.gather(1, a)
        spec = build_tri_attention_spec(a, keep, image, block, ctx_doc_id=docs, anchor_doc_id=anchor_docs,
                                        backward_mode=mode)
        rows = anchors * block
        q = torch.randn(batch, heads, rows, dim, device=device, generator=gen).requires_grad_()
        k = torch.randn(batch, seq + rows, kv_heads, dim, device=device, generator=gen).transpose(1, 2).requires_grad_()
        v = torch.randn(batch, kv_heads, seq + rows, dim, device=device, generator=gen).requires_grad_()
        dy = torch.randn(batch, heads, rows, dim, device=device, generator=gen)
        out = tri_attention(q, k, v, spec, grouped_forward=grouped_forward)
        grads = torch.autograd.grad(out, (q, k, v), dy)
        rf = dense_reference(q, k, v, a, keep, image, block, causal=False, docs=docs, anchor_docs=anchor_docs,
                             scale=dim ** -0.5)
        expected = torch.autograd.grad(rf, (q, k, v), dy)
        for actual, oracle in zip((out, *grads), (rf, *expected), strict=True):
            torch.testing.assert_close(actual, oracle, atol=4e-5, rtol=4e-5)
        sizes = [cache_size(kernel) for kernel in kernels]
        if warm_sizes is None:
            warm_sizes = sizes
        elif all(n is not None for n in sizes + warm_sizes):
            assert sizes == warm_sizes, f"{mode} recompiled for B={batch}, S={seq}, anchors={anchors}"
