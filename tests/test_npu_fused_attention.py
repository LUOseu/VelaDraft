"""Exactness tests for the fused Ascend attention paths without an NPU.

A fake ``npu_fusion_attention`` computes the same normalized output and FP32
softmax statistics on CPU, so the fused forward, the chunked online-LSE merge
and the hand-written backward can be checked against the PyTorch oracle. These
cases prove the operator contract and gradient math only; they are not evidence
that an Ascend kernel ran.
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest
import torch

from vlm_dflash import runtime
from vlm_dflash.dflash import _visual_sharded_npu as fused
from vlm_dflash.dflash._tri_attention_npu import npu_tri_attention
from vlm_dflash.dflash.tri_attention import build_tri_attention_spec, tri_attention_reference
from vlm_dflash.dflash.visual_sharded_attention import _attention_state, _combine


def _fake_bnsd(query, key, value, scale, mask, *, stat_width=None, transposed=False, mask_floor=None):
    batch, heads, rows, dim = query.shape
    kv_heads = key.size(1)
    if heads != kv_heads:
        key = key.repeat_interleave(heads // kv_heads, dim=1)
        value = value.repeat_interleave(heads // kv_heads, dim=1)
    logits = torch.einsum("bhqd,bhkd->bhqk", query, key) * scale
    if mask is not None:
        while mask.dim() < 4:
            mask = mask.unsqueeze(0)
        if mask.size(1) == 1:
            mask = mask.expand(-1, heads, -1, -1)
        logits = logits.masked_fill(mask, float("-inf") if mask_floor is None else mask_floor)
    maximum = logits.max(-1).values
    weights = torch.exp(logits - maximum[..., None])
    total = weights.sum(-1)
    output = torch.einsum("bhqk,bhkd->bhqd", weights, value) / total[..., None]

    def widen(stat):
        if stat_width is None:
            return stat[..., None]
        if transposed:
            stat = stat.permute(0, 2, 1)
        return stat[..., None].expand(*stat.shape, stat_width)

    return output, widen(maximum), widen(total)


def _fake_tnd(query, key, value, kwargs, stat_width=None):
    """TND stand-in: per-sequence BNSD math with CANN's per-sequence statistics."""
    heads = query.size(1)
    q_bounds = [0] + list(kwargs["actual_seq_qlen"])
    kv_bounds = [0] + list(kwargs["actual_seq_kvlen"])
    total = query.size(0)
    outputs, maxima, totals = [], [], []
    for qs, qe, ks, ke in zip(q_bounds[:-1], q_bounds[1:], kv_bounds[:-1], kv_bounds[1:]):
        q = query[qs:qe].transpose(0, 1).unsqueeze(0)
        k = key[ks:ke].transpose(0, 1).unsqueeze(0)
        v = value[ks:ke].transpose(0, 1).unsqueeze(0)
        out, maximum, total_w = _fake_bnsd(q, k, v, kwargs["scale"], None)
        outputs.append(out[0].transpose(0, 1))
        maxima.append(maximum[0][..., 0].transpose(0, 1))
        totals.append(total_w[0][..., 0].transpose(0, 1))
    width = 1 if stat_width is None else stat_width

    def pack(values):
        # CANN reports [T, H, W] but stores one head-major [H, n] block per
        # sequence, each statistic replicated across the register width.
        groups = [value.float().transpose(0, 1).reshape(-1, 1).repeat(1, width) for value in values]
        return torch.cat(groups, 0).reshape(total, heads, width)

    return torch.cat(outputs, 0), pack(maxima), pack(totals)


def make_fake_fusion(records=None, stat_width=None, transposed=False, mask_floor=None):
    """CPU stand-in matching the documented npu_fusion_attention contract.

    ``records`` captures ``(dtype, query shape, layout)`` per call;
    ``stat_width`` reproduces CANN's vector-register aligned statistics and
    ``transposed`` its ``[B, Nq, H, width]`` variant. ``mask_floor`` replaces
    ``-inf`` with a large finite negative, as some Ascend builds do for masked
    scores.
    """

    def fake_fusion(query, key, value, head_num, layout, **kwargs):
        if records is not None:
            records.append((query.dtype, tuple(query.shape), layout))
        if layout == "TND":
            return _fake_tnd(query, key, value, kwargs, stat_width=stat_width)
        return _fake_bnsd(query, key, value, kwargs["scale"], kwargs.get("atten_mask"),
                          stat_width=stat_width, transposed=transposed, mask_floor=mask_floor)

    return fake_fusion


def _fake_grad_core(query, key, value, dy, scale, mask):
    batch, heads, rows, dim = query.shape
    kv_heads = key.size(1)
    group = heads // kv_heads
    k = key if group == 1 else key.repeat_interleave(group, dim=1)
    v = value if group == 1 else value.repeat_interleave(group, dim=1)
    keys = k.size(2)
    logits = torch.einsum("bhqd,bhkd->bhqk", query.float(), k.float()) * scale
    if mask is not None:
        m = mask
        while m.dim() < 4:
            m = m.unsqueeze(0)
        if m.size(1) == 1:
            m = m.expand(-1, heads, -1, -1)
        logits = logits.masked_fill(m, float("-inf"))
    live = torch.isfinite(logits).any(-1)
    safe = logits.masked_fill(~torch.isfinite(logits), -1e30)
    maximum = safe.max(-1, keepdim=True).values
    weights = torch.exp(logits - maximum)
    weights = torch.where(torch.isfinite(weights), weights, torch.zeros_like(weights))
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-30)
    output = torch.einsum("bhqk,bhkd->bhqd", weights, v.float())
    delta = (dy.float() * output).sum(-1, keepdim=True)
    scores_grad = weights * (torch.einsum("bhqd,bhkd->bhqk", dy.float(), v.float()) - delta) * scale
    dq = torch.einsum("bhqk,bhkd->bhqd", scores_grad, k.float())
    dk = torch.einsum("bhqk,bhqd->bhkd", scores_grad, query.float())
    dv = torch.einsum("bhqk,bhqd->bhkd", weights, dy.float())
    dq = torch.where(live[..., None], dq, torch.zeros_like(dq))
    if group > 1:
        dk = dk.reshape(batch, kv_heads, group, keys, dim).sum(2)
        dv = dv.reshape(batch, kv_heads, group, keys, dim).sum(2)
    return dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype)


def make_fake_fusion_grad(records=None):
    """CPU stand-in for ``npu_fusion_attention_grad`` (BNSD and TND)."""

    def fake_grad(query, key, value, dy, head_num, layout, **kwargs):
        if records is not None:
            records.append((query.dtype, tuple(query.shape), layout))
        scale = kwargs["scale_value"]
        if layout == "TND":
            q_bounds = [0] + list(kwargs["actual_seq_qlen"])
            kv_bounds = [0] + list(kwargs["actual_seq_kvlen"])
            dq = torch.zeros_like(query)
            dk = torch.zeros_like(key)
            dv = torch.zeros_like(value)
            for qs, qe, ks, ke in zip(q_bounds[:-1], q_bounds[1:], kv_bounds[:-1], kv_bounds[1:]):
                q = query[qs:qe].transpose(0, 1).unsqueeze(0)
                k = key[ks:ke].transpose(0, 1).unsqueeze(0)
                v = value[ks:ke].transpose(0, 1).unsqueeze(0)
                g = dy[qs:qe].transpose(0, 1).unsqueeze(0)
                dq_slice, dk_slice, dv_slice = _fake_grad_core(q, k, v, g, scale, None)
                dq[qs:qe] = dq_slice[0].transpose(0, 1)
                dk[ks:ke] = dk_slice[0].transpose(0, 1)
                dv[ks:ke] = dv_slice[0].transpose(0, 1)
            return dq, dk, dv, None, None
        return (*_fake_grad_core(query, key, value, dy, scale, kwargs.get("atten_mask")), None, None)

    return fake_grad


fake_fusion = make_fake_fusion()
fake_fusion_grad = make_fake_fusion_grad()


@pytest.fixture
def fusion(monkeypatch):
    monkeypatch.setattr(fused, "_FUSION_OVERRIDE", fake_fusion)
    monkeypatch.setattr(fused, "_GRAD_OVERRIDE", fake_fusion_grad)
    monkeypatch.setattr(fused, "_NATIVE_GQA", None)


def chunked_reference(query, key, value, cutoffs, positions, scale, chunk=64):
    output = lse = None
    for key_chunk, value_chunk, position_chunk in zip(
        key.split(chunk, dim=1), value.split(chunk, dim=1), positions.split(chunk), strict=True
    ):
        visible = position_chunk < cutoffs[..., None]
        state = _attention_state(query, key_chunk, value_chunk, visible, scale)
        output, lse = state if output is None else _combine(output, lse, *state)
    return output, lse


@pytest.mark.parametrize("heads,kv_heads", [(4, 2), (4, 4), (6, 3)])
def test_visual_shard_state_matches_chunked_oracle(fusion, heads, kv_heads):
    g = torch.Generator().manual_seed(11)
    world, rows, keys, dim = 3, 5, 200, 16
    q = torch.randn(world, heads, rows, dim, generator=g).requires_grad_()
    k = torch.randn(kv_heads, keys, dim, generator=g).requires_grad_()
    v = torch.randn(kv_heads, keys, dim, generator=g).requires_grad_()
    positions = torch.arange(keys)
    cutoffs = torch.tensor([[0, 17, 200, 64, 199], [31, 32, 33, 0, 128], [200, 1, 2, 3, 4]])
    fused_out, fused_lse = fused.npu_visual_shard_state(q, k, v, cutoffs, positions, 0.25, chunk_rows=48)
    ref_q, ref_k, ref_v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref_out, ref_lse = chunked_reference(ref_q, ref_k, ref_v, cutoffs, positions, 0.25)
    assert torch.allclose(fused_out, ref_out, atol=1e-4, rtol=1e-4)
    live = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(fused_lse), live)
    assert torch.allclose(fused_lse[live], ref_lse[live], atol=1e-4, rtol=1e-4)
    grad_out = torch.randn_like(ref_out)
    grad_lse = torch.where(live, torch.randn_like(ref_lse), torch.zeros_like(ref_lse))
    ((fused_out * grad_out).sum() + (fused_lse * grad_lse).sum()).backward()
    ((ref_out * grad_out).sum() + (ref_lse * grad_lse).sum()).backward()
    for actual, expected in ((q, ref_q), (k, ref_k), (v, ref_v)):
        assert torch.allclose(actual.grad, expected.grad, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("dtype,tolerance", [(torch.bfloat16, 2e-2), (torch.float16, 5e-3)])
def test_kernel_receives_native_half_precision_dtype(monkeypatch, dtype, tolerance):
    records = []
    monkeypatch.setattr(fused, "_FUSION_OVERRIDE", make_fake_fusion(records=records))
    monkeypatch.setattr(fused, "_NATIVE_GQA", None)
    g = torch.Generator().manual_seed(7)
    world, rows, keys, dim = 2, 4, 48, 8
    q = torch.randn(world, 6, rows, dim, generator=g).to(dtype).requires_grad_()
    k = torch.randn(3, keys, dim, generator=g).to(dtype).requires_grad_()
    v = torch.randn(3, keys, dim, generator=g).to(dtype).requires_grad_()
    positions = torch.arange(keys)
    cutoffs = torch.tensor([[0, 17, 200, 64], [31, 33, 0, 128]])
    fused_out, fused_lse = fused.npu_visual_shard_state(q, k, v, cutoffs, positions, 0.3, chunk_rows=16)
    assert fused_out.dtype == dtype
    assert fused_lse.dtype == torch.float32
    assert records and all(record[0] == dtype for record in records)

    ref_q, ref_k, ref_v = (t.detach().float().requires_grad_() for t in (q, k, v))
    ref_out, ref_lse = chunked_reference(ref_q, ref_k, ref_v, cutoffs, positions, 0.3, chunk=16)
    assert torch.allclose(fused_out.float(), ref_out, atol=tolerance, rtol=tolerance)
    live = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(fused_lse), live)
    assert torch.allclose(fused_lse[live], ref_lse[live], atol=tolerance, rtol=tolerance)
    upstream = torch.randn_like(ref_out)
    (fused_out.float() * upstream).sum().backward()
    (ref_out * upstream).sum().backward()
    for actual, expected in ((q, ref_q), (k, ref_k), (v, ref_v)):
        assert actual.grad.dtype == dtype
        assert torch.allclose(actual.grad.float(), expected.grad, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("transposed", [False, True])
def test_vector_register_stat_layout_matches_the_oracle(monkeypatch, transposed):
    monkeypatch.setattr(fused, "_FUSION_OVERRIDE",
                        make_fake_fusion(stat_width=8, transposed=transposed))
    monkeypatch.setattr(fused, "_NATIVE_GQA", None)
    g = torch.Generator().manual_seed(11)
    world, rows, keys, dim = 2, 5, 200, 16
    q = torch.randn(world, 4, rows, dim, generator=g).requires_grad_()
    k = torch.randn(2, keys, dim, generator=g).requires_grad_()
    v = torch.randn(2, keys, dim, generator=g).requires_grad_()
    positions = torch.arange(keys)
    cutoffs = torch.tensor([[0, 17, 200, 64, 199], [31, 32, 33, 0, 128]])
    fused_out, fused_lse = fused.npu_visual_shard_state(q, k, v, cutoffs, positions, 0.25, chunk_rows=48)
    ref_q, ref_k, ref_v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref_out, ref_lse = chunked_reference(ref_q, ref_k, ref_v, cutoffs, positions, 0.25)
    assert torch.allclose(fused_out, ref_out, atol=1e-4, rtol=1e-4)
    live = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(fused_lse), live)
    assert torch.allclose(fused_lse[live], ref_lse[live], atol=1e-4, rtol=1e-4)
    grad_out = torch.randn_like(ref_out)
    grad_lse = torch.where(live, torch.randn_like(ref_lse), torch.zeros_like(ref_lse))
    ((fused_out * grad_out).sum() + (fused_lse * grad_lse).sum()).backward()
    ((ref_out * grad_out).sum() + (ref_lse * grad_lse).sum()).backward()
    for actual, expected in ((q, ref_q), (k, ref_k), (v, ref_v)):
        assert torch.allclose(actual.grad, expected.grad, atol=2e-4, rtol=2e-4)


def test_strict_schema_rejects_return_softmax_lse_without_retrying(monkeypatch):
    """CANN 9.0.0 returns statistics by default and rejects the keyword.

    ``inspect.signature`` of the real op is generic, so keyword acceptance
    cannot be inferred; the first call must not pass ``return_softmax_lse``.
    """
    calls = []
    inner = make_fake_fusion()

    def strict_fusion(*args, **kwargs):
        calls.append(dict(kwargs))
        if "return_softmax_lse" in kwargs:
            raise RuntimeError(
                "Unknown keyword argument 'return_softmax_lse' for operator "
                "'npu::npu_fusion_attention'.")
        return inner(*args, **kwargs)

    monkeypatch.setattr(fused, "_FUSION_OVERRIDE", strict_fusion)
    monkeypatch.setattr(fused, "_NATIVE_GQA", None)
    g = torch.Generator().manual_seed(5)
    world, rows, keys, dim = 2, 4, 96, 8
    q = torch.randn(world, 4, rows, dim, generator=g)
    k = torch.randn(2, keys, dim, generator=g)
    v = torch.randn(2, keys, dim, generator=g)
    positions = torch.arange(keys)
    cutoffs = torch.tensor([[0, 17, 96, 33], [96, 5, 0, 80]])
    fused_out, fused_lse = fused.npu_visual_shard_state(q, k, v, cutoffs, positions, 0.25, chunk_rows=32)
    ref_out, ref_lse = chunked_reference(q, k, v, cutoffs, positions, 0.25, chunk=32)
    assert fused_out.dtype == torch.float32
    assert torch.allclose(fused_out, ref_out, atol=1e-4, rtol=1e-4)
    live = torch.isfinite(ref_lse)
    assert torch.allclose(fused_lse[live], ref_lse[live], atol=1e-4, rtol=1e-4)
    assert calls and all("return_softmax_lse" not in call for call in calls)


def test_legacy_build_retries_with_return_softmax_lse(monkeypatch):
    """A build that withholds statistics must be asked exactly once more."""
    calls = []
    inner = make_fake_fusion()

    def legacy_fusion(query, key, value, head_num, layout, *, return_softmax_lse=False, **kwargs):
        calls.append(return_softmax_lse)
        result = inner(query, key, value, head_num, layout, **kwargs)
        return result if return_softmax_lse else result[0]

    monkeypatch.setattr(fused, "_FUSION_OVERRIDE", legacy_fusion)
    monkeypatch.setattr(fused, "_NATIVE_GQA", None)
    g = torch.Generator().manual_seed(9)
    world, rows, keys, dim = 2, 4, 96, 8
    q = torch.randn(world, 4, rows, dim, generator=g)
    k = torch.randn(2, keys, dim, generator=g)
    v = torch.randn(2, keys, dim, generator=g)
    positions = torch.arange(keys)
    cutoffs = torch.tensor([[0, 17, 96, 33], [96, 5, 0, 80]])
    fused_out, fused_lse = fused.npu_visual_shard_state(q, k, v, cutoffs, positions, 0.25, chunk_rows=32)
    ref_out, ref_lse = chunked_reference(q, k, v, cutoffs, positions, 0.25, chunk=32)
    assert torch.allclose(fused_out, ref_out, atol=1e-4, rtol=1e-4)
    live = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(fused_lse), live)
    assert torch.allclose(fused_lse[live], ref_lse[live], atol=1e-4, rtol=1e-4)
    assert calls[:2] == [False, True]


def test_fully_masked_rows_stay_dead_under_a_finite_mask_clamp(monkeypatch):
    """Ascend may clamp masked scores to a large finite negative, not -inf.

    A query row with no visible keys must still return zero output and a
    ``-inf`` normalizer; otherwise its finite mean-V output leaks into merges.
    """
    monkeypatch.setattr(fused, "_FUSION_OVERRIDE", make_fake_fusion(mask_floor=-1e4))
    monkeypatch.setattr(fused, "_NATIVE_GQA", None)
    g = torch.Generator().manual_seed(13)
    world, rows, keys, dim = 2, 5, 96, 8
    q = torch.randn(world, 4, rows, dim, generator=g).requires_grad_()
    k = torch.randn(2, keys, dim, generator=g).requires_grad_()
    v = torch.randn(2, keys, dim, generator=g).requires_grad_()
    positions = torch.arange(keys)
    cutoffs = torch.tensor([[0, 17, 96, 33, 64], [96, 5, 0, 80, 1]])
    fused_out, fused_lse = fused.npu_visual_shard_state(q, k, v, cutoffs, positions, 0.25, chunk_rows=32)
    ref_out, ref_lse = chunked_reference(q, k, v, cutoffs, positions, 0.25, chunk=32)
    live = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(fused_lse), live)
    assert torch.allclose(fused_lse[live], ref_lse[live], atol=1e-4, rtol=1e-4)
    assert torch.allclose(fused_out[live], ref_out[live], atol=1e-4, rtol=1e-4)
    dead = fused_out.detach()[~live]
    assert dead.numel() and torch.count_nonzero(dead) == 0
    upstream = torch.randn_like(ref_out)
    (fused_out * upstream).sum().backward()
    ref_q, ref_k, ref_v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref2_out, _ = chunked_reference(ref_q, ref_k, ref_v, cutoffs, positions, 0.25, chunk=32)
    (ref2_out * upstream).sum().backward()
    for actual, expected in ((q, ref_q), (k, ref_k), (v, ref_v)):
        assert torch.allclose(actual.grad, expected.grad, atol=2e-4, rtol=2e-4)


def test_tri_attention_dispatches_all_noise_blocks_as_one_batch(monkeypatch):
    records = []
    monkeypatch.setattr(fused, "_FUSION_OVERRIDE", make_fake_fusion(records=records))
    monkeypatch.setattr(fused, "_NATIVE_GQA", None)
    q, k, v, spec = _tri_case(docs=True, causal=True)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    out = npu_tri_attention(q, k, v, spec, scale=0.5)
    batch, anchors, block = 2, 3, 4
    noise_calls = [shape for _, shape, layout in records if layout == "BNSD" and shape[0] == batch * anchors]
    assert len(noise_calls) == 1
    assert noise_calls[0][2] == block
    assert sum(1 for record in records if record[2] == "TND") == 2
    ref_q, ref_k, ref_v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    expected = tri_attention_reference(ref_q, ref_k, ref_v, spec, scale=0.5)
    assert torch.allclose(out, expected, atol=1e-4, rtol=1e-4)
    upstream = torch.randn_like(expected)
    (out * upstream).sum().backward()
    (expected * upstream).sum().backward()
    for actual, reference in ((q, ref_q), (k, ref_k), (v, ref_v)):
        assert torch.allclose(actual.grad, reference.grad, atol=2e-4, rtol=2e-4)


def test_vector_register_stats_flow_through_tri_attention(monkeypatch):
    monkeypatch.setattr(fused, "_FUSION_OVERRIDE", make_fake_fusion(stat_width=8))
    monkeypatch.setattr(fused, "_NATIVE_GQA", None)
    q, k, v, spec = _tri_case(causal=True, routed=True)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    out = npu_tri_attention(q, k, v, spec, scale=0.5)
    ref_q, ref_k, ref_v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    expected = tri_attention_reference(ref_q, ref_k, ref_v, spec, scale=0.5)
    assert torch.allclose(out, expected, atol=1e-4, rtol=1e-4)
    upstream = torch.randn_like(expected)
    (out * upstream).sum().backward()
    (expected * upstream).sum().backward()
    for actual, reference in ((q, ref_q), (k, ref_k), (v, ref_v)):
        assert torch.allclose(actual.grad, reference.grad, atol=2e-4, rtol=2e-4)


def test_visual_shard_state_requires_a_kernel_or_npu(monkeypatch):
    monkeypatch.setattr(fused, "_FUSION_OVERRIDE", None)
    monkeypatch.setattr(fused, "_fusion_module", lambda: (_ for _ in ()).throw(RuntimeError("no torch_npu")))
    q = torch.randn(1, 2, 3, 4)
    k = torch.randn(2, 8, 4)
    v = torch.randn(2, 8, 4)
    with pytest.raises(RuntimeError):
        fused.npu_visual_shard_state(q, k, v, torch.full((1, 3), 8), torch.arange(8), 0.5)


def _tri_case(*, docs=False, routed=False, causal=False):
    batch, seq, anchors, block, heads, kv_heads, dim = 2, 10, 3, 4, 4, 2, 8
    image_mask = torch.zeros(batch, seq, dtype=torch.bool)
    image_mask[0, :4] = True
    image_mask[1, 2:8] = True
    positions = torch.tensor([[4, 7, 10], [3, 9, 10]])
    keep = torch.ones(batch, anchors, dtype=torch.bool)
    keep[0, 1] = False
    extra = {}
    if docs:
        extra = dict(ctx_doc_id=torch.tensor([[0] * 5 + [1] * 5, [1] * 3 + [0] * 4 + [1] * 3]),
                     anchor_doc_id=torch.tensor([[0, 0, 1], [1, 0, 1]]))
    if routed:
        extra["routed_visual_indices"] = torch.tensor(
            [[[0, 1, -1], [2, 2, 9], [5, -1, -1]], [[3, 4, 2], [7, 8, 0], [6, -1, -1]]])
    spec = build_tri_attention_spec(positions, keep, image_mask, block, causal=causal, **extra)
    g = torch.Generator().manual_seed(3)
    q = torch.randn(batch, heads, anchors * block, dim, generator=g)
    k = torch.randn(batch, kv_heads, seq + anchors * block, dim, generator=g)
    v = torch.randn(batch, kv_heads, seq + anchors * block, dim, generator=g)
    return q, k, v, spec


@pytest.mark.parametrize("docs,causal,routed", [
    (False, False, False),
    (False, True, False),
    (True, False, False),
    (False, False, True),
    (True, True, False),
])
def test_npu_tri_attention_matches_the_oracle(fusion, docs, causal, routed):
    q, k, v, spec = _tri_case(docs=docs, causal=causal, routed=routed)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    fused_out = npu_tri_attention(q, k, v, spec, scale=0.5)
    ref_q, ref_k, ref_v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref_out = tri_attention_reference(ref_q, ref_k, ref_v, spec, scale=0.5)
    assert torch.allclose(fused_out, ref_out, atol=1e-4, rtol=1e-4)
    upstream = torch.randn_like(ref_out)
    (fused_out * upstream).sum().backward()
    (ref_out * upstream).sum().backward()
    for actual, expected in ((q, ref_q), (k, ref_k), (v, ref_v)):
        assert torch.allclose(actual.grad, expected.grad, atol=2e-4, rtol=2e-4)


# The kernel now sees native half operands (no FP32 widening), so the FP32
# oracle comparison carries the input-quantization error. The CPU fake mixes a
# half forward with an FP32 recomputed backward, so gradient error depends on
# the upstream direction; the grad bounds below are the worst case over 30
# fixed upstream directions, and the upstream is seeded so the check is
# reproducible. The FP32 test above remains the strict semantic guard, and the
# 910B3 probe bounds the real kernel at <=0.0177 (bf16) / <=0.0018 (fp16) grads.
@pytest.mark.parametrize("dtype,out_tolerance,grad_tolerance", [
    (torch.bfloat16, 5e-2, 1e-1),
    (torch.float16, 5e-3, 1.5e-2),
])
def test_npu_tri_attention_matches_the_oracle_in_half_precision(
    fusion, dtype, out_tolerance, grad_tolerance
):
    q, k, v, spec = _tri_case()
    q, k, v = (t.to(dtype).requires_grad_() for t in (q, k, v))
    fused_out = npu_tri_attention(q, k, v, spec, scale=0.5)
    ref_q, ref_k, ref_v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref_out = tri_attention_reference(ref_q, ref_k, ref_v, spec, scale=0.5)
    assert torch.allclose(fused_out.float(), ref_out.float(), atol=out_tolerance, rtol=out_tolerance)
    upstream = torch.randn(ref_out.float().shape, generator=torch.Generator().manual_seed(5))
    (fused_out.float() * upstream).sum().backward()
    (ref_out.float() * upstream).sum().backward()
    for actual, expected in ((q, ref_q), (k, ref_k), (v, ref_v)):
        assert torch.allclose(actual.grad.float(), expected.grad.float(),
                              atol=grad_tolerance, rtol=grad_tolerance)


def test_npu_tri_attention_freezes_only_visual_kv_gradients(fusion):
    q, k, v, spec = _tri_case()
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    fused_out = npu_tri_attention(q, k, v, spec, scale=0.5, frozen_visual_kv=True)
    ref_q, ref_k, ref_v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    ref_out = tri_attention_reference(ref_q, ref_k, ref_v, spec, scale=0.5, frozen_visual_kv=True)
    assert torch.allclose(fused_out, ref_out, atol=1e-4, rtol=1e-4)
    upstream = torch.randn_like(ref_out)
    (fused_out * upstream).sum().backward()
    (ref_out * upstream).sum().backward()
    for actual, expected in ((q, ref_q), (k, ref_k), (v, ref_v)):
        assert torch.allclose(actual.grad, expected.grad, atol=2e-4, rtol=2e-4)
    for b in range(2):
        vl, vh = spec.segment_bounds[b, 0, :2].tolist()
        keys = spec.context_indices[b][vl:vh].long()
        assert torch.count_nonzero(k.grad[b, :, keys]) == 0
        assert torch.count_nonzero(v.grad[b, :, keys]) == 0
    assert torch.count_nonzero(k.grad[0, :, spec.ctx_len:]) > 0


def test_npu_tri_attention_falls_back_to_the_oracle(monkeypatch):
    monkeypatch.setattr(fused, "_fusion_module",
                        lambda: (_ for _ in ()).throw(RuntimeError("no torch_npu")))
    q, k, v, spec = _tri_case(causal=True)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    out = npu_tri_attention(q, k, v, spec, scale=0.5)
    ref_q, ref_k, ref_v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    expected = tri_attention_reference(ref_q, ref_k, ref_v, spec, scale=0.5)
    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)
    upstream = torch.randn_like(expected)
    (out * upstream).sum().backward()
    (expected * upstream).sum().backward()
    for actual, reference in ((q, ref_q), (k, ref_k), (v, ref_v)):
        assert torch.allclose(actual.grad, reference.grad, atol=2e-5, rtol=2e-5)


def test_visual_backward_uses_the_fused_gradient(fusion):
    fused.reset_attention_counters()
    g = torch.Generator().manual_seed(21)
    world, rows, keys, dim = 2, 4, 64, 8
    q = torch.randn(world, 4, rows, dim, generator=g).requires_grad_()
    k = torch.randn(2, keys, dim, generator=g).requires_grad_()
    v = torch.randn(2, keys, dim, generator=g).requires_grad_()
    positions = torch.arange(keys)
    cutoffs = torch.tensor([[0, 17, 64, 33], [64, 5, 0, 80]])
    out, lse = fused.npu_visual_shard_state(q, k, v, cutoffs, positions, 0.25, chunk_rows=32)
    upstream = torch.randn_like(out)
    (out * upstream).sum().backward()
    counters = fused.attention_counters()
    assert counters["grad_fused_calls"] > 0
    assert counters["grad_fallback_calls"] == 0


def test_visual_backward_uses_the_eager_substitute_only_without_the_grad_operator(monkeypatch):
    monkeypatch.setattr(fused, "_FUSION_OVERRIDE", fake_fusion)
    monkeypatch.setattr(fused, "_GRAD_OVERRIDE", None)
    monkeypatch.setattr(fused, "_grad_function", lambda: None)
    monkeypatch.setattr(fused, "_NATIVE_GQA", None)
    fused.reset_attention_counters()
    g = torch.Generator().manual_seed(23)
    world, rows, keys, dim = 2, 4, 64, 8
    q = torch.randn(world, 4, rows, dim, generator=g).requires_grad_()
    k = torch.randn(2, keys, dim, generator=g).requires_grad_()
    v = torch.randn(2, keys, dim, generator=g).requires_grad_()
    positions = torch.arange(keys)
    cutoffs = torch.tensor([[0, 17, 64, 33], [64, 5, 0, 80]])
    out, lse = fused.npu_visual_shard_state(q, k, v, cutoffs, positions, 0.25, chunk_rows=32)
    (out * torch.randn_like(out)).sum().backward()
    counters = fused.attention_counters()
    assert counters["grad_fallback_calls"] > 0
    assert counters["grad_fused_calls"] == 0


def test_tri_attention_never_leaves_the_fused_path(monkeypatch):
    monkeypatch.setattr(fused, "_FUSION_OVERRIDE", fake_fusion)
    monkeypatch.setattr(fused, "_GRAD_OVERRIDE", fake_fusion_grad)
    monkeypatch.setattr(fused, "_NATIVE_GQA", None)
    fused.reset_attention_counters()
    q, k, v, spec = _tri_case(causal=True)
    q, k, v = (t.requires_grad_() for t in (q, k, v))
    out = npu_tri_attention(q, k, v, spec, scale=0.5)
    out.sum().backward()
    counters = fused.attention_counters()
    assert counters["grad_fused_calls"] > 0
    assert counters["grad_fallback_calls"] == 0
    assert counters["tri_fallback_calls"] == 0


def test_distributed_backend_defaults_follow_the_device():
    assert runtime.default_distributed_backend("cpu") == "gloo"
    assert runtime.default_distributed_backend("npu:0") == "hccl"
    assert runtime.default_distributed_backend("cuda:3") == "nccl"


def test_hccl_is_unavailable_without_torch_npu(monkeypatch):
    def missing(name):
        if name == "torch_npu":
            raise ImportError("simulated: no torch_npu")
        return importlib.import_module(name)

    monkeypatch.setattr(runtime, "importlib", types.SimpleNamespace(import_module=missing))
    assert runtime.distributed_backend_available("hccl") is False


def test_stream_and_rng_helpers_reject_cpu():
    assert runtime.get_rng_state(torch.device("cpu")) is None
    assert runtime.set_rng_state([1, 2, 3], torch.device("cpu")) is False
    for operation in (runtime.create_stream, runtime.current_stream):
        with pytest.raises(runtime.DeviceResolutionError):
            operation(torch.device("cpu"))


def test_vela_attn_is_allowed_on_a_configured_npu(monkeypatch):
    fake = types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 8)
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    real_import = importlib.import_module
    monkeypatch.setattr(
        runtime, "importlib",
        types.SimpleNamespace(import_module=lambda name: sys.modules["torch_npu"] if name == "torch_npu"
                              else real_import(name)),
    )
    monkeypatch.setitem(sys.modules, "torch_npu", types.SimpleNamespace(npu_fusion_attention=None))
    from vlm_dflash.config import validate_runtime_config

    validate_runtime_config({"train": {"device": "npu:0"}, "drafter": {"attention_backend": "vela_attn"}})
