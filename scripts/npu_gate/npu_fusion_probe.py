#!/usr/bin/env python3
"""Phase 2c real-Ascend gate for the fused attention state paths.

Part 1 probes the installed ``torch_npu.npu_fusion_attention`` contract:
signature, accepted keywords, return tuple, statistic layouts, mask
convention, native GQA and FP32 operand acceptance (this build accepts them;
the fused state path still keeps FP32 on the exact oracle).

Part 2 measures ``npu_visual_shard_state`` and ``npu_tri_attention`` against
the exact FP32 PyTorch oracles, forward and backward. A recorder wraps the real
kernel so a silent fall back to the oracle (or to a widened dtype) is visible
in the report instead of being masked by matching numbers.

Every check records its own error so one unsupported case does not hide the
rest. Prints one JSON document and exits non-zero when a required check fails.
"""

from __future__ import annotations

import inspect
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch_npu

from vlm_dflash.dflash import _visual_sharded_npu as fused_mod
from vlm_dflash.dflash import tri_attention as tri_mod
from vlm_dflash.dflash._tri_attention_npu import npu_tri_attention
from vlm_dflash.dflash._visual_sharded_npu import (
    _canonical_stat,
    attention_counters,
    npu_visual_shard_state,
    reset_attention_counters,
)
from vlm_dflash.dflash.tri_attention import build_tri_attention_spec, tri_attention_backend, tri_attention_reference
from vlm_dflash.dflash.visual_sharded_attention import _attention_state, _combine


LIMITS = {torch.bfloat16: 8e-2, torch.float16: 8e-3}


def max_abs(left, right, keep=None):
    left = left.detach().float().cpu()
    right = right.detach().float().cpu()
    difference = (left - right).abs()
    if keep is not None:
        difference = difference[keep.detach().cpu().bool()]
    return float(difference.max()) if difference.numel() else 0.0


def finite_max_abs(left, right, live):
    return max_abs(left[live], right[live]) if bool(live.any()) else 0.0


def record(checks, name, function):
    try:
        checks[name] = {"ok": True, **function()}
    except Exception as error:  # keep the remaining contract checks running
        checks[name] = {
            "ok": False,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(limit=8),
        }
    return checks[name]["ok"]


def cpu_reference(query, key, value, scale, mask=None):
    q, k, v = (t.detach().float().cpu() for t in (query, key, value))
    logits = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale
    if mask is not None:
        boolean = mask.detach().cpu().bool()
        while boolean.dim() < 4:
            boolean = boolean.unsqueeze(0)
        if boolean.size(1) == 1:
            boolean = boolean.expand(-1, q.size(1), -1, -1)
        logits = logits.masked_fill(boolean, float("-inf"))
    weights = torch.softmax(logits, -1)
    return torch.einsum("bhqk,bhkd->bhqd", weights, v), torch.logsumexp(logits, -1)


def describe(tensor):
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}


def probe_contract(fusion, dtype):
    torch.manual_seed(0)
    batch, heads, rows, dim = 1, 4, 64, 32
    scale = dim ** -0.5
    q = torch.randn(batch, heads, rows, dim, dtype=dtype).npu()
    k = torch.randn(batch, heads, rows, dim, dtype=dtype).npu()
    v = torch.randn(batch, heads, rows, dim, dtype=dtype).npu()
    ref_out, ref_lse = cpu_reference(q, k, v, scale)

    result = {"input_dtype": str(dtype)}
    plain = fusion(q, k, v, heads, "BNSD", scale=scale, keep_prob=1.0, sparse_mode=0)
    items = plain if isinstance(plain, (tuple, list)) else (plain,)
    result["return_length"] = len(items)
    result["tensors"] = [describe(item) for item in items if isinstance(item, torch.Tensor)]
    output = items[0]
    result["output_max_abs"] = max_abs(output, ref_out)
    if len(items) >= 3:
        maximum = _canonical_stat(items[1], batch, heads, rows)
        total = _canonical_stat(items[2], batch, heads, rows)
        safe = total.clamp_min(0)
        lse = maximum + torch.where(safe > 0, safe.log(), torch.full_like(safe, float("-inf")))
        live = torch.isfinite(ref_lse)
        result["stat_layout"] = [list(items[1].shape), list(items[2].shape)]
        result["stat_dtypes"] = [str(items[1].dtype), str(items[2].dtype)]
        result["lse_max_abs"] = finite_max_abs(lse, ref_lse, live)
        result["lse_finite_match"] = bool(torch.equal(torch.isfinite(lse).cpu(), live))
    if len(items) < 3:
        raise RuntimeError("npu_fusion_attention did not return softmax_max/softmax_sum")

    try:
        flexible = fusion(q, k, v, heads, "BNSD", scale=scale, keep_prob=1.0,
                          sparse_mode=0, return_softmax_lse=True)
        result["return_softmax_lse"] = {
            "accepted": True,
            "length": len(flexible) if isinstance(flexible, (tuple, list)) else 1,
            "shapes": [list(t.shape) for t in flexible if isinstance(t, torch.Tensor)][:4],
        }
    except Exception as error:
        result["return_softmax_lse"] = {"accepted": False, "error": f"{type(error).__name__}: {error}"}

    mask = torch.zeros(batch, 1, rows, rows, dtype=torch.bool, device=q.device)
    mask[..., -8:] = True
    masked = fusion(q, k, v, heads, "BNSD", scale=scale, keep_prob=1.0, sparse_mode=0, atten_mask=mask)
    masked_out = masked[0] if isinstance(masked, (tuple, list)) else masked
    masked_ref, _ = cpu_reference(q, k, v, scale, mask)
    result["mask_true_means_masked"] = max_abs(masked_out, masked_ref)
    inverted = fusion(q, k, v, heads, "BNSD", scale=scale, keep_prob=1.0, sparse_mode=0, atten_mask=~mask)
    inverted_out = inverted[0] if isinstance(inverted, (tuple, list)) else inverted
    result["mask_true_means_visible"] = max_abs(inverted_out, masked_ref)
    result["mask_accepts_bool_4d"] = True

    kh = torch.randn(batch, 2, rows, dim, dtype=dtype).npu()
    vh = torch.randn(batch, 2, rows, dim, dtype=dtype).npu()
    gqa = fusion(q, kh, vh, heads, "BNSD", scale=scale, keep_prob=1.0, sparse_mode=0)
    gqa_out = gqa[0] if isinstance(gqa, (tuple, list)) else gqa
    expanded_ref, _ = cpu_reference(q, kh.repeat_interleave(2, dim=1), vh.repeat_interleave(2, dim=1), scale)
    result["native_gqa"] = {"accepted": True, "max_abs": max_abs(gqa_out, expanded_ref)}

    try:
        fusion(q.float(), k.float(), v.float(), heads, "BNSD", scale=scale, keep_prob=1.0, sparse_mode=0)
        result["float32_operands"] = {"accepted": True}
    except Exception as error:
        result["float32_operands"] = {"accepted": False, "error": f"{type(error).__name__}: {error}"}
    return result


def chunked_reference(query, key, value, cutoffs, positions, scale, chunk):
    output = lse = None
    for key_chunk, value_chunk, position_chunk in zip(
        key.split(chunk, dim=1), value.split(chunk, dim=1), positions.split(chunk), strict=True
    ):
        visible = position_chunk < cutoffs[..., None]
        state = _attention_state(query, key_chunk, value_chunk, visible, scale)
        output, lse = state if output is None else _combine(output, lse, *state)
    return output, lse


def visual_case(fusion, dtype):
    torch.manual_seed(11)
    world, heads, kv_heads, rows, keys, dim = 2, 6, 3, 4, 96, 16
    scale = 0.3
    q_values = torch.randn(world, heads, rows, dim)
    k_values = torch.randn(kv_heads, keys, dim)
    v_values = torch.randn(kv_heads, keys, dim)
    cutoffs = torch.tensor([[0, 17, 96, 33], [96, 5, 0, 80]])
    positions = torch.arange(keys)

    calls = []

    def recorder(query, key, value, head_num, layout, **kwargs):
        calls.append({"dtype": str(query.dtype), "shape": list(query.shape)})
        return fusion(query, key, value, head_num, layout, **kwargs)

    q = q_values.to(dtype).npu().requires_grad_(True)
    k = k_values.to(dtype).npu().requires_grad_(True)
    v = v_values.to(dtype).npu().requires_grad_(True)
    fused_mod._NATIVE_GQA = None
    reset_attention_counters()
    output, lse = npu_visual_shard_state(
        q, k, v, cutoffs.npu(), positions.npu(), scale, chunk_rows=32, fusion=recorder
    )
    native_gqa = fused_mod._NATIVE_GQA

    quantized = dtype
    ref_q = q_values.to(quantized).float().requires_grad_(True)
    ref_k = k_values.to(quantized).float().requires_grad_(True)
    ref_v = v_values.to(quantized).float().requires_grad_(True)
    ref_out, ref_lse = chunked_reference(ref_q, ref_k, ref_v, cutoffs, positions, scale, chunk=32)
    live = torch.isfinite(ref_lse)
    finite_match = bool(torch.equal(torch.isfinite(lse).cpu(), live))
    dead = output.detach().float().cpu()[~live]
    zero_error = float(dead.abs().max()) if dead.numel() else 0.0

    grad_out = torch.randn(world, heads, rows, dim)
    grad_lse = torch.where(live, torch.randn(world, heads, rows), torch.zeros(world, heads, rows))
    safe_lse = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
    safe_ref_lse = torch.where(live, ref_lse, torch.zeros_like(ref_lse))
    (output.float().mul(grad_out.npu()).sum() + safe_lse.mul(grad_lse.npu()).sum()).backward()
    (ref_out.mul(grad_out).sum() + safe_ref_lse.mul(grad_lse).sum()).backward()
    counters = attention_counters()
    limit = LIMITS[dtype]
    errors = {
        "output": max_abs(output, ref_out),
        "lse": finite_max_abs(lse, ref_lse, live),
        "grad_q": max_abs(q.grad, ref_q.grad),
        "grad_k": max_abs(k.grad, ref_k.grad),
        "grad_v": max_abs(v.grad, ref_v.grad),
    }
    return {
        "calls": len(calls),
        "expected_chunk_calls": (keys + 31) // 32,
        "call_dtypes": sorted({call["dtype"] for call in calls}),
        "native_gqa": native_gqa,
        "finite_match": finite_match,
        "masked_output_max_abs": zero_error,
        "errors": errors,
        "counters": counters,
        "grad_dtypes": {"q": str(q.grad.dtype), "k": str(k.grad.dtype), "v": str(v.grad.dtype)},
        "passed": (
            len(calls) == (keys + 31) // 32
            and all(call["dtype"] == str(dtype) for call in calls)
            and finite_match
            and max(errors.values()) <= limit
            and all(t.grad.dtype == dtype for t in (q, k, v))
            and counters["grad_fused_calls"] > 0
            and counters["grad_fallback_calls"] == 0
        ),
    }


def tri_metadata(*, docs, routed, causal, device):
    batch, seq, anchors, block = 2, 10, 3, 4
    image_mask = torch.zeros(batch, seq, dtype=torch.bool)
    image_mask[0, :4] = True
    image_mask[1, 2:8] = True
    positions = torch.tensor([[4, 7, 10], [3, 9, 10]])
    keep = torch.ones(batch, anchors, dtype=torch.bool)
    keep[0, 1] = False
    extra = {}
    if docs:
        extra["ctx_doc_id"] = torch.tensor([[0] * 5 + [1] * 5, [1] * 3 + [0] * 4 + [1] * 3])
        extra["anchor_doc_id"] = torch.tensor([[0, 0, 1], [1, 0, 1]])
    if routed:
        extra["routed_visual_indices"] = torch.tensor(
            [[[0, 1, -1], [2, 2, 9], [5, -1, -1]], [[3, 4, 2], [7, 8, 0], [6, -1, -1]]]
        )
    spec = build_tri_attention_spec(
        positions.to(device), keep.to(device), image_mask.to(device), block, causal=causal,
        **{name: tensor.to(device) for name, tensor in extra.items()},
    )
    return spec, (batch, 10, 3, 4, 4, 2, 8)


def tri_case(fusion, dtype, *, docs=False, causal=False, routed=False, frozen=False):
    spec_cpu, (batch, seq, anchors, block, heads, kv_heads, dim) = tri_metadata(
        docs=docs, routed=routed, causal=causal, device="cpu"
    )
    spec_npu, _ = tri_metadata(docs=docs, routed=routed, causal=causal, device="npu")
    torch.manual_seed(3)
    q_values = torch.randn(batch, heads, anchors * block, dim)
    k_values = torch.randn(batch, kv_heads, seq + anchors * block, dim)
    v_values = torch.randn(batch, kv_heads, seq + anchors * block, dim)

    calls = []
    fallbacks = []

    def recorder(query, key, value, head_num, layout, **kwargs):
        calls.append({"dtype": str(query.dtype), "shape": list(query.shape)})
        return fusion(query, key, value, head_num, layout, **kwargs)

    previous_override, previous_gqa = fused_mod._FUSION_OVERRIDE, fused_mod._NATIVE_GQA
    previous_reference = tri_mod.tri_attention_reference

    def spy(*args, **kwargs):
        fallbacks.append(1)
        return previous_reference(*args, **kwargs)

    q = q_values.to(dtype).npu().requires_grad_(True)
    k = k_values.to(dtype).npu().requires_grad_(True)
    v = v_values.to(dtype).npu().requires_grad_(True)
    reset_attention_counters()
    try:
        fused_mod._FUSION_OVERRIDE = recorder
        fused_mod._NATIVE_GQA = None
        tri_mod.tri_attention_reference = spy
        output = npu_tri_attention(q, k, v, spec_npu, scale=0.5, frozen_visual_kv=frozen)
    finally:
        fused_mod._FUSION_OVERRIDE = previous_override
        fused_mod._NATIVE_GQA = previous_gqa
        tri_mod.tri_attention_reference = previous_reference

    ref_q = q_values.to(dtype).float().requires_grad_(True)
    ref_k = k_values.to(dtype).float().requires_grad_(True)
    ref_v = v_values.to(dtype).float().requires_grad_(True)
    expected = previous_reference(ref_q, ref_k, ref_v, spec_cpu, scale=0.5, frozen_visual_kv=frozen)
    upstream = torch.randn(batch, heads, anchors * block, dim)
    output.float().mul(upstream.npu()).sum().backward()
    expected.mul(upstream).sum().backward()
    counters = attention_counters()
    errors = {
        "output": max_abs(output, expected),
        "grad_q": max_abs(q.grad, ref_q.grad),
        "grad_k": max_abs(k.grad, ref_k.grad),
        "grad_v": max_abs(v.grad, ref_v.grad),
    }
    frozen_zero_error = None
    if frozen:
        frozen_zero_error = 0.0
        grad_k = k.grad.detach().float().cpu()
        grad_v = v.grad.detach().float().cpu()
        for row in range(batch):
            low, high = spec_cpu.segment_bounds[row, 0, :2].tolist()
            indices = spec_cpu.context_indices[row][low:high].long()
            frozen_zero_error = max(
                frozen_zero_error,
                float(grad_k[row, :, indices].abs().max()),
                float(grad_v[row, :, indices].abs().max()),
            )
    limit = LIMITS[dtype]
    return {
        "calls": len(calls),
        "call_dtypes": sorted({call["dtype"] for call in calls}),
        "fallback_calls": len(fallbacks),
        "backend": tri_attention_backend(q),
        "errors": errors,
        "frozen_visual_grad_max_abs": frozen_zero_error,
        "counters": counters,
        "grad_dtypes": {"q": str(q.grad.dtype), "k": str(k.grad.dtype), "v": str(v.grad.dtype)},
        "passed": (
            len(calls) > 0
            and not fallbacks
            and all(call["dtype"] == str(dtype) for call in calls)
            and max(errors.values()) <= limit
            and all(t.grad.dtype == dtype for t in (q, k, v))
            and (frozen_zero_error in (None, 0.0))
            and counters["grad_fused_calls"] > 0
            and counters["grad_fallback_calls"] == 0
            and counters["tri_fallback_calls"] == 0
        ),
    }


def main():
    checks = {}
    report = {
        "torch": str(torch.__version__),
        "torch_npu": getattr(torch_npu, "__version__", None),
        "device_count": torch.npu.device_count(),
    }
    torch.npu.set_device(0)
    report["device_name"] = torch.npu.get_device_name(0)
    free, total = torch.npu.mem_get_info(0)
    report["hbm_gib"] = round(total / 2 ** 30, 1)
    for getter in ("npu_get_driver_version", "npu_get_cann_version"):
        function = getattr(torch_npu, getter, None)
        if callable(function):
            try:
                report[getter] = function()
            except Exception as error:
                report[getter] = f"{type(error).__name__}: {error}"

    fusion = getattr(torch_npu, "npu_fusion_attention", None)
    report["fusion_present"] = callable(fusion)
    if not callable(fusion):
        print(json.dumps({"report": report, "checks": checks}, indent=2))
        return 1
    try:
        report["signature"] = str(inspect.signature(fusion))
    except (TypeError, ValueError):
        report["signature"] = None
    report["doc_head"] = (getattr(fusion, "__doc__", None) or "")[:500]
    report["accepts"] = {
        name: fused_mod._accepts_keyword(fusion, name)
        for name in ("return_softmax_lse", "atten_mask", "scale", "sparse_mode", "keep_prob")
    }

    for dtype, name in ((torch.bfloat16, "bf16"), (torch.float16, "fp16")):
        record(checks, f"contract_{name}", lambda dtype=dtype: probe_contract(fusion, dtype))
        record(checks, f"visual_state_{name}", lambda dtype=dtype: visual_case(fusion, dtype))
        record(checks, f"tri_docs_causal_{name}", lambda dtype=dtype: tri_case(
            fusion, dtype, docs=True, causal=True))
        record(checks, f"tri_routed_{name}", lambda dtype=dtype: tri_case(
            fusion, dtype, routed=True))
        record(checks, f"tri_frozen_{name}", lambda dtype=dtype: tri_case(
            fusion, dtype, docs=True, causal=True, frozen=True))

    report["checks"] = checks
    # ``ok`` only says the check ran; every case has to pass its own verdict.
    report["passed"] = all(check.get("passed", check.get("ok", False)) for check in checks.values())
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
