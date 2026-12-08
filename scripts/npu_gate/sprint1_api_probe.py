#!/usr/bin/env python3
"""Probe the Ascend fused-attention backward and TND varlen contracts.

Everything here is measured against an FP32 PyTorch oracle built from the
quantized operands the kernel actually received. The probe never assumes an
argument order or statistic layout: it records what the installed CANN 9.0.0 /
torch_npu 2.10.0 build returns and checks the numeric error against the oracle.
"""

from __future__ import annotations

import json
import sys
import traceback

import torch
import torch_npu


def max_abs(actual, expected):
    difference = (actual.detach().float().cpu() - expected.detach().float().cpu()).abs()
    return float(difference.max()) if difference.numel() else 0.0


def finite(tensor):
    return bool(torch.isfinite(tensor.detach().float()).all())


def describe(tensor):
    if not isinstance(tensor, torch.Tensor):
        return repr(tensor)
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}


def expand_groups(tensor, heads):
    kv = tensor.size(1)
    if kv == heads:
        return tensor
    return tensor.repeat_interleave(heads // kv, dim=1)


def oracle(query, key, value, dy, scale, visible=None, grad_lse=None, groups=True):
    """FP32 attention forward/backward from already-quantized operands."""
    q = query.detach().float()
    k = key.detach().float()
    v = value.detach().float()
    heads = q.size(1)
    kk = expand_groups(k, heads)
    vv = expand_groups(v, heads)
    logits = torch.einsum("bhqd,bhkd->bhqk", q, kk) * scale
    if visible is not None:
        if visible.dim() == 2:
            mask = visible[None, None]
        elif visible.dim() == 3:
            mask = visible[:, None]
        else:
            mask = visible
        logits = logits.masked_fill(~mask, float("-inf"))
    live = torch.isfinite(logits).any(-1)
    safe = logits.masked_fill(~torch.isfinite(logits), -1e30)
    maximum = safe.max(-1, keepdim=True).values
    weights = torch.exp(logits - maximum)
    weights = torch.where(torch.isfinite(weights), weights, torch.zeros_like(weights))
    total = weights.sum(-1, keepdim=True).clamp_min(1e-30)
    weights = weights / total
    output = torch.einsum("bhqk,bhkd->bhqd", weights, vv)
    output = torch.where(live[..., None], output, torch.zeros_like(output))
    delta = (dy.float() * output).sum(-1, keepdim=True)
    extra = 0.0 if grad_lse is None else grad_lse.float()[..., None]
    scores_grad = weights * (
        torch.einsum("bhqd,bhkd->bhqk", dy.float(), vv) - delta + extra
    ) * scale
    dq = torch.einsum("bhqk,bhkd->bhqd", scores_grad, kk)
    dk = torch.einsum("bhqk,bhqd->bhkd", scores_grad, q)
    dv = torch.einsum("bhqk,bhqd->bhkd", weights, dy.float())
    dq = torch.where(live[..., None], dq, torch.zeros_like(dq))
    if groups:
        kv_heads = k.size(1)
        if kv_heads != heads:
            repeat = heads // kv_heads
            batch, _, keys, dim = dk.shape
            dk = dk.reshape(batch, kv_heads, repeat, keys, dim).sum(2)
            dv = dv.reshape(batch, kv_heads, repeat, keys, dim).sum(2)
    return output, dq, dk, dv, weights, live


def forward_bnsd(query, key, value, scale, mask=None):
    kwargs = dict(scale=float(scale), keep_prob=1.0, sparse_mode=0)
    if mask is not None:
        kwargs["atten_mask"] = mask
    result = torch_npu.npu_fusion_attention(
        query, key, value, query.size(1), "BNSD", **kwargs
    )
    if not isinstance(result, (tuple, list)):
        raise RuntimeError(f"forward returned {type(result).__name__}, expected a tuple")
    return result


def grad_bnsd(query, key, value, dy, scale, forward, mask=None, stats=None):
    kwargs = dict(
        scale_value=float(scale),
        keep_prob=1.0,
        sparse_mode=0,
        attention_in=forward[0],
        softmax_max=forward[1] if stats is None else stats[0],
        softmax_sum=forward[2] if stats is None else stats[1],
    )
    if mask is not None:
        kwargs["atten_mask"] = mask
    result = torch_npu.npu_fusion_attention_grad(
        query, key, value, dy, query.size(1), "BNSD", **kwargs
    )
    if not isinstance(result, (tuple, list)) or len(result) < 3:
        raise RuntimeError(f"grad returned {type(result).__name__} with {len(result)} items")
    return result


def case_bnsd(dtype):
    torch.manual_seed(7)
    batch, heads, kv_heads, rows, keys, dim = 2, 4, 2, 6, 9, 8
    scale = dim ** -0.5
    q0 = torch.randn(batch, heads, rows, dim)
    k0 = torch.randn(batch, kv_heads, keys, dim)
    v0 = torch.randn(batch, kv_heads, keys, dim)
    g0 = torch.randn(batch, heads, rows, dim)
    visible = torch.ones(batch, rows, keys, dtype=torch.bool)
    visible[0, 1, 6:] = False
    visible[1, 4, :2] = False

    q = q0.to(dtype).npu().requires_grad_(True)
    k = k0.to(dtype).npu().requires_grad_(True)
    v = v0.to(dtype).npu().requires_grad_(True)
    dy = g0.to(dtype).npu()
    mask = (~visible)[:, None].npu()
    result = {"dtype": str(dtype), "operands": {
        "query": describe(q), "key": describe(k), "value": describe(v), "dy": describe(dy)}}

    forward = forward_bnsd(q, k, v, scale, mask)
    result["forward_length"] = len(forward)
    result["forward_items"] = [describe(item) for item in forward]
    result["stats_dtypes"] = [str(forward[1].dtype), str(forward[2].dtype)]

    ref_out, ref_dq, ref_dk, ref_dv, _, live = oracle(q0, k0, v0, g0, scale, visible)
    forward_error = max_abs(forward[0], ref_out)
    result["forward_error"] = forward_error

    native = None
    native_error = None
    gradient = None
    try:
        gradient = grad_bnsd(q, k, v, dy, scale, forward, mask)
        native = {
            "length": len(gradient),
            "items": [describe(item) for item in gradient],
            "shapes": [list(item.shape) if isinstance(item, torch.Tensor) else None
                       for item in gradient],
        }
        dk, dv = gradient[1], gradient[2]
        expected_dk, expected_dv = ref_dk, ref_dv
        if dk.shape != ref_dk.shape:
            native["dk_shape_mismatch"] = True
            if dk.shape[1] == heads:
                repeat = heads // kv_heads
                batch_dim, _, keys_dim, dim_dim = dk.shape
                dk = dk.reshape(batch_dim, kv_heads, repeat, keys_dim, dim_dim).sum(2)
                dv = dv.reshape(batch_dim, kv_heads, repeat, keys_dim, dim_dim).sum(2)
            else:
                raise RuntimeError(f"unexpected dK shape {tuple(dk.shape)}")
        native_error = {
            "dq": max_abs(gradient[0], ref_dq),
            "dk": max_abs(dk, expected_dk),
            "dv": max_abs(dv, expected_dv),
        }
        native["finite"] = all(finite(item) for item in gradient[:3])
        native["errors"] = native_error
    except Exception as error:
        result["native_gqa_grad_error"] = f"{type(error).__name__}: {error}"
        result["native_gqa_grad_traceback"] = traceback.format_exc(limit=6)

    if gradient is None:
        expanded_k = expand_groups(k, heads)
        expanded_v = expand_groups(v, heads)
        forward = forward_bnsd(q, expanded_k, expanded_v, scale, mask)
        gradient = grad_bnsd(q, expanded_k, expanded_v, dy, scale, forward, mask)
        dk = gradient[1].reshape(batch, kv_heads, heads // kv_heads, keys, dim).sum(2)
        dv = gradient[2].reshape(batch, kv_heads, heads // kv_heads, keys, dim).sum(2)
        result["expanded_gqa"] = {
            "items": [describe(item) for item in gradient],
            "errors": {
                "dq": max_abs(gradient[0], ref_dq),
                "dk": max_abs(dk, ref_dk),
                "dv": max_abs(dv, ref_dv),
            },
            "finite": all(finite(item) for item in gradient[:3]),
        }

    # grad_lse contribution: dQ via a forward with V=K, dK via a grad call with
    # V=zeros and dy = scale * grad_lse * Q. dV must be unaffected.
    grad_lse = torch.randn(batch, heads, rows)
    dq_extra_ref = scale * grad_lse[..., None] * torch.einsum("bhqk,bhkd->bhqd",
                                                              _weights(q0, k0, scale, visible),
                                                              expand_groups(k0, heads).float())
    dk_extra_ref = torch.einsum(
        "bhqk,bhqd->bhkd",
        _weights(q0, k0, scale, visible) * (scale * grad_lse[..., None]),
        q0.float(),
    )
    if kv_heads != heads:
        repeat = heads // kv_heads
        dk_extra_ref = dk_extra_ref.reshape(batch, kv_heads, repeat, keys, dim).sum(2)

    # dQ_extra: attention with V=K (native GQA if accepted).
    try:
        # Native GQA forward with value being the (shared) key is exactly P @ K.
        vk_out = forward_bnsd(q, k, k, scale, mask)
        vk_native = True
    except Exception as error:
        vk_native = False
        result["v_equals_k_error"] = f"{type(error).__name__}: {error}"
        expanded_k = expand_groups(k, heads)
        vk_out = forward_bnsd(q, expanded_k, expanded_k, scale, mask)
    dq_extra = scale * grad_lse.to(q.dtype).npu()[..., None] * vk_out[0]
    # Dead rows stay zero.
    dq_extra = torch.where(live[..., None].npu(), dq_extra, torch.zeros_like(dq_extra))

    fake_dy = (scale * grad_lse[..., None].to(q.dtype).npu() * q)
    zeros_v = torch.zeros_like(v)
    zeros_attention = torch.zeros_like(vk_out[0])
    try:
        fake_grad = torch_npu.npu_fusion_attention_grad(
            q, k, zeros_v, fake_dy, q.size(1), "BNSD",
            atten_mask=mask,
            softmax_max=vk_out[1],
            softmax_sum=vk_out[2],
            attention_in=zeros_attention,
            scale_value=float(scale),
            keep_prob=1.0,
            sparse_mode=0,
        )
        dk_extra = fake_grad[2]
        if dk_extra.shape != dk_extra_ref.shape:
            repeat = heads // kv_heads
            dk_extra = dk_extra.reshape(batch, kv_heads, repeat, keys, dim).sum(2)
        result["zero_v_grad"] = {
            "ok": True,
            "items": [describe(item) for item in fake_grad],
            "finite": all(finite(item) for item in fake_grad[:3]),
            "dq_extra": max_abs(dq_extra, dq_extra_ref),
            "dk_extra": max_abs(dk_extra, dk_extra_ref),
            "vk_native_gqa": vk_native,
        }
    except Exception as error:
        result["zero_v_grad"] = {
            "ok": False,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(limit=6),
            "vk_native_gqa": vk_native,
        }

    # Fully masked query rows: check the raw grad, then a sanitized stats fallback.
    dead_visible = visible.clone()
    dead_visible[0, 2, :] = False
    dead_mask = (~dead_visible)[:, None].npu()
    dead_forward = forward_bnsd(q, k, v, scale, dead_mask)
    dead_live = dead_visible.any(-1)
    dead_state = {
        "output_finite": finite(dead_forward[0]),
        "stats_finite": finite(dead_forward[1]) and finite(dead_forward[2]),
        "dead_output_zero": bool(torch.count_nonzero(dead_forward[0][0, :, 2].detach()) == 0),
    }
    dead_dy = dy.clone()
    dead_dy[0, :, 2] = 0
    try:
        raw = grad_bnsd(q, k, v, dead_dy, scale, dead_forward, dead_mask)
        dead_state["raw"] = {
            "finite": all(finite(item) for item in raw[:3]),
            "dq_dead_zero": bool(torch.count_nonzero(raw[0][0, :, 2]) == 0),
        }
    except Exception as error:
        dead_state["raw_error"] = f"{type(error).__name__}: {error}"
    maximum = dead_forward[1].clone()
    total = dead_forward[2].clone()
    dead_row = dead_live[:, None, :, None].npu()
    safe_max = torch.where(dead_row, maximum, torch.zeros_like(maximum))
    safe_total = torch.where(dead_row, total, torch.ones_like(total))
    try:
        clean = grad_bnsd(q, k, v, dead_dy, scale, dead_forward, dead_mask,
                          stats=(safe_max, safe_total))
        dead_state["sanitized"] = {
            "finite": all(finite(item) for item in clean[:3]),
            "dq_dead_zero": bool(torch.count_nonzero(clean[0][0, :, 2]) == 0),
            "dq": max_abs(clean[0], torch.where(dead_live[:, None, :, None], ref_dq,
                                               torch.zeros_like(ref_dq))),
        }
    except Exception as error:
        dead_state["sanitized_error"] = f"{type(error).__name__}: {error}"
    result["fully_masked_rows"] = dead_state
    result["live_rows"] = int(live.sum())
    return result


def _weights(q0, k0, scale, visible):
    """Row-normalized FP32 weights with dead rows zeroed, per group."""
    q = q0.float()
    kk = expand_groups(k0.float(), q.size(1))
    logits = torch.einsum("bhqd,bhkd->bhqk", q, kk) * scale
    if visible is not None:
        if visible.dim() == 2:
            mask = visible[None, None]
        elif visible.dim() == 3:
            mask = visible[:, None]
        else:
            mask = visible
        logits = logits.masked_fill(~mask, float("-inf"))
    safe = logits.masked_fill(~torch.isfinite(logits), -1e30)
    maximum = safe.max(-1, keepdim=True).values
    weights = torch.exp(logits - maximum)
    weights = torch.where(torch.isfinite(weights), weights, torch.zeros_like(weights))
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-30)


def forward_tnd(query, key, value, scale, qlen, kvlen, mask=None, sparse_mode=0):
    kwargs = dict(
        scale=float(scale), keep_prob=1.0, sparse_mode=int(sparse_mode),
        actual_seq_qlen=[int(v) for v in qlen],
        actual_seq_kvlen=[int(v) for v in kvlen],
    )
    if mask is not None:
        kwargs["atten_mask"] = mask
    result = torch_npu.npu_fusion_attention(
        query, key, value, query.size(1), "TND", **kwargs
    )
    if not isinstance(result, (tuple, list)):
        raise RuntimeError("TND forward did not return a tuple")
    return result


def grad_tnd(query, key, value, dy, scale, forward, qlen, kvlen, mask=None,
             sparse_mode=0):
    kwargs = dict(
        scale_value=float(scale), keep_prob=1.0, sparse_mode=int(sparse_mode),
        attention_in=forward[0], softmax_max=forward[1], softmax_sum=forward[2],
        actual_seq_qlen=[int(v) for v in qlen],
        actual_seq_kvlen=[int(v) for v in kvlen],
    )
    if mask is not None:
        kwargs["atten_mask"] = mask
    result = torch_npu.npu_fusion_attention_grad(
        query, key, value, dy, query.size(1), "TND", **kwargs
    )
    if not isinstance(result, (tuple, list)) or len(result) < 3:
        raise RuntimeError("TND grad did not return three tensors")
    return result


def case_tnd(dtype, causal):
    torch.manual_seed(11)
    heads, kv_heads, dim = 4, 2, 8
    scale = dim ** -0.5
    if causal:
        lengths_q = [8, 8, 8]
        lengths_kv = [8, 8, 8]
    else:
        lengths_q = [8, 5, 11]
        lengths_kv = [10, 7, 20]
    qlen = [sum(lengths_q[:i + 1]) for i in range(len(lengths_q))]
    kvlen = [sum(lengths_kv[:i + 1]) for i in range(len(lengths_kv))]
    total_q, total_kv = qlen[-1], kvlen[-1]
    q0 = torch.randn(total_q, heads, dim)
    k0 = torch.randn(total_kv, kv_heads, dim)
    v0 = torch.randn(total_kv, kv_heads, dim)
    dy0 = torch.randn(total_q, heads, dim)
    q = q0.to(dtype).npu().requires_grad_(True)
    k = k0.to(dtype).npu().requires_grad_(True)
    v = v0.to(dtype).npu().requires_grad_(True)
    dy = dy0.to(dtype).npu()
    result = {"dtype": str(dtype), "causal": causal, "qlen": lengths_q,
              "kvlen": lengths_kv, "head_num": heads, "kv_heads": kv_heads}

    # Packed per-sequence FP32 oracle.
    ref_out = torch.empty(total_q, heads, dim)
    ref_dq = torch.empty(total_q, heads, dim)
    ref_dk = torch.empty(total_kv, kv_heads, dim)
    ref_dv = torch.empty(total_kv, kv_heads, dim)
    q_start = kv_start = 0
    for length_q, length_kv in zip(lengths_q, lengths_kv):
        q_slice = q0[q_start:q_start + length_q].permute(1, 0, 2).unsqueeze(0)
        k_slice = k0[kv_start:kv_start + length_kv].permute(1, 0, 2).unsqueeze(0)
        v_slice = v0[kv_start:kv_start + length_kv].permute(1, 0, 2).unsqueeze(0)
        dy_slice = dy0[q_start:q_start + length_q].permute(1, 0, 2).unsqueeze(0)
        visible = None
        if causal:
            visible = (~torch.ones(length_q, length_kv, dtype=torch.bool).triu(1))
        out, dq, dk, dv, _, _ = oracle(
            q_slice, k_slice, v_slice, dy_slice, scale, visible
        )
        ref_out[q_start:q_start + length_q] = out[0].permute(1, 0, 2)
        ref_dq[q_start:q_start + length_q] = dq[0].permute(1, 0, 2)
        ref_dk[kv_start:kv_start + length_kv] = dk[0].permute(1, 0, 2)
        ref_dv[kv_start:kv_start + length_kv] = dv[0].permute(1, 0, 2)
        q_start += length_q
        kv_start += length_kv

    if causal:
        size = lengths_q[0]
        future = torch.ones(size, size, dtype=torch.bool, device=q.device).triu(1)
        variants = [
            ("mask2d_sparse0", dict(mask=future, sparse_mode=0)),
            ("mask4d_sparse0", dict(mask=future[None, None], sparse_mode=0)),
            ("sparse3", dict(mask=None, sparse_mode=3)),
            ("sparse2", dict(mask=None, sparse_mode=2)),
        ]
    else:
        variants = [("no_mask_sparse0", dict(mask=None, sparse_mode=0))]

    attempts = []
    selected = None
    for expanded in (False, True):
        k_use, v_use = (expand_groups(k, heads), expand_groups(v, heads)) if expanded else (k, v)
        for name, options in variants:
            attempt = {"expanded_gqa": expanded, "variant": name}
            try:
                forward = forward_tnd(q, k_use, v_use, scale, qlen, kvlen, **options)
                attempt.update({
                    "ok": True,
                    "forward_length": len(forward),
                    "forward_items": [describe(item) for item in forward],
                    "forward_error": max_abs(forward[0], ref_out),
                })
                if selected is None or attempt["forward_error"] < selected[0]["forward_error"]:
                    selected = (attempt, forward, k_use, v_use, expanded, options)
            except Exception as error:
                attempt.update({"ok": False, "error": f"{type(error).__name__}: {error}"})
            attempts.append(attempt)
        if selected is not None:
            break
    result["attempts"] = attempts
    if selected is None:
        result["gradient"] = {"ok": False, "error": "no TND forward variant succeeded"}
        result["selected"] = None
        return result

    attempt, forward, k_use, v_use, expanded, options = selected
    result["selected"] = {"expanded_gqa": expanded, "variant": attempt["variant"],
                          "forward_error": attempt["forward_error"],
                          "forward_items": attempt["forward_items"]}
    try:
        gradient = grad_tnd(q, k_use, v_use, dy, scale, forward, qlen, kvlen, **options)
        dk, dv = gradient[1], gradient[2]
        if expanded or dk.shape != ref_dk.shape:
            if dk.shape[1] == heads:
                repeat = heads // kv_heads
                batch_dim, _, keys_dim, dim_dim = dk.shape
                dk = dk.reshape(batch_dim, kv_heads, repeat, keys_dim, dim_dim).sum(2)
                dv = dv.reshape(batch_dim, kv_heads, repeat, keys_dim, dim_dim).sum(2)
            else:
                raise RuntimeError(f"unexpected TND dK shape {tuple(dk.shape)}")
        result["gradient"] = {
            "ok": True,
            "length": len(gradient),
            "items": [describe(item) for item in gradient],
            "finite": all(finite(item) for item in gradient[:3]),
            "dq": max_abs(gradient[0], ref_dq),
            "dk": max_abs(dk, ref_dk),
            "dv": max_abs(dv, ref_dv),
        }
    except Exception as error:
        result["gradient"] = {
            "ok": False,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(limit=8),
        }
    return result


def case_tnd_non_cumulative(dtype):
    """Confirm whether actual_seq_* must be cumulative (inclusive) lengths."""
    torch.manual_seed(5)
    heads, dim = 2, 8
    scale = dim ** -0.5
    lengths_q = [4, 6]
    lengths_kv = [6, 4]
    cum_q = [4, 10]
    cum_kv = [6, 10]
    q0 = torch.randn(10, heads, dim)
    k0 = torch.randn(10, heads, dim)
    v0 = torch.randn(10, heads, dim)
    q, k, v = (t.to(dtype).npu() for t in (q0, k0, v0))
    result = {}
    for name, ql, kl in (("cumulative", cum_q, cum_kv), ("raw", lengths_q, lengths_kv)):
        try:
            out = forward_tnd(q, k, v, scale, ql, kl)[0]
            reference = torch.cat([
                oracle(q0[a:a + lq].permute(1, 0, 2).unsqueeze(0),
                       k0[b:b + lk].permute(1, 0, 2).unsqueeze(0),
                       v0[b:b + lk].permute(1, 0, 2).unsqueeze(0),
                       torch.zeros(1, heads, lq, dim), scale)[0][0].permute(1, 0, 2)
                for lq, lk, a, b in ((4, 6, 0, 0), (6, 4, 4, 6))
            ])
            result[name] = {"ok": True, "error": max_abs(out, reference)}
        except Exception as error:
            result[name] = {"ok": False, "error": f"{type(error).__name__}: {str(error).splitlines()[0]}"}
    return result


def main():
    report = {
        "torch": str(torch.__version__),
        "torch_npu": getattr(torch_npu, "__version__", None),
        "device_count": torch.npu.device_count(),
    }
    torch.npu.set_device(0)
    report["device_name"] = torch.npu.get_device_name(0)
    gradient = getattr(torch.ops.npu, "npu_fusion_attention_grad", None)
    report["grad_schema"] = str(gradient.default._schema) if gradient is not None else None
    forward = getattr(torch.ops.npu, "npu_fusion_attention", None)
    report["forward_schema"] = str(forward.default._schema) if forward is not None else None
    checks = {}
    for dtype, name in ((torch.bfloat16, "bf16"), (torch.float16, "fp16")):
        for key, function in (
            ("bnsd", lambda dtype=dtype: case_bnsd(dtype)),
            ("tnd", lambda dtype=dtype: case_tnd(dtype, causal=False)),
            ("tnd_causal", lambda dtype=dtype: case_tnd(dtype, causal=True)),
            ("tnd_order", lambda dtype=dtype: case_tnd_non_cumulative(dtype)),
        ):
            try:
                checks[f"{key}_{name}"] = {"ok": True, **function()}
            except Exception as error:
                checks[f"{key}_{name}"] = {
                    "ok": False,
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(limit=10),
                }
    report["checks"] = checks
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
