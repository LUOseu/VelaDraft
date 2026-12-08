"""Attention over borrowed target visual KV pages and separate local draft KV."""
from __future__ import annotations

import math
from functools import partial
from numbers import Real

import torch


def _valid_requests(slots, capacity):
    # Tensor-only so validations execute again on every CUDA Graph replay.
    valid = ~((slots < -1) | (slots >= capacity)).any(1)
    if slots.size(1) > 1:
        ordered = slots.sort(1).values
        duplicate = (ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])
        valid = valid & ~duplicate.any(1)
    return valid.contiguous()


def _reference(q, key_pages, value_pages, slots, local_k, local_v, visibility, scale, visual_logit_bias, *,
               visual_query=None, visual_visibility=None, visual_lse_bias=None, return_components=False):
    acc = torch.float64 if q.dtype == torch.float64 else torch.float32
    bsz, heads, nq, dim = q.shape
    pagelen, visual_heads = key_pages.shape[1:3]
    local_heads, nlocal = local_k.shape[1:3]
    result, visual_result = [], []
    q_visual = q if visual_query is None else visual_query
    head_bias = None if visual_lse_bias is None else visual_lse_bias.to(acc)[:, None, None]
    for b in range(bsz):
        ids = slots[b][slots[b] >= 0].long()
        if not len(ids) and not nlocal:
            result.append(torch.zeros_like(q[b]))
            if return_components:
                visual_result.append(torch.zeros_like(q[b]))
            continue
        visual_k, visual_v = (t[ids // pagelen, ids % pagelen].to(acc) for t in (key_pages, value_pages))
        vq = q_visual[b].to(acc).reshape(visual_heads, heads // visual_heads, nq, dim)
        lq = q[b].to(acc).reshape(local_heads, heads // local_heads, nq, dim)
        v_scores = torch.einsum("hgqd,khd->hgqk", vq, visual_k).reshape(heads, nq, len(ids)) * scale
        if visual_logit_bias:
            v_scores = v_scores + visual_logit_bias
        if head_bias is not None:
            v_scores = v_scores + head_bias
        if visual_visibility is not None:
            v_scores = v_scores.masked_fill(~visual_visibility[b], -torch.inf)
        l_scores = torch.einsum("hgqd,hkd->hgqk", lq, local_k[b].to(acc)).reshape(heads, nq, nlocal) * scale
        if visibility is not None:
            l_scores = l_scores.masked_fill(~visibility[b], -torch.inf)
        scores = torch.cat((v_scores, l_scores), -1)
        peak = scores.amax(-1, keepdim=True)
        weights = (scores - torch.where(peak == -torch.inf, 0., peak)).exp()
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1.)
        vp = weights[..., :len(ids)].reshape(visual_heads, heads // visual_heads, nq, len(ids))
        lp = weights[..., len(ids):].reshape(local_heads, heads // local_heads, nq, nlocal)
        visual = torch.einsum("hgqk,khd->hgqd", vp, visual_v).reshape(heads, nq, dim)
        local = torch.einsum("hgqk,hkd->hgqd", lp, local_v[b].to(acc)).reshape(heads, nq, dim)
        result.append((local if return_components else visual + local).to(q.dtype))
        if return_components:
            visual_result.append(visual.to(q.dtype))
    if return_components:
        return torch.stack(result), torch.stack(visual_result)
    return torch.stack(result)


def shared_visual_kv_attention(query, key_pages, value_pages, visual_slot_ids, local_key, local_value, *,
                               local_visibility=None, scale=None, out=None, active_widths=None, visual_logit_bias=0.,
                               visual_query=None, visual_lse_bias=None, return_components=False):
    """Inference primitive returning [B,Hq,Q,D].

    ``key_pages`` and ``value_pages`` are the target's live [pages,page_size,Hv,D]
    tensors or strided views of its native storage. Each [B,K] physical slot ID
    encodes page_id * page_size + offset. Distinct IDs within a request may be
    in any order, with -1 padding. The caller owns the page lifetime, residency
    and request-to-page mapping, and supplies only authorized visual slots.
    K and Q must already share the intended attention/positional coordinate system.

    Local draft K/V use [B,Hl,L,D]. Hq must be divisible by both Hv and Hl.
    ``local_visibility`` is optional Boolean [B,Q,L], with True for visible keys.
    With no mask every query sees every local slot (including its whole noise
    block). The two segments share one softmax. A fully masked query returns zero.
    ``visual_logit_bias`` adds a finite scalar to each visible visual logit
    after attention scaling, before the joint softmax.
    Optional ``visual_lse_bias`` is a floating-point [Hq] tensor that shifts
    the visual segment's log-normalizer once per query head.

    A separate ``visual_query`` is optional and scores only the visual segment.
    With ``return_components=True``, the return value is (local, visual), each
    weighted by the exact same joint softmax denominator. These components
    allow PAVB to map the visual aggregate before summing the two contributions.

    Eager evaluation rejects malformed slot IDs. CUDA Graph replay revalidates
    the fixed-shape metadata on the device and zeros a malformed request. Warm up
    before capture, retain all input storage, and update slot/mask buffers in place.
    Optional contiguous ``out`` uses caller-owned memory and must not alias inputs.
    ``active_widths`` supplies the shared [visual, local] lengths in a device
    tensor when those axes have fixed storage capacity. Ascend NPU uses the exact
    FP32 reference path; the Triton pager remains CUDA-only.
    """
    return _shared_visual_kv_attention(
        query, key_pages, value_pages, visual_slot_ids, local_key, local_value,
        local_visibility=local_visibility, scale=scale, out=out, active_widths=active_widths,
        visual_logit_bias=visual_logit_bias, visual_query=visual_query, visual_lse_bias=visual_lse_bias,
        return_components=return_components,
    )


def _shared_visual_kv_attention(query, key_pages, value_pages, visual_slot_ids, local_key, local_value, *,
                                local_visibility=None, scale=None, out=None, active_widths=None,
                                visual_logit_bias=0., visual_query=None, visual_lse_bias=None,
                                return_components=False, resolved_slots=False):
    q, pk, pv, slots, lk, lv = query, key_pages, value_pages, visual_slot_ids, local_key, local_value
    if q.ndim != 4 or pk.ndim != 4 or lk.ndim != 4 or pk.shape != pv.shape or lk.shape != lv.shape:
        raise ValueError("expected rank-four query and matching pairs of paged and local K/V")
    batch, heads, nq, dim = q.shape
    pages, page_size, hv, dvis = pk.shape
    local_batch, hl, nlocal, dloc = lk.shape
    if (min(heads, dim, page_size, hv, hl) < 1 or heads % hv or heads % hl or local_batch != batch
            or dvis != dim or dloc != dim):
        raise ValueError("incompatible batch, page size, head dimensions or GQA grouping")
    if slots.ndim != 2 or slots.size(0) != batch or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("visual_slot_ids must be an integer [B,K] tensor")
    if local_visibility is not None and (local_visibility.dtype != torch.bool
                                         or local_visibility.shape != (batch, nq, nlocal)):
        raise ValueError("local_visibility must be Boolean [B,Q,L]")
    inputs = (q, pk, pv, lk, lv, slots) + ((local_visibility,) if local_visibility is not None else ())
    if visual_query is not None:
        if visual_query.shape != q.shape or visual_query.dtype != q.dtype:
            raise ValueError("visual_query must match the query's shape and dtype")
        inputs += (visual_query,)
    if visual_lse_bias is not None:
        if visual_lse_bias.shape != (heads,) or not visual_lse_bias.is_floating_point():
            raise ValueError("visual_lse_bias must be floating point [Hq]")
        inputs += (visual_lse_bias,)
    if active_widths is not None:
        if (q.device.type not in ("cuda", "npu") or active_widths.shape != (2,)
                or active_widths.dtype != torch.int32 or not active_widths.is_contiguous()):
            raise ValueError("active_widths must be a contiguous CUDA/NPU int32 [2] tensor")
        inputs += (active_widths,)
    if any(t.device != q.device for t in inputs) or any(t.dtype != q.dtype for t in (pk, pv, lk, lv)):
        raise ValueError("query and KV must share dtype; all inputs must share device")
    if q.device.type not in ("cpu", "cuda", "npu") or not q.is_floating_point():
        raise ValueError("shared visual KV supports floating point on CPU, NVIDIA CUDA or Ascend NPU")
    if q.device.type in ("cuda", "npu") and (torch.version.hip is not None or dim > 256 or
                                            q.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError(f"{q.device.type.upper()} shared visual KV supports dense fp16/bf16/fp32 pages "
                         "and head dimension <= 256")
    if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
        raise ValueError("shared visual KV is an inference primitive; use torch.inference_mode() for trainable inputs")
    if scale is None:
        scale = dim ** -0.5
    if not isinstance(scale, Real) or not math.isfinite(scale):
        raise ValueError("scale must be a finite host scalar")
    if not isinstance(visual_logit_bias, Real) or not math.isfinite(visual_logit_bias):
        raise ValueError("visual_logit_bias must be a finite host scalar")
    if out is None:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    else:
        if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device or not out.is_contiguous() or out.requires_grad:
            raise ValueError("out must be contiguous, non-gradient storage with query's shape, dtype and device")
        if out.numel() and any(t.numel() and out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr() for t in inputs):
            raise ValueError("out must not alias the target pages, local KV, queries or metadata")
    valid = None
    if not resolved_slots:
        if active_widths is None:
            valid = _valid_requests(slots, pages * page_size)
        else:
            visual_width, local_width = active_widths.unbind()
            active_slots = slots.masked_fill(torch.arange(slots.size(1), device=q.device) >= visual_width, -1)
            valid = _valid_requests(active_slots, pages * page_size)
            valid &= (visual_width >= 0) & (visual_width <= slots.size(1)) & (local_width >= 0) & (local_width <= nlocal)
        capturing = False
        if q.is_cuda:
            with torch.cuda.device(q.device):
                capturing = torch.cuda.is_current_stream_capturing()
        elif q.device.type == "npu":
            check = getattr(torch.npu, "is_current_stream_capturing", None)
            capturing = bool(check()) if callable(check) else False
        if not capturing and not bool(valid.all()):
            raise ValueError("visual slot IDs must be unique, in range or -1 padding and active widths must fit capacity")
    visual_out = torch.empty_like(out) if return_components else None
    if not out.numel():
        return (out, visual_out) if return_components else out
    if q.is_cuda:
        from ._shared_visual_kv_triton import paged_forward

        paged_forward(q, pk, pv, slots, lk, lv, local_visibility, valid, float(scale), out, active_widths,
                      float(visual_logit_bias), visual_query=visual_query, visual_lse_bias=visual_lse_bias,
                      visual_out=visual_out)
    else:
        reference = _reference(q, pk, pv, slots, lk, lv, local_visibility, float(scale), float(visual_logit_bias),
                               visual_query=visual_query, visual_lse_bias=visual_lse_bias,
                               return_components=return_components)
        if return_components:
            local, visual = reference
            out.copy_(local)
            visual_out.copy_(visual)
        else:
            out.copy_(reference)
    return (out, visual_out) if return_components else out


# Only request binders and their graph staging buffers supply resolved slots.
_resolved_visual_kv_attention = partial(_shared_visual_kv_attention, resolved_slots=True)
