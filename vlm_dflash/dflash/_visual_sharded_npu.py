"""Ascend visual-shard attention with a fully fused Cube backward.

Forward and backward both run on the Ascend Cube unit through
``torch_npu.npu_fusion_attention`` and ``torch_npu.npu_fusion_attention_grad``.
The forward statistics reconstruct an exact FP32 log normalizer; the backward
feeds the same statistics back to the kernel and adds the log-normalizer terms
analytically:

    dQ_lse = scale * grad_lse * (P @ K)      # fused forward with V = K
    dK_lse = P^T @ (scale * grad_lse * Q)    # fused grad with V = 0

No dense ``[Hq, Nq, Nkv]`` score tensor is ever materialized on either pass.
Fully masked query rows are sanitized to zero output, an ``-inf`` normalizer
and zero gradients. The canvas: ``P`` is never named because it never exists.

The eager chunked matmul backward survives only for builds without
``npu_fusion_attention_grad`` (and CPU fakes). Every backward records whether
it used the fused kernel or the eager substitute, so a silent fallback is
visible instead of being hidden by matching numbers.
"""

from __future__ import annotations

import inspect

import torch

from .visual_sharded_attention import _combine


_FUSION_OVERRIDE = None
_GRAD_OVERRIDE = None
_NATIVE_GQA = None
_HALF_DTYPES = (torch.float16, torch.bfloat16)

_COUNTERS = {
    "forward_calls": 0,
    "grad_fused_calls": 0,
    "grad_fallback_calls": 0,
    "tri_fallback_calls": 0,
}


def reset_attention_counters():
    for name in _COUNTERS:
        _COUNTERS[name] = 0


def attention_counters():
    return dict(_COUNTERS)


def _fusion_module():
    if _FUSION_OVERRIDE is not None:
        return _FUSION_OVERRIDE
    try:
        import torch_npu
    except Exception as error:  # ImportError, OSError (CANN libraries), ...
        raise RuntimeError(f"torch_npu is unavailable ({type(error).__name__}: {error}).") from error
    fusion = getattr(torch_npu, "npu_fusion_attention", None)
    if not callable(fusion):
        raise RuntimeError("This torch_npu build does not expose torch_npu.npu_fusion_attention.")
    return fusion


def _grad_function():
    """The fused backward, or ``None`` when the build does not expose it."""
    if _GRAD_OVERRIDE is not None:
        return _GRAD_OVERRIDE
    try:
        import torch_npu
    except Exception:  # no torch_npu (CPU tests) or missing CANN libraries
        return None
    function = getattr(torch_npu, "npu_fusion_attention_grad", None)
    return function if callable(function) else None


def _on_kernel_device(tensor):
    """The real fused backward only accepts device tensors; overrides stand in for it."""
    return tensor.device.type == "npu" or _GRAD_OVERRIDE is not None


def _accepts_keyword(function, name: str) -> bool:
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return True
    if name in parameters:
        return True
    return any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())


def _call_fusion(fusion, query, key, value, inverted_mask, scale):
    kwargs = dict(scale=float(scale), keep_prob=1.0, sparse_mode=0)
    if inverted_mask is not None:
        kwargs["atten_mask"] = inverted_mask
    result = fusion(query, key, value, query.size(1), "BNSD", **kwargs)
    if not isinstance(result, (tuple, list)) or len(result) < 2:
        # CANN 9.0.0 returns the statistics by default and rejects this keyword;
        # older or restricted builds may withhold them unless it is requested.
        if _accepts_keyword(fusion, "return_softmax_lse"):
            result = fusion(query, key, value, query.size(1), "BNSD",
                            return_softmax_lse=True, **kwargs)
    return result


def _call_fusion_tnd(fusion, query, key, value, q_lengths, kv_lengths, scale):
    kwargs = dict(scale=float(scale), keep_prob=1.0, sparse_mode=0,
                  actual_seq_qlen=[int(v) for v in q_lengths],
                  actual_seq_kvlen=[int(v) for v in kv_lengths])
    result = fusion(query, key, value, query.size(1), "TND", **kwargs)
    if not isinstance(result, (tuple, list)) or len(result) < 2:
        if _accepts_keyword(fusion, "return_softmax_lse"):
            result = fusion(query, key, value, query.size(1), "TND",
                            return_softmax_lse=True, **kwargs)
    return result


def _call_grad(grad_function, query, key, value, dy, stats_max, stats_sum, attention_in,
               inverted_mask, scale):
    kwargs = dict(scale_value=float(scale), keep_prob=1.0, sparse_mode=0,
                  softmax_max=stats_max, softmax_sum=stats_sum,
                  attention_in=attention_in)
    if inverted_mask is not None:
        kwargs["atten_mask"] = inverted_mask
    result = grad_function(query, key, value, dy, query.size(1), "BNSD", **kwargs)
    if not isinstance(result, (tuple, list)) or len(result) < 3:
        raise RuntimeError("npu_fusion_attention_grad did not return dQ/dK/dV for BNSD.")
    return result


def _call_grad_tnd(grad_function, query, key, value, dy, stats_max, stats_sum, attention_in,
                   q_lengths, kv_lengths, scale):
    result = grad_function(
        query, key, value, dy, query.size(1), "TND",
        scale_value=float(scale), keep_prob=1.0, sparse_mode=0,
        softmax_max=stats_max, softmax_sum=stats_sum, attention_in=attention_in,
        actual_seq_qlen=[int(v) for v in q_lengths],
        actual_seq_kvlen=[int(v) for v in kv_lengths],
    )
    if not isinstance(result, (tuple, list)) or len(result) < 3:
        raise RuntimeError("npu_fusion_attention_grad did not return dQ/dK/dV for TND.")
    return result


def _expand_heads(tensor, repeats):
    if repeats == 1:
        return tensor
    return tensor.repeat_interleave(repeats, dim=1)


def _canonical_stat(tensor, batch, heads, rows):
    """Map the kernel's softmax statistic layout onto ``[B, H, Nq]`` FP32.

    CANN returns ``[B, H, Nq, 1]``, or ``[B, H, Nq, 8]`` on the
    vector-register aligned path where the statistic is replicated eight times;
    transposed ``[B, Nq, H, W]`` layouts are also accepted.
    """
    tensor = tensor.to(torch.float32)
    if tensor.dim() == 4 and tensor.size(-1) in (1, 8):
        tensor = tensor[..., 0]
    if tensor.shape == (batch, heads, rows):
        return tensor
    if tensor.numel() == batch * heads * rows:
        for candidate in ((batch, rows, heads), (heads, batch, rows)):
            if tensor.shape == candidate:
                source = (0, 2, 1) if candidate == (batch, rows, heads) else (1, 0, 2)
                return tensor.permute(*source)
        if tensor.numel() == 1 and batch * heads * rows == 1:
            return tensor.reshape(batch, heads, rows)
    if tensor.dim() == 3 and tensor.shape[1:] == (heads, rows) and tensor.size(0) == 1:
        return tensor.expand(batch, heads, rows)
    raise RuntimeError(
        f"npu_fusion_attention returned softmax statistics shaped {tuple(tensor.shape)}; "
        f"expected a broadcastable ({batch}, {heads}, {rows}) layout."
    )


def _canonical_stat_tnd(tensor, heads, lengths):
    """Recover ``[T, H]`` FP32 statistics from the TND per-sequence buffer.

    CANN reports TND statistics with a logical ``[T, H, width]`` shape but
    stores one head-major ``[H, n]`` block per sequence: sequence ``s`` of
    length ``n`` occupies the next ``H * n`` groups. ``lengths`` are the
    per-sequence query lengths in TND order.
    """
    flat = tensor.to(torch.float32).contiguous().reshape(-1)
    width = tensor.size(-1) if tensor.dim() == 3 else 1
    if width > 1:
        flat = flat.reshape(-1, width)[:, 0]
    total = sum(lengths)
    if flat.numel() != total * heads:
        raise RuntimeError(
            f"npu_fusion_attention returned TND softmax statistics with {flat.numel()} groups; "
            f"expected {total * heads}."
        )
    pieces, base = [], 0
    for length in lengths:
        block = flat[base:base + heads * length].reshape(heads, length).transpose(0, 1)
        pieces.append(block)
        base += heads * length
    return torch.cat(pieces, 0)


def _sanitize_visible(visible):
    if visible is not None and visible.dim() == 4:
        if visible.size(1) != 1:
            raise RuntimeError("atten_mask visibility must broadcast over heads.")
        visible = visible[:, 0]
    return visible


def _fused_state(query, key, value, visible, scale, fusion):
    """Run fused attention once and return the state plus what backward needs.

    ``key``/``value`` are either one shared shard ``[Hkv, Nv, D]`` or a
    per-query-batch ``[B, Hkv, Nv, D]`` tensor. Operands reach the kernel in
    their native dtype; only the returned output and statistics are widened.
    """
    batch, heads, rows, _ = query.shape
    batched_kv = key.dim() == 4
    if batched_kv and key.size(0) != batch:
        raise RuntimeError("Batched K/V must share the query batch dimension.")
    kv_heads = key.size(1) if batched_kv else key.size(0)
    if heads % kv_heads:
        raise RuntimeError("Query heads must be divisible by KV heads for npu_fusion_attention.")
    group = heads // kv_heads
    inverted = None if visible is None else (~visible)[:, None]
    if batched_kv:
        key_batch, value_batch = key, value
    else:
        key_batch = key.unsqueeze(0).expand(batch, -1, -1, -1)
        value_batch = value.unsqueeze(0).expand(batch, -1, -1, -1)
    global _NATIVE_GQA
    result = None
    expanded = False
    if group > 1 and _NATIVE_GQA is None:
        try:
            result = _call_fusion(fusion, query, key_batch, value_batch, inverted, scale)
            _NATIVE_GQA = True
        except RuntimeError:
            _NATIVE_GQA = False
    if result is None:
        if group > 1 and _NATIVE_GQA is False:
            key_batch, value_batch = _expand_heads(key_batch, group), _expand_heads(value_batch, group)
            expanded = True
        result = _call_fusion(fusion, query, key_batch, value_batch, inverted, scale)
    _COUNTERS["forward_calls"] += 1
    if not isinstance(result, (tuple, list)):
        raise RuntimeError("npu_fusion_attention did not return softmax statistics; cannot build an exact LSE.")
    if len(result) < 3:
        if len(result) == 2:
            output = result[0].to(torch.float32).reshape(batch, heads, rows, -1)
            lse = _canonical_stat(result[1], batch, heads, rows)
            return output, lse, result[0].reshape(batch, heads, rows, -1), None, key_batch, value_batch, expanded
        raise RuntimeError("npu_fusion_attention returned no softmax statistics.")
    output = result[0].reshape(batch, heads, rows, -1)
    maximum = _canonical_stat(result[1], batch, heads, rows)
    total = _canonical_stat(result[2], batch, heads, rows)
    safe_total = total.clamp_min(0)
    with torch.no_grad():
        lse = maximum + torch.where(safe_total > 0, safe_total.log(), torch.full_like(safe_total, -torch.inf))
    live = torch.isfinite(lse)
    if visible is not None:
        # Some Ascend builds clamp masked scores to a large finite negative
        # instead of -inf, so a query row that sees no keys still gets equal
        # weights over every key: finite normalizer, finite mean-V output.
        # Derive the dead rows from our own mask and match the exact oracle.
        row_live = visible.any(-1).reshape(batch, -1)[:, None, :]
        live = live & row_live
        lse = torch.where(row_live, lse, torch.full_like(lse, -torch.inf))
    kernel_output = torch.where(live[..., None], output, torch.zeros_like(output))
    return (kernel_output.to(torch.float32), lse, kernel_output,
            (result[1], result[2]), key_batch, value_batch, expanded)


def _eager_bnsd_backward(query, key, value, visible, kernel_output, lse, grad_output, grad_lse,
                         scale, need_q, need_k, need_v):
    """FP32 chunked matmul substitute for builds without the fused backward."""
    batch, heads, rows, dim = query.shape
    batched_kv = key.dim() == 4
    kv_heads = key.size(1) if batched_kv else key.size(0)
    keys = key.size(2) if batched_kv else key.size(1)
    group = heads // kv_heads
    q = query.detach().to(torch.float32)
    k = key.detach().to(torch.float32)
    v = value.detach().to(torch.float32)
    output = kernel_output.detach().to(torch.float32)
    go = torch.zeros_like(output) if grad_output is None else grad_output.detach().to(torch.float32)
    if batched_kv:
        k_b = k.reshape(batch * kv_heads, keys, dim)
        v_b = v.reshape(batch * kv_heads, keys, dim)
    else:
        k_b = k.unsqueeze(0).expand(batch, kv_heads, keys, dim).reshape(batch * kv_heads, keys, dim)
        v_b = v.unsqueeze(0).expand(batch, kv_heads, keys, dim).reshape(batch * kv_heads, keys, dim)
    q_b = q.reshape(batch * kv_heads, group * rows, dim)
    g_b = go.reshape(batch * kv_heads, group * rows, dim)
    live = torch.isfinite(lse)

    def single(tensor):
        return tensor.reshape(batch * kv_heads, group * rows, 1)

    safe_lse = single(torch.where(live, lse, torch.zeros_like(lse)))
    delta = single((go * output).sum(-1))
    extra = single(torch.zeros_like(lse) if grad_lse is None else grad_lse.to(torch.float32))
    live_b = single(live)
    mask = None if visible is None else visible.reshape(batch, 1, 1, rows, keys)
    if mask is not None and bool(mask.all()):
        mask = None
    grad_q = torch.zeros_like(q_b) if need_q else None
    if need_k:
        grad_k = torch.zeros_like(k) if batched_kv else torch.zeros(
            kv_heads, keys, dim, dtype=torch.float32, device=k.device)
    else:
        grad_k = None
    if need_v:
        grad_v = torch.zeros_like(v) if batched_kv else torch.zeros(
            kv_heads, keys, dim, dtype=torch.float32, device=v.device)
    else:
        grad_v = None
    chunk = 2048
    for start in range(0, keys, chunk):
        stop = min(keys, start + chunk)
        key_chunk, value_chunk = k_b[:, start:stop], v_b[:, start:stop]
        keep = None
        if mask is not None:
            keep = mask[..., start:stop].expand(batch, kv_heads, group, rows, stop - start)
            keep = keep.reshape(batch * kv_heads, group * rows, stop - start)
        scores = torch.matmul(q_b, key_chunk.transpose(1, 2)) * scale
        if keep is not None:
            scores = scores.masked_fill(~keep, -torch.inf)
        weights = torch.exp(scores - safe_lse)
        weights = torch.where(live_b, weights, torch.zeros_like(weights))
        if keep is not None:
            weights = torch.where(keep, weights, torch.zeros_like(weights))
        delta_p = torch.matmul(g_b, value_chunk.transpose(1, 2))
        grad_scores = weights * (delta_p - delta + extra) * scale
        if need_q:
            grad_q += torch.matmul(grad_scores, key_chunk)
        if need_k:
            partial = torch.matmul(grad_scores.transpose(1, 2), q_b)
            partial = partial.reshape(batch, kv_heads, stop - start, dim)
            if batched_kv:
                grad_k[:, :, start:stop] += partial
            else:
                grad_k[:, start:stop] += partial.sum(0)
        if need_v:
            partial = torch.matmul(weights.transpose(1, 2), g_b)
            partial = partial.reshape(batch, kv_heads, stop - start, dim)
            if batched_kv:
                grad_v[:, :, start:stop] += partial
            else:
                grad_v[:, start:stop] += partial.sum(0)
    grad_query = grad_q.reshape(batch, heads, rows, dim).to(query.dtype) if need_q else None
    if need_k:
        grad_k = grad_k.reshape_as(key).to(key.dtype)
    if need_v:
        grad_v = grad_v.reshape_as(value).to(value.dtype)
    return grad_query, grad_k, grad_v


class _NPUAttentionState(torch.autograd.Function):
    """Fused forward and fused backward, both on the Ascend Cube unit."""

    @staticmethod
    def forward(ctx, query, key, value, visible, scale):
        visible = _sanitize_visible(visible)
        fusion = _fusion_module()
        output, lse, kernel_output, stats, key_used, value_used, expanded = _fused_state(
            query, key, value, visible, scale, fusion)
        ctx.save_for_backward(query, key, value, kernel_output, lse, visible)
        ctx.raw_stats = stats
        ctx.key_used = key_used
        ctx.value_used = value_used
        ctx.expanded = expanded
        ctx.scale = float(scale)
        return output, lse

    @staticmethod
    def backward(ctx, grad_output, grad_lse):
        query, key, value, kernel_output, lse, visible = ctx.saved_tensors
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        if not (need_q or need_k or need_v):
            return None, None, None, None, None
        scale = ctx.scale
        batch, heads, rows, dim = query.shape
        batched_kv = key.dim() == 4
        kv_heads = key.size(1) if batched_kv else key.size(0)
        keys = key.size(2) if batched_kv else key.size(1)
        group = heads // kv_heads
        live = torch.isfinite(lse)
        if visible is not None:
            live = live & visible.any(-1).reshape(batch, -1)[:, None, :]
        if grad_output is None:
            go = torch.zeros_like(kernel_output)
        else:
            go = grad_output.to(query.dtype)
        if visible is not None:
            go = torch.where(live[..., None], go, torch.zeros_like(go))
        gl = grad_lse
        if gl is not None:
            gl = gl.to(torch.float32)
            if gl.dim() == 4 and gl.size(-1) == 1:
                gl = gl[..., 0]
            if visible is not None:
                gl = torch.where(live, gl, torch.zeros_like(gl))
        grad_function = _grad_function()
        if grad_function is None or ctx.raw_stats is None or not _on_kernel_device(query):
            _COUNTERS["grad_fallback_calls"] += 1
            grad_query, grad_k, grad_v = _eager_bnsd_backward(
                query, key, value, visible, kernel_output, lse, grad_output, grad_lse,
                scale, need_q, need_k, need_v)
            return grad_query, grad_k, grad_v, None, None
        _COUNTERS["grad_fused_calls"] += 1
        stats_max, stats_sum = ctx.raw_stats
        inverted = None if visible is None else (~visible)[:, None]
        kernel_query = query if query.dtype == kernel_output.dtype else query.to(kernel_output.dtype)
        result = _call_grad(grad_function, kernel_query, ctx.key_used, ctx.value_used, go.contiguous(),
                            stats_max, stats_sum, kernel_output, inverted, scale)

        def fold(tensor):
            if tensor.size(1) == heads and group > 1:
                tensor = tensor.reshape(batch, kv_heads, group, keys, dim).sum(2)
            if not batched_kv:
                tensor = tensor.sum(0)
            return tensor

        grad_query = result[0].to(torch.float32)
        grad_k = fold(result[1]).to(torch.float32) if need_k else None
        grad_v = fold(result[2]).to(torch.float32) if need_v else None
        fusion = _fusion_module()
        if need_q and gl is not None:
            # P @ K, obtained from the fused forward with the key as value.
            value_as_key = _call_fusion(fusion, kernel_query, ctx.key_used, ctx.key_used, inverted, scale)
            _COUNTERS["forward_calls"] += 1
            grad_query = grad_query + scale * gl[..., None] * value_as_key[0].to(torch.float32)
        if need_k and gl is not None:
            zeros_value = torch.zeros_like(ctx.value_used)
            zeros_output = torch.zeros_like(kernel_output)
            fake_dy = (scale * gl[..., None]).to(kernel_query.dtype) * kernel_query
            fake = _call_grad(grad_function, kernel_query, ctx.key_used, zeros_value, fake_dy,
                              stats_max, stats_sum, zeros_output, inverted, scale)
            grad_k = grad_k + fold(fake[2]).to(torch.float32)
        if visible is not None:
            grad_query = torch.where(live[..., None], grad_query, torch.zeros_like(grad_query))
        grad_query = grad_query.to(query.dtype) if need_q else None
        if grad_k is not None:
            grad_k = grad_k.reshape_as(key).to(key.dtype)
        if grad_v is not None:
            grad_v = grad_v.reshape_as(value).to(value.dtype)
        return grad_query, grad_k, grad_v, None, None


class _NPUFusedTNDState(torch.autograd.Function):
    """Packed variable-length attention across many equal/graded regions.

    ``query`` is ``[Tq, Hq, D]`` and ``key``/``value`` are ``[Tkv, Hkv, D]`` in
    time-major TND order, with cumulative (inclusive) ``actual_seq_*`` lengths.
    One launch covers every packed region; forward and backward share the fused
    statistics of the real BNSD path.
    """

    @staticmethod
    def forward(ctx, query, key, value, q_lengths, kv_lengths, scale):
        fusion = _fusion_module()
        heads = query.size(1)
        rows, dim = query.size(0), query.size(-1)
        expanded = False
        try:
            result = _call_fusion_tnd(fusion, query, key, value, q_lengths, kv_lengths, scale)
        except RuntimeError:
            kv_heads = key.size(1)
            if kv_heads == heads:
                raise
            group = heads // kv_heads
            key = _expand_heads(key, group)
            value = _expand_heads(value, group)
            expanded = True
            result = _call_fusion_tnd(fusion, query, key, value, q_lengths, kv_lengths, scale)
        _COUNTERS["forward_calls"] += 1
        if not isinstance(result, (tuple, list)) or len(result) < 3:
            raise RuntimeError("npu_fusion_attention did not return TND softmax statistics.")
        output = result[0].reshape(rows, heads, dim)
        lengths = [stop - start for start, stop in zip([0, *q_lengths[:-1]], q_lengths)]
        maximum = _canonical_stat_tnd(result[1], heads, lengths)
        total = _canonical_stat_tnd(result[2], heads, lengths).clamp_min(0)
        with torch.no_grad():
            lse = maximum + torch.where(total > 0, total.log(), torch.full_like(total, -torch.inf))
        ctx.save_for_backward(query, key, value, output, lse)
        ctx.raw_stats = (result[1], result[2])
        ctx.lengths = (list(q_lengths), list(kv_lengths))
        ctx.expanded = expanded
        ctx.scale = float(scale)
        return output.to(torch.float32), lse

    @staticmethod
    def backward(ctx, grad_output, grad_lse):
        query, key, value, output, lse = ctx.saved_tensors
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        if not (need_q or need_k or need_v):
            return None, None, None, None, None, None
        scale = ctx.scale
        q_lengths, kv_lengths = ctx.lengths
        heads, kv_heads, dim = query.size(1), key.size(1), query.size(-1)
        keys_total = key.size(0)
        if grad_output is None:
            go = torch.zeros_like(output)
        else:
            go = grad_output.to(query.dtype)
        gl = None if grad_lse is None else grad_lse.to(torch.float32)
        grad_function = _grad_function()
        if grad_function is None or ctx.raw_stats is None or not _on_kernel_device(query):
            _COUNTERS["grad_fallback_calls"] += 1
            grad_query, grad_k, grad_v = _eager_tnd_backward(
                query, key, value, output, grad_output, grad_lse, q_lengths, kv_lengths,
                scale, need_q, need_k, need_v)
            return grad_query, grad_k, grad_v, None, None, None
        _COUNTERS["grad_fused_calls"] += 1
        stats_max, stats_sum = ctx.raw_stats
        result = _call_grad_tnd(grad_function, query, key, value, go.contiguous(), stats_max,
                                stats_sum, output, q_lengths, kv_lengths, scale)

        def fold(tensor):
            if tensor.size(1) == heads and heads != kv_heads:
                group = heads // kv_heads
                tensor = tensor.reshape(tensor.size(0), kv_heads, group, keys_total, dim).sum(2)
            return tensor

        grad_query = result[0].to(torch.float32)
        grad_k = fold(result[1]).to(torch.float32) if need_k else None
        grad_v = fold(result[2]).to(torch.float32) if need_v else None
        fusion = _fusion_module()
        if need_q and gl is not None:
            value_as_key = _call_fusion_tnd(fusion, query, key, key, q_lengths, kv_lengths, scale)
            _COUNTERS["forward_calls"] += 1
            grad_query = grad_query + scale * gl[..., None] * value_as_key[0].to(torch.float32)
        if need_k and gl is not None:
            zeros_value = torch.zeros_like(value)
            zeros_output = torch.zeros_like(output)
            fake_dy = (scale * gl[..., None]).to(query.dtype) * query
            fake = _call_grad_tnd(grad_function, query, key, zeros_value, fake_dy, stats_max,
                                  stats_sum, zeros_output, q_lengths, kv_lengths, scale)
            grad_k = grad_k + fold(fake[2]).to(torch.float32)
        grad_query = grad_query.to(query.dtype) if need_q else None
        if grad_k is not None:
            grad_k = grad_k.reshape_as(key).to(key.dtype)
        if grad_v is not None:
            grad_v = grad_v.reshape_as(value).to(value.dtype)
        return grad_query, grad_k, grad_v, None, None, None


def _eager_tnd_backward(query, key, value, output, grad_output, grad_lse, q_lengths, kv_lengths,
                        scale, need_q, need_k, need_v):
    """Per-sequence FP32 substitute for builds without the fused TND backward."""
    heads, kv_heads, dim = query.size(1), key.size(1), query.size(-1)
    group = heads // kv_heads
    go = torch.zeros_like(output) if grad_output is None else grad_output.to(query.dtype)
    grad_query = torch.zeros_like(query, dtype=torch.float32) if need_q else None
    grad_k = torch.zeros_like(key, dtype=torch.float32) if need_k else None
    grad_v = torch.zeros_like(value, dtype=torch.float32) if need_v else None
    q_start = kv_start = 0
    for q_stop, kv_stop in zip(q_lengths, kv_lengths):
        q_len, kv_len = q_stop - q_start, kv_stop - kv_start
        if q_len and kv_len:
            q_slice = query[q_start:q_stop].transpose(0, 1).unsqueeze(0).to(torch.float32)
            k_slice = key[kv_start:kv_stop].transpose(0, 1).unsqueeze(0).to(torch.float32)
            v_slice = value[kv_start:kv_stop].transpose(0, 1).unsqueeze(0).to(torch.float32)
            o_slice = output[q_start:q_stop].transpose(0, 1).unsqueeze(0).to(torch.float32)
            g_slice = go[q_start:q_stop].transpose(0, 1).unsqueeze(0).to(torch.float32)
            k_full = k_slice.repeat_interleave(group, dim=1) if group > 1 else k_slice
            lse = torch.logsumexp(torch.matmul(q_slice, k_full.transpose(2, 3)) * scale, -1)
            gl_slice = None
            if grad_lse is not None:
                gl_slice = grad_lse[q_start:q_stop].transpose(0, 1).unsqueeze(0).to(torch.float32)
            dq, dk, dv = _eager_bnsd_backward(
                q_slice, k_slice, v_slice, None, o_slice, lse, g_slice, gl_slice, scale,
                need_q, need_k, need_v)
            if need_q:
                grad_query[q_start:q_stop] = dq[0].transpose(0, 1)
            if need_k:
                grad_k[kv_start:kv_stop] = dk[0].transpose(0, 1)
            if need_v:
                grad_v[kv_start:kv_stop] = dv[0].transpose(0, 1)
        q_start, kv_start = q_stop, kv_stop
    return (
        grad_query.to(query.dtype) if need_q else None,
        grad_k.to(key.dtype) if need_k else None,
        grad_v.to(value.dtype) if need_v else None,
    )


def npu_visual_shard_state(query, key, value, cutoffs, positions, scale, *, chunk_rows=4096, fusion=None):
    """Exact visual-prefix state ``(output, lse)`` across gathered queries.

    ``query`` is ``[queries, Hq, Nq, D]`` (the context world is the batch
    axis), while ``key``/``value`` are one rank's ``[Hkv, Nv, D]`` visual shard.
    Positions are not assumed sorted. Chunks bound the fused mask and the
    backward statistics; the per-chunk states merge with the exact online
    log-sum-exp used by the chunked PyTorch path.

    The fused path is validated on half precision, so ``query``/``key``/``value``
    must share ``bfloat16`` or ``float16`` (the output is returned in that
    dtype); float32 or float64 inputs raise and the caller uses the exact
    chunked oracle instead.
    """
    global _FUSION_OVERRIDE
    if fusion is not None:
        previous, _FUSION_OVERRIDE = _FUSION_OVERRIDE, fusion
    try:
        if query.dtype == torch.float64 or key.dtype == torch.float64 or value.dtype == torch.float64:
            raise RuntimeError("npu_fusion_attention does not support float64; use the chunked oracle.")
        if not (query.dtype == key.dtype == value.dtype):
            raise RuntimeError("npu_fusion_attention requires Q/K/V to share one dtype; use the chunked oracle.")
        if query.dtype == torch.float32 and _FUSION_OVERRIDE is None:
            raise RuntimeError("The fused state path is validated on bfloat16/float16; "
                               "use the chunked oracle for float32 inputs.")
        if query.device.type not in ("npu", "cpu") and _FUSION_OVERRIDE is None:
            raise RuntimeError(f"npu visual shard state requires an NPU device, got {query.device}.")
        visual_out = visual_lse = None
        step = max(1, int(chunk_rows))
        for start in range(0, key.size(1), step):
            stop = min(key.size(1), start + step)
            visible = positions[start:stop][None, None, :] < cutoffs[:, :, None]
            out, lse = _NPUAttentionState.apply(query, key[:, start:stop],
                                                value[:, start:stop], visible, float(scale))
            if visual_out is None:
                visual_out, visual_lse = out, lse
            else:
                visual_out, visual_lse = _combine(visual_out, visual_lse, out, lse)
        if visual_out is None:
            raise RuntimeError("The visual shard is empty; use the chunked oracle.")
        return visual_out.to(query.dtype), visual_lse
    finally:
        if fusion is not None:
            _FUSION_OVERRIDE = previous


__all__ = ["attention_counters", "npu_visual_shard_state", "reset_attention_counters"]
