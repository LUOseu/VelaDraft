"""Streaming visual-shard attention state with a differentiable log normalizer."""

import torch
import triton
import triton.language as tl

from ._tri_attention_triton import _next_start, _segment_forward


@triton.jit
def _query_tile(Q, Ends, QB, QH, QT, QD: tl.constexpr, N, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
                BM: tl.constexpr, BD: tl.constexpr):
    bkv = tl.program_id(1).to(tl.int64)
    batch, kv_head = bkv // HK, bkv % HK
    group: tl.constexpr = H // HK
    flat = tl.program_id(0) * BM + tl.arange(0, BM)
    rows, heads = flat // group, kv_head * group + flat % group
    depth = tl.arange(0, BD)
    valid = (rows[:, None] < N) & (depth[None, :] < D)
    query = tl.load(Q + batch * QB + heads[:, None] * QH + rows[:, None].to(tl.int64) * QT + depth[None, :] * QD,
                    valid, other=0.)
    end = tl.load(Ends + batch * N + rows, rows < N, other=0)
    out_rows = (batch * H + heads) * N + rows
    return kv_head, rows, out_rows, depth, valid, query, end


@triton.jit
def _prefix_forward(q, K, V, Order, end, stop, depth, scale,
                    KT, KD: tl.constexpr, VT, VD: tl.constexpr,
                    D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    mass = tl.full((BM,), 0., tl.float32)
    acc = tl.full((BM, BD), 0., tl.float32)
    for start in range(0, stop, BN):
        cols = start + tl.arange(0, BN)
        physical = tl.load(Order + cols, cols < stop, other=0)
        valid = (cols[:, None] < stop) & (depth[None, :] < D)
        k = tl.load(K + physical[:, None] * KT + depth[None, :] * KD, valid, other=0.)
        v = tl.load(V + physical[:, None] * VT + depth[None, :] * VD, valid, other=0.)
        scores = tl.dot(q, tl.trans(k)) * scale
        scores = tl.where(cols[None, :] < end[:, None], scores, -float("inf"))
        maximum_next = tl.maximum(maximum, tl.max(scores, 1))
        safe_max = tl.where(maximum_next == -float("inf"), 0., maximum_next)
        old = tl.exp(maximum - safe_max)
        p = tl.exp(scores - safe_max[:, None])
        acc = tl.dot(p.to(v.dtype), v, acc * old[:, None])
        mass = mass * old + tl.sum(p, 1)
        maximum = maximum_next
    divisor = tl.where(mass > 0., mass, 1.)
    return acc / divisor[:, None], maximum + tl.log(divisor)


@triton.jit(do_not_specialize=("N",), do_not_specialize_on_alignment=("N",))
def _shard_forward(Q, K, V, Order, Ends, Out, LSE, scale,
                   QB, QH, QT, QD: tl.constexpr, KH, KT, KD: tl.constexpr, VH, VT, VD: tl.constexpr,
                   N, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   BD: tl.constexpr, BF16: tl.constexpr):
    kh, rows, out_rows, depth, valid, query, end = _query_tile(Q, Ends, QB, QH, QT, QD, N, H, HK, D, BM, BD)
    stop = tl.max(end, 0)
    if BF16:
        out, lse = _prefix_forward(query.to(tl.bfloat16), K + kh * KH, V + kh * VH, Order, end, stop,
                                   depth, scale, KT, KD, VT, VD, D, BM, BN, BD)
    else:
        begin = tl.full((BM,), 0, tl.int32)
        start = _next_start(begin, end, 0, stop)
        out, lse = _segment_forward(query, K + kh * KH, V + kh * VH, Order, begin, end,
                                    start, stop, depth, scale, KT, KD, VT, VD, D, 0, BM, BN, BD)
    tl.store(Out + out_rows[:, None] * D + depth[None, :], out, valid)
    tl.store(LSE + out_rows, lse, rows < N)


@triton.jit(do_not_specialize=("N", "S"), do_not_specialize_on_alignment=("N", "S"))
def _shard_backward(Q, K, V, Order, Ends, Out, LSE, DO, DLSE, DQ, DK, DV, scale,
                    QB, QH, QT, QD: tl.constexpr, KH, KT, KD: tl.constexpr, VH, VT, VD: tl.constexpr,
                    N, S, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                    BD: tl.constexpr, BF16: tl.constexpr, NEED_Q: tl.constexpr, NEED_K: tl.constexpr,
                    NEED_V: tl.constexpr):
    kh, rows, out_rows, depth, valid, q, end = _query_tile(Q, Ends, QB, QH, QT, QD, N, H, HK, D, BM, BD)
    row_addr = out_rows[:, None] * D + depth[None, :]
    dy = tl.load(DO + row_addr, valid, other=0.)
    lse = tl.load(LSE + out_rows, rows < N, other=0.)
    if NEED_Q or NEED_K:
        out = tl.load(Out + row_addr, valid, other=0.)
        # dLSE adds a score gradient of p * dLSE. The weighted output
        # contributes p * (dO dot V - dO dot O) to the same score gradient.
        adjust = tl.load(DLSE + out_rows, rows < N, other=0.) - tl.sum(dy * out, 1)
    if BF16:
        q = q.to(tl.bfloat16)
    # Products use the input precision, while dO dot O and the softmax stay FP32.
    dy_dot = dy.to(q.dtype)
    dq = tl.full((BM, BD), 0., tl.float32)
    stop = tl.max(end, 0)
    for start in range(0, stop, BN):
        cols = start + tl.arange(0, BN)
        physical = tl.load(Order + cols, cols < stop, other=0)
        keep = (cols[:, None] < stop) & (depth[None, :] < D)
        k = tl.load(K + kh * KH + physical[:, None] * KT + depth[None, :] * KD, keep, other=0.)
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        p = tl.exp(tl.where(cols[None, :] < end[:, None], scores - lse[:, None], -float("inf")))
        if NEED_Q or NEED_K:
            v = tl.load(V + kh * VH + physical[:, None] * VT + depth[None, :] * VD, keep, other=0.)
            dp = tl.dot(dy_dot, tl.trans(v), input_precision="ieee")
            ds = p * (dp + adjust[:, None]) * scale
            ds_dot = ds.to(q.dtype)
        if NEED_Q:
            dq += tl.dot(ds_dot, k, input_precision="ieee")
        # Queries from multiple ranks contribute to the same local K/V row.
        address = (kh * S + physical[:, None]) * D + depth[None, :]
        if NEED_K:
            dk = tl.dot(tl.trans(ds_dot), q, input_precision="ieee")
            tl.atomic_add(DK + address, dk, keep, sem="relaxed")
        if NEED_V:
            dv = tl.dot(tl.trans(p.to(q.dtype)), dy_dot, input_precision="ieee")
            tl.atomic_add(DV + address, dv, keep, sem="relaxed")
    if NEED_Q:
        tl.store(DQ + row_addr, dq, valid)


def _geometry(q, k, bf16, *, backward=False):
    world, heads, rows, dim = q.shape
    kv_heads = k.size(0)
    # The wider BF16 forward tile amortizes the gather and online softmax.
    # Backward needs additional matrix fragments and FP32 gradient atomics.
    if bf16 and dim == 128 and torch.cuda.get_device_capability(q.device) == (8, 0):
        # A800 H32/HKV8 measurements favored this forward tile and a wider
        # query tile in backward, which reduces FP32 writes to K/V gradients.
        bm, bn, stages = (32, 32, 1) if backward else (64, 64, 3)
    else:
        bm, bn, stages = (32, 64, 2) if bf16 and not backward and dim <= 128 else (16, 32, 1)
    grid = (triton.cdiv(rows * (heads // kv_heads), bm), world * kv_heads)
    meta = dict(N=rows, H=heads, HK=kv_heads, D=dim, BM=bm, BN=bn, BF16=bf16,
                BD=max(16, triton.next_power_of_2(dim)), num_warps=4, num_stages=stages)
    return grid, meta


class _VisualShardState(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, order, ends, scale, bf16):
        out = torch.empty_like(q, dtype=torch.float32, memory_format=torch.contiguous_format)
        lse = torch.empty(q.shape[:-1], dtype=torch.float32, device=q.device)
        grid, meta = _geometry(q, k, bf16)
        with torch.cuda.device(q.device):
            _shard_forward[grid](q, k, v, order, ends, out, lse, scale, *q.stride(), *k.stride(), *v.stride(), **meta)
        ctx.save_for_backward(q, k, v, order, ends, out, lse)
        ctx.scale, ctx.bf16 = scale, bf16
        return out, lse

    @staticmethod
    def backward(ctx, dy, dlse):
        q, k, v, order, ends, out, lse = ctx.saved_tensors
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        dq = torch.empty_like(out) if need_q else None
        dk = torch.zeros_like(k, dtype=torch.float32, memory_format=torch.contiguous_format) if need_k else None
        dv = torch.zeros_like(v, dtype=torch.float32, memory_format=torch.contiguous_format) if need_v else None
        grid, meta = _geometry(q, k, ctx.bf16, backward=True)
        with torch.cuda.device(q.device):
            _shard_backward[grid](q, k, v, order, ends, out, lse, dy.contiguous(), dlse.contiguous(), dq, dk, dv,
                                 ctx.scale, *q.stride(), *k.stride(), *v.stride(), S=k.size(1), NEED_Q=need_q,
                                 NEED_K=need_k, NEED_V=need_v, **meta)
        return dq, dk, dv, None, None, None, None


def cuda_visual_shard_state(query, key, value, cutoffs, positions, scale):
    # Search on GPU to support noncontiguous and unsorted physical positions.
    # The permutation is shared across every gathered query and GQA group.
    ordered, order = positions.sort()
    ends = torch.searchsorted(ordered, cutoffs.contiguous(), out_int32=True)
    bf16 = key.dtype == value.dtype == torch.bfloat16 and torch.cuda.get_device_capability(key.device)[0] >= 8
    if not bf16:
        query, key, value = query.float(), key.float(), value.float()
    return _VisualShardState.apply(query, key, value, order, ends, scale, bf16)
