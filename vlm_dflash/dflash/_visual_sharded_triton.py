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


@triton.jit(do_not_specialize=("N",), do_not_specialize_on_alignment=("N",))
def _shard_forward(Q, K, V, Order, Ends, Out, LSE, scale,
                   QB, QH, QT, QD: tl.constexpr, KH, KT, KD: tl.constexpr, VH, VT, VD: tl.constexpr,
                   N, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   BD: tl.constexpr):
    kh, rows, out_rows, depth, valid, query, end = _query_tile(Q, Ends, QB, QH, QT, QD, N, H, HK, D, BM, BD)
    begin = tl.full((BM,), 0, tl.int32)
    stop = tl.max(end, 0)
    start = _next_start(begin, end, 0, stop)
    out, lse = _segment_forward(query, K + kh * KH, V + kh * VH, Order, begin, end,
                                start, stop, depth, scale, KT, KD, VT, VD, D, 0, BM, BN, BD)
    tl.store(Out + out_rows[:, None] * D + depth[None, :], out, valid)
    tl.store(LSE + out_rows, lse, rows < N)


@triton.jit(do_not_specialize=("N", "S"), do_not_specialize_on_alignment=("N", "S"))
def _shard_backward(Q, K, V, Order, Ends, Out, LSE, DO, DLSE, DQ, DK, DV, scale,
                    QB, QH, QT, QD: tl.constexpr, KH, KT, KD: tl.constexpr, VH, VT, VD: tl.constexpr,
                    N, S, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                    BD: tl.constexpr, NEED_Q: tl.constexpr, NEED_K: tl.constexpr, NEED_V: tl.constexpr):
    kh, rows, out_rows, depth, valid, q, end = _query_tile(Q, Ends, QB, QH, QT, QD, N, H, HK, D, BM, BD)
    row_addr = out_rows[:, None] * D + depth[None, :]
    dy = tl.load(DO + row_addr, valid, other=0.)
    lse = tl.load(LSE + out_rows, rows < N, other=0.)
    if NEED_Q or NEED_K:
        out = tl.load(Out + row_addr, valid, other=0.)
        # dLSE adds a score gradient of p * dLSE. The weighted output
        # contributes p * (dO dot V - dO dot O) to the same score gradient.
        adjust = tl.load(DLSE + out_rows, rows < N, other=0.) - tl.sum(dy * out, 1)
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
            dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
            ds = p * (dp + adjust[:, None]) * scale
        if NEED_Q:
            dq += tl.dot(ds, k, input_precision="ieee")
        # Queries from multiple ranks contribute to the same local K/V row.
        address = (kh * S + physical[:, None]) * D + depth[None, :]
        if NEED_K:
            dk = tl.dot(tl.trans(ds), q, input_precision="ieee")
            tl.atomic_add(DK + address, dk, keep, sem="relaxed")
        if NEED_V:
            dv = tl.dot(tl.trans(p), dy, input_precision="ieee")
            tl.atomic_add(DV + address, dv, keep, sem="relaxed")
    if NEED_Q:
        tl.store(DQ + row_addr, dq, valid)


def _geometry(q, k):
    world, heads, rows, dim = q.shape
    kv_heads = k.size(0)
    bm = 16
    grid = (triton.cdiv(rows * (heads // kv_heads), bm), world * kv_heads)
    meta = dict(N=rows, H=heads, HK=kv_heads, D=dim, BM=bm, BN=32,
                BD=max(16, triton.next_power_of_2(dim)), num_warps=4, num_stages=1)
    return grid, meta


class _VisualShardState(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, order, ends, scale):
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        lse = torch.empty(q.shape[:-1], dtype=torch.float32, device=q.device)
        grid, meta = _geometry(q, k)
        with torch.cuda.device(q.device):
            _shard_forward[grid](q, k, v, order, ends, out, lse, scale, *q.stride(), *k.stride(), *v.stride(), **meta)
        ctx.save_for_backward(q, k, v, order, ends, out, lse)
        ctx.scale = scale
        return out, lse

    @staticmethod
    def backward(ctx, dy, dlse):
        q, k, v, order, ends, out, lse = ctx.saved_tensors
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        dq = torch.empty_like(out) if need_q else None
        dk = torch.zeros_like(k, memory_format=torch.contiguous_format) if need_k else None
        dv = torch.zeros_like(v, memory_format=torch.contiguous_format) if need_v else None
        grid, meta = _geometry(q, k)
        with torch.cuda.device(q.device):
            _shard_backward[grid](q, k, v, order, ends, out, lse, dy.contiguous(), dlse.contiguous(), dq, dk, dv,
                                 ctx.scale, *q.stride(), *k.stride(), *v.stride(), S=k.size(1), NEED_Q=need_q,
                                 NEED_K=need_k, NEED_V=need_v, **meta)
        return dq, dk, dv, None, None, None


def cuda_visual_shard_state(query, key, value, cutoffs, positions, scale):
    # Search on GPU to support noncontiguous and unsorted physical positions.
    # The permutation is shared across every gathered query and GQA group.
    ordered, order = positions.sort()
    ends = torch.searchsorted(ordered, cutoffs.contiguous(), out_int32=True)
    return _VisualShardState.apply(query, key.float(), value.float(), order, ends, scale)
