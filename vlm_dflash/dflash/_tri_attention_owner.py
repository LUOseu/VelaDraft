"""Experimental exact backward. Each original K/V row has a single writer."""

import torch
import triton
import triton.language as tl


# Specialize the head/tile geometry. Physical prefix and anchor lengths are
# runtime values, including lengths equal to one or divisible by sixteen.
@triton.jit(do_not_specialize=("N", "S"), do_not_specialize_on_alignment=("N", "S"))
def _query_and_noise(Q, K, V, O, LSE, DO, DQ, DK, DV, Delta, Prefix, Docs, AnchorDocs, scale,
                     QB, QH, QT, QD: tl.constexpr, KB, KH, KT, KD: tl.constexpr, VB, VH, VT, VD: tl.constexpr,
                     OB, OH, OT, OD: tl.constexpr,
                     N, L: tl.constexpr, S, H: tl.constexpr, HK: tl.constexpr,
                     D: tl.constexpr, CAUSAL: tl.constexpr, HAS_DOC: tl.constexpr, BM: tl.constexpr,
                     BN: tl.constexpr, BD: tl.constexpr, BL: tl.constexpr):
    a = tl.program_id(0)
    bkv = tl.program_id(1).to(tl.int64)
    b, kh = bkv // HK, bkv % HK
    group: tl.constexpr = H // HK
    depth = tl.arange(0, BD)
    base = (b * N + a) * 2
    lo = tl.load(Prefix + base)
    hi = tl.load(Prefix + base + 1)
    if HAS_DOC:
        doc = tl.load(AnchorDocs + b * N + a)
    # Load only the anchor's own noise keys, outside the GQA query loop.
    offsets = tl.arange(0, BL)
    noise = S + a * L + offsets
    nv = (offsets[:, None] < L) & (depth[None, :] < D)
    K += b * KB + kh * KH
    V += b * VB + kh * VH
    kn = tl.load(K + noise[:, None].to(tl.int64) * KT + depth[None, :] * KD, nv, other=0.)
    vn = tl.load(V + noise[:, None].to(tl.int64) * VT + depth[None, :] * VD, nv, other=0.)
    dkn = tl.full((BL, BD), 0., tl.float32)
    dvn = tl.full((BL, BD), 0., tl.float32)
    for r0 in range(0, L * group, BM):
        r = r0 + tl.arange(0, BM)
        token = a * L + r // group
        h = kh * group + r % group
        valid = (r[:, None] < L * group) & (depth[None, :] < D)
        q = tl.load(Q + b * QB + h[:, None] * QH + token[:, None].to(tl.int64) * QT + depth[None, :] * QD,
                    valid, other=0.)
        dy = tl.load(DO + b * OB + h[:, None] * OH + token[:, None].to(tl.int64) * OT + depth[None, :] * OD,
                     valid, other=0.)
        qr = (b * H + h) * (N * L) + token
        out = tl.load(O + qr[:, None] * D + depth[None, :], valid, other=0.)
        lse = tl.load(LSE + qr, r < L * group, other=0.)
        delta = tl.sum(out.to(tl.float32) * dy.to(tl.float32), 1)
        tl.store(Delta + qr, delta, r < L * group)
        dq = tl.full((BM, BD), 0., tl.float32)
        # Visual and text gradients share the already merged global LSE. Their
        # union is the strict same-document prefix in original physical order.
        for start in range(lo, hi, BN):
            col = start + tl.arange(0, BN)
            key_ok = col < hi
            if HAS_DOC:
                key_ok = key_ok & (tl.load(Docs + b * S + col, col < hi, other=0) == doc)
            kv = key_ok[:, None] & (depth[None, :] < D)
            k = tl.load(K + col[:, None].to(tl.int64) * KT + depth[None, :] * KD, kv, other=0.)
            v = tl.load(V + col[:, None].to(tl.int64) * VT + depth[None, :] * VD, kv, other=0.)
            logits = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
            p = tl.exp(tl.where(key_ok[None, :], logits - lse[:, None], -float("inf")))
            dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
            ds = (p * (dp - delta[:, None]) * scale).to(q.dtype)
            dq += tl.dot(ds, k, input_precision="ieee")
        visible = (r[:, None] < L * group) & (offsets[None, :] < L)
        if CAUSAL:
            visible = visible & (offsets[None, :] <= (r // group)[:, None])
        logits = tl.dot(q, tl.trans(kn), input_precision="ieee") * scale
        p = tl.exp(tl.where(visible, logits - lse[:, None], -float("inf")))
        dp = tl.dot(dy, tl.trans(vn), input_precision="ieee")
        ds = (p * (dp - delta[:, None]) * scale).to(q.dtype)
        dq += tl.dot(ds, kn, input_precision="ieee")
        dkn += tl.dot(tl.trans(ds), q, input_precision="ieee")
        dvn += tl.dot(tl.trans(p.to(dy.dtype)), dy, input_precision="ieee")
        tl.store(DQ + qr[:, None] * D + depth[None, :], dq, valid)
    address = (bkv * (S + N * L) + noise[:, None]) * D + depth[None, :]
    tl.store(DK + address, dkn, nv)
    tl.store(DV + address, dvn, nv)


@triton.jit(do_not_specialize=("N", "S"), do_not_specialize_on_alignment=("N", "S"))
def _context_kv(Q, K, V, LSE, DO, DK, DV, Delta, Prefix, Docs, AnchorDocs, scale,
                QB, QH, QT, QD: tl.constexpr, KB, KH, KT, KD: tl.constexpr, VB, VH, VT, VD: tl.constexpr,
                OB, OH, OT, OD: tl.constexpr,
                N, L: tl.constexpr, S, H: tl.constexpr, HK: tl.constexpr,
                D: tl.constexpr, HAS_DOC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    tile = tl.program_id(0) * BN
    bkv = tl.program_id(1).to(tl.int64)
    b, kh = bkv // HK, bkv % HK
    group: tl.constexpr = H // HK
    col = tile + tl.arange(0, BN)
    depth = tl.arange(0, BD)
    kv = (col[:, None] < S) & (depth[None, :] < D)
    k = tl.load(K + b * KB + kh * KH + col[:, None].to(tl.int64) * KT + depth[None, :] * KD, kv, other=0.)
    v = tl.load(V + b * VB + kh * VH + col[:, None].to(tl.int64) * VT + depth[None, :] * VD, kv, other=0.)
    if HAS_DOC:
        col_doc = tl.load(Docs + b * S + col, col < S, other=0)
    dk = tl.full((BN, BD), 0., tl.float32)
    dv = tl.full((BN, BD), 0., tl.float32)
    # Find the bounding anchor interval using only O(A) small integers, never
    # an A x S reverse table. Entirely invisible stripes emit zeros directly.
    first = N
    last = 0
    for offset in range(0, N, 64):
        anchor = offset + tl.arange(0, 64)
        base = (b * N + anchor) * 2
        lo = tl.load(Prefix + base, anchor < N, other=0)
        hi = tl.load(Prefix + base + 1, anchor < N, other=0)
        overlap = (hi > lo) & (lo < tile + BN) & (hi > tile)
        first = tl.minimum(first, tl.min(tl.where(overlap, anchor, N), 0))
        last = tl.maximum(last, tl.max(tl.where(overlap, anchor + 1, 0), 0))
    for start in range(first * L * group, last * L * group, BM):
        flat = start + tl.arange(0, BM)
        valid_r = flat < last * L * group
        token = flat // group
        h = kh * group + flat % group
        anchor = token // L
        base = (b * N + anchor) * 2
        lo = tl.load(Prefix + base, valid_r, other=0)
        hi = tl.load(Prefix + base + 1, valid_r, other=0)
        active = valid_r & (hi > lo) & (hi > tile) & (lo < tile + BN)
        if tl.max(active.to(tl.int32), 0):
            visible = active[:, None] & (col[None, :] >= lo[:, None]) & (col[None, :] < hi[:, None])
            if HAS_DOC:
                row_doc = tl.load(AnchorDocs + b * N + anchor, valid_r, other=0)
                visible = visible & (row_doc[:, None] == col_doc[None, :])
            qvalid = active[:, None] & (depth[None, :] < D)
            q = tl.load(Q + b * QB + h[:, None] * QH + token[:, None].to(tl.int64) * QT + depth[None, :] * QD,
                        qvalid, other=0.)
            dy = tl.load(DO + b * OB + h[:, None] * OH + token[:, None].to(tl.int64) * OT + depth[None, :] * OD,
                         qvalid, other=0.)
            qr = (b * H + h) * N * L + token
            lse = tl.load(LSE + qr, active, other=0.)
            delta = tl.load(Delta + qr, active, other=0.)
            logits = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
            p = tl.exp(tl.where(visible, logits - lse[:, None], -float("inf")))
            dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
            ds = (p * (dp - delta[:, None]) * scale).to(q.dtype)
            dk += tl.dot(tl.trans(ds), q, input_precision="ieee")
            dv += tl.dot(tl.trans(p.to(dy.dtype)), dy, input_precision="ieee")
    address = (bkv * (S + N * L) + col[:, None]) * D + depth[None, :]
    tl.store(DK + address, dk, kv)
    tl.store(DV + address, dv, kv)


def owner_backward(q, k, v, out, lse, dy, prefix, docs, anchor_docs, block_size, causal, scale):
    b, h, rows, dim = q.shape
    hk, seq = k.size(1), k.size(2) - rows
    n = prefix.size(1)
    dq, dk, dv = (torch.empty(t.shape, device=t.device, dtype=t.dtype) for t in (q, k, v))
    delta = torch.empty_like(lse)
    has_doc = docs is not None
    docs, anchor_docs = (docs, anchor_docs) if has_doc else (prefix, prefix)
    # Key and gradient memory is accessed in original row order throughout.
    common = dict(N=n, L=block_size, S=seq, H=h, HK=hk, D=dim, HAS_DOC=has_doc, BD=max(16, triton.next_power_of_2(dim)),
                  num_warps=4, num_stages=1)
    strides = (*q.stride(), *k.stride(), *v.stride(), *dy.stride())
    bm = max(16, min(64, triton.next_power_of_2(block_size * (h // hk))))
    with torch.cuda.device(q.device):
        _query_and_noise[(n, b * hk)](q, k, v, out, lse, dy, dq, dk, dv, delta, prefix, docs, anchor_docs, scale,
                                     *strides, CAUSAL=causal, BM=bm, BN=64,
                                     BL=max(16, triton.next_power_of_2(block_size)), **common)
        if seq:
            bn = 32
            _context_kv[(triton.cdiv(seq, bn), b * hk)](q, k, v, lse, dy, dk, dv, delta, prefix, docs, anchor_docs,
                                                       scale, *strides, BM=64, BN=bn, **common)
    return dq, dk, dv
