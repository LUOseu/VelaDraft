"""VelaAttn backward with a single writer for each original K/V row."""

import torch
import triton
import triton.language as tl


@triton.jit
def _query_context_tile(q, dy, lse, delta, K, V, col, key_ok, depth, scale,
                        KT, KD: tl.constexpr, VT, VD: tl.constexpr, D: tl.constexpr):
    kv = key_ok[:, None] & (depth[None, :] < D)
    k = tl.load(K + col[:, None].to(tl.int64) * KT + depth[None, :] * KD, kv, other=0.)
    v = tl.load(V + col[:, None].to(tl.int64) * VT + depth[None, :] * VD, kv, other=0.)
    logits = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
    p = tl.exp(tl.where(key_ok[None, :], logits - lse[:, None], -float("inf")))
    dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
    ds = (p * (dp - delta[:, None]) * scale).to(q.dtype)
    return tl.dot(ds, k, input_precision="ieee")


# Specialize the head/tile geometry. Physical prefix and anchor lengths are
# runtime values, including lengths equal to one or divisible by sixteen.
@triton.jit(do_not_specialize=("N", "S"), do_not_specialize_on_alignment=("N", "S"))
def _query_and_noise(Q, K, V, O, LSE, DO, DQ, DK, DV, Delta, Prefix, Docs, AnchorDocs, Index, Routes, Bounds, scale,
                     QB, QH, QT, QD: tl.constexpr, KB, KH, KT, KD: tl.constexpr, VB, VH, VT, VD: tl.constexpr,
                     OB, OH, OT, OD: tl.constexpr,
                     N, L: tl.constexpr, S, H: tl.constexpr, HK: tl.constexpr,
                     D: tl.constexpr, CAUSAL: tl.constexpr, HAS_DOC: tl.constexpr, BM: tl.constexpr,
                     BN: tl.constexpr, BD: tl.constexpr, BL: tl.constexpr, RK: tl.constexpr,
                     NEED_Q: tl.constexpr, NEED_K: tl.constexpr, NEED_V: tl.constexpr):
    a = tl.program_id(0)
    bkv = tl.program_id(1).to(tl.int64)
    b, kh = bkv // HK, bkv % HK
    group: tl.constexpr = H // HK
    depth = tl.arange(0, BD)
    if NEED_Q:
        if RK >= 0:
            Index += b * S
            Routes += b * N * RK
            Bounds += (b * N + a) * 4
        else:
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
    if NEED_Q or NEED_K:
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
        lse = tl.load(LSE + qr, r < L * group, other=0.)
        if NEED_Q or NEED_K:
            out = tl.load(O + qr[:, None] * D + depth[None, :], valid, other=0.)
            delta = tl.sum(out.to(tl.float32) * dy.to(tl.float32), 1)
            if NEED_K:
                tl.store(Delta + qr, delta, r < L * group)
        dq = tl.full((BM, BD), 0., tl.float32)
        if NEED_Q:
            if RK >= 0:
                for seg in tl.static_range(2):
                    if seg != 0 or RK != 0:
                        table = Routes if seg == 0 else Index
                        low = tl.load(Bounds + seg * 2)
                        high = tl.load(Bounds + seg * 2 + 1)
                        for start in range(low, high, BN):
                            offset = start + tl.arange(0, BN)
                            key_ok = offset < high
                            col = tl.load(table + offset, key_ok, other=0)
                            dq += _query_context_tile(q, dy, lse, delta, K, V, col, key_ok, depth, scale,
                                                      KT, KD, VT, VD, D)
            else:
                # The two exact context segments together form the strict
                # same-document prefix in original physical order.
                for start in range(lo, hi, BN):
                    col = start + tl.arange(0, BN)
                    key_ok = col < hi
                    if HAS_DOC:
                        key_ok = key_ok & (tl.load(Docs + b * S + col, col < hi, other=0) == doc)
                    dq += _query_context_tile(q, dy, lse, delta, K, V, col, key_ok, depth, scale,
                                              KT, KD, VT, VD, D)
        visible = (r[:, None] < L * group) & (offsets[None, :] < L)
        if CAUSAL:
            visible = visible & (offsets[None, :] <= (r // group)[:, None])
        logits = tl.dot(q, tl.trans(kn), input_precision="ieee") * scale
        p = tl.exp(tl.where(visible, logits - lse[:, None], -float("inf")))
        if NEED_Q or NEED_K:
            dp = tl.dot(dy, tl.trans(vn), input_precision="ieee")
            ds = (p * (dp - delta[:, None]) * scale).to(q.dtype)
        if NEED_Q:
            dq += tl.dot(ds, kn, input_precision="ieee")
            tl.store(DQ + qr[:, None] * D + depth[None, :], dq, valid)
        if NEED_K:
            dkn += tl.dot(tl.trans(ds), q, input_precision="ieee")
        if NEED_V:
            dvn += tl.dot(tl.trans(p.to(dy.dtype)), dy, input_precision="ieee")
    address = (bkv * (S + N * L) + noise[:, None]) * D + depth[None, :]
    if NEED_K:
        tl.store(DK + address, dkn, nv)
    if NEED_V:
        tl.store(DV + address, dvn, nv)


@triton.jit
def _route_contains(Routes, Bounds, anchor, col, active, is_visual, RK: tl.constexpr,
                    SEARCH_STEPS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    # Sanitized routes contain unique, ascending physical rows. Search each
    # anchor's compact interval without constructing a context x anchor mask.
    start = tl.load(Bounds + anchor * 4, active, other=0)
    count = tl.load(Bounds + anchor * 4 + 1, active, other=0) - start
    base = Routes + anchor[:, None].to(tl.int64) * RK
    lower = tl.full((BM, BN), 0, tl.int32)
    upper = tl.broadcast_to(count[:, None], (BM, BN))
    use = active[:, None] & is_visual[None, :]
    for _ in range(SEARCH_STEPS):
        probe = (lower + upper) // 2
        open_interval = use & (lower < upper)
        row = tl.load(base + probe, open_interval, other=0)
        right = row < col[None, :]
        lower = tl.where(open_interval & right, probe + 1, lower)
        upper = tl.where(open_interval & ~right, probe, upper)
    in_range = use & (lower < count[:, None])
    row = tl.load(base + lower, in_range, other=-1)
    return in_range & (row == col[None, :])


@triton.jit(do_not_specialize=("N", "S"), do_not_specialize_on_alignment=("N", "S"))
def _context_kv(Q, K, V, LSE, DO, DK, DV, Delta, Prefix, Docs, AnchorDocs, Routes, Bounds, Image, scale,
                QB, QH, QT, QD: tl.constexpr, KB, KH, KT, KD: tl.constexpr, VB, VH, VT, VD: tl.constexpr,
                OB, OH, OT, OD: tl.constexpr,
                N, L: tl.constexpr, S, H: tl.constexpr, HK: tl.constexpr,
                D: tl.constexpr, HAS_DOC: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                RK: tl.constexpr, SEARCH_STEPS: tl.constexpr, FROZEN_VISUAL: tl.constexpr,
                NEED_K: tl.constexpr, NEED_V: tl.constexpr):
    tile = tl.program_id(0) * BN
    bkv = tl.program_id(1).to(tl.int64)
    b, kh = bkv // HK, bkv % HK
    group: tl.constexpr = H // HK
    col = tile + tl.arange(0, BN)
    depth = tl.arange(0, BD)
    kv = (col[:, None] < S) & (depth[None, :] < D)
    trainable = col < S
    if FROZEN_VISUAL or RK >= 0:
        is_visual = tl.load(Image + b * S + col, trainable, other=False)
        if FROZEN_VISUAL or RK == 0:
            trainable = trainable & ~is_visual
    any_trainable = True
    if FROZEN_VISUAL or RK == 0:
        any_trainable = tl.max(trainable.to(tl.int32), 0) != 0
    dk = tl.full((BN, BD), 0., tl.float32)
    dv = tl.full((BN, BD), 0., tl.float32)
    if any_trainable:
        load_kv = trainable[:, None] & (depth[None, :] < D)
        k = tl.load(K + b * KB + kh * KH + col[:, None].to(tl.int64) * KT + depth[None, :] * KD, load_kv, other=0.)
        if NEED_K:
            v = tl.load(V + b * VB + kh * VH + col[:, None].to(tl.int64) * VT + depth[None, :] * VD, load_kv, other=0.)
        if HAS_DOC:
            col_doc = tl.load(Docs + b * S + col, trainable, other=0)
        if RK > 0 and not FROZEN_VISUAL:
            has_visual = tl.max(is_visual.to(tl.int32), 0) != 0
            Routes += b * N * RK
            Bounds += b * N * 4
        # Bound the active anchor range using the physical prefixes. A routed
        # visual row additionally needs an explicit match in the route table.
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
            visible = active[:, None] & trainable[None, :] & (col[None, :] >= lo[:, None]) & (col[None, :] < hi[:, None])
            if HAS_DOC:
                row_doc = tl.load(AnchorDocs + b * N + anchor, active, other=0)
                visible = visible & (row_doc[:, None] == col_doc[None, :])
            if RK > 0 and not FROZEN_VISUAL:
                if has_visual:
                    routed = _route_contains(Routes, Bounds, anchor, col, active, is_visual, RK, SEARCH_STEPS, BM, BN)
                    visible = visible & (~is_visual[None, :] | routed)
            active = tl.max(visible.to(tl.int32), 1) != 0
            if tl.max(active.to(tl.int32), 0):
                qvalid = active[:, None] & (depth[None, :] < D)
                q = tl.load(Q + b * QB + h[:, None] * QH + token[:, None].to(tl.int64) * QT + depth[None, :] * QD,
                            qvalid, other=0.)
                dy = tl.load(DO + b * OB + h[:, None] * OH + token[:, None].to(tl.int64) * OT + depth[None, :] * OD,
                             qvalid, other=0.)
                qr = (b * H + h) * N * L + token
                lse = tl.load(LSE + qr, active, other=0.)
                logits = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
                p = tl.exp(tl.where(visible, logits - lse[:, None], -float("inf")))
                if NEED_K:
                    delta = tl.load(Delta + qr, active, other=0.)
                    dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
                    ds = (p * (dp - delta[:, None]) * scale).to(q.dtype)
                    dk += tl.dot(tl.trans(ds), q, input_precision="ieee")
                if NEED_V:
                    dv += tl.dot(tl.trans(p.to(dy.dtype)), dy, input_precision="ieee")
    address = (bkv * (S + N * L) + col[:, None]) * D + depth[None, :]
    if NEED_K:
        tl.store(DK + address, dk, kv)
    if NEED_V:
        tl.store(DV + address, dv, kv)


def owner_backward(q, k, v, out, lse, dy, prefix, docs, anchor_docs, block_size, causal, scale,
                   indices, routes, bounds, route_width, image_mask, need_q, need_k, need_v, frozen_visual):
    b, h, rows, dim = q.shape
    hk, seq = k.size(1), k.size(2) - rows
    n = prefix.size(1)
    dq, dk, dv = (torch.empty_like(t, memory_format=torch.contiguous_format) if need else None
                  for t, need in zip((q, k, v), (need_q, need_k, need_v), strict=True))
    delta = torch.empty_like(lse) if need_k else None
    has_doc = docs is not None
    docs, anchor_docs = (docs, anchor_docs) if has_doc else (prefix, prefix)
    # Key and gradient memory is accessed in original row order throughout.
    common = dict(N=n, L=block_size, S=seq, H=h, HK=hk, D=dim, HAS_DOC=has_doc, BD=max(16, triton.next_power_of_2(dim)),
                  RK=route_width, NEED_K=need_k, NEED_V=need_v, num_warps=4, num_stages=1)
    strides = (*q.stride(), *k.stride(), *v.stride(), *dy.stride())
    bm = max(16, min(64, triton.next_power_of_2(block_size * (h // hk))))
    with torch.cuda.device(q.device):
        _query_and_noise[(n, b * hk)](q, k, v, out, lse, dy, dq, dk, dv, delta, prefix, docs, anchor_docs,
                                     indices, routes, bounds, scale, *strides, CAUSAL=causal, BM=bm, BN=64, NEED_Q=need_q,
                                     BL=max(16, triton.next_power_of_2(block_size)), **common)
        if seq:
            bn = 32
            _context_kv[(triton.cdiv(seq, bn), b * hk)](
                q, k, v, lse, dy, dk, dv, delta, prefix, docs, anchor_docs, routes, bounds, image_mask, scale,
                *strides, BM=64, BN=bn, SEARCH_STEPS=route_width.bit_length(), FROZEN_VISUAL=frozen_visual, **common,
            )
    return dq, dk, dv
