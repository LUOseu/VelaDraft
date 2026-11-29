"""Forward-only online softmax over target page addresses and local dense KV."""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _add_tile(q, k, v, visible, scale, maximum, mass, acc):
    score = tl.where(visible, tl.dot(q, tl.trans(k), input_precision="ieee") * scale, -float("inf"))
    peak = tl.maximum(maximum, tl.max(score, 1))
    safe = tl.where(peak == -float("inf"), 0., peak)
    old = tl.exp(maximum - safe)
    weight = tl.exp(score - safe[:, None])
    acc = acc * old[:, None] + tl.dot(weight.to(v.dtype), v, input_precision="ieee")
    mass = mass * old + tl.sum(weight, 1)
    return peak, mass, acc


@triton.jit(do_not_specialize=("PAGES", "NQ", "NV", "NL", "visual_logit_bias"),
            do_not_specialize_on_alignment=("PAGES", "NQ", "NV", "NL"))
def _paged_visual_local(Q, PK, PV, Slots, LK, LV, Mask, Valid, Widths, Out, scale, visual_logit_bias,
                        QB, QH, QT, QD: tl.constexpr,
                        KP, KS, KH, KD: tl.constexpr, VP, VS, VH, VD: tl.constexpr,
                        IB, IT, KB, KLH, KT, KLD: tl.constexpr, VB, VLH, VT, VLD: tl.constexpr,
                        MB, MQ, MK, PAGES, NQ, NV, NL,
                        PS: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, HL: tl.constexpr,
                        G: tl.constexpr, D: tl.constexpr, HAS_MASK: tl.constexpr, HAS_WIDTHS: tl.constexpr,
                        HAS_VISUAL_BIAS: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    worker = tl.program_id(1).to(tl.int64)
    b = worker // (H // G)
    first_head = (worker % (H // G)) * G
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    query_row = r // G
    h = first_head + r % G
    dep = tl.arange(0, BD)
    in_q = (query_row[:, None] < NQ) & (dep[None, :] < D)
    output = tl.full((BM, BD), 0., tl.float32)
    if tl.load(Valid + b):
        visual_len = tl.load(Widths) if HAS_WIDTHS else NV
        local_len = tl.load(Widths + 1) if HAS_WIDTHS else NL
        q = tl.load(Q + b * QB + h[:, None] * QH + query_row[:, None].to(tl.int64) * QT + dep[None, :] * QD,
                    mask=in_q, other=0.)
        maximum = tl.full((BM,), -float("inf"), tl.float32)
        mass = tl.full((BM,), 0., tl.float32)
        acc = tl.full((BM, BD), 0., tl.float32)
        vhead = first_head // (H // HV)
        for start in range(0, visual_len, BN):
            c = start + tl.arange(0, BN)
            slot = tl.load(Slots + b * IB + c * IT, mask=c < visual_len, other=-1).to(tl.int64)
            active = (slot >= 0) & (slot < PAGES.to(tl.int64) * PS)
            safe_slot = tl.where(active, slot, 0)
            page, offset = safe_slot // PS, safe_slot % PS
            # Addresses belong to the target's original strided page pool.
            # Each tile is consumed in registers, including shared GQA heads.
            load_kv = active[:, None] & (dep[None, :] < D)
            k = tl.load(PK + page[:, None] * KP + offset[:, None] * KS + vhead * KH + dep[None, :] * KD,
                        mask=load_kv, other=0.)
            v = tl.load(PV + page[:, None] * VP + offset[:, None] * VS + vhead * VH + dep[None, :] * VD,
                        mask=load_kv, other=0.)
            visible = (query_row[:, None] < NQ) & active[None, :]
            maximum, mass, acc = _add_tile(q, k, v, visible, scale, maximum, mass, acc)
        if HAS_VISUAL_BIAS:
            # Shift the visual partition once. Its mass and accumulator are
            # already measured relative to the visual maximum.
            maximum = maximum + visual_logit_bias
        lhead = first_head // (H // HL)
        for start in range(0, local_len, BN):
            c = start + tl.arange(0, BN)
            load_kv = (c[:, None] < local_len) & (dep[None, :] < D)
            k = tl.load(LK + b * KB + lhead * KLH + c[:, None].to(tl.int64) * KT + dep[None, :] * KLD,
                        mask=load_kv, other=0.)
            v = tl.load(LV + b * VB + lhead * VLH + c[:, None].to(tl.int64) * VT + dep[None, :] * VLD,
                        mask=load_kv, other=0.)
            visible = (query_row[:, None] < NQ) & (c[None, :] < local_len)
            if HAS_MASK:
                visible = tl.load(Mask + b * MB + query_row[:, None].to(tl.int64) * MQ + c[None, :].to(tl.int64) * MK,
                                  mask=visible, other=False)
            maximum, mass, acc = _add_tile(q, k, v, visible, scale, maximum, mass, acc)
        output = acc / tl.where(mass > 0., mass, 1.)[:, None]
    address = ((b * H + h[:, None]) * NQ + query_row[:, None]) * D + dep[None, :]
    tl.store(Out + address, output, mask=in_q)


def paged_forward(q, pk, pv, slots, lk, lv, visibility, valid, scale, out, active_widths, visual_logit_bias):
    batch, heads, nq, dim = q.shape
    pages, page_size, visual_heads, _ = pk.shape
    _, local_heads, nlocal, _ = lk.shape
    # One tile may share KV across only those Q heads that share both KV mappings.
    group = math.gcd(heads // visual_heads, heads // local_heads)
    bm, bn = 16, 32
    grid = (triton.cdiv(nq * group, bm), batch * (heads // group))
    mask = slots if visibility is None else visibility
    mask_strides = (0, 0, 0) if visibility is None else visibility.stride()
    with torch.cuda.device(q.device):
        _paged_visual_local[grid](q, pk, pv, slots, lk, lv, mask, valid, active_widths, out, scale, visual_logit_bias,
                                  *q.stride(), *pk.stride(), *pv.stride(), *slots.stride(), *lk.stride(), *lv.stride(),
                                  *mask_strides, pages, nq, slots.size(1), nlocal, PS=page_size, H=heads,
                                  HV=visual_heads, HL=local_heads, G=group, D=dim, HAS_MASK=visibility is not None,
                                  HAS_WIDTHS=active_widths is not None,
                                  HAS_VISUAL_BIAS=visual_logit_bias != 0.,
                                  BM=bm, BN=bn, BD=max(16, triton.next_power_of_2(dim)), num_warps=4, num_stages=1)
