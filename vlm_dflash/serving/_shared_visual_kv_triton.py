"""Forward-only online softmax over target pages and draft text/noise K/V."""
import math
import os
from functools import cache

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


@triton.jit(do_not_specialize=("PAGES", "NQ", "NV", "NL", "ROWS", "text_capacity", "visual_logit_bias"),
            do_not_specialize_on_alignment=("PAGES", "NQ", "NV", "NL", "ROWS", "text_capacity"))
def _paged_visual_local(Q, QVis, VisHeadBias, PK, PV, Slots, LK, LV, Mask, Valid, Widths,
                        TextK, TextV, TextSlots, text_capacity,
                        Out, VisualOut, Parts, VisualParts, Stats, scale, visual_logit_bias,
                        QB, QH, QT, QD: tl.constexpr,
                        VQB, VQH, VQT, VQD: tl.constexpr, VHB: tl.constexpr,
                        KP, KS, KH, KD: tl.constexpr, VP, VS, VH, VD: tl.constexpr,
                        IB, IT, KB, KLH, KT, KLD: tl.constexpr, VB, VLH, VT, VLD: tl.constexpr,
                        TKS, TKH, TKD, TIB, TIT: tl.constexpr,
                        MB, MQ, MK, PAGES, NQ, NV, NL, ROWS,
                        PS: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, HL: tl.constexpr,
                        G: tl.constexpr, D: tl.constexpr, HAS_MASK: tl.constexpr, HAS_WIDTHS: tl.constexpr,
                        HAS_VISUAL_BIAS: tl.constexpr, HAS_VISUAL_HEAD_BIAS: tl.constexpr, HAS_VALID: tl.constexpr,
                        SEPARATE_QUERY: tl.constexpr, SPLIT_OUTPUT: tl.constexpr, POOLED_TEXT: tl.constexpr,
                        SPLITS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    worker = tl.program_id(1).to(tl.int64)
    b = worker // (H // G)
    first_head = (worker % (H // G)) * G
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    query_row = r // G
    h = first_head + r % G
    dep = tl.arange(0, BD)
    in_q = (query_row[:, None] < NQ) & (dep[None, :] < D)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    mass = tl.full((BM,), 0., tl.float32)
    acc = tl.full((BM, BD), 0., tl.float32)
    if SPLIT_OUTPUT:
        visual_acc = tl.full((BM, BD), 0., tl.float32)
        visual_maximum = tl.full((BM,), -float("inf"), tl.float32)
    request_valid = tl.load(Valid + b) if HAS_VALID else True
    if request_valid:
        visual_len = tl.load(Widths) if HAS_WIDTHS else NV
        local_len = tl.load(Widths + 1) if HAS_WIDTHS else NL
        q = tl.load(Q + b * QB + h[:, None] * QH + query_row[:, None].to(tl.int64) * QT + dep[None, :] * QD,
                    mask=in_q, other=0.)
        if SEPARATE_QUERY:
            q_vis = tl.load(
                QVis + b * VQB + h[:, None] * VQH + query_row[:, None].to(tl.int64) * VQT + dep[None, :] * VQD,
                mask=in_q, other=0.,
            )
        else:
            q_vis = q
        visual_start = 0
        visual_stop = visual_len
        local_start = 0
        local_stop = local_len
        if SPLITS > 1:
            # Split the combined visual and local tile sequence without
            # changing either segment's tile boundaries or slot order.
            split = tl.program_id(2)
            visual_tiles = tl.cdiv(visual_len, BN)
            total_tiles = visual_tiles + tl.cdiv(local_len, BN)
            first_tile = split * total_tiles // SPLITS
            last_tile = (split + 1) * total_tiles // SPLITS
            visual_start = tl.minimum(first_tile, visual_tiles) * BN
            visual_stop = tl.minimum(last_tile * BN, visual_len)
            local_start = tl.maximum(first_tile - visual_tiles, 0) * BN
            local_stop = tl.minimum(tl.maximum(last_tile - visual_tiles, 0) * BN, local_len)
        vhead = first_head // (H // HV)
        for start in range(visual_start, visual_stop, BN):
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
            maximum, mass, acc = _add_tile(q_vis, k, v, visible, scale, maximum, mass, acc)
        if HAS_VISUAL_BIAS:
            # Shift the visual partition once. Its mass and accumulator are
            # already measured relative to the visual maximum.
            maximum = maximum + visual_logit_bias
        if HAS_VISUAL_HEAD_BIAS:
            maximum = maximum + tl.load(VisHeadBias + h * VHB).to(tl.float32)
        if SPLIT_OUTPUT:
            # Only the value numerator splits. Keep the common running softmax
            # mass, then rescale the saved visual numerator by the final peak.
            visual_acc, visual_maximum = acc, maximum
            acc = tl.full((BM, BD), 0., tl.float32)
        lhead = first_head // (H // HL)
        for start in range(local_start, local_stop, BN):
            c = start + tl.arange(0, BN)
            load_kv = (c[:, None] < local_len) & (dep[None, :] < D)
            local_pos = c
            if POOLED_TEXT:
                text_len = local_len - NQ
                is_text = c < text_len
                local_pos = tl.maximum(c - text_len, 0)
                text_slot = tl.load(TextSlots + b * TIB + c * TIT, mask=is_text, other=-1).to(tl.int64)
                valid_text = (text_slot >= 0) & (text_slot < text_capacity)
                safe_slot = tl.maximum(text_slot, 0)
                text_offset = safe_slot[:, None] * TKS + lhead * TKH + dep[None, :] * TKD
                text_mask = load_kv & is_text[:, None] & valid_text[:, None]
                text_k = tl.load(TextK + text_offset, mask=text_mask, other=0.)
                text_v = tl.load(TextV + text_offset, mask=text_mask, other=0.)
                load_kv = load_kv & ~is_text[:, None]
            local_pos = local_pos[:, None].to(tl.int64)
            k = tl.load(LK + b * KB + lhead * KLH + local_pos * KT + dep[None, :] * KLD,
                        mask=load_kv, other=0.)
            v = tl.load(LV + b * VB + lhead * VLH + local_pos * VT + dep[None, :] * VLD,
                        mask=load_kv, other=0.)
            if POOLED_TEXT:
                k = tl.where(is_text[:, None], text_k, k)
                v = tl.where(is_text[:, None], text_v, v)
            visible = (query_row[:, None] < NQ) & (c[None, :] < local_len)
            if HAS_MASK:
                visible = tl.load(Mask + b * MB + query_row[:, None].to(tl.int64) * MQ + c[None, :].to(tl.int64) * MK,
                                  mask=visible, other=False)
            if POOLED_TEXT:
                visible = visible & (~is_text[None, :] | valid_text[None, :])
            maximum, mass, acc = _add_tile(q, k, v, visible, scale, maximum, mass, acc)
    row = (b * H + h) * NQ + query_row
    if SPLIT_OUTPUT:
        safe_maximum = tl.where(maximum == -float("inf"), 0., maximum)
        visual_acc = visual_acc * tl.exp(visual_maximum - safe_maximum)[:, None]
    if SPLITS > 1:
        part = tl.program_id(2).to(tl.int64) * ROWS + row
        tl.store(Stats + part * 2, maximum, mask=query_row < NQ)
        tl.store(Stats + part * 2 + 1, mass, mask=query_row < NQ)
        tl.store(Parts + part[:, None] * D + dep[None, :], acc, mask=in_q)
        if SPLIT_OUTPUT:
            tl.store(VisualParts + part[:, None] * D + dep[None, :], visual_acc, mask=in_q)
    else:
        denominator = tl.where(mass > 0., mass, 1.)[:, None]
        output = acc / denominator
        tl.store(Out + row[:, None] * D + dep[None, :], output, mask=in_q)
        if SPLIT_OUTPUT:
            tl.store(VisualOut + row[:, None] * D + dep[None, :], visual_acc / denominator, mask=in_q)


@triton.jit(do_not_specialize=("ROWS",))
def _merge_splits(Parts, VisualParts, Stats, Out, VisualOut, ROWS, D: tl.constexpr, SPLITS: tl.constexpr,
                  BS: tl.constexpr, BD: tl.constexpr, SPLIT_OUTPUT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    split = tl.arange(0, BS)
    dim = tl.arange(0, BD)
    part = split.to(tl.int64) * ROWS + row
    peak = tl.load(Stats + part * 2, mask=split < SPLITS, other=-float("inf"))
    mass = tl.load(Stats + part * 2 + 1, mask=split < SPLITS, other=0.)
    maximum = tl.max(peak, 0)
    safe = tl.where(maximum == -float("inf"), 0., maximum)
    fraction = tl.exp(peak - safe)
    numerator = tl.load(Parts + part[:, None] * D + dim[None, :],
                        mask=(split[:, None] < SPLITS) & (dim[None, :] < D), other=0.)
    normalizer = tl.sum(mass * fraction, 0)
    denominator = tl.where(normalizer > 0., normalizer, 1.)
    result = tl.sum(numerator * fraction[:, None], 0) / denominator
    tl.store(Out + row * D + dim, result, mask=dim < D)
    if SPLIT_OUTPUT:
        visual_numerator = tl.load(VisualParts + part[:, None] * D + dim[None, :],
                                  mask=(split[:, None] < SPLITS) & (dim[None, :] < D), other=0.)
        visual_result = tl.sum(visual_numerator * fraction[:, None], 0) / denominator
        tl.store(VisualOut + row * D + dim, visual_result, mask=dim < D)


@cache
def _configured_launch():
    split_setting = os.environ.get("VELA_SHARED_VISUAL_KV_SPLITS")
    stage_setting = os.environ.get("VELA_SHARED_VISUAL_KV_STAGES")
    splits = int(split_setting) if split_setting is not None else None
    stages = int(stage_setting) if stage_setting is not None else None
    if (splits is not None and not 1 <= splits <= 32) or stages not in (None, 1, 2, 3):
        raise ValueError("VELA_SHARED_VISUAL_KV_SPLITS must be 1–32 and VELA_SHARED_VISUAL_KV_STAGES must be 1–3.")
    return splits, stages


@cache
def _sm_count(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def _launch_parameters(batch, sm_count, ctas_per_request, tiles, splits, stages):
    if splits is None:
        occupancy = triton.next_power_of_2(triton.cdiv(2 * sm_count, batch * ctas_per_request))
        # Leave at least four tiles per split to amortize the LSE merge.
        tile_limit = 1 << (max(1, tiles // 4).bit_length() - 1)
        splits = min(16, occupancy, tile_limit) if batch < 8 else 1
    splits = min(splits, max(1, tiles))
    return splits, (2 if splits > 1 else 1) if stages is None else stages


def paged_forward(q, pk, pv, slots, lk, lv, visibility, valid, scale, out, active_widths, visual_logit_bias, *,
                  visual_query=None, visual_lse_bias=None, visual_out=None, text_kv=None, text_slots=None):
    batch, heads, nq, dim = q.shape
    pages, page_size, visual_heads, _ = pk.shape
    _, local_heads, nlocal, _ = lk.shape
    if text_kv is not None:
        text_k, text_v = text_kv.unbind(0)
        text_capacity = text_k.size(0)
        text_strides, slot_strides = text_k.stride(), text_slots.stride()
        nlocal += text_slots.size(1)
    else:
        text_k = text_v = None
        text_capacity = 0
        text_strides, slot_strides = (0, 0, 0), (0, 0)
    # One tile may share KV across only those Q heads that share both KV mappings.
    group = math.gcd(heads // visual_heads, heads // local_heads)
    bm, bn = 16, 32
    q_tiles = triton.cdiv(nq * group, bm)
    sm_count = _sm_count(q.device)
    splits, stages = _launch_parameters(
        batch, sm_count, q_tiles * (heads // group), triton.cdiv(slots.size(1), bn) + triton.cdiv(nlocal, bn),
        *_configured_launch(),
    )
    rows = batch * heads * nq
    parts = torch.empty((splits, rows, dim), dtype=torch.float32, device=q.device) if splits > 1 else None
    visual_parts = torch.empty_like(parts) if visual_out is not None and parts is not None else None
    stats = torch.empty((splits, rows, 2), dtype=torch.float32, device=q.device) if splits > 1 else None
    grid = (q_tiles, batch * (heads // group), splits)
    mask = slots if visibility is None else visibility
    mask_strides = (0, 0, 0) if visibility is None else visibility.stride()
    bd = max(16, triton.next_power_of_2(dim))
    visual_query_strides = (0, 0, 0, 0) if visual_query is None else visual_query.stride()
    visual_lse_bias_stride = 0 if visual_lse_bias is None else visual_lse_bias.stride(0)
    with torch.cuda.device(q.device):
        _paged_visual_local[grid](q, visual_query, visual_lse_bias, pk, pv, slots, lk, lv, mask, valid, active_widths,
                                  text_k, text_v, text_slots, text_capacity,
                                  out, visual_out, parts, visual_parts, stats,
                                  scale, visual_logit_bias,
                                  *q.stride(), *visual_query_strides, visual_lse_bias_stride, *pk.stride(), *pv.stride(),
                                  *slots.stride(), *lk.stride(), *lv.stride(),
                                  *text_strides, *slot_strides,
                                  *mask_strides, pages, nq, slots.size(1), nlocal, rows, PS=page_size, H=heads,
                                  HV=visual_heads, HL=local_heads, G=group, D=dim, HAS_MASK=visibility is not None,
                                  HAS_WIDTHS=active_widths is not None,
                                  HAS_VISUAL_BIAS=visual_logit_bias != 0., HAS_VISUAL_HEAD_BIAS=visual_lse_bias is not None,
                                  HAS_VALID=valid is not None,
                                  SEPARATE_QUERY=visual_query is not None, SPLIT_OUTPUT=visual_out is not None,
                                  POOLED_TEXT=text_kv is not None,
                                  SPLITS=splits, BM=bm, BN=bn, BD=bd, num_warps=4, num_stages=stages)
        if splits > 1:
            _merge_splits[(rows,)](parts, visual_parts, stats, out, visual_out, rows, dim, splits,
                                   triton.next_power_of_2(splits), bd, visual_out is not None, num_warps=4)
