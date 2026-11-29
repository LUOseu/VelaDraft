"""Tiled NVIDIA kernel for exact DFlash three-segment attention. Imported lazily."""

import torch
import triton
import triton.language as tl

from .tri_attention import GROUPED_FORWARD_TILES


@triton.jit
def _query_rows(tile, N, L: tl.constexpr, BM: tl.constexpr, RK: tl.constexpr):
    if RK >= 0:
        # Each routed visual list is local to an anchor. Visit exactly that
        # list, including when a draft block is shorter than the tensor-core tile.
        tiles_per_block: tl.constexpr = (L + BM - 1) // BM
        local = (tile % tiles_per_block) * BM + tl.arange(0, BM)
        return tl.where(local < L, (tile // tiles_per_block) * L + local, N * L)
    else:
        return tile * BM + tl.arange(0, BM)


@triton.jit
def _bounds(Bounds, rows, SEG: tl.constexpr, N, L: tl.constexpr, S, CAUSAL: tl.constexpr):
    valid = rows < N * L
    if SEG < 2:
        table = Bounds + (rows // L) * 4 + SEG * 2
        lo = tl.load(table, mask=valid, other=0)
        hi = tl.load(table + 1, mask=valid, other=0)
    else:
        lo = S + (rows // L) * L
        if CAUSAL:
            hi = lo + rows % L + 1
        else:
            hi = lo + L
        hi = tl.where(valid, hi, lo)
    return lo, hi


@triton.jit
def _next_start(lo, hi, previous_end, stop):
    # Skip gaps between documents/blocks if a query tile straddles a boundary.
    remaining = (hi > lo) & (hi > previous_end)
    return tl.min(tl.where(remaining, tl.maximum(lo, previous_end), stop), 0)


@triton.jit
def _key_rows(Index, cols, lo, hi, SEG: tl.constexpr,
              DIRECT: tl.constexpr = False, split=0, first_shift=0, second_shift=0):
    visible = (cols[None, :] >= lo[:, None]) & (cols[None, :] < hi[:, None])
    needed = tl.max(visible.to(tl.int32), 0) != 0
    if DIRECT:
        key_rows = cols + tl.where(cols < split, first_shift, second_shift)
    elif SEG < 2:
        key_rows = tl.load(Index + cols, mask=needed, other=0)
    else:
        key_rows = cols
    return key_rows, needed, visible


@triton.jit
def _segment_forward(q, K, V, Index, lo, hi, start, stop, depth, scale,
                     KT, KD: tl.constexpr, VT, VD: tl.constexpr,
                     D: tl.constexpr, SEG: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                     DIRECT: tl.constexpr = False, split=0, first_shift=0, second_shift=0):
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    mass = tl.full((BM,), 0., tl.float32)
    acc = tl.full((BM, BD), 0., tl.float32)
    while start < stop:
        cols = start + tl.arange(0, BN)
        kr, needed, visible = _key_rows(Index, cols, lo, hi, SEG, DIRECT, split, first_shift, second_shift)
        valid = needed[:, None] & (depth[None, :] < D)
        k = tl.load(K + kr[:, None].to(tl.int64) * KT + depth[None, :] * KD, mask=valid, other=0.)
        v = tl.load(V + kr[:, None].to(tl.int64) * VT + depth[None, :] * VD, mask=valid, other=0.)
        scores = tl.where(visible, tl.dot(q, tl.trans(k), input_precision="ieee") * scale, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        # Choosing zero here makes an entirely masked tile contribute (0, 0).
        safe_max = tl.where(new_max == -float("inf"), 0., new_max)
        old = tl.exp(maximum - safe_max)
        p = tl.exp(scores - safe_max[:, None])
        acc = acc * old[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        mass = mass * old + tl.sum(p, 1)
        maximum = new_max
        start = _next_start(lo, hi, start + BN, stop)
    divisor = tl.where(mass > 0., mass, 1.)
    return acc / divisor[:, None], maximum + tl.log(divisor)


@triton.jit
def _context_forward(q, K, V, Index, RunEnds, lo, hi, start, stop, depth, scale,
                     KT, KD: tl.constexpr, VT, VD: tl.constexpr,
                     D: tl.constexpr, SEG: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    # Prove the mapping for the whole query tile, including tiles that cross
    # anchor or document boundaries. Keep its logical columns and visibility.
    split = tl.load(RunEnds + start, mask=start < stop, other=stop)
    end = tl.load(RunEnds + split, mask=split < stop, other=stop)
    if end >= stop:
        first_shift = tl.load(Index + start, mask=start < stop, other=0) - start
        second_shift = tl.load(Index + split, mask=split < stop, other=0) - split
        part, lse = _segment_forward(q, K, V, Index, lo, hi, start, stop, depth, scale,
                                     KT, KD, VT, VD, D, SEG, BM, BN, BD, True, split, first_shift, second_shift)
    else:
        part, lse = _segment_forward(q, K, V, Index, lo, hi, start, stop, depth, scale,
                                     KT, KD, VT, VD, D, SEG, BM, BN, BD)
    return part, lse


# Batch geometry varies between updates. Outer strides stay runtime values so
# their alignment can inform memory access without specializing on the length.
@triton.jit(do_not_specialize=("N", "S", "SHAPE_BUCKET"), do_not_specialize_on_alignment=("N", "S", "SHAPE_BUCKET"))
def _forward(Q, K, V, Index, Routes, Bounds, RunEnds, Out, LSE, scale, SHAPE_BUCKET,
             QB, QH, QT, QD: tl.constexpr, KB, KH, KT, KD: tl.constexpr, VB, VH, VT, VD: tl.constexpr,
             N, L: tl.constexpr, S, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
             CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr, RK: tl.constexpr,
             GROUPED_Q: tl.constexpr, CONTIGUOUS_CONTEXT: tl.constexpr):
    tile = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    group: tl.constexpr = H // HK
    if GROUPED_Q:
        b, kh = bh // HK, bh % HK
        # Flatten (token, head within this KV head). Routed tiles pad the
        # flattened span of each anchor independently, before decoding rows.
        flat = _query_rows(tile.to(tl.int64), N.to(tl.int64), L * group, BM, RK)
        rows = (flat // group).to(tl.int32)
        h = kh * group + flat % group
        q_head_offset = h[:, None] * QH
        out_row = (b * H + h) * N * L + rows
    else:
        b, h = bh // H, bh % H
        kh = h // group
        rows = _query_rows(tile, N, L, BM, RK)
        q_head_offset = h * QH
        out_row = bh * N * L + rows
    depth = tl.arange(0, BD)
    valid = (rows[:, None] < N * L) & (depth[None, :] < D)
    q = tl.load(Q + b * QB + q_head_offset + rows[:, None].to(tl.int64) * QT + depth[None, :] * QD,
                mask=valid, other=0.)
    K += b * KB + kh * KH
    V += b * VB + kh * VH
    Index += b * S
    Bounds += b * N * 4
    merged = tl.full((BM, BD), 0., tl.float32)
    lse = tl.full((BM,), -float("inf"), tl.float32)
    for seg in tl.static_range(3):
        lo, hi = _bounds(Bounds, rows, seg, N, L, S, CAUSAL)
        stop = tl.max(tl.where(hi > lo, hi, 0), 0)
        start = _next_start(lo, hi, 0, stop)
        if RK >= 0 and seg == 0:
            index_table = Routes + b * N * RK
        else:
            index_table = Index
        if CONTIGUOUS_CONTEXT and seg < 2:
            part, part_lse = _context_forward(q, K, V, index_table, RunEnds + b * S, lo, hi, start, stop, depth,
                                              scale, KT, KD, VT, VD, D, seg, BM, BN, BD)
        else:
            part, part_lse = _segment_forward(q, K, V, index_table, lo, hi, start, stop, depth, scale,
                                              KT, KD, VT, VD, D, seg, BM, BN, BD)
        peak = tl.maximum(lse, part_lse)
        safe_peak = tl.where(peak == -float("inf"), 0., peak)
        old = tl.exp(lse - safe_peak)
        new = tl.exp(part_lse - safe_peak)
        mass = old + new
        merged = (merged * old[:, None] + part * new[:, None]) / tl.where(mass > 0., mass, 1.)[:, None]
        lse = safe_peak + tl.log(mass)
    tl.store(Out + out_row[:, None] * D + depth[None, :], merged, mask=valid)
    tl.store(LSE + out_row, lse, mask=rows < N * L)


def _shared_memory_candidates(configs, named_args, **kwargs):
    depth = triton.next_power_of_2(kwargs.get("D", named_args.get("D", 128)))
    # Conservative BF16 estimate for resident Q and pipelined K/V on SM80.
    # Keep the smallest tile irrespective of the estimate as a fallback.
    return [cfg for cfg in configs if
            (cfg.kwargs["BM"], cfg.kwargs["BN"], cfg.num_stages) == (32, 32, 1)
            or 2 * depth * (cfg.kwargs["BM"] + 2 * cfg.kwargs["BN"] * cfg.num_stages) <= 160 * 1024]


_tuned_forward = triton.autotune(
    configs=[triton.Config({"BM": bm, "BN": bn}, num_warps=4 if max(bm, bn) <= 64 else 8, num_stages=stages)
             for bm, bn in GROUPED_FORWARD_TILES for stages in (1, 2, 3, 4) if min(bm, bn) >= 64 or stages == 1],
    key=["SHAPE_BUCKET", "L", "H", "HK", "D", "CAUSAL", "CONTIGUOUS_CONTEXT"],
    prune_configs_by={"early_config_prune": _shared_memory_candidates},
)(_forward)


@triton.jit(do_not_specialize=("N", "S"), do_not_specialize_on_alignment=("N", "S"))
def _backward(Q, K, V, Index, Routes, Bounds, Out, LSE, DO, DQ, DK, DV, scale,
              QB, QH, QT, QD: tl.constexpr, KB, KH, KT, KD: tl.constexpr, VB, VH, VT, VD: tl.constexpr,
              OB, OH, OT, OD: tl.constexpr,
              N, L: tl.constexpr, S, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
              CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr, RK: tl.constexpr,
              NEED_Q: tl.constexpr, NEED_K: tl.constexpr, NEED_V: tl.constexpr, FROZEN_VISUAL: tl.constexpr):
    bh = tl.program_id(1).to(tl.int64)
    b = bh // H
    h = bh % H
    kh = h // (H // HK)
    rows = _query_rows(tl.program_id(0), N, L, BM, RK)
    depth = tl.arange(0, BD)
    valid = (rows[:, None] < N * L) & (depth[None, :] < D)
    q = tl.load(Q + b * QB + h * QH + rows[:, None].to(tl.int64) * QT + depth[None, :] * QD, mask=valid, other=0.)
    dy = tl.load(DO + b * OB + h * OH + rows[:, None].to(tl.int64) * OT + depth[None, :] * OD, mask=valid, other=0.)
    out_row = bh * N * L + rows
    lse = tl.load(LSE + out_row, mask=rows < N * L, other=0.)
    if NEED_Q or NEED_K:
        out = tl.load(Out + out_row[:, None] * D + depth[None, :], mask=valid, other=0.)
        delta = tl.sum(dy.to(tl.float32) * out.to(tl.float32), 1)
    K += b * KB + kh * KH
    V += b * VB + kh * VH
    Index += b * S
    Bounds += b * N * 4
    kv_base = (b * HK + kh) * (S + N * L) * D
    dq = tl.full((BM, BD), 0., tl.float32)
    for seg in tl.static_range(3):
        train_k = NEED_K and (seg != 0 or not FROZEN_VISUAL)
        train_v = NEED_V and (seg != 0 or not FROZEN_VISUAL)
        if NEED_Q or train_k or train_v:
            lo, hi = _bounds(Bounds, rows, seg, N, L, S, CAUSAL)
            if RK >= 0 and seg == 0:
                index_table = Routes + b * N * RK
            else:
                index_table = Index
            stop = tl.max(tl.where(hi > lo, hi, 0), 0)
            start = _next_start(lo, hi, 0, stop)
            while start < stop:
                cols = start + tl.arange(0, BN)
                kr, needed, visible = _key_rows(index_table, cols, lo, hi, seg)
                kvalid = needed[:, None] & (depth[None, :] < D)
                k = tl.load(K + kr[:, None].to(tl.int64) * KT + depth[None, :] * KD, mask=kvalid, other=0.)
                scores = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
                p = tl.exp(tl.where(visible, scores - lse[:, None], -float("inf")))
                if NEED_Q or train_k:
                    v = tl.load(V + kr[:, None].to(tl.int64) * VT + depth[None, :] * VD, mask=kvalid, other=0.)
                    dp = tl.dot(dy, tl.trans(v), input_precision="ieee")
                    ds = (p * (dp - delta[:, None]) * scale).to(q.dtype)
                if NEED_Q:
                    dq += tl.dot(ds, k, input_precision="ieee")
                address = kv_base + kr[:, None].to(tl.int64) * D + depth[None, :]
                # Many anchors and GQA heads can contribute to the same original row.
                # Guard missing gradient pointers with the constexpr input
                # flags, since a combined boolean can be lowered to an IR value.
                if NEED_K:
                    if train_k:
                        dk = tl.dot(tl.trans(ds), q, input_precision="ieee")
                        tl.atomic_add(DK + address, dk, mask=kvalid, sem="relaxed")
                if NEED_V:
                    if train_v:
                        dv = tl.dot(tl.trans(p.to(dy.dtype)), dy, input_precision="ieee")
                        tl.atomic_add(DV + address, dv, mask=kvalid, sem="relaxed")
                start = _next_start(lo, hi, start + BN, stop)
    if NEED_Q:
        tl.store(DQ + out_row[:, None] * D + depth[None, :], dq, mask=valid)


def _launch_shape(q, k, bounds, block_size, causal, route_width, *, grouped_forward=False, tile=None):
    batch, heads, rows, dim = q.shape
    kv_heads = k.size(1)
    launch_heads = kv_heads if grouped_forward else heads
    group = heads // launch_heads
    # A scalar exact tile spans four of the usual 8-token draft blocks.
    bm, bn = tile if tile is not None else (16 if route_width >= 0 and block_size <= 16 else 32, 32)
    tiles = (bounds.shape[1] * triton.cdiv(block_size * group, bm)
             if route_width >= 0 else triton.cdiv(rows * group, bm))
    grid = (tiles, batch * launch_heads)
    meta = dict(N=bounds.shape[1], L=block_size, S=k.size(2) - rows, H=heads, HK=kv_heads, D=dim,
                CAUSAL=causal, BM=bm, BN=bn, BD=max(16, triton.next_power_of_2(dim)), RK=route_width,
                num_warps=4, num_stages=1)
    return grid, meta


def _launch_forward(q, k, v, indices, routes, bounds, out, lse, scale, block_size, causal, route_width,
                    grouped_forward, run_ends, forward_tile):
    grid, meta = _launch_shape(q, k, bounds, block_size, causal, route_width, grouped_forward=grouped_forward,
                               tile=forward_tile if isinstance(forward_tile, tuple) else None)
    args = (q, k, v, indices, routes, bounds, indices if run_ends is None else run_ends, out, lse, scale)
    meta.update(GROUPED_Q=grouped_forward, CONTIGUOUS_CONTEXT=run_ends is not None)
    with torch.cuda.device(q.device):
        tune = (forward_tile == "auto" and q.dtype in (torch.float16, torch.bfloat16) and q.size(-1) <= 128
                and torch.cuda.get_device_capability(q.device)[0] >= 8 and not torch.cuda.is_current_stream_capturing())
        if tune:
            # The choice can vary coarsely with prefix length and anchor count
            # without making either a specialization parameter of the kernel.
            bucket = (meta["S"].bit_length() << 8) | meta["N"].bit_length()
            flat_rows = q.size(2) * (q.size(1) // k.size(1))
            for opt in ("BM", "BN", "num_warps", "num_stages"):
                del meta[opt]
            _tuned_forward[lambda config: (triton.cdiv(flat_rows, config["BM"]), grid[1])](
                *args, bucket, *q.stride(), *k.stride(), *v.stride(), **meta,
            )
        else:
            _forward[grid](*args, 0, *q.stride(), *k.stride(), *v.stride(), **meta)


class _TriAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, indices, routes, bounds, block_size, causal, scale, route_width,
                prefix_bounds, context_docs, anchor_docs, grouped_forward, run_ends, image_mask, frozen_visual_kv,
                forward_tile):
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        _launch_forward(q, k, v, indices, routes, bounds, out, lse, scale, block_size, causal, route_width,
                        grouped_forward, run_ends, forward_tile)
        ctx.save_for_backward(q, k, v, indices, routes, bounds, out, lse, prefix_bounds, context_docs, anchor_docs,
                              image_mask)
        ctx.block_size, ctx.causal, ctx.scale, ctx.route_width = block_size, causal, scale, route_width
        ctx.frozen_visual_kv = frozen_visual_kv
        return out

    @staticmethod
    def backward(ctx, dy):
        q, k, v, indices, routes, bounds, out, lse, prefix, docs, anchor_docs, image_mask = ctx.saved_tensors
        need_q, need_k, need_v = ctx.needs_input_grad[:3]
        if prefix is not None and (need_k or need_v):
            from ._tri_attention_owner import owner_backward

            grads = owner_backward(q, k, v, out, lse, dy, prefix, docs, anchor_docs,
                                   ctx.block_size, ctx.causal, ctx.scale, indices, routes, bounds, ctx.route_width,
                                   image_mask, need_q, need_k, need_v, ctx.frozen_visual_kv)
            return grads + (None,) * 15
        dq = torch.empty_like(q, memory_format=torch.contiguous_format) if need_q else None
        dk = torch.zeros(k.shape, device=q.device, dtype=torch.float32) if need_k else None
        dv = torch.zeros(v.shape, device=v.device, dtype=torch.float32) if need_v else None
        grid, meta = _launch_shape(q, k, bounds, ctx.block_size, ctx.causal, ctx.route_width)
        with torch.cuda.device(q.device):
            _backward[grid](q, k, v, indices, routes, bounds, out, lse, dy, dq, dk, dv, ctx.scale,
                            *q.stride(), *k.stride(), *v.stride(), *dy.stride(), NEED_Q=need_q, NEED_K=need_k,
                            NEED_V=need_v, FROZEN_VISUAL=ctx.frozen_visual_kv, **meta)
        return (dq, None if dk is None else dk.to(k.dtype), None if dv is None else dv.to(v.dtype)) + (None,) * 15


def cuda_tri_attention(q, k, v, spec, scale, *, grouped_forward=False, frozen_visual_kv=False, forward_tile=None):
    routes = spec.routed_visual_indices
    # A valid tensor pointer is available even for an empty route table.
    table = spec.context_indices if routes is None or routes.numel() == 0 else routes
    return _TriAttention.apply(q, k, v, spec.context_indices, table, spec.segment_bounds, spec.block_size,
                               spec.causal, scale, -1 if routes is None else routes.size(-1), spec.prefix_bounds,
                               spec.context_docs, spec.anchor_docs, grouped_forward and q.size(1) != k.size(1),
                               spec.context_run_ends if routes is None else None, spec.image_mask, frozen_visual_kv,
                               forward_tile)
