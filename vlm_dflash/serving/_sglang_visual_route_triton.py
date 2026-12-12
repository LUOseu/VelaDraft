"""Compute visual routing scores directly from resident KV pages."""

import torch
import triton
import triton.language as tl


@triton.jit
def _load_slots(Slots, batch, col, count, pages, SB, SV: tl.constexpr, PS: tl.constexpr):
    slot = tl.load(Slots + batch * SB + col * SV, mask=col < count, other=-1).to(tl.int64)
    valid = (slot >= 0) & (slot < pages * PS)
    return tl.where(valid, slot, 0), valid


@triton.jit
def _load_keys(K, safe, valid, kv_head, dim, KP: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr,
               KD: tl.constexpr, D: tl.constexpr, PS: tl.constexpr):
    return tl.load(K + (safe[:, None] // PS) * KP + (safe[:, None] % PS) * KS + kv_head * KH
                   + dim[None, :] * KD, mask=valid[:, None] & (dim[None, :] < D), other=0).to(tl.float32)


@triton.jit
def _head_logits(Q, key, batch, head, dim, valid, scale,
                 QB: tl.constexpr, QH: tl.constexpr, QD: tl.constexpr, D: tl.constexpr):
    query = tl.load(Q + batch * QB + head * QH + dim * QD, mask=dim < D, other=0).to(tl.float32)
    score = tl.sum(key * query[None, :], axis=1) * scale
    return tl.where(valid, score, -float("inf"))


@triton.jit(do_not_specialize=["count", "pages", "SB", "tiles"])
def _paged_logits(
    Q, K, Slots, Out, count, pages, scale, tiles,
    QB: tl.constexpr, QH: tl.constexpr, QD: tl.constexpr,
    KP: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr, KD: tl.constexpr,
    SB, SV: tl.constexpr,
    H: tl.constexpr, KV: tl.constexpr, G: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
    BV: tl.constexpr, BD: tl.constexpr, PARTIALS: tl.constexpr,
):
    worker = tl.program_id(1)
    batch = worker // KV
    kv_head = worker % KV
    tile = tl.program_id(0)
    col = tile * BV + tl.arange(0, BV)
    dim = tl.arange(0, BD)
    safe, valid = _load_slots(Slots, batch, col, count, pages, SB, SV, PS)
    # The tile is read once and shared by every query head in this KV group.
    key = _load_keys(K, safe, valid, kv_head, dim, KP, KS, KH, KD, D, PS)
    for group in tl.static_range(G):
        head = kv_head * G + group
        score = _head_logits(Q, key, batch, head, dim, valid, scale, QB, QH, QD, D)
        row = (batch * H + head).to(tl.int64)
        if PARTIALS:
            peak = tl.max(score, 0)
            safe_peak = tl.where(peak == -float("inf"), 0., peak)
            mass = tl.sum(tl.exp(score - safe_peak), 0)
            tl.store(Out + row * 2 * tiles + tile, peak)
            tl.store(Out + row * 2 * tiles + tiles + tile, mass)
        else:
            tl.store(Out + row * count + col, score, mask=col < count)


@triton.jit(do_not_specialize=["tiles"])
def _route_normalizers(Partials, Norms, tiles, BT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.arange(0, BT)
    base = row * 2 * tiles + tile
    peak = tl.load(Partials + base, mask=tile < tiles, other=-float("inf"))
    mass = tl.load(Partials + base + tiles, mask=tile < tiles, other=0.)
    maximum = tl.max(peak, 0)
    safe = tl.where(maximum == -float("inf"), 0., maximum)
    total = tl.sum(mass * tl.exp(peak - safe), 0)
    tl.store(Norms + row * 2, maximum)
    tl.store(Norms + row * 2 + 1, total)


@triton.jit(do_not_specialize=["count", "pages", "SB"])
def _paged_visual_scores(
    Q, K, Slots, Norms, Out, count, pages, scale,
    QB: tl.constexpr, QH: tl.constexpr, QD: tl.constexpr,
    KP: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr, KD: tl.constexpr,
    SB, SV: tl.constexpr,
    H: tl.constexpr, KV: tl.constexpr, G: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
    BV: tl.constexpr, BD: tl.constexpr,
):
    batch = tl.program_id(1)
    col = tl.program_id(0) * BV + tl.arange(0, BV)
    dim = tl.arange(0, BD)
    safe, valid = _load_slots(Slots, batch, col, count, pages, SB, SV, PS)
    scores = tl.full((BV,), 0., tl.float32)
    for kv_head in range(KV):
        key = _load_keys(K, safe, valid, kv_head, dim, KP, KS, KH, KD, D, PS)
        for group in tl.static_range(G):
            head = kv_head * G + group
            score = _head_logits(Q, key, batch, head, dim, valid, scale, QB, QH, QD, D)
            row = (batch * H + head).to(tl.int64)
            peak = tl.load(Norms + row * 2)
            mass = tl.load(Norms + row * 2 + 1)
            weight = tl.exp(score - tl.where(mass > 0., peak, 0.)) / tl.where(mass > 0., mass, 1.)
            # Invalid floating inputs trigger the materialized ranking fallback.
            scores += tl.where(mass > 0., weight, mass)
    tl.store(Out + batch.to(tl.int64) * count + col, tl.where(valid, scores / H, -float("inf")), mask=col < count)


def _route_geometry(query, key_pages, slots):
    batch, heads, dim = query.shape
    pages, page_size, kv_heads, key_dim = key_pages.shape
    if (not query.is_cuda or query.device != key_pages.device or query.device != slots.device
            or query.dtype != key_pages.dtype or heads % kv_heads or dim != key_dim
            or slots.ndim != 2 or slots.size(0) != batch or slots.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Incompatible target query, paged keys or visual slot indices.")
    return batch, heads, dim, pages, page_size, kv_heads


def paged_visual_logits(query, key_pages, slots, scale):
    batch, heads, dim, pages, page_size, kv_heads = _route_geometry(query, key_pages, slots)
    count = slots.size(1)
    output = torch.empty((batch, heads, count), dtype=torch.float32, device=query.device)
    if not output.numel():
        return output
    tile = 32
    with torch.cuda.device(query.device):
        _paged_logits[(triton.cdiv(count, tile), batch * kv_heads)](
            query, key_pages, slots, output, count, pages, float(scale), 0,
            *query.stride(), *key_pages.stride(), *slots.stride(),
            H=heads, KV=kv_heads, G=heads // kv_heads, D=dim, PS=page_size,
            BV=tile, BD=triton.next_power_of_2(dim), PARTIALS=False, num_warps=4,
        )
    return output


def paged_visual_scores(query, key_pages, slots, scale):
    """Reduce per-head visual softmax directly to [B,L] float32 scores."""
    batch, heads, dim, pages, page_size, kv_heads = _route_geometry(query, key_pages, slots)
    count = slots.size(1)
    output = torch.empty((batch, count), dtype=torch.float32, device=query.device)
    if not output.numel():
        return output
    tile = 32
    tiles = triton.cdiv(count, tile)
    partials = output.new_empty((batch, heads, 2, tiles))
    norms = output.new_empty((batch, heads, 2))
    strides = (*query.stride(), *key_pages.stride(), *slots.stride())
    geometry = dict(H=heads, KV=kv_heads, G=heads // kv_heads, D=dim, PS=page_size,
                    BV=tile, BD=triton.next_power_of_2(dim), num_warps=4)
    with torch.cuda.device(query.device):
        _paged_logits[(tiles, batch * kv_heads)](
            query, key_pages, slots, partials, count, pages, float(scale), tiles, *strides, PARTIALS=True, **geometry,
        )
        _route_normalizers[(batch * heads,)](partials, norms, tiles, triton.next_power_of_2(tiles), num_warps=4)
        _paged_visual_scores[(tiles, batch)](
            query, key_pages, slots, norms, output, count, pages, float(scale), *strides, **geometry,
        )
    return output


@triton.jit(do_not_specialize=["rows", "pages", "sinks"])
def _page_envelopes(
    Keys, Slots, Minimum, Maximum, rows, pages, sinks,
    KP: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr, KD: tl.constexpr,
    SV: tl.constexpr, H: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr, BLOCK_CHANNELS: tl.constexpr,
):
    page = tl.program_id(0)
    visual = page * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    channel = tl.program_id(1) * BLOCK_CHANNELS + tl.arange(0, BLOCK_CHANNELS)
    safe, valid = _load_slots(Slots, 0, visual, rows, pages.to(tl.int64), 0, SV, PS)
    valid = valid & (visual >= sinks)
    offset = ((safe[:, None] // PS) * KP + (safe[:, None] % PS) * KS
              + (channel[None, :] // D) * KH + (channel[None, :] % D) * KD)
    mask = valid[:, None] & (channel[None, :] < H * D)
    values = tl.load(Keys + offset, mask=mask, other=0).to(tl.float32)
    minimum = tl.min(tl.where(mask, values, float("inf")), axis=0)
    maximum = tl.max(tl.where(mask, values, -float("inf")), axis=0)
    has_values = tl.sum(valid.to(tl.int32), axis=0) > 0
    has_nan = tl.sum((mask & (values != values)).to(tl.int32), axis=0) > 0
    minimum = tl.where(has_nan, float("nan"), tl.where(has_values, minimum, 0))
    maximum = tl.where(has_nan, float("nan"), tl.where(has_values, maximum, 0))
    store = page * H * D + channel
    tl.store(Minimum + store, minimum, mask=channel < H * D)
    tl.store(Maximum + store, maximum, mask=channel < H * D)


def build_page_envelopes_triton(key_pages, slots, *, page_size, sink_tokens=0):
    """Reduce logical visual pages from a strided [page, slot, head, dim] KV view."""
    if (key_pages.ndim != 4 or not key_pages.is_cuda or not key_pages.is_floating_point()
            or slots.ndim != 1 or slots.device != key_pages.device
            or slots.dtype not in (torch.int32, torch.int64)
            or page_size not in (32, 64) or sink_tokens < 0):
        raise ValueError("Expected CUDA paged keys and integral visual slots for logical pages of 32 or 64 rows.")
    pages, physical_page_size, heads, dim = key_pages.shape
    if not pages or not physical_page_size or not heads or not dim:
        raise ValueError("Expected a nonempty physical key pool.")
    logical_pages = triton.cdiv(slots.numel(), page_size)
    minimum = key_pages.new_empty((logical_pages, heads, dim))
    maximum = torch.empty_like(minimum)
    if logical_pages:
        channels = 32
        with torch.cuda.device(key_pages.device):
            _page_envelopes[(logical_pages, triton.cdiv(heads * dim, channels))](
                key_pages, slots, minimum, maximum, slots.numel(), pages,
                min(sink_tokens, slots.numel()), *key_pages.stride(), slots.stride(0),
                H=heads, D=dim, PS=physical_page_size, BLOCK_ROWS=page_size,
                BLOCK_CHANNELS=channels, num_warps=4,
            )
    return minimum, maximum
