"""Compute grouped visual routing logits directly from resident KV pages."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["count", "pages", "SB"])
def _paged_logits(
    Q, K, Slots, Out, count, pages, scale,
    QB: tl.constexpr, QH: tl.constexpr, QD: tl.constexpr,
    KP: tl.constexpr, KS: tl.constexpr, KH: tl.constexpr, KD: tl.constexpr,
    SB, SV: tl.constexpr,
    H: tl.constexpr, KV: tl.constexpr, G: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
    BV: tl.constexpr, BD: tl.constexpr,
):
    worker = tl.program_id(1)
    batch = worker // KV
    kv_head = worker % KV
    col = tl.program_id(0) * BV + tl.arange(0, BV)
    dim = tl.arange(0, BD)
    slot = tl.load(Slots + batch * SB + col * SV, mask=col < count, other=-1).to(tl.int64)
    valid = (slot >= 0) & (slot < pages * PS)
    safe = tl.where(valid, slot, 0)
    # The tile is read once and shared by every query head in this KV group.
    key = tl.load(K + (safe[:, None] // PS) * KP + (safe[:, None] % PS) * KS + kv_head * KH
                  + dim[None, :] * KD, mask=valid[:, None] & (dim[None, :] < D), other=0).to(tl.float32)
    for group in tl.static_range(G):
        head = kv_head * G + group
        query = tl.load(Q + batch * QB + head * QH + dim * QD, mask=dim < D, other=0).to(tl.float32)
        score = tl.sum(key * query[None, :], axis=1) * scale
        tl.store(Out + (batch * H + head) * count + col, tl.where(valid, score, -float("inf")), mask=col < count)


def paged_visual_logits(query, key_pages, slots, scale):
    batch, heads, dim = query.shape
    pages, page_size, kv_heads, key_dim = key_pages.shape
    if (not query.is_cuda or query.device != key_pages.device or query.device != slots.device
            or query.dtype != key_pages.dtype or heads % kv_heads or dim != key_dim
            or slots.ndim != 2 or slots.size(0) != batch or slots.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Incompatible target query, paged keys or visual slot indices.")
    count = slots.size(1)
    output = torch.empty((batch, heads, count), dtype=torch.float32, device=query.device)
    if not output.numel():
        return output
    tile = 32
    with torch.cuda.device(query.device):
        _paged_logits[(triton.cdiv(count, tile), batch * kv_heads)](
            query, key_pages, slots, output, count, pages, float(scale),
            *query.stride(), *key_pages.stride(), *slots.stride(),
            H=heads, KV=kv_heads, G=heads // kv_heads, D=dim, PS=page_size,
            BV=tile, BD=triton.next_power_of_2(dim), num_warps=4,
        )
    return output
