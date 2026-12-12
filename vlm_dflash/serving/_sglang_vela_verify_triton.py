"""CUDA split-KV target verification over SGLang token-addressed KV storage."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class VerifyLaunch:
    splits: int
    bn: int
    warps: int
    stages: int
    bm: int | None = None


def choose_launch(batch, kv_heads, max_length, sm_count, group, width):
    """Use enough sequence partitions to fill the device without tiny splits."""
    if min(batch, kv_heads, max_length, sm_count, group, width) < 1:
        raise ValueError("Verify launch dimensions must be positive.")
    resident = triton.cdiv(2 * sm_count, batch * kv_heads)
    splits = min(64, triton.next_power_of_2(resident), max(1, triton.cdiv(max_length, 256)))
    return VerifyLaunch(splits, 64, 4, 3)


@triton.jit
def _attend(query, key, value, visible, peak, normalizer, accum, scale, LOGIT_CAP: tl.constexpr):
    scores = tl.dot(query, tl.trans(key)) * scale
    if LOGIT_CAP > 0:
        x = 2.0 * scores / LOGIT_CAP
        scores = LOGIT_CAP * (2.0 * tl.sigmoid(x) - 1.0)
    scores = tl.where(visible, scores * 1.4426950408889634, -float("inf"))
    next_peak = tl.maximum(peak, tl.max(scores, axis=1))
    safe_peak = tl.where(next_peak == -float("inf"), 0.0, next_peak)
    rescale = tl.exp2(peak - safe_peak)
    weights = tl.exp2(scores - safe_peak[:, None])
    normalizer = normalizer * rescale + tl.sum(weights, axis=1)
    accum = tl.dot(weights.to(value.dtype), value, accum * rescale[:, None])
    return next_peak, normalizer, accum


@triton.jit
def _verify(
    Q, K, V, EK, EV, QueryPtr, KVPtr, Locations, Parts, Stats, Output, scale,
    QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
    KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr, KS3: tl.constexpr,
    VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr, VS3: tl.constexpr,
    EKS0: tl.constexpr, EKS1: tl.constexpr, EKS2: tl.constexpr,
    EVS0: tl.constexpr, EVS1: tl.constexpr, EVS2: tl.constexpr,
    OS0: tl.constexpr, OS1: tl.constexpr, OS2: tl.constexpr,
    PS: tl.constexpr, QH: tl.constexpr, GROUP: tl.constexpr, WIDTH: tl.constexpr,
    D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
    SPLITS: tl.constexpr, STAGES: tl.constexpr, LOGIT_CAP: tl.constexpr,
    SEPARATE_SUFFIX: tl.constexpr,
):
    split = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    q_start = tl.load(QueryPtr + batch)
    width = tl.load(QueryPtr + batch + 1) - q_start
    kv_start = tl.load(KVPtr + batch)
    kv_count = tl.load(KVPtr + batch + 1) - kv_start
    if SEPARATE_SUFFIX:
        prefix = kv_count
    else:
        prefix = kv_count - width

    row = tl.arange(0, BM)
    q_idx = row // GROUP
    q_head = head * GROUP + row % GROUP
    q_row = q_start + q_idx
    q_valid = q_idx < width
    d = tl.arange(0, BD)
    q = tl.load(Q + q_row[:, None] * QS0 + q_head[:, None] * QS1 + d[None, :] * QS2,
                q_valid[:, None] & (d[None, :] < D), 0)

    peak = tl.full((BM,), -float("inf"), tl.float32)
    normalizer = tl.full((BM,), 0.0, tl.float32)
    accum = tl.full((BM, BD), 0.0, tl.float32)

    tiles = tl.cdiv(kv_count, BN)
    tiles_per_split = tl.maximum(tl.cdiv(tiles, SPLITS), 1)
    first = split * tiles_per_split
    last = tl.minimum(first + tiles_per_split, tiles)
    column = tl.arange(0, BN)
    for tile in tl.range(first, last, num_stages=STAGES):
        key_idx = tile * BN + column
        live = key_idx < kv_count
        location = tl.load(Locations + kv_start + key_idx, live, 0).to(tl.int64)
        page = location // PS
        row_in_page = location % PS
        k_offsets = page[:, None] * KS0 + row_in_page[:, None] * KS1 + head * KS2 + d[None, :] * KS3
        v_offsets = page[:, None] * VS0 + row_in_page[:, None] * VS1 + head * VS2 + d[None, :] * VS3
        mask = live[:, None] & (d[None, :] < D)
        key = tl.load(K + k_offsets, mask, 0)
        value = tl.load(V + v_offsets, mask, 0)
        if SEPARATE_SUFFIX:
            visible = q_valid[:, None] & live[None, :]
        else:
            visible = (q_valid[:, None] & live[None, :]
                       & (key_idx[None, :] <= prefix + q_idx[:, None]))
        peak, normalizer, accum = _attend(q, key, value, visible, peak, normalizer, accum, scale, LOGIT_CAP)

    if SEPARATE_SUFFIX:
        # The suffix is issued only by the final active prefix partition. It
        # remains directly addressable when the cache write uses paged storage.
        if split == tl.maximum(tiles - 1, 0) // tiles_per_split:
            candidate = column < width
            k_offsets = (q_start + column[:, None]) * EKS0 + head * EKS1 + d[None, :] * EKS2
            v_offsets = (q_start + column[:, None]) * EVS0 + head * EVS1 + d[None, :] * EVS2
            mask = candidate[:, None] & (d[None, :] < D)
            key = tl.load(EK + k_offsets, mask, 0)
            value = tl.load(EV + v_offsets, mask, 0)
            visible = q_valid[:, None] & candidate[None, :] & (column[None, :] <= q_idx[:, None])
            peak, normalizer, accum = _attend(q, key, value, visible, peak, normalizer, accum, scale, LOGIT_CAP)

    output_mask = q_valid[:, None] & (d[None, :] < D)
    if SPLITS == 1:
        denom = tl.where(normalizer > 0, normalizer, 1.0)
        offsets = q_row[:, None] * OS0 + q_head[:, None] * OS1 + d[None, :] * OS2
        tl.store(Output + offsets, accum / denom[:, None], output_mask)
    else:
        offset = (q_row * QH + q_head) * SPLITS + split
        tl.store(Parts + offset[:, None] * D + d[None, :], accum, output_mask)
        tl.store(Stats + offset * 2, peak, q_valid)
        tl.store(Stats + offset * 2 + 1, normalizer, q_valid)


@triton.jit
def _merge(
    Parts, Stats, QueryPtr, Output,
    QH: tl.constexpr, WIDTH: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
    SS: tl.constexpr, SPLITS: tl.constexpr,
    OS0: tl.constexpr, OS1: tl.constexpr, OS2: tl.constexpr,
):
    worker = tl.program_id(0)
    row = worker // QH
    head = worker % QH
    batch = row // WIDTH
    query = row % WIDTH
    first = tl.load(QueryPtr + batch)
    last = tl.load(QueryPtr + batch + 1)
    q_row = first + query
    if q_row < last:
        split = tl.arange(0, SS)
        d = tl.arange(0, BD)
        offset = (q_row * QH + head) * SPLITS + split
        peak = tl.load(Stats + offset * 2, split < SPLITS, -float("inf"))
        mass = tl.load(Stats + offset * 2 + 1, split < SPLITS, 0.0)
        global_peak = tl.max(peak, axis=0)
        rescale = tl.exp2(peak - tl.where(global_peak == -float("inf"), 0.0, global_peak))
        denominator = tl.sum(mass * rescale, axis=0)
        value = tl.load(Parts + offset[:, None] * D + d[None, :],
                        (split[:, None] < SPLITS) & (d[None, :] < D), 0.0)
        result = tl.sum(value * rescale[:, None], axis=0) / tl.where(denominator > 0, denominator, 1.0)
        tl.store(Output + q_row * OS0 + head * OS1 + d * OS2, result, d < D)


def _pool_geometry(pool, page_size, layout):
    if pool.ndim == 3:
        token, head = (0, 1) if layout == "nhd" else (1, 0)
        return pool.shape[head], (pool.stride(token), 0, pool.stride(head), pool.stride(2)), 1
    if pool.ndim != 4:
        raise ValueError("Expected a token or page-addressed KV pool.")
    token, head = (1, 2) if layout == "nhd" else (2, 1)
    if pool.shape[token] != page_size:
        raise ValueError("Page dimension does not match page_size.")
    return pool.shape[head], (pool.stride(0), pool.stride(token), pool.stride(head), pool.stride(3)), page_size


def verify_attention(
    q, k_buffer, v_buffer, o, qo_indptr, kv_indptr, kv_indices, *, max_width, max_kv_len,
    page_size=1, kv_layout="nhd", k_extend=None, v_extend=None, sm_scale=None, logit_cap=0.0,
    config=None, scratch=None,
):
    """Write causal verification output in-place for packed query rows.

    Each slot in kv_indices is a physical token location. With k_extend/v_extend
    supplied, the CSR metadata covers the committed prefix and the candidate K/V
    follows qo_indptr. Otherwise, each CSR segment is the full prefix + candidate
    sequence. The final width positions of that sequence are causal by query row.
    Only host shape hints influence launch selection during CUDA graph capture.
    """
    if (q.ndim != 3 or q.shape != o.shape or q.device.type != "cuda"
            or q.dtype != torch.bfloat16 or o.dtype != q.dtype):
        raise ValueError("VelaVerify requires BF16 CUDA [rows, heads, head_dim] queries and output.")
    if kv_layout not in ("nhd", "hnd") or page_size < 1:
        raise ValueError("KV layout must be nhd or hnd with a positive page size.")
    rows, query_heads, dim = q.shape
    kv_heads, k_strides, ps = _pool_geometry(k_buffer, page_size, kv_layout)
    v_heads, v_strides, v_ps = _pool_geometry(v_buffer, page_size, kv_layout)
    if (not kv_heads or kv_heads != v_heads or ps != v_ps or query_heads % kv_heads or not 1 <= dim <= 256
            or k_buffer.shape[-1] != dim or v_buffer.shape[-1] != dim
            or k_buffer.dtype != q.dtype or v_buffer.dtype != q.dtype):
        raise ValueError("Incompatible VelaVerify Q/K/V geometry or dtype.")
    separate = k_extend is not None
    if separate != (v_extend is not None) or separate and any(
        tensor.shape != (rows, kv_heads, dim) or tensor.dtype != q.dtype for tensor in (k_extend, v_extend)
    ):
        raise ValueError("Provide both candidate K/V tensors with packed query row order.")
    batch = qo_indptr.numel() - 1
    if batch == 0:
        return
    if (batch < 0 or qo_indptr.ndim != 1 or qo_indptr.shape != kv_indptr.shape
            or kv_indices.ndim != 1 or not 1 <= max_width <= 32):
        raise ValueError("Expected matching row pointer vectors and a maximum query width of 1–32.")
    group = query_heads // kv_heads
    if config is None:
        config = choose_launch(batch, kv_heads, max_kv_len, torch.cuda.get_device_properties(q.device).multi_processor_count,
                               group, max_width)
    splits, bn = config.splits, config.bn
    bm = config.bm or max(16, triton.next_power_of_2(group * max_width))
    bd = max(16, triton.next_power_of_2(dim))
    if (not 1 <= splits <= 64 or bm < group * max_width or bn < max_width
            or bm not in (16, 32, 64) or bn not in (16, 32, 64, 128)):
        raise ValueError("Invalid VelaVerify launch tile or split count.")
    with torch.cuda.device(q.device):
        parts = stats = None
        if splits > 1:
            entries = rows * query_heads * splits
            if scratch is None:
                parts = torch.empty(entries * dim, dtype=torch.float32, device=q.device)
                stats = torch.empty(entries * 2, dtype=torch.float32, device=q.device)
            else:
                parts, stats = scratch.reserve(
                    entries * dim, entries * 2, device=q.device,
                    capturing=torch.cuda.is_current_stream_capturing(),
                )
        _verify[(splits, kv_heads, batch)](
            q, k_buffer, v_buffer, k_extend, v_extend, qo_indptr, kv_indptr, kv_indices, parts, stats, o,
            sm_scale if sm_scale is not None else dim**-0.5,
            *q.stride(), *k_strides, *v_strides, *(k_extend.stride() if separate else (0, 0, 0)),
            *(v_extend.stride() if separate else (0, 0, 0)), *o.stride(),
            PS=ps, QH=query_heads, GROUP=group, WIDTH=max_width, D=dim, BM=bm, BN=bn, BD=bd,
            SPLITS=splits, STAGES=config.stages, LOGIT_CAP=logit_cap, SEPARATE_SUFFIX=separate,
            num_warps=config.warps, num_stages=config.stages,
        )
        if splits > 1:
            _merge[(batch * max_width * query_heads,)](
                parts, stats, qo_indptr, o, query_heads, max_width, dim, bd, triton.next_power_of_2(splits),
                splits, *o.stride(), num_warps=4,
            )
