"""Tiled Triton reduction for frozen heads, including non-power-of-two vocabularies."""

import torch
import triton
import triton.language as tl


@triton.jit
def _tile_stats(X, MAXIMUM, SUMEXP, ARGMAX, V: tl.constexpr, T: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * V + col, mask=col < V, other=-float("inf")).to(tl.float32)
    maximum = tl.max(x, axis=0)
    dest = row * T + tile
    tl.store(MAXIMUM + dest, maximum)
    tl.store(SUMEXP + dest, tl.sum(tl.exp(x - maximum), axis=0))
    tl.store(ARGMAX + dest, tl.min(tl.where(x == maximum, col, V), axis=0))


@triton.jit
def _finalize(
    X,
    LABEL,
    MAXIMUM,
    SUMEXP,
    ARGMAX,
    ROWMAX,
    INV_SUM,
    NLL,
    PRED,
    V: tl.constexpr,
    T: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    t = tl.arange(0, WIDTH)
    m = tl.load(MAXIMUM + row * T + t, mask=t < T, other=-float("inf"))
    s = tl.load(SUMEXP + row * T + t, mask=t < T, other=0.0)
    idx = tl.load(ARGMAX + row * T + t, mask=t < T, other=V)
    maximum = tl.max(m, axis=0)
    denom = tl.sum(tl.exp(m - maximum) * s, axis=0)
    label = tl.load(LABEL + row)
    valid = (label >= 0) & (label < V)
    target = tl.load(X + row * V + label, mask=valid, other=float("nan")).to(tl.float32)
    tl.store(ROWMAX + row, maximum)
    tl.store(INV_SUM + row, 1.0 / denom)
    tl.store(NLL + row, (maximum - target) + tl.log(denom))
    tl.store(PRED + row, tl.min(tl.where(m == maximum, idx, V), axis=0))


@triton.jit
def _overwrite_grad(X, LABEL, MAXIMUM, INV_SUM, W, V: tl.constexpr, BLOCK: tl.constexpr):
    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * V + col, mask=col < V, other=-float("inf")).to(tl.float32)
    prob = tl.exp(x - tl.load(MAXIMUM + row)) * tl.load(INV_SUM + row)
    grad = (prob - (col == tl.load(LABEL + row)).to(tl.float32)) * tl.load(W + row)
    tl.store(X + row * V + col, grad, mask=col < V)


def score_cuda(logits, labels, coefficients, *, fp32_nll=False):
    rows, vocab = logits.shape
    block = 1024
    tiles = triton.cdiv(vocab, block)
    stats = torch.empty((2, rows, tiles), device=logits.device, dtype=torch.float32)
    maxima, sums = stats.unbind(0)
    arg = torch.empty((rows, tiles), device=logits.device, dtype=torch.int32)
    normalizers = torch.empty((2, rows), device=logits.device, dtype=torch.float32)
    rowmax, inv_sum = normalizers.unbind(0)
    nll = logits.new_empty(rows, dtype=torch.float32 if fp32_nll else logits.dtype)
    pred = torch.empty_like(labels)
    with torch.cuda.device(logits.device):
        _tile_stats[(rows, tiles)](logits, maxima, sums, arg, vocab, tiles, block)
        _finalize[(rows,)](
            logits,
            labels,
            maxima,
            sums,
            arg,
            rowmax,
            inv_sum,
            nll,
            pred,
            vocab,
            tiles,
            triton.next_power_of_2(tiles),
        )
        if coefficients is not None:
            _overwrite_grad[(rows, tiles)](logits, labels, rowmax, inv_sum, coefficients, vocab, block)
    return nll, pred
