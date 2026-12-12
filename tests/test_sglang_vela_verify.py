"""Check native verifier addressing, causal suffix visibility, and graph replay."""
import itertools

import pytest
import torch

pytest.importorskip("triton")

from vlm_dflash.serving._sglang_splitkv_verify import VerifyScratch
from vlm_dflash.serving._sglang_vela_verify_triton import VerifyLaunch, choose_launch, verify_attention


def test_launch_occupancy_and_bounds():
    for batch, expected in ((1, 32), (4, 8), (8, 4)):
        settings = choose_launch(batch, 8, 65536, 84, 4, 8)
        assert settings.splits == expected
        assert batch * 8 * settings.splits >= 2 * 84
    assert choose_launch(1, 8, 1, 84, 4, 8).splits == 1


def reference(q, keys, values, widths, prefixes, logit_cap=0.0):
    answers = []
    for qr, kr, vr, count, prefix in zip(q.split(widths), keys, values, widths, prefixes, strict=True):
        group = qr.shape[1] // kr.shape[1]
        kr = kr.repeat_interleave(group, dim=1).float()
        vr = vr.repeat_interleave(group, dim=1).float()
        scores = torch.einsum("qhd,khd->hqk", qr.float(), kr) * qr.shape[-1] ** -0.5
        if logit_cap:
            scores = logit_cap * torch.tanh(scores / logit_cap)
        causal = torch.arange(kr.shape[0], device=q.device)[None, :] <= (
            prefix + torch.arange(count, device=q.device)[:, None]
        )
        scores.masked_fill_(~causal, -torch.inf)
        answers.append(torch.einsum("hqk,khd->qhd", scores.softmax(dim=-1), vr))
    return torch.cat(answers)


def fixture(widths, prefixes, page_size, layout, separate_suffix=False, logit_cap=0.0):
    device = "cuda"
    rng = torch.Generator(device=device).manual_seed(270)
    entries = sum(p + w for w, p in zip(widths, prefixes, strict=True))
    n_pages = (entries + page_size - 1) // page_size
    shape = (n_pages, page_size, 8, 128)
    k = torch.randn(shape, dtype=torch.bfloat16, generator=rng, device=device)
    v = torch.randn(shape, dtype=k.dtype, generator=rng, device=device).mul_(0.25)
    q = torch.randn((sum(widths), 32, 128), dtype=k.dtype, device=device, generator=rng)
    sizes = [p + w for p, w in zip(prefixes, widths, strict=True)]
    pages = torch.randperm(n_pages, generator=rng, device=device)
    addresses = (pages[:, None] * page_size + torch.arange(page_size, device=device)).flatten()[:entries]
    addresses = addresses.split(sizes)
    keys = [k.flatten(0, 1).index_select(0, index) for index in addresses]
    values = [v.flatten(0, 1).index_select(0, index) for index in addresses]
    if layout == "hnd":
        k, v = k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
    if page_size == 1:
        axis = 1 if layout == "nhd" else 2
        k, v = k.squeeze(axis), v.squeeze(axis)
        if layout == "hnd":
            k, v = k.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous()
    options = {"max_width": max(widths), "max_kv_len": max(sizes), "page_size": page_size, "kv_layout": layout,
               "logit_cap": logit_cap}
    if separate_suffix:
        options["k_extend"] = torch.cat([key[p:] for key, p in zip(keys, prefixes, strict=True)])
        options["v_extend"] = torch.cat([val[p:] for val, p in zip(values, prefixes, strict=True)])
        locations = [idx[:p] for idx, p in zip(addresses, prefixes, strict=True)]
        counts = prefixes
    else:
        locations = addresses
        counts = sizes
    qo = torch.tensor([0, *itertools.accumulate(widths)], dtype=torch.int32, device=device)
    kv = torch.tensor([0, *itertools.accumulate(counts)], dtype=torch.int32, device=device)
    indices = torch.cat(locations)
    return q, k, v, qo, kv, indices, options, reference(q, keys, values, widths, prefixes, logit_cap)


@pytest.fixture(autouse=True)
def strict_fp32_matmul():
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(old)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "page_size,layout,separate_suffix,widths,prefixes,logit_cap",
    [
        (1, "nhd", False, [8, 8], [137, 191], 0.0),
        (1, "hnd", True, [4, 4], [1024, 129], 12.0),
        (16, "nhd", True, [8, 4, 2, 1], [0, 257, 191, 1024], 0.0),
        (16, "hnd", False, [8, 4, 2, 1], [128, 1007, 32, 223], 0.0),
    ],
)
def test_verify_causal_layouts(page_size, layout, separate_suffix, widths, prefixes, logit_cap):
    q, k, v, qo, kv, indices, options, expected = fixture(
        widths, prefixes, page_size, layout, separate_suffix, logit_cap
    )
    output = torch.empty_like(q)
    verify_attention(q, k, v, output, qo, kv, indices, config=VerifyLaunch(8, 32, 4, 2), **options)
    torch.testing.assert_close(output.float(), expected, atol=3e-3, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph")
@pytest.mark.parametrize("widths", ([8, 8, 8, 8], [8, 4, 2, 1], [8, 4, 2, 15]))
def test_verify_graph_reads_live_ragged_metadata(widths):
    prefixes = [128, 333, 256, 1024]
    q, k, v, qo, kv, indices, options, expected = fixture(widths, prefixes, 16, "hnd", True)
    output = torch.empty_like(q)
    scratch = VerifyScratch()
    verify_attention(q, k, v, output, qo, kv, indices, scratch=scratch, **options)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        verify_attention(q, k, v, output, qo, kv, indices, scratch=scratch, **options)
    scratch.reserve(q.numel() * 64 + 1, q.numel() * 2, device=q.device, capturing=False)
    assert scratch.retained_graph_buffers == 1
    graph.replay()
    torch.testing.assert_close(output.float(), expected, atol=3e-3, rtol=0.0)
    # Captured addresses and capacities remain fixed when both width and prefix
    # metadata change. Repartition the same number of query rows.
    new_widths = widths[1:] + widths[:1]
    new_prefixes = prefixes[1:] + prefixes[:1]
    new_q, new_k, new_v, new_qo, new_kv, new_indices, new_options, expected = fixture(
        new_widths, new_prefixes, 16, "hnd", True
    )
    for destination, source in (
        (q, new_q), (k, new_k), (v, new_v), (qo, new_qo), (kv, new_kv), (indices, new_indices),
        (options["k_extend"], new_options["k_extend"]), (options["v_extend"], new_options["v_extend"]),
    ):
        destination.copy_(source)
    graph.replay()
    torch.testing.assert_close(output.float(), expected, atol=3e-3, rtol=0.0)
