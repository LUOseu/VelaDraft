"""Compare resident-page bounds with the existing gathered reference."""

import pytest
import torch

from vlm_dflash.page_summary_route import VisualPageSummary
from vlm_dflash.serving._sglang_visual_route import _build_page_summary
from vlm_dflash.serving.native_visual_kv import _sglang_pages


@pytest.mark.parametrize("layout,physical", [("nhd", 1), ("nhd", 16), ("hnd", 1), ("hnd", 16)])
@pytest.mark.parametrize("width,sinks", [(32, 0), (64, 4), (32, 79)])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA",
))])
def test_page_envelopes_match_gathered_bounds(layout, physical, width, sinks, device):
    generator = torch.Generator().manual_seed(83)
    size = 192
    storage = torch.randn(size + physical, 3, 19, generator=generator, dtype=torch.bfloat16).to(device)
    pool = storage if layout == "nhd" else storage.unflatten(0, (-1, physical)).transpose(1, 2).contiguous()
    pages = _sglang_pages(pool, layout, size, physical)
    slots = torch.randperm(size, generator=generator)[:73].to(device) + physical
    positions = torch.arange(73, device=device, dtype=torch.long) * 3 + 1
    actual = _build_page_summary(pages, slots, positions, width, sinks)
    expected = VisualPageSummary.from_keys(storage[slots], positions, page_size=width, sink_tokens=sinks)
    assert torch.equal(actual.positions, positions)
    assert torch.equal(actual.minimum, expected.minimum)
    assert torch.equal(actual.maximum, expected.maximum)
