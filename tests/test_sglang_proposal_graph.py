from types import SimpleNamespace as NS

import pytest
import torch

from vlm_dflash.serving._sglang_proposal_graph import ProposalGraph, ProposalGraphConfig
from vlm_dflash.serving._sglang_text_kv_pool import TextKVPool
from vlm_dflash.serving.native_visual_kv import NativeVisualRound


def test_default_proposal_graph_holds_long_video_text():
    config = ProposalGraphConfig.from_environment({"VELA_SGLANG_PROPOSAL_GRAPH_BATCHES": "1"})
    assert config.text_capacity == 4096
    assert config.fits(NS(requests=[object()], text_width=2528, borrowed=NS(slots=torch.empty((1, 1024)))))
    assert config.visual_capacity == 2048


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")
def test_pooled_graph_reads_reordered_text_slots_without_copying_kv():
    torch.manual_seed(183)
    batch, width, heads, head_dim = 2, 8, 2, 32
    attention = NS(num_heads=2 * heads, num_kv_heads=heads, head_dim=head_dim, scaling=head_dim**-0.5)

    def tensor(shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    pool = TextKVPool(80, layers=1, heads=heads, head_dim=head_dim)
    embeds = tensor((batch * width, attention.num_heads * head_dim))

    def allocate(counts):
        with pool.allocations(counts, like=embeds) as groups:
            for chunks in groups:
                for chunk in chunks:
                    chunk.copy_(tensor(chunk.shape))
            return groups

    groups = allocate((9, 7, 11))
    requests = [NS(chunks=groups[0] + groups[2], text_tokens=20),
                NS(chunks=groups[1], text_tokens=7)]
    visual = ((tensor((5, 16, heads, head_dim)), tensor((5, 16, heads, head_dim))),)
    slots = torch.tensor([[16, 32, 35], [41, 43, -1]], device="cuda")
    positions = torch.arange(batch * width, device="cuda")
    q = tensor((batch * width, attention.num_heads * head_dim))
    visual_q = torch.empty_like(q).copy_(q.roll(1, dims=-1))
    k = tensor((batch * width, heads * head_dim))
    v = tensor((batch * width, heads * head_dim))

    def proposal_for(entries, slot_ids, text_width):
        visibility = torch.stack([
            (torch.arange(text_width + width, device="cuda") < request.text_tokens) |
            (torch.arange(text_width + width, device="cuda") >= text_width)
            for request in entries
        ])
        borrowed = NativeVisualRound(visual, slot_ids, visibility[:, None].expand(-1, width, -1),
                                     _slots_resolved=True)
        return NS(requests=entries, block_size=width, text_width=text_width, borrowed=borrowed)

    plan = proposal_for(requests, slots, 20)
    draft = NS(layers=[NS(self_attn=attention)])
    config = ProposalGraphConfig((batch,), 64, 16)
    pooled = ProposalGraph(config, plan, embeds, positions, draft, text_pool=pool)
    dense = ProposalGraph(config, plan, embeds, positions, draft)
    assert pooled.local is None
    assert pooled.text_storage.data_ptr() == pool.storage.data_ptr()
    assert pooled.staging_bytes < dense.staging_bytes // 2

    def forward(graph):
        return graph.attend(0, q, k, v, attention, visual_query=visual_q, return_components=True)

    pooled.stage(plan, embeds, positions)
    dense.stage(plan, embeds, positions)
    torch.testing.assert_close(forward(pooled), forward(dense), atol=2e-3, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = forward(pooled)
    extra, = allocate((4,))
    requests[1].chunks += extra
    requests[1].text_tokens += 4
    moved = proposal_for(requests[::-1], slots.flip(0), 28)
    pooled.stage(moved, embeds, positions)
    dense.stage(moved, embeds, positions)
    graph.replay()
    torch.testing.assert_close(actual, forward(dense), atol=2e-3, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires NVIDIA CUDA")
def test_borrowed_attention_launch_uses_sm_occupancy_and_independent_overrides():
    from vlm_dflash.serving._shared_visual_kv_triton import _launch_parameters

    assert _launch_parameters(1, 84, 16, 160, None, None) == (16, 2)
    assert _launch_parameters(8, 84, 16, 160, None, None) == (1, 1)
    assert _launch_parameters(1, 84, 16, 4, None, None) == (1, 1)
    assert _launch_parameters(1, 84, 16, 160, 3, None) == (3, 2)
    assert _launch_parameters(1, 84, 16, 160, None, 1) == (16, 1)
