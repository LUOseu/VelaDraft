"""Exercise the native DFlash adapter using pinned-shaped CPU modules."""

import importlib
import sys
from dataclasses import replace
from functools import partial
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from vlm_dflash.serving._sglang_proposal_graph import ProposalGraph, ProposalGraphConfig
from vlm_dflash.serving.native_visual_kv import NativeVisualRound
from vlm_dflash.serving.sglang_worker import _ProposalRound


class _Linear(nn.Linear):
    def forward(self, rows):
        return super().forward(rows), None


def _rotary(positions, q, k):
    if positions.ndim == 2:
        assert positions.size(0) == 3
        torch.testing.assert_close(positions, positions[:1].expand_as(positions))
        positions = positions[0]
    return q + positions[:, None] * 0.2, k - positions[:, None] * 0.1


class _StockAttention(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.hidden_size = 8
        self.num_heads = 2
        self.num_kv_heads = 1
        self.head_dim = 4
        self.q_size = 8
        self.kv_size = 4
        self.scaling = 0.5
        self.use_table_qk_norm_rope = False
        self.use_gemma_norm = False
        self.v_scale = None
        self.qkv_proj = _Linear(8, 16, bias=False)
        self.o_proj = _Linear(8, 8, bias=False)
        self.q_norm = nn.RMSNorm(4, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(4, eps=config.rms_norm_eps)
        self.rotary_emb = _rotary


class _StockLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = self.attention_cls(config=config, layer_id=0)


class _StockModel(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList([self.decoder_layer_cls(config)])

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        with torch.no_grad():
            for key, value in weights:
                if key in params:
                    params[key].copy_(value)


def _qk_norm(q, k, q_norm, k_norm, head_dim, *, allow_inplace):
    return (
        q_norm(q.reshape(-1, head_dim)).reshape_as(q),
        k_norm(k.reshape(-1, head_dim)).reshape_as(k),
    )


@pytest.fixture
def native_model(monkeypatch):
    stubs = {
        "sglang.srt.layers.layernorm": {"RMSNorm": nn.RMSNorm},
        "sglang.srt.models.dflash": {
            "DFlashAttention": _StockAttention,
            "DFlashDecoderLayer": _StockLayer,
            "DFlashDraftModel": _StockModel,
        },
        "sglang.srt.models.registry": {"ModelRegistry": SimpleNamespace(models={})},
        "sglang.srt.models.utils": {"apply_qk_norm": _qk_norm},
    }
    for name, contents in stubs.items():
        stub = ModuleType(name)
        vars(stub).update(contents)
        monkeypatch.setitem(sys.modules, name, stub)
    name = "vlm_dflash.serving._sglang_pavb_model"
    try:
        yield importlib.import_module(name)
    finally:
        sys.modules.pop(name, None)


def _make_model(native_model, mode, separate, **score_extensions):
    settings = {"mode": mode, "target_layer_ids": [2], "separate_query": separate, **score_extensions}
    config = SimpleNamespace(
        dflash_config={"pavb": settings},
        vela_serve={"visual_target_layer_ids": [2]},
        num_hidden_layers=1,
        num_attention_heads=2,
        head_dim=4,
        hidden_size=8,
        rms_norm_eps=1e-6,
        attention_bias=False,
    )
    model_class = native_model.register_sglang_pavb()
    assert model_class.__name__ == "VelaPavbDFlashDraftModel"
    assert native_model.register_sglang_pavb() is model_class
    return model_class(config).double()


def test_native_loader_requires_trained_bridge_and_query_weights(native_model):
    model = _make_model(native_model, "cross_head", True)
    weights = {
        name: torch.randn_like(weight, dtype=torch.float32)
        for name, weight in model.named_parameters()
    }
    model.load_weights(weights.items())
    for name, weight in model.named_parameters():
        torch.testing.assert_close(weight, weights[name].to(weight))
    key = "layers.0.self_attn.pavb_query_norm.weight"
    del weights[key]
    with pytest.raises(ValueError, match="missing.*pavb_query_norm.weight"):
        model.load_weights(weights.items())


@pytest.mark.parametrize("mode,separate,score_extensions", [
    ("per_head", False, {}), ("cross_head", True, {}),
    ("per_head", False, {"key_bridge": True}), ("cross_head", True, {"visual_lse_bias": True}),
    ("cross_head", True, {"key_bridge": True, "visual_lse_bias": True}),
])
@torch.inference_mode()
def test_native_eager_and_graph_staging_use_joint_softmax(native_model, mode, separate, score_extensions):
    model = _make_model(native_model, mode, separate, **score_extensions)
    attn = model.layers[0].self_attn
    generator = torch.Generator().manual_seed(34)

    def random_tensor(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.float64)

    for param in attn.pavb.parameters():
        param.copy_(random_tensor(*param.shape))
    embeds = random_tensor(4, 8)
    key, value = (random_tensor(2, 2, 1, 4) for _ in range(2))
    prefix = random_tensor(2, 2, 1, 1, 4)
    requests = tuple(SimpleNamespace(chunks=[chunk[None]], text_tokens=1) for chunk in prefix)
    slots = torch.tensor([[2, 3], [-1, -1]])
    visible = torch.ones((2, 2, 3), dtype=torch.bool)
    pages = NativeVisualRound(((key, value),), slots, visible, _slots_resolved=True)
    proposal = _ProposalRound(pages, requests, torch.tensor([[-3], [0]]), 1, 2)
    local_positions = torch.tensor([5, 6, 2, 3])
    target_positions = torch.tensor([2, 3, 2, 3])
    positions = torch.stack((local_positions, target_positions)) if separate else local_positions
    attn.pavb_visual_rotary = _rotary
    with pytest.raises(ValueError, match="PAVB.*borrowed worker"):
        attn(positions, embeds, None)
    attn.borrowed_attention = partial(proposal.attend, 0, attention=attn)
    actual = attn(positions, embeds, None)

    packed = F.linear(embeds, attn.qkv_proj.weight)
    q, k, v = packed.split([8, 4, 4], dim=-1)
    q, k = _qk_norm(q, k, attn.q_norm, attn.k_norm, 4, allow_inplace=False)
    q, k = _rotary(local_positions, q, k)
    visual_q = q
    if separate:
        visual_q = attn.pavb_query_norm(attn.pavb_query(embeds).view(-1, 4)).view_as(q)
        visual_q = visual_q + target_positions[:, None] * 0.2
    expected = []
    for row in range(2):
        block = slice(2 * row, 2 * row + 2)
        selected = slots[row][slots[row] >= 0]
        local_k = torch.cat((prefix[row, 0, :, 0], k[block]))
        local_v = torch.cat((prefix[row, 1, :, 0], v[block]))
        visual_k = key.flatten(0, 1)[selected, 0]
        visual_v = value.flatten(0, 1)[selected, 0]
        local_logits = torch.einsum("qhd,ld->qhl", q[block].view(2, 2, 4), local_k)
        if score_extensions.get("key_bridge"):
            real, imaginary = attn.pavb.key_bridge.unbind(-1)
            x, y = visual_k[:, None].chunk(2, dim=-1)
            visual_keys = torch.cat((real * x - imaginary * y, imaginary * x + real * y), dim=-1)
            visual_logits = torch.einsum("qhd,vhd->qhv", visual_q[block].view(2, 2, 4), visual_keys)
        else:
            visual_logits = torch.einsum("qhd,vd->qhv", visual_q[block].view(2, 2, 4), visual_k)
        visual_logits = visual_logits * 0.5
        if score_extensions.get("visual_lse_bias"):
            visual_logits = visual_logits + attn.pavb.visual_lse_bias[:, None]
        weights = torch.cat((local_logits * 0.5, visual_logits), -1).softmax(-1)
        local = weights[..., :3] @ local_v
        visual = weights[..., 3:] @ visual_v
        if mode == "per_head":
            visual = torch.einsum("qhd,hde->qhe", visual, attn.pavb.head_matrix)
            expected.append(F.linear((local + visual).flatten(1), attn.o_proj.weight))
        else:
            expected.append(F.linear(local.flatten(1), attn.o_proj.weight)
                            + F.linear(visual.flatten(1), attn.pavb.output_projection.weight))
    torch.testing.assert_close(actual, torch.cat(expected))
    assert proposal.borrowed.pages[0][1].data_ptr() == value.data_ptr()

    graph = ProposalGraph(ProposalGraphConfig((2,), 1, 2), proposal, embeds, positions, model)
    # Both axes exactly fill staging here. Dynamic width masking needs CUDA.
    graph.borrowed = replace(graph.borrowed, active_widths=None)
    graph.stage(proposal, embeds, positions)
    attn.borrowed_attention = partial(graph.attend, 0, attention=attn)
    torch.testing.assert_close(attn(graph.positions, graph.embeds, None), actual)

    # A later scheduler round can update the positions and selected physical
    # slots while preserving the graph's input storage and target page views.
    staged_positions = graph.positions.data_ptr()
    moved_slots = slots.flip(0)
    moved = replace(proposal, borrowed=replace(pages, slots=moved_slots))
    graph.stage(moved, embeds, positions + 1)
    restaged = attn(graph.positions, graph.embeds, None)
    attn.borrowed_attention = partial(moved.attend, 0, attention=attn)
    torch.testing.assert_close(restaged, attn(positions + 1, embeds, None))
    assert graph.positions.data_ptr() == staged_positions
