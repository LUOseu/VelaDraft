import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding, apply_rotary_pos_emb

from vlm_dflash.dflash.post_attention_value_bridge import PostAttentionValueBridge
from vlm_dflash.serving.shared_visual_kv import shared_visual_kv_attention


@torch.inference_mode()
def test_visual_lse_bias_reweights_only_the_visual_partition_per_query_head():
    random = torch.Generator().manual_seed(91)

    def rows(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=random)

    q, q_visual = rows(2, 4, 2, 8), rows(2, 4, 2, 8)
    key, value = rows(2, 3, 2, 8), rows(2, 3, 2, 8)
    local_key, local_value = rows(2, 1, 2, 8), rows(2, 1, 2, 8)
    slots = torch.tensor([[0, 2, 3], [-1, -1, -1]])
    visibility = torch.tensor([[[True, False], [True, True]], [[False, False], [True, True]]])
    bridge = PostAttentionValueBridge("per_head", 4, 8, 32, visual_lse_bias=True).double()
    assert bridge.key_bridge is None
    assert torch.count_nonzero(bridge.visual_lse_bias) == 0
    args = (q, key, value, slots, local_key, local_value)
    opts = dict(visual_query=q_visual, local_visibility=visibility, visual_logit_bias=0.4, return_components=True)
    baseline = shared_visual_kv_attention(*args, **opts)
    torch.testing.assert_close(shared_visual_kv_attention(*args, **opts, visual_lse_bias=bridge.visual_lse_bias),
                               baseline, atol=0, rtol=0)
    bridge.visual_lse_bias.copy_(torch.tensor([-3., 0.5, 3., -0.5], dtype=q.dtype))
    actual = shared_visual_kv_attention(*args, **opts, visual_lse_bias=bridge.visual_lse_bias)

    visual_key, visual_value = (pool.flatten(0, 1)[slots[0]].repeat_interleave(2, dim=1) for pool in (key, value))
    visual_scores = torch.einsum("hqd,khd->hqk", q_visual[0], visual_key) / 8**0.5
    local_scores = torch.einsum("hqd,jkd->hqk", q[0], local_key[0]) / 8**0.5
    local_scores = local_scores.masked_fill(~visibility[0], -torch.inf)
    lse = torch.stack((local_scores.logsumexp(-1),
                       visual_scores.logsumexp(-1) + 0.4 + bridge.visual_lse_bias[:, None]), -1)
    local_mass, visual_mass = lse.softmax(-1).unbind(-1)
    local_average = local_scores.softmax(-1) @ local_value[0]
    visual_average = torch.einsum("hqk,khd->hqd", visual_scores.softmax(-1), visual_value)
    torch.testing.assert_close(actual[0][0], local_mass[..., None] * local_average, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual[1][0], visual_mass[..., None] * visual_average, atol=1e-12, rtol=1e-12)
    assert torch.count_nonzero(actual[1][1]) == 0
    torch.testing.assert_close(actual[0][1], baseline[0][1], atol=0, rtol=0)


def test_complex_key_bridge_commutes_with_native_interleaved_mrope():
    random = torch.Generator().manual_seed(13)
    heads, dim = 32, 128
    bridge = PostAttentionValueBridge("cross_head", heads, dim, 16, key_bridge=True).double()
    assert bridge.visual_lse_bias is None
    assert bridge.key_bridge.numel() == 4096
    query = torch.randn(1, 5, heads, dim, dtype=torch.float64, generator=random)
    key = torch.randn(1, 7, heads, dim, dtype=torch.float64, generator=random)
    torch.testing.assert_close(bridge.transform_visual_query(query), query, atol=0, rtol=0)
    with torch.no_grad():
        bridge.key_bridge.copy_(torch.randn(bridge.key_bridge.shape, dtype=torch.float64, generator=random))

    config = Qwen3VLTextConfig(head_dim=dim, rope_scaling={"rope_type": "default", "mrope_section": [24, 20, 20]})
    rotary = Qwen3VLTextRotaryEmbedding(config)
    query_positions = torch.tensor([[[13, 17, 21, 22, 26]], [[4, 5, 5, 6, 7]], [[1, 7, 3, 11, 12]]])
    key_positions = torch.tensor([[[1, 2, 3, 4, 5, 6, 7]], [[0, 0, 0, 1, 1, 1, 2]], [[0, 1, 2, 0, 1, 2, 0]]])

    def rotate(rows, positions):
        return apply_rotary_pos_emb(rows, rows, *rotary(rows, positions), unsqueeze_dim=2)[0]

    def mix_keys(rows):
        real, imaginary = bridge.key_bridge.unbind(-1)
        real_key, imaginary_key = rows.chunk(2, dim=-1)
        return torch.cat((real * real_key - imaginary * imaginary_key,
                          imaginary * real_key + real * imaginary_key), dim=-1)

    rotated_query, rotated_key = rotate(query, query_positions), rotate(key, key_positions)
    torch.testing.assert_close(mix_keys(rotated_key), rotate(mix_keys(key), key_positions), atol=2e-14, rtol=2e-14)
    transformed_query = bridge.transform_visual_query(rotated_query)
    torch.testing.assert_close(transformed_query, rotate(bridge.transform_visual_query(query), query_positions),
                               atol=2e-14, rtol=2e-14)
    actual = torch.einsum("bqhd,bkhd->bhqk", transformed_query, rotated_key)
    expected = torch.einsum("bqhd,bkhd->bhqk", rotated_query, rotate(mix_keys(key), key_positions))
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
