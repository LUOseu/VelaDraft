import pytest
import torch


def test_uniform_routes_match_proxy_counts_sinks_and_causal_prefix():
    from scripts.benchmark_visual_routing_readout import plan_budget
    image = torch.tensor([[0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0]], dtype=torch.bool)
    a = torch.tensor([[8, 2, 12, 0, 8]])
    keep = torch.tensor([[1, 1, 1, 0, 1]], dtype=torch.bool)
    probe = {"probe_positions": torch.tensor([[1, 5, 10]]),
             "visual_topk_indices": torch.tensor([[[1, -1, -1, -1], [5, 2, 1, -1], [10, 9, 6, 5]]])}
    p = plan_budget(a, keep, image, probe, k=4, sinks=1, seed=91, sample_id="a")
    proxy, uniform = p["proxy_routes"], p["uniform_routes"]
    assert (proxy >= 0).sum(-1).tolist() == [[3, 1, 4, 0, 3]]
    assert torch.equal((proxy >= 0).sum(-1), (uniform >= 0).sum(-1))
    assert torch.equal(uniform, plan_budget(a, keep, image, probe, k=4, sinks=1, seed=91, sample_id="a")["uniform_routes"])
    assert torch.equal(uniform[0, 0], uniform[0, 4])
    for i in (0, 1, 2, 4):
        selected = uniform[0, i][uniform[0, i] >= 0]
        assert 1 in selected and (selected < a[0, i]).all() and image[0, selected].all()
        assert len(selected) == len(selected.unique())
    assert not (uniform[0, 3] >= 0).any()


def test_real_trainer_readout_freezes_anchors_and_reports_draft_only_prefix():
    from scripts.benchmark_visual_routing_readout import read_sample, summarize
    from tests.test_trainer_smoke import _tiny_module
    m = _tiny_module().eval()
    m.attention_backend = "vela_attn"
    g = torch.Generator().manual_seed(90)
    ids = torch.randint(4, 200, (1, 24), generator=g)
    image = torch.zeros_like(ids, dtype=torch.bool)
    image[:, 1:5] = True
    loss = torch.ones_like(ids, dtype=torch.float32); loss[:, :7] = 0
    batch = dict(input_ids=ids, hidden=torch.randn(1, 24, m.draft_model.fc.in_features, generator=g),
                 image_mask=image, loss_mask=loss, position3=torch.arange(24).view(1, 1, 24).expand(3, 1, -1),
                 probe_positions=torch.tensor([[6, 9, 15]]),
                 visual_topk_indices=torch.tensor([[[4, 3, 2, 1], [3, 4, 2, 1], [1, 2, 3, 4]]]))
    a = torch.tensor([[8, 15]]); keep = torch.ones_like(a, dtype=torch.bool)
    record = read_sample(m, batch, (a, keep), ks=[2, 4, 8], sinks=1, seed=23, sample_id="tiny", warmup=0, repeats=1)
    assert record["unavailable_k"] == {"8": "capture width 4"}
    arms = record["arms"]
    for name in ("full", "uniform_k4", "proxy_k4"):
        metrics = arms[name]["metrics"]
        assert metrics == arms["full"]["metrics"]
        assert metrics["prefix_draft_sum"] == metrics["prefix_with_bonus_sum"] - metrics["valid_blocks"]
        assert metrics["slot0_count"] == 2
        assert arms[name]["visual_rows"] == 8 and arms[name]["visual_pairs_per_query_head_per_layer"] == 8 * m.block_size
        assert arms[name]["raw"][0]["wall_ms"] > 0
    assert arms["proxy_k2"]["visual_rows"] == arms["uniform_k2"]["visual_rows"] == 4
    assert m.visual_top_k == 0
    summary = summarize([record, record]); pair = summary["arms"]["full"]
    assert pair["valid_tokens"] == 2 * arms["full"]["metrics"]["valid_tokens"]
    assert summary["paired"]["4"]["proxy_minus_uniform_prefix_per_valid_block"] == pytest.approx(0.)


@pytest.mark.parametrize("tied", [True, False])
def test_readout_moves_non_registered_frozen_head_and_embedding(tied):
    from scripts.benchmark_visual_routing_readout import _place_module
    from tests.test_trainer_smoke import _tiny_module

    module = _tiny_module()
    if not tied:
        module.lm_head.weight = torch.nn.Parameter(module.embed_tokens.weight.detach().clone())
    _place_module(module, torch.device("meta"), torch.float32)
    assert next(module.draft_model.parameters()).is_meta
    assert module.embed_tokens.weight.is_meta
    assert module.lm_head.weight.is_meta
    assert (module.lm_head.weight is module.embed_tokens.weight) == tied
