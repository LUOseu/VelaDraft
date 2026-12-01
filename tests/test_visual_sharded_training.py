from copy import deepcopy
from dataclasses import replace
from datetime import timedelta

import pytest
import torch
from torch import distributed as dist
from torch import multiprocessing as mp
from transformers import Qwen3Config

from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
from vlm_dflash.dflash.trainer_core import DFlashTrainerModule


def test_layer_grad_reducer_packs_into_one_fp32_output(monkeypatch):
    from vlm_dflash.dflash import visual_sharded_training as training

    drafts = tuple(torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16)) for _ in range(2))
    masters = tuple(torch.nn.Parameter(torch.zeros(2, 3)) for _ in drafts)
    for i, draft in enumerate(drafts):
        draft.grad = (torch.arange(6, dtype=draft.dtype) + i).view(3, 2).T
    reference = tuple(draft.grad.float() for draft in drafts)
    cat = torch.cat
    inputs = []

    def track_cat(tensors, *, out=None):
        inputs.append((tuple(t.dtype for t in tensors), out))
        return cat(tensors, out=out)

    class CompletedWork:
        def wait(self):
            pass

    reduced = []

    def reduce(tensor, *, async_op):
        assert async_op
        reduced.append(tensor)
        return CompletedWork()

    monkeypatch.setattr(torch, "cat", track_cat)
    monkeypatch.setattr(training, "_reduce_parameter_bucket", reduce)
    result = training._LayerGradReducer(drafts, masters, 64).finish()
    assert result.calls == 1 and result.max_pack_bytes == 48
    [(dtypes, packed)] = inputs
    assert dtypes == (torch.bfloat16,) * 2
    assert packed is reduced[0] and packed.dtype == torch.float32
    for master, expected in zip(masters, reference, strict=True):
        torch.testing.assert_close(master.grad, expected, rtol=0, atol=0)


def test_frozen_visual_shard_preserves_forward_and_only_stops_visual_kv_grad(monkeypatch):
    from scripts.train_visual_sharded import _synthetic_shard
    from types import SimpleNamespace
    from vlm_dflash.dflash.visual_sharded_training import _sharded_forward

    config = Qwen3Config(vocab_size=65, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_target_layers=1,
                         block_size=4, dflash_config={"mask_token_id": 64, "target_layer_ids": [0]})
    config._attn_implementation = "sdpa"
    draft = Qwen3DFlashDraftModel(config).train()
    embed = torch.nn.Embedding(65, 32).requires_grad_(False)
    batch = _synthetic_shard(SimpleNamespace(visual_rows=9, anchors=2, seed=419), draft, 0, 1, torch.device("cpu"))
    positions = batch.anchors[:, None] + torch.arange(draft.block_size)
    observed = []

    def attention(q, cutoffs, vk, vv, visual_pos, lk, lv, visibility, **kwargs):
        observed.append((q, vk, vv, lk, lv))
        return q + (vk.sum() + vv.sum() + lk.sum() + lv.sum()) * .001

    monkeypatch.setattr("vlm_dflash.dflash.draft_model.visual_sharded_attention", attention)
    normal = _sharded_forward(draft, batch, embed, positions, 8)
    frozen = _sharded_forward(draft, batch, embed, positions, 8, frozen_visual_kv=True)
    torch.testing.assert_close(frozen, normal, rtol=0, atol=0)
    assert all(tensor.requires_grad for tensor in observed[0])
    assert [tensor.requires_grad for tensor in observed[1]] == [True, False, False, True, True]


def test_native_visual_shard_bypasses_context_projection_and_passes_frozen_donor(monkeypatch):
    from scripts.train_visual_sharded import _synthetic_shard
    from types import SimpleNamespace
    from vlm_dflash.dflash.visual_sharded_training import _sharded_forward, _validate_batch

    config = Qwen3Config(vocab_size=65, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_target_layers=1,
                         block_size=4, dflash_config={"mask_token_id": 64, "target_layer_ids": [0],
                         "spatial_rope_enabled": True, "spatial_rope_sections": [2, 1, 1]})
    config._attn_implementation = "sdpa"
    draft = Qwen3DFlashDraftModel(config).train()
    embed = torch.nn.Embedding(65, 32).requires_grad_(False)
    batch = _synthetic_shard(SimpleNamespace(visual_rows=9, anchors=2, seed=419), draft, 0, 1, torch.device("cpu"))
    donor = tuple(torch.randn(batch.visual_positions.numel(), 2, 8) for _ in range(2))
    batch = replace(batch, visual_hidden=None, native_visual_kv=(donor,))
    lengths = []
    draft.layers[0].self_attn.k_proj.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))

    def attention(q, cutoffs, vk, vv, visual_pos, lk, lv, visibility, **kwargs):
        for got, expected in zip((vk, vv), donor, strict=True):
            assert got.data_ptr() == expected.data_ptr() and not got.requires_grad
        assert lk.requires_grad and lv.requires_grad and kwargs["visual_query"].requires_grad
        assert lk.shape[1] == batch.text_positions.numel() + batch.anchors.numel() * draft.block_size
        return q

    monkeypatch.setattr("vlm_dflash.dflash.draft_model.visual_sharded_attention", attention)
    _validate_batch(draft, batch)
    _sharded_forward(draft, batch, embed, batch.anchors[:, None] + torch.arange(draft.block_size), 8)
    assert lengths == [batch.text_positions.numel(), batch.anchors.numel() * draft.block_size]


def _two_rank_training(rank, rendezvous, exchange, overlap=False):
    from vlm_dflash.dflash.visual_sharded_training import (
        VisualShardedBatch,
        visual_sharded_train_step,
    )

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(27)
        config = Qwen3Config(
            vocab_size=29,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_target_layers=4,
            block_size=4,
            attention_bias=True,
            dflash_config={
                "mask_token_id": 28,
                "target_layer_ids": [1, 3],
                "spatial_rope_enabled": True,
                "spatial_rope_mode": "gated",
                "spatial_rope_sections": [2, 1, 1],
                "spatial_rope_interleaved": True,
                "layer_routing_enabled": True,
            },
        )
        config._attn_implementation = "sdpa"
        draft = Qwen3DFlashDraftModel(config).train()
        # Exercise both position tables before any training update.
        draft.spatial_rope_gates.detach().copy_(torch.tensor([0.16, -0.24]))
        draft.layer_route_gates.detach().copy_(torch.tensor([0.20, -0.12]))
        reference = deepcopy(draft)
        embed = torch.nn.Embedding(
            config.vocab_size, config.hidden_size
        ).requires_grad_(False)
        head = torch.nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        ).requires_grad_(False)
        gamma = 2.5
        trainer = DFlashTrainerModule(
            reference,
            head,
            embed,
            draft.mask_token_id,
            block_size=draft.block_size,
            attention_backend="sdpa",
            loss_decay_gamma=gamma,
        )
        optimizer = torch.optim.AdamW(draft.parameters(), lr=0.001, eps=1e-5)
        reference_optimizer = torch.optim.AdamW(
            reference.parameters(), lr=0.001, eps=1e-5
        )

        actual_hidden, reference_hidden, projected_rows = [], [], []
        draft.register_forward_hook(
            lambda _layer, _args, value: actual_hidden.append(value.detach())
        )
        reference.register_forward_hook(
            lambda _layer, _args, value: reference_hidden.append(value.detach())
        )
        for layer in draft.layers:
            layer.self_attn.k_proj.register_forward_pre_hook(
                lambda _layer, args: projected_rows.append(args[0].size(1))
            )

        seq = 17
        input_ids = torch.randint(config.vocab_size - 1, (seq,))
        loss_mask = torch.ones(seq)
        loss_mask[[1, 2, 7, 14]] = 0
        loss_mask[8] = 0.25
        positions = torch.arange(seq)
        mrope = torch.stack((positions // 3, positions % 5, positions // 2))
        anchors = torch.tensor([1, 6, 11])
        visual_positions = torch.tensor([1, 3, 4, 6, 10, 12, 15])
        text_positions = positions[~torch.isin(positions, visual_positions)]
        # Ragged work, a visual-only rank, and a rank with no visual/text/query rows.
        for case in range(3):
            if case == 2:
                visual = positions if rank == 0 else positions[:0]
                text = positions[:0]
            else:
                visual, text = visual_positions[rank::2], text_positions
            anchor_indices = (
                torch.tensor([0, 2] if rank == 0 else [1])
                if case == 0
                else torch.arange(3)
                if rank == 0
                else positions[:0]
            )
            features = torch.randn(seq, draft.fc.in_features).requires_grad_()
            visual_features = features.detach()[visual].requires_grad_()
            shard = VisualShardedBatch(
                input_ids=input_ids,
                loss_mask=loss_mask,
                anchors=anchors[anchor_indices],
                visual_positions=visual,
                visual_hidden=visual_features,
                text_positions=text,
                text_hidden=features.detach()[text],
                multimodal_position_ids=mrope,
            )
            if case == 1:
                shard = replace(
                    shard, visual_hidden=None, text_hidden=None,
                    packed_hidden=torch.cat((visual_features, features.detach()[text])),
                )
            reference_optimizer.zero_grad(set_to_none=True)
            expected = trainer(
                input_ids=input_ids.unsqueeze(0),
                loss_mask=loss_mask.unsqueeze(0),
                hidden_states=features.unsqueeze(0),
                anchor_table=(anchors[None], torch.ones_like(anchors[None]).bool()),
                multimodal_position_ids=mrope.unsqueeze(1),
            )
            expected.loss.backward()
            reference_optimizer.step()

            projected_rows.clear()
            actual = visual_sharded_train_step(
                draft,
                shard,
                optimizer,
                embed_tokens=embed,
                lm_head=head,
                loss_decay_gamma=gamma,
                visual_chunk_rows=2,
                ce_chunk_rows=2,
                visual_exchange=exchange,
                grad_bucket_bytes=512 if overlap else 0,
                overlap_gradients=overlap,
            )
            if overlap:
                assert actual.gradient_sync.overlapped_calls > 0
            assert (
                projected_rows
                == [
                    visual.numel() + text.numel(),
                    anchor_indices.numel() * draft.block_size,
                ]
                * 2
            )
            assert all(
                layer.self_attn.last_attention_backend_info["effective_backend"]
                == ("visual_kv_exchange" if exchange == "kv" else "visual_sharded")
                for layer in draft.layers
            )
            torch.testing.assert_close(actual.loss, expected.loss, rtol=2e-6, atol=2e-6)
            torch.testing.assert_close(actual.loss_weight, expected.loss_weight)
            local_hidden = reference_hidden[-1].view(
                3, draft.block_size, config.hidden_size
            )[anchor_indices]
            torch.testing.assert_close(
                actual_hidden[-1],
                local_hidden.reshape(1, -1, config.hidden_size),
                rtol=2e-5,
                atol=3e-6,
            )
            torch.testing.assert_close(
                visual_features.grad, features.grad[visual], rtol=1e-4, atol=2e-6
            )
            for (name, param), ref_param in zip(
                draft.named_parameters(), reference.parameters(), strict=True
            ):
                torch.testing.assert_close(
                    param.grad, ref_param.grad, rtol=1e-4, atol=3e-6, msg=f"{name} grad"
                )
                torch.testing.assert_close(
                    param, ref_param, rtol=1e-4, atol=3e-6, msg=f"{name} update"
                )

        with pytest.raises(ValueError, match="supervised draft slot"):
            visual_sharded_train_step(
                draft,
                replace(shard, loss_mask=loss_mask * 0),
                optimizer,
                embed_tokens=embed,
                lm_head=head,
            )
        assert all(optimizer.state[param]["step"] == 3 for param in draft.parameters())
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo"
)
@pytest.mark.parametrize("exchange,overlap", [("query", False), ("kv", False), ("query", True)])
def test_visual_sharded_model_gradients_and_adamw_updates_match_dense_training(
    tmp_path, exchange, overlap,
):
    mp.spawn(
        _two_rank_training,
        args=((tmp_path / "rendezvous").as_uri(), exchange, overlap),
        nprocs=2,
        join=True,
    )


def _two_context_groups_training(rank, rendezvous):
    from vlm_dflash.dflash.visual_sharded_training import VisualShardedBatch, visual_sharded_train_step

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=60))
    try:
        first = dist.new_group([0, 1])
        second = dist.new_group([2, 3])
        context_group = first if rank < 2 else second
        torch.manual_seed(17)
        cfg = Qwen3Config(vocab_size=41, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_target_layers=1,
                          block_size=4, dflash_config={"mask_token_id": 40, "target_layer_ids": [0]})
        cfg._attn_implementation = "sdpa"
        draft = Qwen3DFlashDraftModel(cfg).train()
        dense = deepcopy(draft)
        embed = torch.nn.Embedding(41, 32).requires_grad_(False)
        head = torch.nn.Linear(32, 41, bias=False).requires_grad_(False)
        trainer = DFlashTrainerModule(dense, head, embed, 40, block_size=4, attention_backend="sdpa")
        opt = torch.optim.AdamW(draft.parameters(), lr=.002, eps=1e-5)
        dense_opt = torch.optim.AdamW(dense.parameters(), lr=.002, eps=1e-5)

        for step in range(2):
            objectives = []
            local = None
            for sample in range(2):
                leaves = torch.Generator().manual_seed(101 + 8 * step + sample)
                ids = torch.randint(0, 40, (14 + sample,), generator=leaves)
                hidden = torch.randn(len(ids), 32, generator=leaves)
                positions = torch.arange(len(ids))
                text = positions[::3]
                visual = positions[~torch.isin(positions, text)]
                anchors = torch.tensor([5, 9] if sample == 0 else [11])
                loss_mask = torch.full((len(ids),), 1. if sample == 0 else .25)
                expected = trainer(input_ids=ids[None], loss_mask=loss_mask[None], hidden_states=hidden[None],
                                   anchor_table=(anchors[None], torch.ones_like(anchors[None]).bool()))
                objectives.append((expected.loss, expected.loss_weight))
                if sample == rank // 2:
                    owned = visual[rank % 2::2]
                    local = VisualShardedBatch(ids, loss_mask, anchors[rank % 2::2], owned,
                                               hidden[owned], text, hidden[text])
            numerator = sum(loss * (weight + 1e-6) for loss, weight in objectives)
            weight = sum(weight for _, weight in objectives)
            expected_loss = numerator / (weight + 1e-6)
            dense_opt.zero_grad(set_to_none=True)
            expected_loss.backward()
            dense_opt.step()
            bucket_bytes = 4096 if step else 0
            actual = visual_sharded_train_step(draft, local, opt, embed_tokens=embed, lm_head=head,
                                               context_group=context_group, loss_decay_gamma=None,
                                               visual_chunk_rows=3, ce_chunk_rows=3, grad_bucket_bytes=bucket_bytes)
            torch.testing.assert_close(actual.loss, expected_loss, rtol=2e-5, atol=3e-6)
            torch.testing.assert_close(actual.loss_weight, weight)
            parameter_count = len(list(draft.parameters()))
            assert actual.gradient_sync.input_bytes == sum(p.grad.nbytes for p in draft.parameters())
            if bucket_bytes:
                assert 0 < actual.gradient_sync.calls < parameter_count
                assert 0 < actual.gradient_sync.max_pack_bytes <= bucket_bytes
            else:
                assert actual.gradient_sync.calls == parameter_count
                assert actual.gradient_sync.max_pack_bytes == 0
            for got, ref in zip(draft.parameters(), dense.parameters(), strict=True):
                torch.testing.assert_close(got.grad, ref.grad, rtol=1e-4, atol=3e-6)
                torch.testing.assert_close(got, ref, rtol=1e-4, atol=3e-6)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
def test_independent_context_groups_use_global_token_weighted_adamw(tmp_path):
    mp.spawn(_two_context_groups_training, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4, join=True)


def _bf16_master_training(rank, rendezvous, overlap):
    from types import SimpleNamespace
    from unittest.mock import patch

    from scripts.train_visual_sharded import _synthetic_shard
    from vlm_dflash.dflash.visual_sharded_training import visual_sharded_train_step

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(62)
        cfg = Qwen3Config(vocab_size=29, hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_target_layers=1,
                          block_size=4, dflash_config={"mask_token_id": 28, "target_layer_ids": [0]})
        cfg._attn_implementation = "sdpa"
        draft = Qwen3DFlashDraftModel(cfg).train()
        masters = tuple(torch.nn.Parameter(p.detach().clone()) for p in draft.parameters())
        separate = tuple(torch.nn.Parameter(p.detach().clone()) for p in masters)
        draft.to(torch.bfloat16)
        compute = tuple(draft.parameters())
        embed = torch.nn.Embedding(29, 32, dtype=torch.bfloat16).requires_grad_(False)
        head = torch.nn.Linear(32, 29, bias=False, dtype=torch.bfloat16).requires_grad_(False)
        batch = _synthetic_shard(SimpleNamespace(seed=41, anchors=3, visual_rows=13),
                                 draft, rank, 2, torch.device("cpu"), dtype=torch.bfloat16)
        opt = torch.optim.AdamW(masters, lr=.003)
        explicit_update = torch.optim.AdamW(separate, lr=.003)
        local_grads = {}
        for index, param in enumerate(compute):
            param.register_post_accumulate_grad_hook(
                lambda current, index=index: local_grads.__setitem__(index, current.grad.detach().clone())
            )
        step_impl = opt.step
        for _ in range(2):
            reduced = []
            def record_step():
                for master in masters:
                    assert master.grad is not None and master.grad.dtype == torch.float32
                    reduced.append(master.grad.clone())
                return step_impl()
            with patch.object(opt, "step", record_step):
                actual = visual_sharded_train_step(
                    draft, batch, opt, embed_tokens=embed, lm_head=head, master_parameters=masters,
                    ce_chunk_rows=3, visual_chunk_rows=3, grad_bucket_bytes=4096,
                    overlap_gradients=overlap,
                )
            assert actual.loss.dtype == torch.float32 and torch.isfinite(actual.loss)
            assert actual.gradient_sync.input_bytes == sum(p.numel() * 4 for p in compute)
            for index, ref in enumerate(separate):
                assert local_grads[index].dtype == torch.bfloat16
                ref.grad = local_grads[index].float()
                dist.all_reduce(ref.grad)
                torch.testing.assert_close(reduced[index], ref.grad, rtol=0, atol=0)
            explicit_update.step()
            explicit_update.zero_grad(set_to_none=True)
            for param, master, ref in zip(compute, masters, separate, strict=True):
                torch.testing.assert_close(master, ref, rtol=0, atol=0)
                torch.testing.assert_close(param, ref.bfloat16(), rtol=0, atol=0)
                assert opt.state[master]["exp_avg_sq"].dtype == torch.float32
                assert master.grad is None and param.grad is None
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.parametrize("overlap", [False, True])
def test_bf16_sharded_training_reduces_gradients_and_updates_masters_in_fp32(tmp_path, overlap):
    mp.spawn(_bf16_master_training, args=((tmp_path / "rendezvous").as_uri(), overlap), nprocs=2, join=True)


def test_offline_visual_shard_selects_owned_rows_before_layer_reorder():
    from scripts.train_visual_sharded import _capture_record_shard

    ids = torch.tensor([3, 9, 9, 4, 11, 11, 5, 6, 7])
    offsets = torch.arange(len(ids))
    hidden = torch.stack((offsets, offsets + 10, offsets + 20, offsets + 30), dim=-1).float()
    record = dict(input_ids=ids, loss_mask=torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1.]),
                  hidden=hidden, position3=offsets.expand(3, -1))
    plans = [
        _capture_record_shard(record, visual_token_ids=(9, 11), capture_layers=[1, 4], draft_layers=[4],
                              anchor_count=2, block_size=3, seed=2, rank=rank, world=2, device="cpu")
        for rank in (0, 1)
    ]
    assert all(plan is not None for plan in plans)
    visual = torch.cat([plan.visual_positions for plan in plans])
    assert visual.tolist() == [1, 2, 4, 5]
    torch.testing.assert_close(
        torch.cat([plan.packed_hidden[:plan.visual_positions.numel()] for plan in plans]), hidden[visual, 2:]
    )
    assert torch.cat([plan.anchors for plan in plans]).tolist() == [6]
    for plan in plans:
        assert plan.text_positions.tolist() == [0, 3, 6, 7, 8]
        assert plan.visual_hidden is None and plan.text_hidden is None
        torch.testing.assert_close(plan.packed_hidden[plan.visual_positions.numel():], hidden[plan.text_positions, 2:])


def test_visual_sharded_weights_record_new_objective_and_keep_parent_lineage():
    from scripts.train_visual_sharded import _visual_sharded_checkpoint

    parent = {
        "format": "vlm-dflash-ckpt-v1", "algorithm": "dflash", "draft_config": {"fixture": True},
        "identity": {"model_fingerprint": "target"}, "mask_token_id": 7, "block_size": 8,
        "target_layer_ids": [1, 4], "capture_layer_ids": [1, 4], "attention_backend": "sdpa",
        "feature_mode": "online", "objective_profile": "on_policy_tv", "step": 22,
        "on_policy_training": {"borrowed_visual_kv": {"visual_budget": 128}},
        "train_recipe": {"name": "opd_tv"}, "feature_store_digest": "parent digest",
    }
    weights = {"x": torch.ones(1)}
    got = _visual_sharded_checkpoint(
        parent, weights, steps=5, anchors=4, loss_decay_gamma=7., capture_layers=[1, 4, 7],
        head_mode="target_lm_head", feature_digest="new digest", checkpoint_sha256="previous sha",
        context_parallel_size=2,
    )
    assert got["model"] is weights and got["step"] == 5
    assert got["feature_mode"] == "offline" and got["feature_store_digest"] == "new digest"
    assert got["objective_profile"] == "controlled_ce" and got["training_attention_backend"] == "visual_sharded"
    assert got["capture_layer_ids"] == [1, 4, 7]
    assert "on_policy_training" not in got and "train_recipe" not in got
    assert got["source_checkpoint"]["step"] == 22
    assert got["source_checkpoint"]["sha256"] == "previous sha"
    assert got["source_checkpoint"]["on_policy_training"] == parent["on_policy_training"]
