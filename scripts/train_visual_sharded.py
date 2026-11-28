#!/usr/bin/env python3
"""Train fixed-anchor DFlash from rank-local visual features with torchrun."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
from torch import distributed as dist
from torch import nn
from transformers import Qwen3Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
from vlm_dflash.dflash.factory import load_checkpoint
from vlm_dflash.dflash.features import FeatureDataset, capture_layer_layout, offline_feature_digest, select_capture_layers
from vlm_dflash.dflash.visual_sharded_training import (
    VisualShardedBatch,
    visual_sharded_train_step,
)
from vlm_dflash.provenance import assert_identity, assert_source_identity, identity_from_contract
from vlm_dflash.utils import sha256_file, write_json


def _rank_interval(size, rank, world):
    return size * rank // world, size * (rank + 1) // world


def _synthetic_shard(args, draft, rank, world, device):
    block_size = draft.block_size
    offsets = torch.arange(block_size, device=device)
    block_index = torch.arange(args.anchors, device=device)
    visual_before = ((block_index + 1) * args.visual_rows) // args.anchors
    anchors = visual_before + block_index * block_size
    text_positions = (anchors[:, None] + offsets).flatten()
    local_indices = torch.arange(
        *_rank_interval(args.visual_rows, rank, world), device=device
    )
    visual_positions = local_indices + block_size * torch.searchsorted(
        visual_before, local_indices, right=True
    )
    positions = torch.arange(args.visual_rows + text_positions.numel(), device=device)
    loss_mask = torch.zeros_like(positions, dtype=torch.bool)
    loss_mask[text_positions] = True
    text_rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    visual_rng = torch.Generator(device=device).manual_seed(args.seed + 2 + rank)
    start, stop = _rank_interval(args.anchors, rank, world)
    return VisualShardedBatch(
        input_ids=positions.remainder(draft.mask_token_id),
        loss_mask=loss_mask,
        anchors=anchors[start:stop],
        visual_positions=visual_positions,
        visual_hidden=torch.randn(
            local_indices.numel(),
            draft.fc.in_features,
            device=device,
            generator=visual_rng,
        ),
        text_positions=text_positions,
        text_hidden=torch.randn(
            text_positions.numel(),
            draft.fc.in_features,
            device=device,
            generator=text_rng,
        ),
        multimodal_position_ids=torch.stack(
            (positions, positions % 64, positions // 64)
        ),
    )


def _capture_record_shard(record, *, visual_token_ids, capture_layers, draft_layers, anchor_count,
                          block_size, seed, rank, world, device):
    ids, mask = record["input_ids"], record["loss_mask"]
    extent = min(max(1, ids.numel() - block_size + 1), ids.numel() - 1)
    candidates = ((mask[:extent] > 0.5) & (mask[1:extent + 1] > 0.5)).nonzero().flatten()
    if not candidates.numel():
        return None
    order = torch.randperm(len(candidates), generator=torch.Generator().manual_seed(seed))
    anchors = candidates[order[:anchor_count]].sort().values
    visual = torch.isin(ids, ids.new_tensor(visual_token_ids))
    all_visual = visual.nonzero().flatten()
    start, stop = _rank_interval(all_visual.numel(), rank, world)
    own_visual = all_visual[start:stop]
    text = (~visual).nonzero().flatten()
    start, stop = _rank_interval(anchors.numel(), rank, world)

    def features(rows):
        # Read only owned visual rows and replicated text from the mapped shard.
        selected = record["hidden"].index_select(0, rows)
        return select_capture_layers(selected, capture_layers, draft_layers).to(device=device, dtype=torch.float32)

    return VisualShardedBatch(
        ids.to(device), mask.to(device), anchors[start:stop].to(device),
        own_visual.to(device), features(own_visual), text.to(device), features(text),
        record["position3"].to(device),
    )


def _offline_inputs(args, device):
    contract = json.loads(args.contract.read_text())
    data = FeatureDataset(args.features, mmap=True)
    identity = identity_from_contract(contract)
    assert_source_identity(identity, data.store.manifest["identity"], "visual-sharded features")
    draft, meta = load_checkpoint(args.checkpoint)
    assert_identity(identity, meta["identity"], "visual-sharded checkpoint")
    if meta.get("algorithm", "dflash") != "dflash":
        raise ValueError("Captured visual-sharded training requires a DFlash checkpoint")
    frozen = torch.load(args.features / "target_head.pt", map_location="cpu", weights_only=False, mmap=True)
    if frozen["model_fingerprint"] != identity["model_fingerprint"]:
        raise ValueError("The captured head uses a different target")
    embed = nn.Embedding.from_pretrained(frozen["embed_tokens"].to(device=device, dtype=torch.float32))
    weights = frozen.get("lm_head")
    if weights is None and not contract.get("head", {}).get("tie_word_embeddings", True):
        raise ValueError("The untied target must supply its captured vocabulary head")
    head = nn.Linear(embed.embedding_dim, embed.num_embeddings, bias=False, device="meta")
    head.weight = embed.weight if weights is None else nn.Parameter(
        weights.to(device=device, dtype=torch.float32), requires_grad=False
    )
    draft = draft.to(device=device, dtype=torch.float32).train()
    capture_layers, _ = capture_layer_layout(data.store.manifest, contract["text"]["hidden_size"])
    visual_ids = tuple({int(contract["tokens"]["image_token_id"]), *args.visual_token_id})
    return (draft, embed, head), data, meta, capture_layers, visual_ids


def _visual_sharded_checkpoint(meta, weights, *, steps, anchors, loss_decay_gamma, capture_layers,
                               head_mode, feature_digest, checkpoint_sha256, context_parallel_size):
    inference_fields = (
        "format", "algorithm", "draft_config", "identity", "attention_backend",
        "target_layer_ids", "block_size", "mask_token_id",
    )
    parent_fields = ("step", "feature_mode", "objective_profile", "train_recipe", "on_policy_training")
    parent = {key: meta[key] for key in parent_fields if key in meta}
    return {
        **{key: meta[key] for key in inference_fields if key in meta},
        "model": weights,
        "step": steps,
        "num_anchors": anchors,
        "loss_decay_gamma": loss_decay_gamma,
        "head": head_mode,
        "objective_profile": "controlled_ce",
        "feature_mode": "offline",
        "feature_backend": "feature_store",
        "feature_store_digest": feature_digest,
        "capture_layer_ids": list(capture_layers),
        "training_attention_backend": "visual_sharded",
        "draft_dtype": "float32",
        "visual_context_parallel_size": context_parallel_size,
        "source_checkpoint": {"sha256": checkpoint_sha256, **parent},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    parser.add_argument("--visual-rows", type=int, default=129)
    parser.add_argument("--anchors", type=int, default=3)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--visual-chunk-rows", type=int, default=256)
    parser.add_argument("--ce-chunk-rows", type=int, default=128)
    parser.add_argument("--seed", type=int, default=419)
    parser.add_argument("--features", type=Path, help="captured offline feature store")
    parser.add_argument("--contract", type=Path, help="contract belonging to the captured store")
    parser.add_argument("--checkpoint", type=Path, help="initial DFlash checkpoint")
    parser.add_argument("--visual-token-id", type=int, action="append", default=[],
                        help="additional image or video placeholder ID used by the capture")
    parser.add_argument("--learning-rate", type=float, help="override 2e-5 for capture, or 1e-3 for synthetic input")
    parser.add_argument("--out", type=Path, help="fresh output directory for the summary and warm-start weights")
    args = parser.parse_args(argv)
    if (
        args.visual_rows < 0
        or min(args.anchors, args.steps, args.visual_chunk_rows, args.ce_chunk_rows) < 1
    ):
        parser.error(
            "visual rows must be nonnegative and anchors, steps, and chunk sizes must be positive"
        )
    if "RANK" not in os.environ:
        parser.error("launch this script with torchrun --standalone --nproc-per-node=2")
    offline = args.features is not None
    if any(p is not None for p in (args.features, args.contract, args.checkpoint)) and not all(
        p is not None for p in (args.features, args.contract, args.checkpoint)
    ):
        parser.error("offline training needs --features, --contract, and --checkpoint together")
    rate = args.learning_rate if args.learning_rate is not None else (2e-5 if offline else 1e-3)
    if not math.isfinite(rate) or rate <= 0 or any(token < 0 for token in args.visual_token_id):
        parser.error("the learning rate must be positive and the visual token IDs nonnegative")
    if args.backend == "nccl":
        if not dist.is_nccl_available() or not torch.cuda.is_available():
            parser.error(
                "NCCL requires a CUDA device per rank and a PyTorch build with NCCL"
            )
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    else:
        if not dist.is_gloo_available():
            parser.error("this PyTorch build does not include Gloo")
        torch.set_num_threads(1)
        device = torch.device("cpu")

    dist.init_process_group(args.backend)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if rank == 0 and args.out is not None:
            args.out.mkdir(parents=True, exist_ok=False)
        torch.manual_seed(args.seed)
        config = Qwen3Config(
            vocab_size=65,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_target_layers=2,
            block_size=4,
            dflash_config={
                "mask_token_id": 64,
                "target_layer_ids": [0, 1],
                "spatial_rope_enabled": True,
                "spatial_rope_mode": "replace",
                "spatial_rope_sections": [2, 1, 1],
                "spatial_rope_interleaved": True,
            },
        )
        config._attn_implementation = "sdpa"
        if offline:
            (draft, embed, head), data, meta, capture_layers, visual_ids = _offline_inputs(args, device)
            if not len(data):
                raise ValueError("offline capture is empty")
        else:
            draft = Qwen3DFlashDraftModel(config).to(device).train()
            embed = nn.Embedding(config.vocab_size, config.hidden_size, device=device).requires_grad_(False)
            head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, device=device).requires_grad_(False)
            batch = _synthetic_shard(args, draft, rank, world, device)
        optimizer = torch.optim.AdamW(draft.parameters(), lr=rate, weight_decay=0.0)
        loss_decay_gamma = meta.get("loss_decay_gamma", 7.0) if offline else 7.0
        trained_weight = draft.layers[0].self_attn.o_proj.weight
        initial_weight = trained_weight.detach().clone()
        losses = []
        records = []
        cursor = 0
        for _ in range(args.steps):
            if offline:
                for _ in range(len(data)):
                    record = data[cursor % len(data)]
                    batch = _capture_record_shard(
                        record, visual_token_ids=visual_ids, capture_layers=capture_layers,
                        draft_layers=draft.target_layer_ids, anchor_count=args.anchors, block_size=draft.block_size,
                        seed=args.seed + cursor, rank=rank, world=world, device=device,
                    )
                    cursor += 1
                    if batch is not None:
                        records.append(record["sample_id"])
                        break
                if batch is None:
                    raise ValueError("offline capture has no reference with eligible supervised anchors")
            step = visual_sharded_train_step(
                draft,
                batch,
                optimizer,
                embed_tokens=embed,
                lm_head=head,
                visual_chunk_rows=args.visual_chunk_rows,
                ce_chunk_rows=args.ce_chunk_rows,
                loss_decay_gamma=loss_decay_gamma,
            )
            losses.append(float(step.loss))
        updated = not torch.equal(initial_weight, trained_weight)
        if not updated or not all(map(math.isfinite, losses)):
            raise RuntimeError(
                "Expected finite training losses and a change to the draft weights."
            )
        owned = batch.anchors.new_tensor(
            [batch.visual_positions.numel(), batch.anchors.numel()]
        )
        all_owned = [torch.empty_like(owned) for _ in range(world)]
        dist.all_gather(all_owned, owned)
        if rank == 0:
            counts = [value.tolist() for value in all_owned]
            summary = {
                "backend": args.backend,
                "device": device.type,
                "draft_layers": len(draft.layers),
                "visual_rows_per_rank": [count[0] for count in counts],
                "anchor_blocks_per_rank": [count[1] for count in counts],
                "losses": losses,
                "updated_draft": updated,
                "input": "offline" if offline else "synthetic",
                "sample_ids": records,
            }
            if args.out is not None:
                if offline:
                    summary["feature_digest"] = offline_feature_digest(args.features)
                    summary["initial_checkpoint_sha256"] = sha256_file(args.checkpoint)
                    final = args.out / "ckpt_final.pt"
                    temp = final.with_suffix(".tmp")
                    checkpoint = _visual_sharded_checkpoint(
                        meta, draft.state_dict(), steps=args.steps, anchors=args.anchors,
                        loss_decay_gamma=loss_decay_gamma, capture_layers=capture_layers,
                        head_mode="tied_embedding" if head.weight is embed.weight else "target_lm_head",
                        feature_digest=summary["feature_digest"], checkpoint_sha256=summary["initial_checkpoint_sha256"],
                        context_parallel_size=world,
                    )
                    torch.save(checkpoint, temp)
                    temp.replace(final)
                write_json(args.out / "train_summary.json", summary)
            print(json.dumps(summary), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
