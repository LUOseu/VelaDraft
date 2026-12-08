#!/usr/bin/env python3
"""Train fixed-anchor DFlash from rank-local visual features with torchrun."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import torch
from torch import distributed as dist
from torch import nn
from transformers import Qwen3Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash import runtime
from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
from vlm_dflash.dflash.factory import load_checkpoint
from vlm_dflash.dflash.features import FeatureDataset, capture_layer_layout, offline_feature_digest, select_capture_layers
from vlm_dflash.dflash.visual_sharded_state import (
    load_sharded_state,
    model_weights,
    run_on_rank_zero,
    save_sharded_state,
)
from vlm_dflash.dflash.visual_sharded_training import (
    VisualShardedBatch,
    visual_sharded_train_step,
)
from vlm_dflash.provenance import assert_identity, assert_source_identity, identity_from_contract
from vlm_dflash.utils import sha256_file, write_json


def _rank_interval(size, rank, world):
    return size * rank // world, size * (rank + 1) // world


def _synthetic_shard(args, draft, rank, world, device, sample_index=0, dtype=torch.float32):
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
    seed = args.seed + sample_index * (world + 2)
    text_rng = torch.Generator(device=device).manual_seed(seed + 1)
    visual_rng = torch.Generator(device=device).manual_seed(seed + 2 + rank)
    start, stop = _rank_interval(args.anchors, rank, world)
    return VisualShardedBatch(
        input_ids=(positions + sample_index).remainder(draft.mask_token_id),
        loss_mask=loss_mask,
        anchors=anchors[start:stop],
        visual_positions=visual_positions,
        visual_hidden=torch.randn(
            local_indices.numel(),
            draft.fc.in_features,
            device=device,
            generator=visual_rng,
        ).to(dtype=dtype),
        text_positions=text_positions,
        text_hidden=torch.randn(
            text_positions.numel(),
            draft.fc.in_features,
            device=device,
            generator=text_rng,
        ).to(dtype=dtype),
        multimodal_position_ids=torch.stack(
            (positions, positions % 64, positions // 64)
        ),
    )


def _candidate_anchors(mask, block_size):
    extent = min(max(1, mask.numel() - block_size + 1), max(0, mask.numel() - 1))
    return ((mask[:extent] > 0.5) & (mask[1:extent + 1] > 0.5)).nonzero().flatten()


def _eligible_schedule(data, block_size, bucket_window):
    eligible, lengths = [], []
    for index in range(len(data)):
        record = data.metadata(index) if hasattr(data, "metadata") else data[index]
        if _candidate_anchors(record["loss_mask"], block_size).numel():
            eligible.append(index)
            if bucket_window:
                lengths.append(record["input_ids"].numel())
    if not bucket_window:
        return eligible, None
    order = []
    for start in range(0, len(eligible), bucket_window):
        slots = range(start, min(start + bucket_window, len(eligible)))
        order.extend(sorted(slots, key=lengths.__getitem__))
    return eligible, order


def _capture_record_shard(record, *, visual_token_ids, capture_layers, draft_layers, anchor_count,
                          block_size, seed, rank, world, device, dtype=torch.float32):
    ids, mask = record["input_ids"], record["loss_mask"]
    candidates = _candidate_anchors(mask, block_size)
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

    # Match the decoder's existing visual-then-text layout before transferring
    # features, so it can consume one device allocation directly.
    rows = torch.cat((own_visual, text))
    selected = record["hidden"].index_select(0, rows)
    packed = select_capture_layers(selected, capture_layers, draft_layers).to(device=device, dtype=dtype)

    return VisualShardedBatch(
        ids.to(device), mask.to(device), anchors[start:stop].to(device),
        own_visual.to(device), None, text.to(device), None,
        record["position3"].to(device), packed_hidden=packed,
    )


def _native_record_shard(record, *, capture_layers, draft_layers, borrowed_layers, anchor_count,
                         block_size, seed, rank, world, device, dtype, non_blocking=False):
    ids, mask = record["input_ids"], record["loss_mask"]
    candidates = _candidate_anchors(mask, block_size)
    order = torch.randperm(len(candidates), generator=torch.Generator().manual_seed(seed))
    anchors = candidates[order[:anchor_count]].sort().values
    start, stop = _rank_interval(anchors.numel(), rank, world)

    def move(tensor, cast=None):
        if non_blocking and not tensor.is_pinned():
            tensor = tensor.pin_memory()
        return tensor.to(device=device, dtype=cast, non_blocking=non_blocking)

    hidden = select_capture_layers(record["text_hidden"], capture_layers, draft_layers)
    native = tuple(tuple(move(t, dtype) for t in record["visual_kv"][layer]) for layer in borrowed_layers)
    return VisualShardedBatch(
        move(ids, torch.long), move(mask, torch.float32), move(anchors[start:stop]),
        move(record["visual_positions"], torch.long), None,
        move(record["text_positions"], torch.long), move(hidden, dtype), move(record["position3"], torch.long),
        native_visual_kv=native,
    )


class _NativeKVPrefetch:
    """One pinned host read and device copy in flight, ready before the next update."""

    def __init__(self, data, build, device):
        self.data, self.build, self.device = data, build, device
        self.stream = runtime.create_stream(device)
        self.pinned = runtime.pin_memory_supported(device)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.future = None

    def _read(self, index, seed):
        host = self.data.load(index, pin_memory=self.pinned)
        with runtime.stream_context(self.device, self.stream):
            batch = self.build(host, seed=seed, non_blocking=True)
            ready = self.stream.record_event()
        return host, batch, ready

    def stage(self, index, seed):
        if self.future is not None:
            raise RuntimeError("Consume the current native visual prefetch before scheduling the next.")
        self.future = self.worker.submit(self._read, index, seed)

    def take(self):
        host, batch, ready = self.future.result()
        self.future = None
        # Wait only for this copy. The host tensors stay live through the wait;
        # the following reference can overlap the current training computation.
        ready.synchronize()
        return host, batch

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
        self.stream.synchronize()


def _offline_inputs(args, device, dtype, *, context_rank=0, context_size=1):
    contract = json.loads(args.contract.read_text())
    if getattr(args, "native_borrowed_kv", False):
        from vlm_dflash.dflash.borrowed_features import BorrowedFeatureDataset
        data = BorrowedFeatureDataset(args.features, rank=context_rank, world_size=context_size)
        manifest = data.manifest
    else:
        data = FeatureDataset(args.features, mmap=True)
        manifest = data.store.manifest
    identity = identity_from_contract(contract)
    assert_source_identity(identity, manifest["identity"], "visual-sharded features")
    draft, meta = load_checkpoint(args.checkpoint)
    assert_identity(identity, meta["identity"], "visual-sharded checkpoint")
    if meta.get("algorithm", "dflash") != "dflash":
        raise ValueError("Captured visual-sharded training requires a DFlash checkpoint")
    frozen = torch.load(args.features / "target_head.pt", map_location="cpu", weights_only=False, mmap=True)
    if frozen["model_fingerprint"] != identity["model_fingerprint"]:
        raise ValueError("The captured head uses a different target")
    embed = nn.Embedding.from_pretrained(frozen["embed_tokens"].to(device=device, dtype=dtype))
    weights = frozen.get("lm_head")
    if weights is None and not contract.get("head", {}).get("tie_word_embeddings", True):
        raise ValueError("The untied target must supply its captured vocabulary head")
    head = nn.Linear(embed.embedding_dim, embed.num_embeddings, bias=False, device="meta")
    head.weight = embed.weight if weights is None else nn.Parameter(
        weights.to(device=device, dtype=dtype), requires_grad=False
    )
    capture_layers, _ = capture_layer_layout(manifest, contract["text"]["hidden_size"])
    visual_ids = tuple(sorted({int(contract["tokens"]["image_token_id"]),
                               *manifest.get("visual_token_ids", ()), *args.visual_token_id}))
    return (draft, embed, head), data, meta, capture_layers, visual_ids


def _visual_sharded_checkpoint(meta, weights, *, steps, anchors, loss_decay_gamma, capture_layers,
                               head_mode, feature_digest, checkpoint_sha256, context_parallel_size,
                               data_parallel_size=1, draft_dtype="float32", length_bucket_steps=0,
                               visual_exchange="query", frozen_visual_kv=False):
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
        "training_attention_backend": "visual_kv_exchange" if visual_exchange == "kv" else "visual_sharded",
        "draft_dtype": draft_dtype,
        "weights_dtype": "float32",
        "visual_context_parallel_size": context_parallel_size,
        "visual_data_parallel_size": data_parallel_size,
        **({"length_bucket_steps": length_bucket_steps} if length_bucket_steps else {}),
        **({"frozen_visual_kv": True} if frozen_visual_kv else {}),
        "source_checkpoint": {"sha256": checkpoint_sha256, **parent},
    }


@contextmanager
def _update_cuda_trace(path, device):
    if path is None:
        yield
        return
    from torch.profiler import ProfilerActivity, profile, record_function

    runtime.synchronize(device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        with record_function("vela.visual_sharded_update"):
            yield
            runtime.synchronize(device)
    trace.export_chrome_trace(str(path))


def _profile_rank_update(batch, step, block_size, device, sample_id, started, train_started, finished):
    peak_allocated = runtime.max_memory_allocated(device)
    peak_reserved = runtime.max_memory_reserved(device)
    sequence_tokens = batch.input_ids.numel()
    labels = batch.anchors[:, None] + torch.arange(1, block_size, device=device)
    valid = (labels < sequence_tokens) & (batch.loss_mask[labels.clamp(max=sequence_tokens - 1)] > 0)
    hidden_bytes = sum(t.nbytes for t in (batch.packed_hidden, batch.visual_hidden, batch.text_hidden) if t is not None)
    native_bytes = sum(t.nbytes for pair in (batch.native_visual_kv or ()) for t in pair)
    return {
        "sample_id": sample_id,
        "sequence_tokens": sequence_tokens,
        "visual_rows": batch.visual_positions.numel(),
        "anchor_blocks": batch.anchors.numel(),
        "supervised_slots": int(valid.sum().item()),
        "loss_weight": float(step.loss_weight),
        "gradient_all_reduce_calls": step.gradient_sync.calls,
        "gradient_input_bytes": step.gradient_sync.input_bytes,
        "gradient_max_pack_bytes": step.gradient_sync.max_pack_bytes,
        "gradient_overlapped_calls": step.gradient_sync.overlapped_calls,
        "gradient_readiness_calls": step.gradient_sync.readiness_calls,
        "input_seconds": train_started - started,
        "train_step_seconds": finished - train_started,
        "update_seconds": finished - started,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "input_hidden_tensor_bytes": hidden_bytes,
        "input_native_visual_kv_tensor_bytes": native_bytes,
    }


def _summarize_update_profiles(rank_profiles, context_size=None, first_step=1):
    context_size = context_size or len(rank_profiles)
    updates = []
    for step_number, ranks in enumerate(zip(*rank_profiles, strict=True), start=first_step):
        samples = []
        for start in range(0, len(ranks), context_size):
            fields = {key: ranks[start][key] for key in ("sample_id", "sequence_tokens")}
            group = ranks[start:start + context_size]
            if any(r[key] != value for r in group for key, value in fields.items()):
                raise RuntimeError("Context ranks did not load the same reference.")
            fields["visual_rows"] = sum(rank["visual_rows"] for rank in group)
            samples.append(fields)
        update = {"step": step_number, "loss_weight": ranks[0]["loss_weight"]}
        update.update(samples[0] if len(samples) == 1 else {"samples": samples})
        for key in ("visual_rows", "anchor_blocks", "supervised_slots"):
            update[key] = sum(rank[key] for rank in ranks)
        for key in ("input_seconds", "train_step_seconds", "update_seconds"):
            update[key] = max(rank[key] for rank in ranks)
        for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
            update[f"{key}_per_rank"] = [rank[key] for rank in ranks]
        for key in ("gradient_all_reduce_calls", "gradient_input_bytes", "gradient_max_pack_bytes",
                    "gradient_overlapped_calls", "gradient_readiness_calls", "input_hidden_tensor_bytes",
                    "input_native_visual_kv_tensor_bytes"):
            update[f"{key}_per_rank"] = [rank.get(key, 0) for rank in ranks]
        updates.append(update)
    return {
        "timing_scope": "Maximum per-rank device-synchronized wall time for each phase. "
        "For offline inputs, input time includes mapped reads and materialization; "
        "synthetic inputs reuse the prebuilt rank-local batch.",
        "memory_scope": "CUDA/NPU allocator peaks over input materialization and training for each update.",
        "updates": updates,
        "rank_updates": [
            [{"step": step_number, **row} for step_number, row in enumerate(rank, start=first_step)]
            for rank in rank_profiles
        ],
    }


def _context_group(rank, world, context_size):
    if context_size == world:
        return None
    group = None
    for start in range(0, world, context_size):
        ranks = range(start, start + context_size)
        handle = dist.new_group(ranks=list(ranks))
        if rank in ranks:
            group = handle
    return group


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gloo", "nccl", "hccl"), default="gloo")
    parser.add_argument("--cpu-threads", type=int, default=1, help="PyTorch compute threads per Gloo rank")
    parser.add_argument("--context-parallel-size", type=int,
                        help="ranks per reference sequence, defaulting to the entire training world")
    parser.add_argument("--length-bucket-steps", type=int, default=0,
                        help="group offline references by length within N data-parallel updates, 0 keeps store order")
    parser.add_argument("--grad-bucket-mib", type=int, default=0,
                        help="cap for packing consecutive compatible gradients, 0 reduces tensors individually")
    parser.add_argument("--draft-dtype", choices=("float32", "bfloat16"), default="float32",
                        help="compute dtype. BF16 uses FP32 master weights and gradients.")
    parser.add_argument("--visual-rows", type=int, default=129)
    parser.add_argument("--anchors", type=int, default=3)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--synthetic-hidden-size", type=int, default=32,
                        help="Synthetic draft hidden width (production runs set 4096)")
    parser.add_argument("--synthetic-intermediate-size", type=int, default=64)
    parser.add_argument("--synthetic-layers", type=int, default=2)
    parser.add_argument("--synthetic-heads", type=int, default=4)
    parser.add_argument("--synthetic-kv-heads", type=int, default=2)
    parser.add_argument("--synthetic-head-dim", type=int, default=8)
    parser.add_argument("--synthetic-block-size", type=int, default=4)
    parser.add_argument("--synthetic-vocab-size", type=int, default=65)
    parser.add_argument("--synthetic-mask-token", type=int, default=64)
    parser.add_argument("--synthetic-target-layers", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--synthetic-spatial-rope-sections", type=int, nargs=3, default=None,
                        help="MRoPE split; default derives [head_dim/4, head_dim/8, head_dim/8]")
    parser.add_argument("--visual-chunk-rows", type=int, default=256)
    parser.add_argument("--fused-visual", action="store_true",
                        help="Use the Triton (CUDA) or npu_fusion_attention (NPU) visual prefix state")
    parser.add_argument("--visual-exchange", choices=("query", "kv"), default="query",
                        help="Exchange queries or all-gather visual K/V before dense SDPA")
    parser.add_argument("--frozen-visual-kv", action="store_true",
                        help="Stop gradients at visual K/V while keeping projected forward values")
    parser.add_argument("--overlap-gradients", action="store_true",
                        help="Launch ready gradient buckets at full-world decoder backward boundaries")
    parser.add_argument("--native-borrowed-kv", action="store_true",
                        help="Read frozen target K/V shards and project only text and noise rows")
    parser.add_argument("--prefetch-native-kv", action="store_true",
                        help="Read and stage the next native shard from host memory on a CUDA/NPU stream")
    parser.add_argument("--ce-chunk-rows", type=int, default=128)
    parser.add_argument("--seed", type=int, default=419)
    parser.add_argument("--features", type=Path, help="captured offline feature store")
    parser.add_argument("--contract", type=Path, help="contract belonging to the captured store")
    parser.add_argument("--checkpoint", type=Path, help="initial DFlash checkpoint")
    parser.add_argument("--visual-token-id", type=int, action="append", default=[],
                        help="additional image or video placeholder ID used by the capture")
    parser.add_argument("--learning-rate", type=float, help="override 2e-5 for capture, or 1e-3 for synthetic input")
    parser.add_argument("--out", type=Path, help="fresh output directory for the summary and warm-start weights")
    parser.add_argument("--profile-phases", action="store_true",
                        help="record device-synchronized input, training, and allocator peaks for each update")
    parser.add_argument("--cuda-trace-step", type=int, help="Export a per-rank Kineto trace of this NCCL training update")
    parser.add_argument("--no-save-weights", action="store_true",
                        help="report the run and its input fingerprints without serializing updated weights")
    parser.add_argument("--save-state-every", type=int, default=0,
                        help="save a rolling optimizer checkpoint every N completed updates and at the end")
    parser.add_argument("--resume-state", type=Path,
                        help="restore a visual-sharded training state and continue to the total --steps target")
    args = parser.parse_args(argv)
    if (
        args.visual_rows < 0
        or args.grad_bucket_mib < 0
        or args.length_bucket_steps < 0
        or args.save_state_every < 0
        or (args.context_parallel_size is not None and args.context_parallel_size < 1)
        or min(args.anchors, args.steps, args.visual_chunk_rows, args.ce_chunk_rows, args.cpu_threads) < 1
    ):
        parser.error(
            "Visual rows, bucket sizes and state interval must be nonnegative. "
            "Anchors, steps, chunk sizes and threads must be positive"
        )
    if "RANK" not in os.environ:
        parser.error("launch this script with torchrun --standalone --nproc-per-node=2")
    if args.save_state_every and args.out is None:
        parser.error("--save-state-every requires --out")
    if args.overlap_gradients and not args.grad_bucket_mib:
        parser.error("--overlap-gradients requires --grad-bucket-mib greater than zero")
    if args.cuda_trace_step is not None and (
        args.backend != "nccl" or args.out is None or not 1 <= args.cuda_trace_step <= args.steps
    ):
        parser.error("--cuda-trace-step requires NCCL, --out and an update in the requested step range")
    if args.visual_exchange == "kv" and args.fused_visual:
        parser.error("--fused-visual requires --visual-exchange query")
    offline = args.features is not None
    if args.native_borrowed_kv and (not offline or args.visual_exchange != "query"):
        parser.error("--native-borrowed-kv requires offline features and Query-Exchange")
    if args.prefetch_native_kv and (not args.native_borrowed_kv or args.backend not in ("nccl", "hccl")):
        parser.error("--prefetch-native-kv requires native borrowed K/V and NCCL/CUDA or HCCL/NPU")
    if args.length_bucket_steps and not offline:
        parser.error("--length-bucket-steps requires captured offline features")
    if any(p is not None for p in (args.features, args.contract, args.checkpoint)) and not all(
        p is not None for p in (args.features, args.contract, args.checkpoint)
    ):
        parser.error("offline training needs --features, --contract, and --checkpoint together")
    rate = args.learning_rate if args.learning_rate is not None else (2e-5 if offline else 1e-3)
    if not math.isfinite(rate) or rate <= 0 or any(token < 0 for token in args.visual_token_id):
        parser.error("the learning rate must be positive and the visual token IDs nonnegative")
    rope_sections = args.synthetic_spatial_rope_sections
    if rope_sections is None:
        if args.synthetic_head_dim % 8:
            parser.error(
                "--synthetic-spatial-rope-sections is required when the synthetic head dim is not a multiple of 8"
            )
        rope_sections = [args.synthetic_head_dim // 4, args.synthetic_head_dim // 8, args.synthetic_head_dim // 8]
    if (
        min(
            args.synthetic_hidden_size, args.synthetic_intermediate_size, args.synthetic_layers,
            args.synthetic_heads, args.synthetic_kv_heads, args.synthetic_head_dim,
            args.synthetic_block_size, args.synthetic_mask_token,
        ) < 1
        or args.synthetic_vocab_size <= args.synthetic_mask_token
        or args.synthetic_heads % args.synthetic_kv_heads
        or min(args.synthetic_target_layers) < 0
        or len(set(args.synthetic_target_layers)) != len(args.synthetic_target_layers)
        or 2 * sum(rope_sections) != args.synthetic_head_dim
        or any(
            axis + 3 * (section - 1) >= args.synthetic_head_dim // 2
            for axis, section in ((1, rope_sections[1]), (2, rope_sections[2]))
        )
    ):
        parser.error(
            "Synthetic geometry needs positive widths, heads divisible by KV heads, a mask token below the "
            "vocab, unique nonnegative target layers, and an interleaved MRoPE split whose doubled sum is head_dim"
        )
    if args.backend == "nccl":
        if not dist.is_nccl_available() or not torch.cuda.is_available():
            parser.error(
                "NCCL requires a CUDA device per rank and a PyTorch build with NCCL"
            )
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    elif args.backend == "hccl":
        if not runtime.distributed_backend_available("hccl"):
            parser.error("HCCL requires a working torch_npu/CANN install and an Ascend NPU per rank")
        try:
            device = runtime.resolve_device(f"npu:{int(os.environ['LOCAL_RANK'])}", context="LOCAL_RANK")
        except runtime.DeviceResolutionError as error:
            parser.error(str(error))
    else:
        if not dist.is_gloo_available():
            parser.error("this PyTorch build does not include Gloo")
        torch.set_num_threads(args.cpu_threads)
        device = torch.device("cpu")

    dist.init_process_group(args.backend)
    prefetcher = None
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        context_size = args.context_parallel_size or world
        if world % context_size:
            raise ValueError(f"Context size {context_size} must divide the training world size {world}.")
        context_rank, data_rank = rank % context_size, rank // context_size
        data_size = world // context_size
        if args.native_borrowed_kv and data_size != 1:
            raise ValueError("Native borrowed feature training uses one full-world context group.")
        if args.length_bucket_steps and data_size < 2:
            raise ValueError("--length-bucket-steps requires at least two data-parallel groups.")
        context_group = _context_group(rank, world, context_size)
        if args.out is not None:
            run_on_rank_zero(lambda: args.out.mkdir(parents=True, exist_ok=False))
        torch.manual_seed(args.seed)
        dtype = getattr(torch, args.draft_dtype)
        config = Qwen3Config(
            vocab_size=args.synthetic_vocab_size,
            hidden_size=args.synthetic_hidden_size,
            intermediate_size=args.synthetic_intermediate_size,
            num_hidden_layers=args.synthetic_layers,
            num_attention_heads=args.synthetic_heads,
            num_key_value_heads=args.synthetic_kv_heads,
            head_dim=args.synthetic_head_dim,
            num_target_layers=len(args.synthetic_target_layers),
            block_size=args.synthetic_block_size,
            dflash_config={
                "mask_token_id": args.synthetic_mask_token,
                "target_layer_ids": list(args.synthetic_target_layers),
                "spatial_rope_enabled": True,
                "spatial_rope_mode": "replace",
                "spatial_rope_sections": list(rope_sections),
                "spatial_rope_interleaved": True,
            },
        )
        config._attn_implementation = "sdpa"
        if offline:
            (draft, embed, head), data, meta, capture_layers, visual_ids = _offline_inputs(
                args, device, dtype, context_rank=context_rank, context_size=context_size,
            )
            if not len(data):
                raise ValueError("offline capture is empty")
            if data_size > 1 or args.native_borrowed_kv:
                eligible, bucket_order = run_on_rank_zero(
                    lambda: _eligible_schedule(data, draft.block_size, args.length_bucket_steps * data_size)
                )
                if len(eligible) < data_size:
                    raise ValueError(
                        f"The feature store contains {len(eligible)} eligible references. "
                        f"This mesh requires at least {data_size} eligible references, one per data-parallel group."
                    )
        else:
            draft = Qwen3DFlashDraftModel(config)
            embed = nn.Embedding(config.vocab_size, config.hidden_size, device=device).to(dtype).requires_grad_(False)
            head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, device=device).to(dtype).requires_grad_(False)
            batch = _synthetic_shard(args, draft, context_rank, context_size, device, sample_index=data_rank, dtype=dtype)
        named_masters = {
            name: nn.Parameter(p.detach().to(device=device, dtype=torch.float32, copy=True))
            for name, p in draft.named_parameters() if p.requires_grad
        } if dtype == torch.bfloat16 else {}
        draft = draft.to(device=device, dtype=dtype).train()
        masters = tuple(named_masters.values()) if named_masters else None
        optimizer = torch.optim.AdamW(draft.parameters() if masters is None else masters, lr=rate, weight_decay=0.0)
        loss_decay_gamma = meta.get("loss_decay_gamma", 7.0) if offline else 7.0
        execution = {
            "context_parallel_ranks": context_size,
            "data_parallel_groups": data_size,
            "anchors": args.anchors,
            "visual_chunk_rows": args.visual_chunk_rows,
            "ce_chunk_rows": args.ce_chunk_rows,
            "grad_bucket_bytes": args.grad_bucket_mib << 20,
            "draft_dtype": args.draft_dtype,
            "learning_rate": rate,
            "seed": args.seed,
        }
        if args.length_bucket_steps:
            execution["length_bucket_steps"] = args.length_bucket_steps
        if args.fused_visual:
            execution["fused_visual"] = True
        if args.visual_exchange != "query":
            execution["visual_exchange"] = args.visual_exchange
        if args.frozen_visual_kv:
            execution["frozen_visual_kv"] = True
        if args.overlap_gradients:
            execution["overlap_gradients"] = True
        if args.native_borrowed_kv:
            execution.update(native_borrowed_kv=True, borrowed_layer_ids=data.manifest["borrowed_layer_ids"],
                             prefetch_native_kv=args.prefetch_native_kv)
        input_digests = {}
        state_plan = None
        track_state = bool(args.resume_state or args.save_state_every)
        if track_state:
            if offline:
                input_digests = run_on_rank_zero(lambda: {
                    "feature_digest": data.digest if args.native_borrowed_kv else offline_feature_digest(args.features),
                    "initial_checkpoint_sha256": sha256_file(args.checkpoint),
                })
            state_plan = {
                **execution,
                **input_digests,
                "backend": args.backend,
                "cpu_threads": args.cpu_threads if device.type == "cpu" else None,
                "input": "offline" if offline else "synthetic",
                "visual_rows": args.visual_rows if not offline else None,
                "visual_token_ids": list(visual_ids) if offline else None,
                "capture_layers": list(capture_layers) if offline else None,
                "loss_decay_gamma": loss_decay_gamma,
            }
        trained_weight = named_masters.get("layers.0.self_attn.o_proj.weight", draft.layers[0].self_attn.o_proj.weight)
        losses = []
        records = []
        rank_profile = []
        cursor = 0
        resumed_from = 0
        owned_rows = None
        if args.resume_state is not None:
            resumed_from, losses, local = load_sharded_state(
                args.resume_state, plan=state_plan, total_steps=args.steps, draft=draft,
                named_masters=named_masters, optimizer=optimizer, device=device,
            )
            cursor, records, owned_rows = local["cursor"], list(local["sample_ids"]), local["owned"]
        initial_weight = trained_weight.detach().clone()
        saved_updates = []

        def save_update(step_number):
            start = time.perf_counter()
            save_sharded_state(
                args.out / "train_state.pt", plan=state_plan, step=step_number, losses=losses,
                cursor=cursor, records=records, owned=owned_rows, draft=draft, named_masters=named_masters,
                optimizer=optimizer, device=device,
            )
            saved_updates.append({"step": step_number, "seconds": time.perf_counter() - start})

        if args.profile_phases:
            dist.barrier(device_ids=[device.index] if device.type == "cuda" else None)
        if args.cuda_trace_step is not None and args.cuda_trace_step <= resumed_from:
            raise ValueError("Choose a CUDA trace step after the restored checkpoint.")
        synchronize_profile = partial(runtime.synchronize, device)
        if args.native_borrowed_kv:
            build_native = partial(_native_record_shard, capture_layers=capture_layers,
                                   draft_layers=draft.target_layer_ids, borrowed_layers=data.manifest["borrowed_layer_ids"],
                                   anchor_count=args.anchors, block_size=draft.block_size, rank=context_rank,
                                   world=context_size, device=device, dtype=dtype)
            if args.prefetch_native_kv and resumed_from < args.steps:
                prefetcher = _NativeKVPrefetch(data, build_native, device)
                prefetcher.stage(eligible[cursor % len(eligible)], args.seed + cursor)
                synchronize_profile = runtime.current_stream(device).synchronize
        for update in range(resumed_from, args.steps):
            if args.profile_phases:
                synchronize_profile()
                runtime.reset_peak_memory_stats(device)
                started = time.perf_counter()
            if args.native_borrowed_kv:
                if prefetcher is None:
                    record = data[eligible[cursor % len(eligible)]]
                    batch = build_native(record, seed=args.seed + cursor)
                else:
                    record, batch = prefetcher.take()
                records.append(record["sample_id"])
                cursor += 1
            elif offline:
                if data_size > 1:
                    cursor = update * data_size + data_rank
                    occurrence, slot = divmod(cursor, len(eligible))
                    source_slot = slot if bucket_order is None else bucket_order[slot]
                    indices = (eligible[source_slot],)
                    # Keep each record's anchor draws tied to its original slot within the cycle.
                    anchor_offset = occurrence * len(eligible) + source_slot
                else:
                    first = cursor
                    indices = ((first + offset) % len(data) for offset in range(len(data)))
                for index in indices:
                    record = data[index]
                    batch = _capture_record_shard(
                        record, visual_token_ids=visual_ids, capture_layers=capture_layers,
                        draft_layers=draft.target_layer_ids, anchor_count=args.anchors, block_size=draft.block_size,
                        seed=args.seed + (anchor_offset if data_size > 1 else cursor),
                        rank=context_rank, world=context_size, device=device, dtype=dtype,
                    )
                    cursor += 1
                    if batch is not None:
                        records.append(record["sample_id"])
                        break
                if batch is None:
                    raise ValueError("offline capture has no reference with eligible supervised anchors")
            if args.profile_phases:
                synchronize_profile()
                train_started = time.perf_counter()
            trace_path = (args.out / f"cuda-step{update + 1:04d}-rank{rank:02d}.json"
                          if update + 1 == args.cuda_trace_step else None)
            with _update_cuda_trace(trace_path, device):
                if prefetcher is not None and update + 1 < args.steps:
                    prefetcher.stage(eligible[cursor % len(eligible)], args.seed + cursor)
                step = visual_sharded_train_step(
                    draft,
                    batch,
                    optimizer,
                    embed_tokens=embed,
                    lm_head=head,
                    visual_chunk_rows=args.visual_chunk_rows,
                    ce_chunk_rows=args.ce_chunk_rows,
                    loss_decay_gamma=loss_decay_gamma,
                    context_group=context_group,
                    grad_bucket_bytes=args.grad_bucket_mib << 20,
                    master_parameters=masters,
                    fused_visual=args.fused_visual,
                    visual_exchange=args.visual_exchange,
                    frozen_visual_kv=args.frozen_visual_kv,
                    overlap_gradients=args.overlap_gradients,
                )
            if args.profile_phases:
                synchronize_profile()
                rank_profile.append(_profile_rank_update(
                    batch, step, draft.block_size, device,
                    records[-1] if offline else (f"synthetic-{data_rank}" if data_size > 1 else None),
                    started, train_started, time.perf_counter(),
                ))
            loss = float(step.loss)
            if not math.isfinite(loss):
                raise RuntimeError("Expected a finite training loss before committing an update.")
            losses.append(loss)
            owned_rows = [batch.visual_positions.numel(), batch.anchors.numel()]
            if offline:
                del batch, record
            step_number = update + 1
            if args.save_state_every and (step_number % args.save_state_every == 0 or step_number == args.steps):
                save_update(step_number)
        if args.save_state_every and resumed_from == args.steps:
            save_update(resumed_from)
        updated = not torch.equal(initial_weight, trained_weight)
        if (resumed_from < args.steps and not updated) or not torch.isfinite(trained_weight).all():
            raise RuntimeError(
                "Expected finite training losses and a finite change to the draft weights."
            )
        owned = torch.tensor(owned_rows, dtype=torch.long, device=device)
        all_owned = [torch.empty_like(owned) for _ in range(world)]
        dist.all_gather(all_owned, owned)
        if args.profile_phases:
            rank_profiles = [None] * world
            dist.all_gather_object(rank_profiles, rank_profile)
        if data_size > 1 and offline:
            rank_records = [None] * world
            dist.all_gather_object(rank_records, records)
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
                "context_parallel_size": context_size,
                "data_parallel_size": data_size,
                "draft_dtype": args.draft_dtype,
                "optimizer_dtype": "float32",
            }
            if data_size > 1 and offline:
                summary["sample_ids_per_data_group"] = rank_records[::context_size]
            if not offline:
                summary["synthetic_geometry"] = {
                    "hidden_size": config.hidden_size,
                    "intermediate_size": config.intermediate_size,
                    "draft_layers": config.num_hidden_layers,
                    "heads": config.num_attention_heads,
                    "kv_heads": config.num_key_value_heads,
                    "head_dim": config.head_dim,
                    "block_size": config.block_size,
                    "vocab_size": config.vocab_size,
                    "target_layer_ids": list(draft.target_layer_ids),
                    "spatial_rope_sections": list(draft.spatial_rope_sections),
                }
            if args.visual_exchange != "query":
                summary["visual_exchange"] = args.visual_exchange
            if args.frozen_visual_kv:
                summary["frozen_visual_kv"] = True
            if args.native_borrowed_kv:
                summary.update(native_borrowed_kv=True, borrowed_layer_ids=data.manifest["borrowed_layer_ids"],
                               prefetch_native_kv=args.prefetch_native_kv)
            if args.length_bucket_steps:
                summary["length_bucket_steps"] = args.length_bucket_steps
            if track_state:
                summary["resumed_from_step"] = resumed_from
                summary["steps_completed"] = len(losses)
                summary["checkpoint_writes"] = saved_updates
            if args.cuda_trace_step is not None:
                summary["cuda_trace_step"] = args.cuda_trace_step
                summary["cuda_trace_scope"] = "Profiled forward, backward, gradient reduction and optimizer. Use other steps for throughput."
            if args.profile_phases:
                summary["profile"] = _summarize_update_profiles(rank_profiles, context_size, first_step=resumed_from + 1)
                summary["profile"]["execution"] = {**execution, "steps": args.steps}
            if offline:
                summary["visual_token_ids"] = list(visual_ids)
                if track_state:
                    summary.update(input_digests)
                elif args.out is not None or args.no_save_weights:
                    summary["feature_digest"] = data.digest if args.native_borrowed_kv else offline_feature_digest(args.features)
                    summary["initial_checkpoint_sha256"] = sha256_file(args.checkpoint)
            if args.out is not None:
                if offline and not args.no_save_weights:
                    final = args.out / "ckpt_final.pt"
                    temp = final.with_suffix(".tmp")
                    checkpoint = _visual_sharded_checkpoint(
                        meta, model_weights(draft, named_masters),
                        steps=args.steps, anchors=args.anchors,
                        loss_decay_gamma=loss_decay_gamma, capture_layers=capture_layers,
                        head_mode="tied_embedding" if head.weight is embed.weight else "target_lm_head",
                        feature_digest=summary["feature_digest"], checkpoint_sha256=summary["initial_checkpoint_sha256"],
                        context_parallel_size=context_size, data_parallel_size=data_size, draft_dtype=args.draft_dtype,
                        length_bucket_steps=args.length_bucket_steps, visual_exchange=args.visual_exchange,
                        frozen_visual_kv=args.frozen_visual_kv,
                    )
                    torch.save(checkpoint, temp)
                    temp.replace(final)
                write_json(args.out / "train_summary.json", summary)
            print(json.dumps(summary), flush=True)
    finally:
        if prefetcher is not None:
            prefetcher.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
