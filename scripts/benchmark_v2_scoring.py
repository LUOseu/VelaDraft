#!/usr/bin/env python3
"""Measure DFlash output scoring and its hidden-state gradient on captured real draft outputs."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_multifidelity_control import load_sources
from vlm_dflash import runtime
from vlm_dflash.algorithms.registry import algorithm_name
from vlm_dflash.config import apply_overrides, load_config, validate_runtime_config
from vlm_dflash.dflash import trainer_core
from vlm_dflash.dflash.features import collate_features, offline_feature_digest
from vlm_dflash.utils import sha256_file

ARMS = ("dense", "checkpoint", "precompute", "inplace")


class _HeadReached(Exception):
    """Stop the capture before allocating stock full-vocabulary logits."""


@torch.no_grad()
def capture_inputs(module, batch, table):
    captured = []

    def save_hidden(head, args):
        captured.append(args[0].detach())
        raise _HeadReached

    old_chunk_size = module.ce_chunk_size
    hook = module.lm_head.register_forward_pre_hook(save_hidden)
    try:
        module.ce_chunk_size = 0
        module(input_ids=batch["input_ids"], hidden_states=batch["hidden"], loss_mask=batch["loss_mask"],
               image_mask=batch["image_mask"], multimodal_position_ids=batch["position3"], anchor_table=table)
    except _HeadReached:
        pass
    finally:
        module.ce_chunk_size = old_chunk_size
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("expected one logical hidden tensor at the frozen DFlash head")
    _, targets, mask = module._build_block_targets(batch["input_ids"], batch["loss_mask"], *table,
                                                   batch["input_ids"].size(1), label_start=module.input_shift)
    return (captured[0], targets, mask), dict(module.last_workload)


def scorer_window(module, saved, arm, chunk, *, collect=True):
    """Replay the stock trainer scorer and backpropagate CE to the exact logical head input."""
    hidden, targets, mask = saved
    leaf = hidden.detach().requires_grad_(True)
    device = leaf.device
    module.last_workload = {}
    frozen_acceptance = trainer_core.compute_acceptance_stats
    emitted = []

    def tap_argmax(predictions, labels, valid):
        # All four native scorers already produce these token IDs for acceptance.
        emitted.append((predictions.detach(), valid))
        return frozen_acceptance(predictions, labels, valid)

    def stock_forward():
        if arm == "dense":
            b, n, block = targets.shape
            logits = module.lm_head(leaf)
            module._count(student_head_calls=1, student_head_rows=b * n * block)
            return module._block_loss_step(logits=logits, target_ids=targets, block_mask=mask, aux_loss=None,
                                           aux_metrics=None, bsz=b, n=n, bs=block)
        if arm not in ARMS:
            raise ValueError(f"unknown scorer {arm}")
        module.ce_chunk_size, module.ce_backward = chunk, arm
        return module._chunked_ce_step(leaf, targets, mask, None, None)

    tap = patch.object(trainer_core, "compute_acceptance_stats", tap_argmax) if collect else nullcontext()
    with tap:
        runtime.synchronize(device)
        runtime.reset_peak_memory_stats(device)
        resident = runtime.memory_allocated(device)
        start = time.perf_counter()
        result = stock_forward()
        runtime.synchronize(device)
        forward_end = time.perf_counter()
        result.loss.backward()
        runtime.synchronize(device)
        end = time.perf_counter()
    peak = runtime.max_memory_allocated(device)
    stats = dict(arm=arm, chunk=0 if arm == "dense" else chunk, loss=float(result.loss.detach()),
                 resident_allocated_bytes=resident, peak_allocated_bytes=peak,
                 peak_above_resident_bytes=None if peak is None else peak - resident,
                 forward_s=forward_end - start, backward_s=end - forward_end, wall_s=end - start,
                 **module.last_workload)
    if not collect:
        return stats, None
    (predictions, valid), = emitted
    return stats, (predictions[valid].cpu(), leaf.grad.detach().cpu())


def tensor_digest(tensor):
    return hashlib.sha256(memoryview(tensor.contiguous().view(torch.uint8).numpy())).hexdigest()


def capture_batches(module, dataset, contract, cfg, args, device):
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed)).tolist()
    batch_size = int(cfg["train"].get("micro_batch_size", 8))
    captured, skipped = [], []
    for i in range(0, len(order), batch_size):
        indices = order[i:i + batch_size]
        items = [dataset[j] for j in indices]
        packed = collate_features(items, int(contract["tokens"]["image_token_id"]))
        batch = {key: packed[key].to(device) for key in ("input_ids", "hidden", "loss_mask", "image_mask", "position3")}
        try:
            table = module._sample_anchor_positions(batch["input_ids"].size(1), batch["loss_mask"], device)
        except trainer_core.NoValidAnchorsError:
            skipped.append(indices)
            continue
        payload, layout = capture_inputs(module, batch, table)
        host = tuple(t.cpu() for t in payload)
        metadata = dict(batch=len(captured), dataset_indices=indices, sample_ids=[r["sample_id"] for r in items],
                        lengths=packed["lengths"].tolist(), anchors=[a[k].tolist() for a, k in zip(*table)],
                        hidden_sha256=tensor_digest(host[0]), targets_sha256=tensor_digest(host[1]),
                        mask_sha256=tensor_digest(host[2]), hidden_shape=list(host[0].shape), **layout)
        captured.append((host, metadata))
        if len(captured) == args.batches:
            return captured, skipped
    raise ValueError(f"found {len(captured)} usable feature batches; requested {args.batches}")


def parity(ref, current):
    loss0, (ids0, gradient0) = ref
    loss, (ids, gradient) = current
    if ids.shape != ids0.shape or gradient.shape != gradient0.shape:
        raise ValueError("scorer returned incompatible prediction or hidden gradient shapes")
    # All coordinates contribute. Bound host temporaries even for public 8B hidden states.
    base, error, max_abs = 0., 0., 0.
    for a, b in zip(gradient0.reshape(-1).split(1 << 20), gradient.reshape(-1).split(1 << 20)):
        a = a.float()
        diff = b.float() - a
        base += float(torch.dot(a, a))
        error += float(torch.dot(diff, diff))
        max_abs = max(max_abs, float(diff.abs().max()))
    if not all(map(math.isfinite, (loss0, loss, base, error, max_abs))):
        raise FloatingPointError("nonfinite loss or hidden gradient in scoring benchmark")
    return dict(loss_abs_delta=abs(loss - loss0), supervised_argmax_mismatches=int((ids != ids0).sum()),
                supervised_argmax_count=ids.numel(), hidden_gradient_max_abs=max_abs,
                hidden_gradient_relative_l2=math.sqrt(error / base) if base else (0. if error == 0. else None))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "features", "contract", "checkpoint", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--batches", type=int, default=2, help="distinct real logical batches")
    p.add_argument("--warmup", type=int, default=1, help="warmup passes per scorer and batch")
    p.add_argument("--repeats", "--updates", type=int, default=3, help="measured passes per scorer and batch")
    p.add_argument("--chunk-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args(argv)
    if min(args.batches, args.repeats, args.chunk_size) <= 0 or args.warmup < 0:
        p.error("batches, repeats, and chunk size must be positive; warmup must be nonnegative")
    cfg = apply_overrides(load_config(args.config), args.set)
    validate_runtime_config(cfg, require_devices=True)
    if algorithm_name(cfg.get("algorithm")) != "dflash":
        p.error("select DFlash for this paired scoring benchmark")
    device = torch.device(cfg["train"].get("device", "cuda:0"))
    runtime.seed_all(args.seed, device)
    contract, dataset, module = load_sources(args, cfg)
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[cfg["train"].get("draft_dtype", "bfloat16")]
    if any(m.weight.dtype != dtype for m in (module.lm_head, module.embed_tokens)):
        p.error("captured target embedding/head dtype differs from train.draft_dtype")
    module.to(device).train()
    module.draft_model.to(dtype)
    module.embed_tokens.to(device)
    module.lm_head.to(device)
    runtime.seed_all(args.seed, device)
    captured, skipped = capture_batches(module, dataset, contract, cfg, args, device)
    # Keep only the frozen head and scorer on device. No saved real tensor is written to disk.
    del dataset, module.draft_model, module.embed_tokens
    gc.collect()
    head_bytes = sum(t.nbytes for t in module.lm_head.parameters())
    args.out.mkdir(parents=True, exist_ok=False)
    windows = []
    with (args.out / "windows.jsonl").open("x", buffering=1) as log:
        for host, info in captured:
            saved = tuple(x.to(device) for x in host)
            b, q, _ = saved[0].shape
            for k in range(args.warmup):
                for arm in ARMS:
                    scorer_window(module, saved, arm, args.chunk_size, collect=False)
            for k in range(args.repeats):
                rot = (info["batch"] + k) % len(ARMS)
                order = ARMS[rot:] + ARMS[:rot]
                rows, results = {}, {}
                for arm in order:
                    rows[arm], result = scorer_window(module, saved, arm, args.chunk_size)
                    results[arm] = rows[arm]["loss"], result
                for place, arm in enumerate(order):
                    row = dict(**rows[arm], **parity(results["dense"], results[arm]), batch=info["batch"],
                               repeat=k, order=place, samples=b, q_per_sequence=q, allocated_q_rows=b*q,
                               kept_blocks=info["kept_blocks"], backbone_rows=info["backbone_rows"],
                               supervised_rows=info["effective_positions"], scorer_input_bytes=sum(t.nbytes for t in saved))
                    windows.append(row)
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                del results, result
            del saved
    summary = {}
    for arm in ARMS:
        part = [row for row in windows if row["arm"] == arm]
        peaks = [r["peak_above_resident_bytes"] for r in part if r["peak_above_resident_bytes"] is not None]
        summary[arm] = dict(windows=len(part), median_wall_s=statistics.median(r["wall_s"] for r in part),
                            max_peak_above_resident_bytes=max(peaks, default=None))
    sources = [Path(__file__).resolve(), ROOT / "scripts/benchmark_multifidelity_control.py",
               *sorted((ROOT / "vlm_dflash").rglob("*.py"))]
    sha = hashlib.sha256()
    for file in sources:
        sha.update(file.relative_to(ROOT).as_posix().encode())
        sha.update(file.read_bytes())
    report = dict(scope="Isolated frozen-head scoring forward, scoring metrics, and CE backward to the logical "
                        "draft hidden input. Input capture, draft backbone backward, optimizer, host parity, and "
                        "data transfers run outside the windows. Peaks use the tensor allocator.",
                  captures=[info for _, info in captured], skipped_batch_indices=skipped, summary=summary,
                  frozen_head_bytes=head_bytes, vocab_size=module.lm_head.weight.size(0),
                  seed=args.seed, warmup=args.warmup, repeats=args.repeats, chunk_size=args.chunk_size,
                  torch=str(torch.__version__), device=str(device), device_name=runtime.device_name(device),
                  checkpoint_sha256=sha256_file(args.checkpoint), contract_sha256=sha256_file(args.contract),
                  feature_digest=offline_feature_digest(args.features), worktree_source_sha256=sha.hexdigest(), config=cfg)
    (args.out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
