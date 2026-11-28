#!/usr/bin/env python3
"""Continue one full-view, quarter-view, or two-level DFlash training arm."""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_multifidelity_control import (
    ControlAdamW,
    load_batch,
    load_control_config,
    load_sources,
    place_module,
    run_arm,
    worktree_source_digest,
)
from vlm_dflash import runtime
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import validate_runtime_config
from vlm_dflash.contract import contract_capture_layer_ids
from vlm_dflash.dflash.features import offline_feature_digest
from vlm_dflash.dflash.trainer_core import NoValidAnchorsError
from vlm_dflash.provenance import identity_from_contract
from vlm_dflash.utils import sha256_file


@torch.no_grad()
def optimizer_moments(adam):
    """Summarize the actual post-clip AdamW state across all trainable coordinates."""
    beta1, beta2 = adam.optimizer.defaults["betas"]
    eps = adam.optimizer.defaults["eps"]
    count = sum(adam.sizes)
    m2 = torch.zeros((), device=adam.device)
    v = torch.zeros_like(m2)
    sqrt_v = torch.zeros_like(m2)
    for master in adam.masters:
        state = adam.optimizer.state.get(master)
        if not state:
            continue
        step = float(state["step"])
        bias1 = 1. - beta1**step
        bias2 = 1. - beta2**step
        m = state["exp_avg"].reshape(-1)
        second = state["exp_avg_sq"].reshape(-1)
        m2.add_(torch.dot(m, m) / bias1**2)
        v.add_(second.sum() / bias2)
        for chunk in second.split(1 << 20):
            sqrt_v.add_(chunk.sqrt().sum() / math.sqrt(bias2))
    mean_m2, mean_v, mean_sqrt_v = (torch.stack((m2, v, sqrt_v)) / count).tolist()
    return dict(moment_coordinates=count, mhat_rms=math.sqrt(mean_m2), vhat_mean=mean_v,
                adam_denominator_mean=mean_sqrt_v + eps)


def train_arm(args, cfg, contract, dataset, module, adam, clip):
    """Replay the same seeded logical batches and anchors for each chosen arm."""
    device = adam.device
    batch_size = int(cfg["train"].get("micro_batch_size", 8))
    image_token_id = int(contract["tokens"]["image_token_id"])
    data_rng = torch.Generator().manual_seed(args.seed)
    draws = random.Random(args.draw_seed)
    runtime.seed_all(args.seed, device)
    rows, skipped = [], []
    active_wall_s = 0.
    epoch = 0
    stop_reason = None
    started = time.perf_counter()
    with (args.out / "updates.jsonl").open("x", buffering=1) as log:
        while stop_reason is None:
            epoch += 1
            order = torch.randperm(len(dataset), generator=data_rng).tolist()
            updates_at_epoch_start = len(rows)
            for off in range(0, len(order), batch_size):
                indices = order[off:off + batch_size]
                runtime.synchronize(device)
                update_start = time.perf_counter()
                batch, ids = load_batch(dataset, indices, image_token_id, device)
                try:
                    table = module._sample_anchor_positions(batch["input_ids"].size(1), batch["loss_mask"], device)
                except NoValidAnchorsError:
                    runtime.synchronize(device)
                    elapsed = time.perf_counter() - update_start
                    active_wall_s += elapsed
                    skipped.append(dict(epoch=epoch, dataset_indices=indices, sample_ids=ids,
                                        reason="no logical anchors", wall_s=elapsed))
                    del batch
                    continue
                _, metrics = run_arm(module, batch, table, args.arm, clip, rng=draws, adam=adam,
                                     fractions=(args.image_fraction, args.anchor_fraction), return_gradient=False,
                                     merge_cheap_passes=args.merge_cheap_passes)
                elapsed = time.perf_counter() - update_start
                active_wall_s += elapsed
                step = len(rows) + 1
                moments = optimizer_moments(adam) if args.moment_every and step % args.moment_every == 0 else {}
                row = dict(update=step, epoch=epoch, dataset_indices=indices, sample_ids=ids,
                           logical_anchors=[a[k].tolist() for a, k in zip(*table)],
                           lengths=batch["lengths"].tolist(), full_visual_tokens=batch["image_mask"].sum(1).tolist(),
                           lr=adam.optimizer.param_groups[0]["lr"], update_wall_s=elapsed, active_wall_s=active_wall_s,
                           **metrics, **moments)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(f"{args.arm} learning update {step}, active wall {active_wall_s:.3f}s", flush=True)
                del batch, table
                if args.active_seconds is not None and active_wall_s >= args.active_seconds:
                    stop_reason = "active_seconds"
                elif step == args.updates:
                    stop_reason = "updates"
                if stop_reason is not None:
                    break
            if len(rows) == updates_at_epoch_start:
                raise ValueError("feature store has no batches with valid logical anchors")
    summary = dict(updates_completed=len(rows), stop_reason=stop_reason, active_wall_s=active_wall_s,
                   loop_wall_s=time.perf_counter() - started,
                   compute_wall_s=sum(row["wall_s"] for row in rows),
                   clip_frequency=statistics.mean(int(row["clipped"]) for row in rows),
                   mean_preclip_norm=statistics.mean(row["preclip_norm"] for row in rows),
                   moment_samples=sum("vhat_mean" in row for row in rows),
                   peak_allocated_bytes=max((r["peak_allocated_bytes"] for r in rows
                                              if r["peak_allocated_bytes"] is not None), default=None))
    return summary, skipped


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "features", "contract", "checkpoint", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--arm", choices=("full", "cheap", "ht"), required=True)
    p.add_argument("--updates", type=int, help="maximum completed updates (default 8 without a time budget)")
    p.add_argument("--active-seconds", type=float, help="stop after the completed update crossing this active time")
    p.add_argument("--lr", type=float, help="constant learning rate, defaulting to train.lr")
    p.add_argument("--seed", type=int, default=42, help="shared data-order and logical-anchor seed")
    p.add_argument("--draw-seed", type=int, default=101, help="independent HT correction stream")
    p.add_argument("--host-threads", type=int, default=min(8, torch.get_num_threads()))
    p.add_argument("--moment-every", type=int, default=1,
                   help="sample all-coordinate optimizer moments every N completed updates; 0 disables")
    p.add_argument("--image-fraction", type=float, default=.5)
    p.add_argument("--anchor-fraction", type=float, default=.5)
    p.add_argument("--merge-cheap-passes", action="store_true",
                   help="HT only: combine the cheap base and cheap correction into one weighted backward")
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args(argv)
    if args.updates is None and args.active_seconds is None:
        args.updates = 8
    if args.updates is not None and args.updates < 1:
        p.error("--updates must be positive")
    if args.active_seconds is not None and (not math.isfinite(args.active_seconds) or args.active_seconds <= 0):
        p.error("--active-seconds must be finite and positive")
    if args.moment_every < 0:
        p.error("--moment-every must be nonnegative")
    if args.merge_cheap_passes and args.arm != "ht":
        p.error("--merge-cheap-passes requires --arm ht")
    if args.host_threads < 1 or not (0 < args.image_fraction <= 1 and 0 < args.anchor_fraction <= 1):
        p.error("use positive threads and fractions in (0, 1]")
    torch.set_num_threads(args.host_threads)
    try:
        cfg = load_control_config(args)
    except ValueError as err:
        p.error(str(err))
    train = cfg["train"]
    lr = args.lr if args.lr is not None else float(train.get("lr", 0.))
    if not math.isfinite(lr) or lr <= 0:
        p.error("provide a finite, positive --lr or train.lr")
    train["lr"] = lr
    clip = float(train.get("max_grad_norm", 1.))
    if not math.isfinite(clip) or clip <= 0 or int(train.get("micro_batch_size", 8)) < 1:
        p.error("use finite, positive max_grad_norm and positive micro_batch_size")

    validate_runtime_config(cfg, require_devices=True)
    device = torch.device(train.get("device", "cuda:0"))
    runtime.seed_all(args.seed, device)
    contract, dataset, module, parent_step = load_sources(args, cfg, include_parent_step=True)
    tied_head = module.embed_tokens.weight is module.lm_head.weight
    checkpoint_meta = get_algorithm("dflash").checkpoint_metadata(contract, cfg, module.draft_model.config)
    gc.collect()
    place_module(module, train, device)
    adam = ControlAdamW(module, train, device)
    args.out.mkdir(parents=True, exist_ok=False)

    lineage = dict(parent_checkpoint_sha256=sha256_file(args.checkpoint), parent_step=parent_step,
                   feature_source_digest=offline_feature_digest(args.features),
                   contract_sha256=sha256_file(args.contract), config_sha256=sha256_file(args.config),
                   worktree_source_sha256=worktree_source_digest(Path(__file__).resolve()))
    control = dict(**lineage, arm=args.arm, seed=args.seed,
                   draw_seed=args.draw_seed if args.arm == "ht" else None,
                   image_fraction=args.image_fraction, anchor_fraction=args.anchor_fraction,
                   updates_limit=args.updates, active_seconds_limit=args.active_seconds,
                   moment_every=args.moment_every,
                   merged_cheap_passes=args.merge_cheap_passes,
                   optimizer={"name": "AdamW", "schedule": "constant", "state_initialization": "fresh",
                              "master_dtype": "float32", "lr": lr, "max_grad_norm": clip,
                              **{key: adam.optimizer.defaults.get(key)
                                 for key in ("betas", "eps", "weight_decay", "foreach", "fused")}})
    summary, skipped = train_arm(args, cfg, contract, dataset, module, adam, clip)

    checkpoint = args.out / "ckpt_final.pt"
    temporary = checkpoint.with_suffix(".pt.tmp")
    torch.save(dict(format="vlm-dflash-ckpt-v1", algorithm="dflash", **checkpoint_meta,
                    head="tied_embedding" if tied_head else "target_lm_head",
                    identity=identity_from_contract(contract), capture_layer_ids=contract_capture_layer_ids(contract),
                    feature_mode="offline", feature_backend="feature_store",
                    feature_source_digest=lineage["feature_source_digest"], draft_device=str(device),
                    draft_backend=device.type, training_control={**control, "summary": summary},
                    step=summary["updates_completed"],
                    model={name: tensor.detach().cpu() for name, tensor in module.draft_model.state_dict().items()}),
               temporary)
    temporary.replace(checkpoint)
    result = dict(**control, summary=summary, skipped=skipped,
                  checkpoint=checkpoint.name, checkpoint_sha256=sha256_file(checkpoint),
                  config=cfg, host_threads=args.host_threads, torch=str(torch.__version__), device=str(device),
                  device_name=runtime.device_name(device), execution=module.execution_switches(),
                  attention=module.attention_runtime_report(),
                  timing_scope="Active wall measures synchronized feature loading, collation, transfer, anchor "
                               "sampling, forward, backward, FP32 gradient accumulation, clipping, AdamW, and "
                               "master copy from the first update. Skipped batches contribute their elapsed time. "
                               "Loop wall also covers reporting and optimizer moment diagnostics.",
                  moment_scope="Bias correction uses each parameter's AdamW step and configured betas. "
                               "All trainable coordinates count, including zeros, with epsilon added to sqrt(vhat).")
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
