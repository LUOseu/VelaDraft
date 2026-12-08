#!/usr/bin/env python3
"""Time one fresh-process DFlash training arm on an existing offline feature store."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash import runtime
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.algorithms.registry import algorithm_name
from vlm_dflash.objectives import resolve_recipe
from vlm_dflash.config import load_config, validate_runtime_config, apply_overrides
from vlm_dflash.dflash.features import FeatureDataset, capture_layer_layout, offline_feature_digest
from vlm_dflash.dflash import train
from vlm_dflash.provenance import assert_identity, assert_source_identity, identity_from_contract
from vlm_dflash.utils import sha256_file


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--contract", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="new directory for this arm")
    p.add_argument("--warmup", type=int, default=12)
    p.add_argument("--updates", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--profile-optimizer", action="store_true",
                   help="record CUDA/NPU stream time for each complete FP32-master optimizer phase")
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args(argv)
    if args.updates < 1 or args.warmup < 0:
        p.error("updates must be positive and warmup nonnegative")
    cfg = apply_overrides(load_config(args.config), args.set)
    steps = args.warmup + args.updates
    cfg["train"].update(
        feature_mode="offline",
        timing_windows=[[args.warmup, steps]],
        save_final_state=False,
        lr=0.0,
        seed=args.seed,
    )
    validate_runtime_config(cfg, require_devices=True)
    contract = json.loads(args.contract.read_text())
    ds = FeatureDataset(
        args.features, mmap=bool(cfg["train"].get("offline_feature_mmap", False)),
        mmap_cache_shards=cfg["train"].get("offline_feature_mmap_cache_shards", 1),
    )
    identity = identity_from_contract(contract)
    assert_source_identity(identity, ds.store.manifest["identity"], "benchmark features")
    checkpoint = torch.load(args.checkpoint, mmap=True, weights_only=False, map_location="cpu")
    name = algorithm_name(cfg.get("algorithm"))
    recipe = resolve_recipe(cfg, name)
    if checkpoint.get("algorithm") != "dflash" or name != "dflash" or (recipe and recipe.name != "controlled_ce"):
        p.error("a published DFlash weights checkpoint and controlled CE config are required")
    assert_identity(identity, checkpoint["identity"], "benchmark checkpoint")
    head = torch.load(args.features / "target_head.pt", map_location="cpu", mmap=True, weights_only=False)
    if head["model_fingerprint"] != identity["model_fingerprint"]:
        p.error("feature store head and target identities differ")
    algorithm = get_algorithm("dflash")
    config = algorithm.build_draft_config(contract, cfg)
    module = algorithm.build_trainer_module(config, contract, cfg, head["embed_tokens"], head.get("lm_head"))
    module.configure_feature_layout(*capture_layer_layout(ds.store.manifest, contract["text"]["hidden_size"]))
    module.draft_model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint, head
    gc.collect()
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device(cfg["train"].get("device", "cuda:0"))
    if args.profile_optimizer and device.type not in ("cuda", "npu"):
        p.error("--profile-optimizer requires a CUDA or NPU training device")
    runtime.seed_all(args.seed)
    optimizer_events = []
    original_step = train._step_with_master_weights

    def timed_step(*args, **kwargs):
        start = runtime.create_event(device)
        end = runtime.create_event(device)
        stream = runtime.current_stream(device)
        start.record(stream)
        norm = original_step(*args, **kwargs)
        end.record(stream)
        optimizer_events.append((start, end))
        return norm

    update = timed_step if args.profile_optimizer else original_step
    with patch.object(train, "_step_with_master_weights", update):
        result = train.run_training_loop(
            module,
            ds,
            cfg,
            contract,
            device=device,
            total_steps=steps,
            seed=args.seed,
            shuffle=True,
            log_path=args.out / "updates.jsonl",
        )
    window = result["summary"]["instrument"]["windows"][0]
    source = hashlib.sha256()
    for path in sorted((Path(__file__).resolve().parents[1] / "vlm_dflash").rglob("*.py")):
        source.update(path.relative_to(Path(__file__).resolve().parents[1]).as_posix().encode())
        source.update(path.read_bytes())
    report = {
        "scope": "offline complete optimizer updates at lr=0; fixed-weight execution probe",
        "window": window,
        "seed": args.seed,
        "config": cfg,
        "worktree_source_sha256": source.hexdigest(),
        "feature_digest": offline_feature_digest(args.features),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "torch": str(torch.__version__),
        "device": str(device),
        "device_name": runtime.device_name(device),
        "execution": module.execution_switches(),
        "attention": module.attention_runtime_report(),
        "allocator_peak_scope": "synchronized measured window, forward + backward + FP32 AdamW",
    }
    if optimizer_events:
        # The training loop synchronizes at the end of its measurement window.
        report["optimizer_event_ms"] = [
            start.elapsed_time(end) for start, end in optimizer_events[args.warmup:]
        ]
    if int(cfg["train"].get("num_workers", 0)) == 0:
        report["feature_shard_cache"] = ds.store.cache_info()
    (args.out / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
