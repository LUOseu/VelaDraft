#!/usr/bin/env python3
"""Warm-start a published DFlash drafter into Borrowed 0-KV + PAVB.

The preflight is deliberately stricter than training: it proves the checkpoint
state dict, routing, target identity and continuation recipe before any NPU is
allocated, so a failed compatibility check cannot waste a training window.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import apply_overrides, load_config
from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
from vlm_dflash.dflash.post_attention_value_bridge import configure_pavb
from vlm_dflash.provenance import identity_diff, identity_from_contract
from vlm_dflash.utils import sha256_file, write_json

CHECKPOINT_MODULES = ("fc.weight", "norm.weight", "hidden_norm.weight")


def load_published_checkpoint(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("format") != "vlm-dflash-ckpt-v1":
        raise ValueError(f"{path} is not a vlm-dflash-ckpt-v1 checkpoint.")
    return checkpoint


def _require(condition, message, errors):
    if not condition:
        errors.append(message)


def compatibility_report(config_path: Path, checkpoint_path: Path, *, layers, pavb_mode, pavb_init,
                         visual_budget, selection="topk_attn", overrides=()) -> dict:
    cfg = apply_overrides(load_config(config_path), list(overrides))
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    identity = identity_from_contract(contract)
    checkpoint = load_published_checkpoint(checkpoint_path)
    draft_config = checkpoint["draft_config"]
    dflash_config = draft_config.get("dflash_config") or {}
    num_target_layers = int(contract["text"]["num_target_layers"])
    errors = []

    _require(checkpoint.get("algorithm") == "dflash", f"algorithm is {checkpoint.get('algorithm')!r}, not dflash", errors)
    _require(dflash_config.get("pavb") is None, "checkpoint already carries PAVB settings", errors)
    _require(not (checkpoint.get("on_policy_training") or {}).get("borrowed_visual_kv"),
             "checkpoint already carries borrowed visual KV metadata", errors)
    expected_layers = int(cfg["drafter"]["num_hidden_layers"])
    _require(int(draft_config["num_hidden_layers"]) == expected_layers == len(layers),
             f"draft depth is checkpoint={draft_config.get('num_hidden_layers')} config={expected_layers} "
             f"requested={len(layers)}", errors)
    _require(int(checkpoint["block_size"]) == int(cfg["drafter"]["block_size"]),
             f"block size is checkpoint={checkpoint.get('block_size')} config={cfg['drafter']['block_size']}", errors)
    _require(int(checkpoint["mask_token_id"]) == int(cfg["drafter"]["mask_token_id"]),
             f"mask token is checkpoint={checkpoint.get('mask_token_id')} config={cfg['drafter']['mask_token_id']}",
             errors)
    _require(list(checkpoint["target_layer_ids"]) == list(contract["layers"]["draft_layer_ids"]),
             f"draft routing is checkpoint={checkpoint.get('target_layer_ids')} "
             f"contract={contract['layers']['draft_layer_ids']}", errors)
    _require(len(set(layers)) == len(layers) and all(0 <= layer < num_target_layers for layer in layers),
             f"borrowed visual layers {list(layers)} must be distinct and inside {num_target_layers} target layers",
             errors)
    _require(pavb_mode in ("cross_head", "per_head"), f"unsupported PAVB mode {pavb_mode!r}", errors)
    _require(pavb_init in ("draft", "target"), f"unsupported PAVB initialization {pavb_init!r}", errors)
    _require(visual_budget is None or visual_budget > 0, "visual budget must be positive", errors)
    _require(selection in ("full", "topk_attn"), f"visual selection {selection!r} cannot use a visual budget", errors)
    identity_differences = identity_diff(identity, checkpoint["identity"])
    if identity_differences:
        errors.append("target identity mismatch:\n    " + "\n    ".join(identity_differences))

    module_report = {}
    if not errors:
        algorithm = get_algorithm("dflash")
        probe = algorithm.build_inference_module(checkpoint["draft_config"], "sdpa")
        try:
            probe.load_state_dict(checkpoint["model"], strict=True)
        except RuntimeError as error:
            errors.append(f"state dict does not load strictly: {error}")
        else:
            configure_pavb(probe, pavb_mode, layers, target=None)
            for layer in probe.layers:
                attention = layer.self_attn
                if attention.pavb is None:
                    errors.append("PAVB bridge was not installed for an existing draft layer")
                    break
                if attention.pavb.output_projection.weight.shape != attention.o_proj.weight.shape:
                    errors.append("PAVB output projection does not match the draft output geometry")
                    break
            module_report = {
                "checkpoint_parameters": sum(t.numel() for t in checkpoint["model"].values()),
                "pavb_parameters": sum(
                    tensor.numel() for layer in probe.layers for tensor in layer.self_attn.pavb.parameters()
                ),
                "bridge_mode": probe.config.dflash_config["pavb"]["mode"],
                "bridge_target_layers": probe.config.dflash_config["pavb"]["target_layer_ids"],
                "separate_query": probe.config.dflash_config["pavb"]["separate_query"],
            }
        del probe
    del checkpoint

    return {
        "config_path": str(config_path.resolve()),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "target_identity": identity,
        "identity_differences": identity_differences,
        "borrowed_visual_layers": list(layers),
        "pavb_mode": pavb_mode,
        "pavb_init": pavb_init,
        "visual_budget": visual_budget,
        "visual_selection": selection,
        "num_target_layers": num_target_layers,
        "modules": module_report,
        "errors": errors,
        "compatible": not errors,
    }


def training_command(args) -> list[str]:
    python = os.environ.get("VLM_DFLASH_PYTHON", sys.executable)
    layers = [str(layer) for layer in args.layers]
    command = [
        python, "-m", "vlm_dflash", "train-opd",
        "--config", str(args.config.resolve()),
        "--set", "drafter.attention_backend=sdpa",
        "--set", f"train.seed={args.seed}",
        "--set", f"train.grad_accumulation_steps={args.accumulation}",
        "--dataset-run", str(args.dataset_run.resolve()),
        "--checkpoint", str(args.checkpoint.resolve()),
        "--objective", "reference_ce",
        "--teacher-hidden-capture", "selected",
        "--visual-route-layers", *layers,
        "--anchors", str(args.anchors),
        "--steps", str(args.steps),
        "--run-dir", str(args.run_dir.resolve()),
        "--visual-selection", args.visual_selection,
        "--borrowed-visual-layers", *layers,
        "--borrowed-visual-budget", str(args.visual_budget),
        "--borrowed-anchor-execution", "packed",
        "--borrowed-frozen-visual-backward",
        "--pavb-mode", args.pavb_mode,
        "--pavb-init", args.pavb_init,
    ]
    if args.kl_weight:
        command.extend(["--reference-kl-weight", str(args.kl_weight)])
    if args.save_weights_only:
        command.append("--save-weights-only")
    if args.set:
        for override in args.set:
            command.extend(["--set", override])
    return command


def _add_common(parser):
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[17, 25, 33])
    parser.add_argument("--pavb-mode", choices=("cross_head", "per_head"), default="cross_head")
    parser.add_argument("--pavb-init", choices=("draft", "target"), default="draft")
    parser.add_argument("--visual-budget", type=int, default=128)
    parser.add_argument("--visual-selection", choices=("topk_attn", "full"), default="topk_attn")
    parser.add_argument("--set", action="append", default=[], help="Extra train-opd --set override (train only).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("check", help="Validate warm-start compatibility and print a JSON report.")
    _add_common(check)
    check.add_argument("--out", type=Path, help="Optional JSON report path.")
    train = sub.add_parser("train", help="Preflight, then run the warm-start continuation.")
    _add_common(train)
    train.add_argument("--dataset-run", required=True, type=Path)
    train.add_argument("--run-dir", required=True, type=Path)
    train.add_argument("--steps", type=int, default=256)
    train.add_argument("--anchors", type=int, default=32)
    train.add_argument("--accumulation", type=int, default=8)
    train.add_argument("--kl-weight", type=float, default=0.3)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--save-weights-only", action="store_true")
    train.add_argument("--execute", action="store_true", help="Run the command instead of printing it.")
    args = parser.parse_args()

    if args.action == "train" and (args.steps < 1 or args.anchors < 1 or args.accumulation < 1
                                   or not args.kl_weight >= 0):
        parser.error("steps, anchors and accumulation must be positive and KL weight nonnegative")
    report = compatibility_report(
        args.config, args.checkpoint, layers=args.layers, pavb_mode=args.pavb_mode,
        pavb_init=args.pavb_init, visual_budget=args.visual_budget, selection=args.visual_selection,
        overrides=args.set,
    )
    if args.action == "check":
        if args.out:
            write_json(args.out, report)
        print(json.dumps(report, indent=1))
        return 0 if report["compatible"] else 1

    if not (args.dataset_run / "regen" / "target_data.jsonl").is_file():
        report["errors"].append(f"dataset run has no regen/target_data.jsonl: {args.dataset_run}")
    if not (args.dataset_run / "data" / "meta.json").is_file():
        report["errors"].append(f"dataset run has no data/meta.json: {args.dataset_run}")
    if not report["compatible"]:
        print(json.dumps(report, indent=1))
        return 1
    command = training_command(args)
    print(json.dumps({**report, "command": command, "executed": bool(args.execute)}, indent=1))
    if not args.execute:
        return 0
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
