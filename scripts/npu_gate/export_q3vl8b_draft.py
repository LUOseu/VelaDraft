#!/usr/bin/env python3
"""Assemble one visual-sharded training result as a run dir and export the HF draft.

``scripts/train_visual_sharded.py`` writes ``ckpt_final.pt`` and
``train_summary.json`` directly under its output directory, while
``vlm_dflash.export.hf.export_run`` expects a run directory with
``contract.json``, ``config.json`` and ``train/``. This script stages that
layout (hard-linking the checkpoint when possible) and then runs the repo's
own ``export_run`` so the portable artifact has exactly the standard format.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vlm_dflash.config import load_config
from vlm_dflash.export.hf import export_run, load_export
from vlm_dflash.utils import read_json, sha256_file, write_json


def stage_run_dir(run_dir, contract_path, config_path, checkpoint, train_summary):
    if run_dir.exists():
        raise FileExistsError(run_dir)
    (run_dir / "train").mkdir(parents=True)
    shutil.copyfile(contract_path, run_dir / "contract.json")
    write_json(run_dir / "config.json", load_config(config_path))
    destination = run_dir / "train" / "ckpt_final.pt"
    try:
        os.link(checkpoint, destination)
    except OSError:
        shutil.copyfile(checkpoint, destination)
    if train_summary is not None:
        shutil.copyfile(train_summary, run_dir / "train" / "train_summary.json")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-summary", type=Path)
    parser.add_argument("--run-dir", type=Path, help="staging run dir (default: <out>-run)")
    parser.add_argument("--out", type=Path, required=True, help="portable HF export directory")
    parser.add_argument("--report", type=Path, help="defaults to <out>.json next to the export")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    run_dir = args.run_dir or args.out.parent / f"{args.out.name}-run"
    checkpoint = stage_run_dir(
        run_dir, args.contract, args.config, args.checkpoint, args.train_summary,
    )
    export_dir = export_run(run_dir, checkpoint="ckpt_final.pt", out_dir=args.out)
    model, exported = load_export(export_dir)
    report = {
        "artifact": "q3vl8b-hf-draft-export-check-v1",
        "export": str(export_dir),
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "method": exported["method"],
        "adapter": exported["adapter"],
        "target_model_fingerprint": exported["target"]["model_fingerprint"],
        "feature_mode": exported["feature_mode"],
        "drafter": {
            key: exported["drafter"].get(key) for key in (
                "num_hidden_layers", "block_size", "mask_token_id", "target_layer_ids",
                "capture_layer_ids", "attention_backend", "training_attention_backend",
            )
        },
        "spatial_rope": exported["drafter"]["spatial_rope"],
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "files": {
            path.name: path.stat().st_size
            for path in sorted(export_dir.iterdir()) if path.is_file()
        },
        "torch": str(torch.__version__),
    }
    report_path = args.report or args.out.with_name(f"{args.out.name}.json")
    write_json(report_path, report)
    print(json.dumps({key: report[key] for key in (
        "method", "adapter", "trainable_parameters", "target_model_fingerprint")}), flush=True)
    print(report_path)


if __name__ == "__main__":
    main()
