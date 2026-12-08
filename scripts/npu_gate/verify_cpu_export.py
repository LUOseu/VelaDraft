#!/usr/bin/env python3
"""Load and forward an exported draft on CPU with no torch_npu in the process.

Run with ``TORCH_DEVICE_BACKEND_AUTOLOAD=0`` so a machine that merely *has*
torch_npu installed cannot autoload it. The report records whether torch_npu
ever entered ``sys.modules``; the check fails if it did.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vlm_dflash.dflash.mask import create_dflash_sdpa_mask
from vlm_dflash.export.hf import load_export
from vlm_dflash.utils import read_json, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--anchors", type=int, default=2)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if "torch_npu" in sys.modules:
        raise SystemExit("torch_npu was imported before the check started; rerun with TORCH_DEVICE_BACKEND_AUTOLOAD=0.")

    started = time.perf_counter()
    model, exported = load_export(args.export)
    contract = read_json(args.export / "target_contract.json")
    hidden = int(contract["text"]["hidden_size"])
    draft = exported["drafter"]
    block = int(draft["block_size"])
    target_layers = [int(layer) for layer in draft["target_layer_ids"]]
    anchors = torch.tensor([[2, 2 + block]], dtype=torch.long)
    if args.anchors != anchors.shape[1]:
        raise ValueError("Keep the anchor count in sync with the check tensor.")
    keep = torch.ones_like(anchors, dtype=torch.bool)
    context = 2 * block
    mask = create_dflash_sdpa_mask(
        anchors, keep, context, block, torch.device("cpu"), torch.float32,
    )
    generator = torch.Generator().manual_seed(7)
    target_hidden = torch.randn(
        1, context, len(target_layers) * hidden, generator=generator,
    )
    noise = torch.randn(1, anchors.numel() * block, hidden, generator=generator)
    position_ids = torch.arange(context + anchors.numel() * block).unsqueeze(0)
    # A text-only prompt makes all three MRoPE axes identical.
    multimodal_position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
    model.eval()
    with torch.no_grad():
        logits = model(
            position_ids=position_ids,
            multimodal_position_ids=multimodal_position_ids,
            attention_mask=mask,
            noise_embedding=noise,
            target_hidden=target_hidden,
        )
    expected = (1, anchors.numel() * block, hidden)
    if tuple(logits.shape) != expected:
        raise RuntimeError(f"Draft forward returned {tuple(logits.shape)}, expected {expected}.")
    if not torch.isfinite(logits).all():
        raise RuntimeError("Draft forward produced non-finite values.")
    if "torch_npu" in sys.modules:
        raise RuntimeError("torch_npu entered sys.modules during the CPU export check.")
    report = {
        "artifact": "q3vl8b-hf-draft-cpu-check-v1",
        "export": str(args.export),
        "device": "cpu",
        "torch_npu_imported": False,
        "torch_device_backend_autoload": "0",
        "method": exported["method"],
        "target_layer_ids": target_layers,
        "hidden_size": hidden,
        "block_size": block,
        "context_tokens": context,
        "anchors": anchors.tolist(),
        "output_shape": list(logits.shape),
        "output_finite": True,
        "output_abs_mean": round(float(logits.abs().mean()), 6),
        "seconds": round(time.perf_counter() - started, 3),
        "torch": str(torch.__version__),
        "python": sys.version.split()[0],
    }
    if args.report is not None:
        report_path = args.report
    elif args.export.is_dir():
        report_path = args.export / "cpu_check.json"
    else:
        report_path = args.export.with_name("cpu_check.json")
    write_json(report_path, report)
    print(json.dumps({key: report[key] for key in (
        "device", "torch_npu_imported", "output_shape", "seconds")}), flush=True)
    print(report_path)


if __name__ == "__main__":
    main()
