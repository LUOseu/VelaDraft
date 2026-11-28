"""Audit the real optimizer's final weight artifact before releasing scratch space."""

import argparse
import hashlib
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vlm_dflash.utils import sha256_file, write_json


def audit(initial_path, final_path):
    initial = torch.load(initial_path, weights_only=True, mmap=True, map_location="cpu")
    final = torch.load(final_path, weights_only=True, mmap=True, map_location="cpu")
    if initial["model"].keys() != final["model"].keys():
        raise ValueError("Native OPD changed the model parameter schema.")
    changed, total = 0, 0
    digests = {}
    for name, updated in final["model"].items():
        before = initial["model"][name].to(updated.dtype)
        if not torch.isfinite(updated).all():
            raise ValueError(f"Nonfinite trained parameter {name}.")
        changed += int(updated.ne(before).sum())
        total += updated.numel()
        digests[name] = hashlib.sha256(memoryview(updated.contiguous().view(torch.uint8).numpy())).hexdigest()
    if changed == 0:
        raise ValueError("The finished checkpoint did not change any model weights.")
    return {
        "step": final["step"], "initial_sha256": sha256_file(initial_path),
        "final_sha256": sha256_file(final_path), "total_elements": total, "elements_changed_vs_initial": changed,
        "training_plan_digest": final["training_plan_digest"], "on_policy_training": final["on_policy_training"],
        "tensor_sha256": digests,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("final", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, audit(args.initial, args.final))
