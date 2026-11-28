"""Time two HT implementations on the same real batches, weights and draws."""

import argparse
import gc
import json
from pathlib import Path
import random
from statistics import median
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_multifidelity_control import (
    AdamReplay, compare_gradients, load_batch, load_control_config, load_sources, place_module,
    run_arm, worktree_source_digest,
)
from vlm_dflash import runtime
from vlm_dflash.config import validate_runtime_config
from vlm_dflash.dflash.features import offline_feature_digest
from vlm_dflash.utils import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "features", "contract", "checkpoint", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    args.seed = 42
    torch.set_num_threads(4)
    cfg = load_control_config(args)
    train = cfg["train"]
    train["lr"] = 0.
    validate_runtime_config(cfg, require_devices=True)
    device = torch.device(train["device"])
    runtime.seed_all(args.seed, device)
    contract, data, module = load_sources(args, cfg)
    gc.collect()
    place_module(module, train, device)
    adam = AdamReplay(module, train, device)
    runtime.seed_all(args.seed, device)
    image_id = int(contract["tokens"]["image_token_id"])
    order = torch.randperm(len(data), generator=torch.Generator().manual_seed(args.seed)).tolist()
    width = int(train["micro_batch_size"])
    rng = {arm: random.Random(101) for arm in ("separate", "merged")}
    rows = []
    for step, offset in enumerate(range(0, 14 * width, width), 1):
        indices = order[offset:offset + width]
        batch, ids = load_batch(data, indices, image_id, device)
        table = module._sample_anchor_positions(batch["input_ids"].size(1), batch["loss_mask"], device)
        readings = {}
        for arm in (("separate", "merged") if step % 2 else ("merged", "separate")):
            adam.load(arm)
            gradient, details = run_arm(
                module, batch, table, "ht", train["max_grad_norm"], rng=rng[arm], adam=adam,
                merge_cheap_passes=arm == "merged",
            )
            moments = adam.save(arm)
            readings[arm] = gradient, moments, details
        separate, var_separate, a = readings["separate"]
        merged, var_merged, b = readings["merged"]
        if a["draw"] != b["draw"]:
            raise ValueError("The paired low-fidelity passes used different correction draws.")
        error = compare_gradients(separate, merged, a["clip_scale"], b["clip_scale"],
                                  var_separate, var_merged, step)
        rows.append({"step": step, "warmup": step <= 2, "ids": ids,
                     "logical_anchors": [indexes[keep].tolist() for indexes, keep in zip(*table)],
                     "separate": a, "merged": b, "error": error})
        del batch, table, readings, gradient, moments, separate, merged, var_separate, var_merged
        print(f"paired fixed-weight update {step}/14", flush=True)
    timed = rows[2:]
    summary = {}
    for arm in rng:
        measurements = [row[arm] for row in timed]
        summary[arm] = {
            "update_ms_p50": 1000 * median(row["wall_s"] for row in measurements),
            "gradient_ms_p50": 1000 * median(row["gradient_wall_s"] for row in measurements),
            "max_peak_bytes": max(row["peak_allocated_bytes"] for row in measurements),
            "physical_passes": sum(len(row["stages"]) for row in measurements),
        }
    result = {"seed": args.seed, "draw_seed": 101, "config": cfg, "rows": rows, "summary": summary,
              "checkpoint_sha256": sha256_file(args.checkpoint), "feature_digest": offline_feature_digest(args.features),
              "source_sha256": worktree_source_digest(Path(__file__).resolve()),
              "contract_sha256": sha256_file(args.contract), "device": runtime.device_name(device),
              "torch": str(torch.__version__)}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
