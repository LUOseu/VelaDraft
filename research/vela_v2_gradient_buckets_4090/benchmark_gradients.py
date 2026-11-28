"""Measure actual Gloo reductions using published DFlash parameter shapes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
import time

import torch
from torch import distributed as dist
from transformers import Qwen3Config

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
from vlm_dflash.dflash.visual_sharded_training import _sum_replicated_gradients
from vlm_dflash.utils import sha256_file


def parameter_shapes(path):
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if checkpoint.get("format") != "vlm-dflash-ckpt-v1" or checkpoint.get("algorithm", "dflash") != "dflash":
        raise ValueError("A published DFlash checkpoint is required.")
    config = Qwen3Config.from_dict(checkpoint["draft_config"])
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        draft = Qwen3DFlashDraftModel(config)
    shapes = [(name, tuple(param.shape)) for name, param in draft.named_parameters() if param.requires_grad]
    if any(tuple(checkpoint["model"][name].shape) != shape for name, shape in shapes):
        raise ValueError("The reconstructed parameter layout does not match the checkpoint.")
    return shapes


def run(args):
    torch.set_num_threads(args.cpu_threads)
    dist.init_process_group("gloo")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        shapes = parameter_shapes(args.checkpoint)
        gradients = tuple(torch.empty(shape, dtype=torch.float32) for _, shape in shapes)
        contribution = [float(rank + 1 + index % 7) for index in range(len(gradients))]
        expected = [float(world * (world + 1) // 2 + world * (index % 7)) for index in range(len(gradients))]
        windows = []
        for repeat in range(args.repeats + 1):
            order = args.buckets if repeat % 2 == 0 else reversed(args.buckets)
            for cap in order:
                for grad, value in zip(gradients, contribution, strict=True):
                    grad.fill_(value)
                dist.barrier()
                started = time.perf_counter()
                sync = _sum_replicated_gradients(gradients, cap << 20)
                elapsed = time.perf_counter() - started
                for grad, value in zip(gradients, expected, strict=True):
                    extrema = torch.aminmax(grad)
                    if float(extrema.min) != value or float(extrema.max) != value:
                        raise ValueError(f"Gradient sum changed with the {cap} MiB bucket cap on rank {rank}.")
                windows.append({"repeat": repeat, "warmup": not repeat, "bucket_mib": cap,
                                "seconds": elapsed, "elementwise_verified": True, **asdict(sync)})
            if rank == 0:
                print(f"Gradient comparison repeat {repeat}/{args.repeats} complete", flush=True)
        observations = [None] * world
        dist.all_gather_object(observations, windows)
        if rank == 0:
            result = {
                "backend": "gloo", "device": "cpu", "world": world, "cpu_threads": args.cpu_threads,
                "parameters": shapes, "checkpoint_sha256": sha256_file(args.checkpoint),
                "torch": str(torch.__version__), "platform": platform.platform(),
                "bucket_mib": args.buckets, "repeats": args.repeats, "windows_by_rank": observations,
                "scope": "FP32 gradient tensors with the checkpoint's trainable parameter shapes. "
                         "Timed packing, Gloo all-reduce and copy back. Input refresh, correctness checks "
                         "and barriers are outside the timed windows."
            }
            with args.out.open("x") as output:
                json.dump(result, output, indent=2, allow_nan=False)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--buckets", type=int, nargs="+", default=[0, 64, 128, 256])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    if (args.repeats < 1 or args.cpu_threads < 1 or min(args.buckets) < 0
            or len(set(args.buckets)) != len(args.buckets)):
        parser.error("Use positive repeats and threads and unique nonnegative MiB caps.")
    run(args)
