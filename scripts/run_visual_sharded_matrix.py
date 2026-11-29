#!/usr/bin/env python3
"""Run resumable 32K, 64K and 128K visual-shard smoke or captured cases."""

from argparse import ArgumentParser
import os
from pathlib import Path
from shutil import disk_usage
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash.utils import read_json, sha256_file, write_json


ROOT = Path(__file__).resolve().parents[1]
CONTEXTS = (32768, 65536, 131072)


def preflight(ranks):
    command = """import torch
devices = torch.cuda.device_count()
if devices < RANKS or not torch.distributed.is_nccl_available():
    raise SystemExit(f'Require {RANKS} visible CUDA devices with NCCL, found {devices}')
for gpu in range(RANKS):
    print(gpu, torch.cuda.get_device_name(gpu), torch.cuda.mem_get_info(gpu))
""".replace("RANKS", str(ranks))
    subprocess.run([sys.executable, "-c", command], timeout=60, check=True)


def sources(record):
    paths = {name: Path(record[name]).resolve() for name in ("features", "contract", "checkpoint")}
    if not paths["features"].is_dir() or not paths["contract"].is_file() or not paths["checkpoint"].is_file():
        raise FileNotFoundError("Each captured case needs a feature store, contract and draft checkpoint.")
    if sha256_file(paths["checkpoint"]) != record["checkpoint_sha256"]:
        raise ValueError(f"The draft checkpoint selected for {paths['features']} differs from the manifest.")
    return [part for name, path in paths.items() for part in (f"--{name}", str(path))]


def run(args):
    preflight(args.ranks)
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    print(f"{root}: {disk_usage(root).free / 2**30:.2f} GiB available for reports and rolling checkpoints", flush=True)
    manifest = read_json(args.capture_manifest) if args.capture_manifest else None
    for length in CONTEXTS:
        commands = ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.ranks}",
                    "scripts/train_visual_sharded.py", "--backend", "nccl", "--context-parallel-size", str(args.ranks),
                    "--draft-dtype", "bfloat16", "--steps", str(args.steps), "--anchors", str(args.anchors),
                    "--profile-phases", "--no-save-weights", "--save-state-every", str(args.save_state_every)]
        if args.fused_visual:
            commands.append("--fused-visual")
        case = {"visual_rows": length, "scope": "captured" if manifest else "synthetic"}
        if manifest:
            case["capture"] = manifest[str(length)]
            commands.extend(sources(case["capture"]))
        else:
            commands.extend(("--visual-rows", str(length)))
        case["command"] = commands
        directory = root / f"visual-{length}"
        directory.mkdir(exist_ok=True)
        plan = directory / "case.json"
        if plan.exists() and read_json(plan) != case:
            raise ValueError(f"Run settings changed in {directory}. Use a fresh output root.")
        if not plan.exists():
            write_json(plan, case)
        attempts = sorted(directory.glob("attempt-*"))
        if any((attempt / "train_summary.json").is_file() for attempt in attempts):
            continue
        checkpoint = next((attempt / "train_state.pt" for attempt in reversed(attempts)
                           if (attempt / "train_state.pt").is_file()), None)
        if checkpoint is not None:
            commands.extend(("--resume-state", str(checkpoint)))
        output = directory / f"attempt-{time.time_ns()}"
        env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1")}
        with output.with_suffix(".log").open("x") as log:
            subprocess.run([sys.executable, *commands, "--out", str(output)], cwd=ROOT, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        report = read_json(output / "train_summary.json")
        if report["backend"] != "nccl" or report["context_parallel_size"] != args.ranks:
            raise ValueError(f"Unexpected collective or mesh in {output}.")
        print(output / "train_summary.json", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ranks", required=True, type=int)
    parser.add_argument("--anchors", type=int, default=64)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--save-state-every", type=int, default=2)
    parser.add_argument("--fused-visual", action="store_true")
    parser.add_argument("--capture-manifest", type=Path,
                        help="JSON keyed by 32768/65536/131072 with features, contract, checkpoint and checkpoint_sha256")
    args = parser.parse_args()
    if min(args.ranks, args.steps, args.anchors, args.save_state_every) < 1:
        parser.error("Provide positive ranks, steps, anchors and checkpoint interval.")
    run(args)
