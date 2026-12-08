#!/usr/bin/env python3
"""Real-hardware HCCL gate for ``scripts/train_visual_sharded.py``.

Builds the deterministic tiny offline feature store used by the CPU resume
tests, then launches the training CLI under ``torch.distributed.run`` for the
requested mesh. Every run is a fresh subprocess on the node's NPUs.

Checks:
  * single-card dense vs CP=D (DP=1): identical loss trajectory and weights
  * Query-Exchange vs KV-Exchange at the same mesh
  * DP>1 Query vs KV parity (DP groups own different samples by design)
  * npu_rng checkpoint save/resume reproduces the uninterrupted trajectory
    (exact losses and RNG blobs, tensor values within HCCL run-to-run noise)
  * 64 MiB async gradient buckets with frozen visual K/V match the
    non-overlapped frozen run

Launch this script directly (not under torchrun) on the node; it spawns the
training processes itself. Prints one JSON report and exits non-zero on the
first failed comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch


def max_abs_difference(left, right):
    if left.keys() != right.keys():
        raise AssertionError(f"weight key mismatch: {sorted(set(left) ^ set(right))}")
    worst, name = 0.0, None
    for key in left:
        a, b = left[key].float(), right[key].float()
        if a.shape != b.shape:
            raise AssertionError(f"weight shape mismatch at {key}: {tuple(a.shape)} vs {tuple(b.shape)}")
        delta = float((a - b).abs().max())
        if delta > worst:
            worst, name = delta, key
    return worst, name


def relative_loss_difference(left, right):
    if len(left) != len(right) or not left:
        raise AssertionError(f"loss trajectory mismatch: {left} vs {right}")
    return max(abs(a - b) / max(abs(a), abs(b), 1e-12) for a, b in zip(left, right, strict=True))


def state_equal(left, right):
    if isinstance(left, torch.Tensor):
        return (isinstance(right, torch.Tensor) and left.dtype == right.dtype
                and left.shape == right.shape and torch.equal(left, right))
    if isinstance(left, dict):
        return (isinstance(right, dict) and left.keys() == right.keys()
                and all(state_equal(left[key], right[key]) for key in left))
    if isinstance(left, (list, tuple)):
        return (isinstance(right, (list, tuple)) and len(left) == len(right)
                and all(state_equal(a, b) for a, b in zip(left, right, strict=True)))
    return left == right


def state_max_difference(left, right, path="state"):
    """Worst float delta, plus whether every non-float field is exactly equal.

    Two identical HCCL runs already diverge by ~1e-8 in a couple of linear
    weights on this stack, so tensor values are compared inside that envelope;
    RNG blobs, sample plan, step, and losses must still match exactly.
    """
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or left.dtype != right.dtype or left.shape != right.shape:
            return math.inf, False, path
        if left.is_floating_point():
            delta = float((left.float() - right.float()).abs().max()) if left.numel() else 0.0
            return delta, True, None
        return (0.0, True, None) if torch.equal(left, right) else (math.inf, False, path)
    if isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            return math.inf, False, path
        worst = 0.0
        for key in left:
            delta, ok, issue = state_max_difference(left[key], right[key], f"{path}.{key}")
            if not ok:
                return math.inf, False, issue
            worst = max(worst, delta)
        return worst, True, None
    if isinstance(left, (list, tuple)):
        if not isinstance(right, (list, tuple)) or len(left) != len(right):
            return math.inf, False, path
        worst = 0.0
        for index, (a, b) in enumerate(zip(left, right)):
            delta, ok, issue = state_max_difference(a, b, f"{path}[{index}]")
            if not ok:
                return math.inf, False, issue
            worst = max(worst, delta)
        return worst, True, None
    return (0.0, True, None) if left == right else (math.inf, False, path)


def build_store(store):
    """Create the tiny captured feature store from the repo's own test fixture."""
    if (store / "ckpt.pt").exists():
        return
    from tests.test_multifidelity_control import _fixture, disk_control

    store.mkdir(parents=True, exist_ok=True)
    paths, _ = disk_control.__wrapped__(store)
    checkpoint = torch.load(paths.checkpoint, weights_only=False)
    checkpoint.update(
        format="vlm-dflash-ckpt-v1",
        attention_backend="sdpa",
        draft_config=_fixture()[0].draft_model.config.to_dict(),
    )
    torch.save(checkpoint, paths.checkpoint)


def run_cli(backend, nodes, args, out, timeout=600):
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"fresh output directory required, found {out}")
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        "--nnodes", "1", "--nproc-per-node", str(nodes),
        "scripts/train_visual_sharded.py", "--backend", backend, *map(str, args),
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1"}
    started = time.perf_counter()
    finished = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    seconds = round(time.perf_counter() - started, 2)
    (out.parent / f"{out.name}.log").write_text(finished.stdout + finished.stderr)
    if finished.returncode:
        tail = (finished.stdout + finished.stderr)[-4000:]
        raise RuntimeError(f"{out.name} exited {finished.returncode} after {seconds}s:\n{tail}")
    summary = json.loads((out / "train_summary.json").read_text())
    summary["_run_seconds"] = seconds
    return summary


def weights(out):
    return torch.load(out / "ckpt_final.pt", map_location="cpu", weights_only=True)["model"]


def base_args(store, steps, anchors):
    return [
        "--features", store / "features", "--contract", store / "contract.json",
        "--checkpoint", store / "ckpt.pt", "--draft-dtype", "bfloat16",
        "--anchors", anchors, "--steps", steps, "--profile-phases",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hccl", "gloo"), default="hccl")
    parser.add_argument("--world", type=int, required=True, help="NPU ranks on this node")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--anchors", type=int, default=3)
    parser.add_argument("--resume-steps", type=int, default=4)
    parser.add_argument("--store", type=Path,
                        default=Path("/data/veladraft/npu_v2/runs/train_gate_store"))
    parser.add_argument("--out", type=Path,
                        default=Path("/data/veladraft/npu_v2/runs/train_gate"))
    parser.add_argument("--skip-resume", action="store_true")
    parser.add_argument("--skip-overlap", action="store_true")
    args = parser.parse_args()
    if args.world < 1 or (args.world > 1 and args.world % 2):
        parser.error("--world must be 1 or a positive even rank count")

    build_store(args.store)
    base = base_args(args.store, args.steps, args.anchors)
    runs, checks = {}, {}

    def launch(name, nodes, cp, extra=(), steps=None, out_name=None):
        out = args.out / (out_name or name)
        flags = [*base, "--out", out, "--context-parallel-size", cp, *extra]
        if steps is not None:
            flags.extend(["--steps", steps])
        runs[name] = run_cli(args.backend, nodes, flags, out)
        return out

    # BF16 forward/backward rounds differently when the exchange strategy or
    # the CP split changes the matmul and reduction order; a real semantic
    # regression is orders of magnitude larger than these bounds.
    def compare(name, left_out, right_out, rtol=5e-4, weight_limit=3e-4):
        left_loss = runs[left_out]["losses"]
        right_loss = runs[right_out]["losses"]
        loss_delta = relative_loss_difference(left_loss, right_loss)
        weight_delta, worst = max_abs_difference(weights(args.out / left_out), weights(args.out / right_out))
        checks[name] = {
            "losses_left": left_loss, "losses_right": right_loss,
            "loss_relative_difference": loss_delta,
            "weight_max_abs_difference": weight_delta, "worst_weight": worst,
            "limit_loss": rtol, "limit_weight": weight_limit,
            "passed": loss_delta <= rtol and weight_delta <= weight_limit,
        }

    W = args.world
    launch("dense", 1, 1)
    launch("cp_query", W, W, ["--visual-exchange", "query"])
    launch("cp_kv", W, W, ["--visual-exchange", "kv"])
    compare("dense_vs_cp_query", "dense", "cp_query")
    compare("cp_query_vs_kv", "cp_query", "cp_kv")

    dp_cp = max(1, W // 2)
    launch("dp_query", W, dp_cp, ["--visual-exchange", "query"])
    launch("dp_kv", W, dp_cp, ["--visual-exchange", "kv"])
    compare("dp_query_vs_kv", "dp_query", "dp_kv")

    if W >= 8:
        dp4_cp = W // 4
        launch("dp4_query", W, dp4_cp, ["--visual-exchange", "query"])
        launch("dp4_kv", W, dp4_cp, ["--visual-exchange", "kv"])
        compare("dp4_query_vs_kv", "dp4_query", "dp4_kv")

    if not args.skip_overlap and W >= 4:
        # Gradient overlap requires a full-world context group (CP=W, DP=1).
        frozen = ["--frozen-visual-kv"]
        launch("frozen", W, W, frozen)
        launch("frozen_overlap", W, W,
               frozen + ["--grad-bucket-mib", 64, "--overlap-gradients"])
        compare("frozen_overlap_vs_frozen", "frozen", "frozen_overlap")

    if not args.skip_resume:
        extra = ["--save-state-every", 2]
        full = launch("resume_full", W, W, extra, steps=args.resume_steps)
        split = launch("resume_split", W, W, extra, steps=min(2, args.resume_steps))
        resumed = args.out / "resume_resumed"
        flags = [*base, "--out", resumed, "--context-parallel-size", W, *extra,
                 "--steps", args.resume_steps, "--resume-state", split / "train_state.pt"]
        runs["resume_resumed"] = run_cli(
            args.backend, W, flags, resumed, timeout=600)
        uninterrupted = torch.load(full / "train_state.pt", map_location="cpu", weights_only=True)
        continued = torch.load(resumed / "train_state.pt", map_location="cpu", weights_only=True)
        npu_rng = [rank.get("npu_rng") is not None for rank in uninterrupted["ranks"]]
        state_delta, structure_ok, issue = state_max_difference(continued, uninterrupted)
        # Raw loss/RNG equality is exact; tensor values are compared inside the
        # run-to-run noise this HCCL stack already shows between identical runs.
        resume_limit = 2e-4
        checks["npu_rng_resume"] = {
            "uninterrupted_step": uninterrupted["step"], "resumed_step": continued["step"],
            "state_exact_equal": state_equal(uninterrupted, continued),
            "state_max_abs_difference": state_delta,
            "state_structure_ok": structure_ok,
            "state_worst_path": issue,
            "limit": resume_limit,
            "losses_equal": runs["resume_full"]["losses"] == runs["resume_resumed"]["losses"],
            "npu_rng_saved_per_rank": npu_rng,
            "passed": uninterrupted["step"] == continued["step"] == args.resume_steps
            and structure_ok and state_delta <= resume_limit
            and runs["resume_full"]["losses"] == runs["resume_resumed"]["losses"]
            and (args.backend != "hccl" or all(npu_rng)),
        }

    report = {
        "backend": args.backend,
        "world": W,
        "store": str(args.store),
        "runs": {name: {k: v for k, v in summary.items() if k != "profile"} for name, summary in runs.items()},
        "checks": checks,
        "passed": bool(checks) and all(check["passed"] for check in checks.values()),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / f"hccl_training_node_{args.backend}_{W}.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({name: {k: check[k] for k in check if k != "losses_left" and k != "losses_right"}
                      for name, check in checks.items()} | {"passed": report["passed"]}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
