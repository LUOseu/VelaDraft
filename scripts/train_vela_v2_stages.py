#!/usr/bin/env python3
"""Run EDR followed by fresh on-policy TV in separate train-opd processes."""

from __future__ import annotations

import argparse
import fcntl
import itertools
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vlm_dflash.config import apply_overrides, load_config
from vlm_dflash.data.sharegpt import load_sharegpt
from vlm_dflash.utils import read_json, sha256_file, sha256_json, write_json

EDR = "stage1_edr"
TV = "stage2_on_policy_tv"
FINAL = Path("train/ckpt_final.pt")
STATE = Path("train/opd_last.pt")
SUMMARY = Path("train/train_summary.json")
PLAN_FORMAT = "vlm-dflash-vela-v2-stage-plan-v1"


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Initial DFlash checkpoint for Stage 1")
    parser.add_argument("--run-dir", type=Path, required=True, help="Fresh output directory or the same staged run on resume")
    parser.add_argument("--edr-steps", type=int, required=True, help="Stage 1 optimizer updates")
    parser.add_argument("--tv-steps", type=int, required=True, help="Stage 2 optimizer updates with a new optimizer")
    parser.add_argument("--resume", action="store_true", help="Continue the saved plan, reusing completed stages")
    parser.add_argument("--save-every", type=int, default=10, help="Updates between resume states in each stage (default 10)")
    parser.add_argument("--anchors", type=int, default=4)
    parser.add_argument("--horizon", type=int, help="Proposal width, defaults to block_size - 1")
    parser.add_argument("--branches", type=int, default=2, help="Sampled branches per Stage 2 anchor")
    parser.add_argument("--chunk-rows", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--teacher-mode", choices=("tree", "indexed", "serial"), default="tree",
                        help="Stage 2 target branch scoring mode")
    parser.add_argument("--edr-visual-priority", type=float, default=0.0, help="Stage 1 visual sampling priority")
    parser.add_argument("--borrowed-visual-layers", type=int, nargs="+", help="Stage 2 Qwen3-VL target layer per draft layer")
    parser.add_argument("--borrowed-visual-budget", type=int, help="Stage 2 number of preceding image rows to borrow")
    parser.add_argument("--borrowed-anchor-execution", choices=("serial", "packed"), default="serial",
                        help="Stage 2 execution of anchors with borrowed visual KV")
    parser.add_argument("--set", action="append", default=[], help="Train config override applied to both stages")
    args = parser.parse_args(argv)
    if min(args.edr_steps, args.tv_steps, args.anchors, args.branches, args.chunk_rows) < 1 or args.save_every < 0:
        parser.error("steps, anchors, branches and chunk rows must be positive, and save-every nonnegative")
    if args.horizon is not None and args.horizon < 1:
        parser.error("horizon must be positive")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("temperature must be finite and positive")
    if not math.isfinite(args.edr_visual_priority) or args.edr_visual_priority < 0:
        parser.error("EDR visual priority must be finite and nonnegative")
    layers, budget = args.borrowed_visual_layers, args.borrowed_visual_budget
    if (layers is None) != (budget is None):
        parser.error("borrowed visual layers and budget must be supplied together")
    if layers is not None and (min(layers) < 0 or budget < 1):
        parser.error("borrowed visual KV requires zero-based layers and a positive budget")
    if layers is None and args.borrowed_anchor_execution != "serial":
        parser.error("--borrowed-anchor-execution requires Stage 2 borrowed visual KV")
    return args


def _build_plan(args, root):
    # Use the trainer's exact data identity, including the prepared media bytes.
    from vlm_dflash.dflash.train_opd import _source_digest

    config, dataset, checkpoint = args.config.resolve(), args.dataset_run.resolve(), args.checkpoint.resolve()
    effective_config = apply_overrides(load_config(config), args.set)
    rows_file, meta_file = dataset / "regen/target_data.jsonl", dataset / "data/meta.json"
    rows, media = load_sharegpt(rows_file, meta_path=meta_file)
    common = ["--config", str(config), "--dataset-run", str(dataset), "--anchors", str(args.anchors),
              "--chunk-rows", str(args.chunk_rows), "--temperature", str(args.temperature),
              "--save-every", str(args.save_every)]
    if args.horizon is not None:
        common.extend(("--horizon", str(args.horizon)))
    for override in args.set:
        common.extend(("--set", override))

    edr_options = ["--edr-visual-priority", str(args.edr_visual_priority)]
    tv_options = ["--branches", str(args.branches), "--teacher-mode", args.teacher_mode]
    if args.borrowed_visual_layers is not None:
        tv_options.extend(("--borrowed-visual-layers", *map(str, args.borrowed_visual_layers),
                           "--borrowed-visual-budget", str(args.borrowed_visual_budget)))
        if args.borrowed_anchor_execution != "serial":
            tv_options.extend(("--borrowed-anchor-execution", args.borrowed_anchor_execution))
    stages = []
    for name, objective, steps, start, options in (
        (EDR, "edr", args.edr_steps, checkpoint, edr_options),
        (TV, "on_policy_tv", args.tv_steps, root / EDR / FINAL, tv_options),
    ):
        stages.append({
            "name": name, "objective": objective, "steps": steps, "checkpoint": str(start),
            "arguments": [*common, "--run-dir", str(root / name), "--checkpoint", str(start),
                          "--objective", objective, "--steps", str(steps), *options],
        })
    plan = {
        "format": PLAN_FORMAT, "working_directory": str(Path.cwd()),
        "config_sha256": sha256_json(effective_config),
        "dataset_sha256": _source_digest(rows_file, meta_file, rows, media),
        "initial_checkpoint_sha256": sha256_file(checkpoint), "stages": stages,
    }
    return {**plan, "fingerprint": sha256_json(plan)}


def _lock_file(lock, description):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"{description} is already in use.") from exc


def _stage_result(root, stage, plan, initial_sha):
    directory = root / stage["name"]
    summary_path, checkpoint = directory / SUMMARY, directory / FINAL
    if not summary_path.is_file():
        return None
    summary = read_json(summary_path)
    run = summary["run"]
    options = run["options"]
    step = summary["stopped_at"]
    if (run["config_sha256"] != plan["config_sha256"] or run["dataset_sha256"] != plan["dataset_sha256"]
            or run["draft_checkpoint_sha256"] != initial_sha or options["objective"] != stage["objective"]
            or options["steps"] != stage["steps"] or not 0 <= step <= stage["steps"]):
        raise ValueError(f"The {stage['name']} summary disagrees with the saved stage plan.")
    if step != stage["steps"] or not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        return None
    return {
        "objective": stage["objective"], "steps": step, "initial_checkpoint_sha256": initial_sha,
        "checkpoint": str(checkpoint.relative_to(root)), "checkpoint_sha256": sha256_file(checkpoint),
        "train_summary": str(summary_path.relative_to(root)), "train_summary_sha256": sha256_file(summary_path),
    }


def _preserve_uncommitted(directory):
    if not directory.exists() or all(path.name == ".opd.lock" for path in directory.iterdir()):
        return
    with (directory / ".opd.lock").open("a") as lock:
        _lock_file(lock, str(directory))
        for attempt in itertools.count(1):
            archive = directory.with_name(f"{directory.name}.uncommitted-{attempt}")
            if not archive.exists():
                directory.rename(archive)
                print(f"Preserved interrupted stage files in {archive}", flush=True)
                return


def _run_stages(root, plan, lock):
    journal = root / "stage_results.json"
    results = (read_json(journal) if journal.exists()
               else {"plan_fingerprint": plan["fingerprint"], "stages": {}})
    if results["plan_fingerprint"] != plan["fingerprint"]:
        raise ValueError("Stage results disagree with the saved stage plan.")
    expected_input = plan["initial_checkpoint_sha256"]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    for stage in plan["stages"]:
        name = stage["name"]
        recorded = results["stages"].get(name)
        current = _stage_result(root, stage, plan, expected_input)
        if recorded is not None:
            if current != recorded:
                raise ValueError(f"The completed stage {name} checkpoint or summary changed.")
        else:
            if current is None:
                directory = root / name
                resume = (directory / STATE).is_file()
                if not resume:
                    _preserve_uncommitted(directory)
                command = [sys.executable, "-m", "vlm_dflash", "train-opd", *stage["arguments"]]
                if resume:
                    command.append("--resume")
                print(f"{'Resuming' if resume else 'Starting'} {name} for {stage['steps']} planned updates", flush=True)
                # Inherit the lock so a surviving trainer still owns this run
                # if the launcher is interrupted before the child exits.
                subprocess.run(command, check=True, cwd=plan["working_directory"], env=env, pass_fds=(lock.fileno(),))
                current = _stage_result(root, stage, plan, expected_input)
                if current is None:
                    raise RuntimeError(f"{name} returned without its completed training summary and final checkpoint.")
            results["stages"][name] = current
            if name == TV:
                results["final_checkpoint"] = current["checkpoint"]
            write_json(journal, results)
        expected_input = current["checkpoint_sha256"]
    return root / results["final_checkpoint"]


def main(argv=None):
    args = _parse_args(argv)
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock_path, plan_path = root / ".vela_v2_stages.lock", root / "stage_plan.json"
    with lock_path.open("a") as lock:
        _lock_file(lock, str(root))
        if args.resume and not plan_path.is_file():
            raise ValueError(f"No saved stage plan in {root}.")
        if not args.resume and any(path != lock_path for path in root.iterdir()):
            raise FileExistsError(f"Use a fresh stage output directory or request --resume: {root}")
        plan = _build_plan(args, root)
        if args.resume:
            if read_json(plan_path) != plan:
                raise ValueError("Resume requires the same stage plan, config, dataset and initial checkpoint.")
        else:
            write_json(plan_path, plan)
        final = _run_stages(root, plan, lock)
    print(f"Final checkpoint {final}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from None
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
