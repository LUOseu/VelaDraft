#!/usr/bin/env python3
"""Run pinned external competitors against an existing scaled P0 plan.

Register a JSON spec containing `repositories` (absolute checkout paths and full
Git revisions), `assets` (absolute paths mapped to SHA-256 hashes), and `stages`
(literal argv, working directory, and allocated `gpu_count` for each stage).
Stages are `prepare`, `train`, and `eval-{panel}-{25,50,75,100,final}`. Only
SpecForge MMFlash requires a separate `prepare` stage.

Each driver receives `P0_STAGE_REQUEST`, an absolute JSON file defining frozen
inputs, budget thresholds, and output paths. The preparation result reports
the campaign hash and, for MMFlash, counts for both Visual-KL teacher passes.
Training outputs `training_rows.jsonl` (one `{step, id}` entry per supervised
reference) and `milestones/{point}.json` (`campaign_sha256`, `step`,
`checkpoint_files`, `train_rows_sha256`, `train_meta_sha256`, `target_identity`,
and `initialization`). Checkpoint files map relative paths to SHA-256 hashes.
Evaluations return the campaign
and checkpoint hashes, target/dataset identity, greedy output settings, and
per-image prompt fingerprints, target/actual tokens, and verification rounds.
Drivers must publish result files atomically after closing their artifacts.
"""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import p0_time_to_quality as ttq
from scripts import run_p0_borrowed_pair as campaign
from vlm_dflash.utils import read_json, read_jsonl, sha256_file, sha256_json, write_json


METHODS = ("specforge_mmflash", "speculators_dflash", "dflash_edr")


def verify_preparation(method, result, *, train_count):
    if method == "specforge_mmflash":
        kl = result.get("visual_kl", {})
        if (kl.get("with_image_rows") != train_count or kl.get("without_image_rows") != train_count
                or kl.get("scored_response_tokens", 0) < train_count):
            raise ValueError("MMFlash must measure both Visual-KL passes over the complete eligible corpus.")


def verify_sample(sample, reference):
    controls = ("id", "images", "prompt_tokens", "prompt_token_ids_sha256", "target_tokens")
    if (any(sample[key] != reference[key] for key in controls) or sample["output_tokens"] != reference["target_tokens"]
            or type(sample["verify_steps"]) is not int or sample["verify_steps"] < 1):
        raise ValueError("Competitor sample prompt or greedy target tokens differ from the common P0 evaluation.")
    return len(sample["output_tokens"]), sample["verify_steps"]


def _assert_pins(spec):
    if not spec["repositories"]:
        raise ValueError("Pin the competitor implementation to a Git checkout and full revision.")
    for entry in spec["repositories"]:
        path, revision = Path(entry["path"]), entry["revision"]
        if not path.is_absolute() or not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError("Competitor source pins need absolute paths and complete Git revisions.")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
        changes = subprocess.check_output(["git", "status", "--porcelain"], cwd=path, text=True)
        if head != revision or changes:
            raise ValueError(f"The competitor source at {path} differs from its clean pinned revision.")
    for path, digest in spec.get("assets", {}).items():
        if not Path(path).is_absolute() or sha256_file(path) != digest:
            raise ValueError(f"The pinned competitor asset {path} changed.")


def _checkpoints(directory, marker):
    files = marker["checkpoint_files"]
    if not files:
        raise ValueError("The competitor milestone does not identify its checkpoint files.")
    for name, expected in files.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or sha256_file(path) != expected:
            raise ValueError(f"The competitor checkpoint file {name} does not match its milestone digest.")
    return sha256_json(files)


def _check_training_inputs(plan, result):
    if any(result[key] != plan[key] for key in ("train_rows_sha256", "train_meta_sha256")):
        raise ValueError("The competitor used different regenerated rows or media metadata.")


def _verify_marker(plan, marker, preparation_target):
    _check_training_inputs(plan, marker)
    if (marker["initialization"] != plan["initialization"]
            or type(marker["step"]) is not int or marker["step"] < 1
            or (preparation_target is not None and marker["target_identity"] != preparation_target)):
        raise ValueError("The competitor checkpoint disagrees with the planned initialization or preparation target.")


def _stage_receipt(directory, stage):
    return directory / "allocations" / f"{stage}.json"


def _verified_output(directory, stage, path, campaign_sha256):
    allocation = read_json(_stage_receipt(directory, stage))
    ttq.gpu_seconds(allocation, artifact=path)
    result = read_json(path)
    if result["campaign_sha256"] != campaign_sha256:
        raise ValueError("The competitor artifact was produced for a different P0 plan.")
    return result, allocation


def _shared_competitor_preparation(directory, method, spec, plan, campaign_sha256):
    common = campaign._common_preparation_seconds(plan)
    if "prepare" not in spec["stages"]:
        return common, None
    result, allocation = _verified_output(directory, "prepare", directory / "preparation.json", campaign_sha256)
    _check_training_inputs(plan, result)
    verify_preparation(method, result, train_count=plan["eligible_train_count"])
    return common + ttq.gpu_seconds(allocation), result["target_identity"]


def register(work, method, spec_path):
    plan = read_json(work / "plan.json")
    if not plan.get("milestones"):
        raise ValueError("External time-to-quality comparisons need a scaled P0 plan with a GPU-hour budget.")
    spec = read_json(spec_path)
    _assert_pins(spec)
    required = {"train", *(f"eval-{panel}-{point}" for panel in campaign.PANELS for point in (*plan["milestones"], "final"))}
    if method == "specforge_mmflash":
        required.add("prepare")
    if required - spec["stages"].keys():
        raise ValueError(f"Competitor spec is missing stages {sorted(required - spec['stages'].keys())}.")
    for name, stage in spec["stages"].items():
        if (name not in {*required, "prepare"} or not isinstance(stage["argv"], list) or not stage["argv"]
                or not all(isinstance(arg, str) and arg for arg in stage["argv"]) or not Path(stage["cwd"]).is_absolute()
                or type(stage["gpu_count"]) is not int or stage["gpu_count"] < 1):
            raise ValueError(f"Invalid command, directory, or GPU allocation for competitor stage {name!r}.")
    spec["campaign_sha256"] = sha256_file(work / "plan.json")
    path = work / "competitors" / method / "spec.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(spec, stream, indent=2)


def run_stage(work, method, stage):
    plan = read_json(work / "plan.json")
    campaign._assert_plan_inputs(plan)
    directory = work / "competitors" / method
    digest = sha256_file(work / "plan.json")
    spec = read_json(directory / "spec.json")
    if spec["campaign_sha256"] != digest or stage not in spec["stages"]:
        raise ValueError("Competitor stage does not match the frozen P0 plan.")
    _assert_pins(spec)
    chosen = spec["stages"][stage]
    request = {"campaign_sha256": digest, "plan_path": str(work / "plan.json"), "method": method,
               "stage": stage, "work_dir": str(directory), "allocated_gpu_count": chosen["gpu_count"],
               "train_rows_path": plan["train_rows_path"], "train_meta_path": plan["train_meta_path"],
               "train_rows_sha256": plan["train_rows_sha256"], "train_meta_sha256": plan["train_meta_sha256"],
               "initialization": plan["initialization"], "training_epochs": plan["epochs"],
               "elapsed_clock": "allocation wall seconds multiplied by allocated GPUs", "max_new_tokens": 128,
               "temperature": 0.0}
    result_path = directory / "preparation.json" if stage == "prepare" else directory / f"{stage}.json"
    artifact_dir, artifact_pattern = directory, result_path.name
    if stage != "prepare":
        prep, target = _shared_competitor_preparation(directory, method, spec, plan, digest)
        request.update(preparation_gpu_seconds=prep, target_identity=target)
    if stage == "train":
        labels = [str(pct) for pct in campaign.MILESTONES]
        seconds = ttq.training_clock([plan["milestones"][label] for label in labels], shared_gpu_seconds=prep,
                                     train_gpu_count=chosen["gpu_count"])
        artifact_dir, artifact_pattern = directory / "milestones", "*.json"
        request.update(milestone_directory=str(artifact_dir), training_rows_output=str(directory / "training_rows.jsonl"),
                       training_wall_second_targets=dict(zip(labels, seconds, strict=True)))
    if stage.startswith("eval-"):
        _, panel, point = stage.split("-")
        campaign._assert_panel_inputs(plan, panel)
        marker_path = directory / "milestones" / f"{point}.json"
        marker, _ = _verified_output(directory, "train", marker_path, digest)
        _verify_marker(plan, marker, target)
        request.update(panel=plan["validation"][panel], milestone=point, checkpoint=marker,
                       checkpoint_digest=_checkpoints(directory, marker))
    request["result_output"] = str(result_path)
    request_path = directory / "requests" / f"{stage}.json"
    write_json(request_path, request)
    ttq.measure(chosen["argv"], cwd=Path(chosen["cwd"]), receipt_path=_stage_receipt(directory, stage),
                gpu_count=chosen["gpu_count"], artifact_dir=artifact_dir, artifact_pattern=artifact_pattern,
                env={**os.environ, "P0_STAGE_REQUEST": str(request_path)})
    if stage == "prepare":
        _shared_competitor_preparation(directory, method, spec, plan, digest)


def summarize(work, method):
    plan = read_json(work / "plan.json")
    campaign._assert_plan_inputs(plan)
    directory = work / "competitors" / method
    digest = sha256_file(work / "plan.json")
    spec = read_json(directory / "spec.json")
    if spec["campaign_sha256"] != digest:
        raise ValueError("Competitor spec does not match the frozen P0 plan.")
    prep, preparation_target = _shared_competitor_preparation(directory, method, spec, plan, digest)
    eligible = set(plan["eligible_train_ids"])
    rows = read_jsonl(directory / "training_rows.jsonl")
    steps = [row["step"] for row in rows]
    if (not rows or any(row["id"] not in eligible for row in rows) or steps != sorted(steps)
            or set(steps) != set(range(1, steps[-1] + 1))):
        raise ValueError("Competitor training used references outside the frozen P0 input corpus.")
    points = {}
    for point in (*plan["milestones"], "final"):
        marker_path = directory / "milestones" / f"{point}.json"
        if not marker_path.is_file():
            continue
        marker, allocation = _verified_output(directory, "train", marker_path, digest)
        _verify_marker(plan, marker, preparation_target)
        step = marker["step"]
        training = [row for row in rows if row["step"] <= step]
        if not training or max(row["step"] for row in training) != step:
            raise ValueError("Competitor milestone step is absent from the supervised training journal.")
        checkpoint_digest = _checkpoints(directory, marker)
        spent = ttq.gpu_seconds(allocation, artifact=marker_path) if point != "final" else ttq.gpu_seconds(allocation)
        panels = {}
        for panel in campaign.PANELS:
            native_path = work / f"projected_full-{panel}.json"
            stage = f"eval-{panel}-{point}"
            path = directory / f"{stage}.json"
            if not native_path.is_file() or not path.is_file():
                continue
            native_receipt = read_json(campaign._allocation_path(work, f"eval-projected_full-{panel}"))
            ttq.gpu_seconds(native_receipt, artifact=native_path)
            ttq.gpu_seconds(native_receipt)
            native = read_json(native_path)
            result, eval_alloc = _verified_output(directory, stage, path, digest)
            if (not native["complete"] or not native["passed"] or marker["target_identity"] != native["identity"]
                    or result["checkpoint_digest"] != checkpoint_digest or result["target_identity"] != native["identity"]
                    or result["dataset"] != native["dataset"] or result["dataset"] != plan["validation"][panel]["provenance"]
                    or result["max_new_tokens"] != 128 or result["temperature"] != 0
                    or result["stop_token_ids"] != native["stop_token_ids"]):
                raise ValueError("Competitor evaluation controls differ from the common P0 evaluation.")
            pairs = [verify_sample(sample, reference) for sample, reference in zip(result["samples"], native["samples"], strict=True)]
            panels[panel] = {"mean_al": campaign._progress(pairs), "evaluation_gpu_hours": ttq.gpu_seconds(eval_alloc) / 3600}
        hours = (prep + spent) / 3600
        coverage = campaign._coverage_summary([row["id"] for row in training], plan["eligible_train_ids"])
        points[point] = {"step": step, "coverage": coverage,
                         "allocated_gpu_hours_to_checkpoint": hours, "budget_gpu_hours": plan["milestones"].get(point),
                         "checkpoint_digest": checkpoint_digest, "panels": panels,
                         "status": "evaluated" if len(panels) == len(campaign.PANELS) else "awaiting_matched_evaluation"}
        if len(panels) == len(campaign.PANELS):
            points[point].update(macro_mean_al=sum(x["mean_al"] for x in panels.values()) / len(panels),
                                 gpu_hours_through_evaluation=hours + sum(x["evaluation_gpu_hours"] for x in panels.values()))
    target = plan["quality_target"]
    reached = [label for label, result in points.items() if target is not None and result.get("macro_mean_al", -1) >= target]
    first = min(reached, key=lambda label: points[label]["allocated_gpu_hours_to_checkpoint"], default=None)
    return {"method": method, "preparation_gpu_hours": prep / 3600, "points": points, "target_al": target,
            "first_measured_quality_target": None if first is None else {"milestone": first, **points[first]}}


def summarize_registered(work):
    results = {}
    for method in METHODS:
        directory = work / "competitors" / method
        if not (directory / "spec.json").is_file():
            continue
        if not (directory / "training_rows.jsonl").is_file():
            results[method] = {"status": "awaiting_training"}
        else:
            results[method] = summarize(work, method)
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("register", "run", "summarize"):
        command = sub.add_parser(name)
        command.add_argument("--work", type=Path, required=True)
        command.add_argument("--method", choices=METHODS, required=True)
        if name == "register":
            command.add_argument("--spec", type=Path, required=True)
        if name == "run":
            command.add_argument("--stage", required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.command == "register":
        register(work, args.method, args.spec)
    elif args.command == "run":
        run_stage(work, args.method, args.stage)
    else:
        print(json.dumps(summarize(work, args.method), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
