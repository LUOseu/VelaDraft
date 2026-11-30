#!/usr/bin/env python3
"""Run pinned external competitors against an existing scaled P0 plan.

Register a JSON spec containing `repositories` (absolute checkout paths and full
Git revisions), `assets` (absolute paths mapped to SHA-256 hashes), and `stages`
(literal argv, working directory, and allocated `gpu_count` for each stage).
Stages are `prepare`, `train`, and `eval-{panel}-{25,50,75,100,final}`.
The built-in SpecForge and Speculators drivers use a measured offline
`prepare` stage. The repo EDR driver trains from the regenerated references.
`register-driver` assembles commands from the built-in source pins, and
`smoke` runs four eight-reference updates on the first 32 eligible examples.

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
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import p0_time_to_quality as ttq
from scripts import run_p0_borrowed_pair as campaign
from vlm_dflash.utils import read_json, read_jsonl, sha256_file, sha256_json, write_json


METHODS = ("specforge_mmflash", "speculators_dflash", "dflash_edr")
DRIVER = "scripts/p0_competitor_driver.py"
BUILTIN_SOURCES = (DRIVER, "scripts/p0_competitor_native.py", "scripts/p0_competitor_upstream.py")
UPSTREAM_REVISIONS = {
    "specforge_mmflash": "f71dbbcc3f0f9b0f2bad937a7c0418fd5847946b",
    "speculators_dflash": "db305f14c362c7edb89f99782f1943a8936f61ec",
}
PREPARATION_METHODS = {"specforge_mmflash", "speculators_dflash"}


def verify_preparation(method, result, *, train_count):
    if method == "speculators_dflash" and "feature_rows" in result and result["feature_rows"] != train_count:
        raise ValueError("Speculators must capture features for the complete eligible corpus.")
    if method == "specforge_mmflash":
        kl = result.get("visual_kl", {})
        if (kl.get("with_image_rows") != train_count or kl.get("without_image_rows") != train_count
                or kl.get("scored_response_tokens", 0) < train_count):
            raise ValueError("MMFlash must measure both Visual-KL passes over the complete eligible corpus.")


def verify_sample(sample, reference, *, require_token_exact=False):
    controls = ("id", "images", "prompt_tokens", "prompt_token_ids_sha256", "target_tokens")
    if (any(sample[key] != reference[key] for key in controls)
            or not isinstance(sample.get("output_tokens"), list) or not sample["output_tokens"]
            or type(sample["verify_steps"]) is not int
            or not 1 <= sample["verify_steps"] <= len(sample["output_tokens"])):
        raise ValueError("Competitor sample prompt, AR reference, or verification rounds differ from the common P0 evaluation.")
    if require_token_exact and sample["output_tokens"] != reference["target_tokens"]:
        raise ValueError("Competitor sample prompt or greedy target tokens differ from the common P0 evaluation.")
    return len(sample["output_tokens"]), sample["verify_steps"]


def _assert_pins(spec):
    if not spec["repositories"]:
        built_in = spec.get("builtin") == "dflash_edr" and set(spec.get("assets", ())) >= {
            str(ROOT / name) for name in BUILTIN_SOURCES
        }
        if not built_in:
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
    if not plan.get("milestones") and not plan.get("smoke_step_targets"):
        raise ValueError("External time-to-quality comparisons need a scaled P0 plan with a GPU-hour budget.")
    spec = read_json(spec_path)
    _assert_pins(spec)
    points = plan["milestones"] or plan["smoke_step_targets"]
    required = {"train", *(f"eval-{panel}-{point}" for panel in plan["validation"] for point in (*points, "final"))}
    if method == "specforge_mmflash" or (spec.get("builtin") == method and method in PREPARATION_METHODS):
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
        artifact_dir, artifact_pattern = directory / "milestones", "*.json"
        request.update(milestone_directory=str(artifact_dir), training_rows_output=str(directory / "training_rows.jsonl"))
        if plan["milestones"]:
            labels = [str(pct) for pct in campaign.MILESTONES]
            seconds = ttq.training_clock([plan["milestones"][label] for label in labels], shared_gpu_seconds=prep,
                                         train_gpu_count=chosen["gpu_count"])
            request["training_wall_second_targets"] = dict(zip(labels, seconds, strict=True))
        else:
            request["training_step_targets"] = plan["smoke_step_targets"]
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



def comparison_reference(work, panel, result, digest):
    engine = result.get("native_engine")
    if engine in {"vllm", "sglang"}:
        stage = f"native-projected_full-{engine}-{panel}-final"
        path = work / f"{stage}.json"
        if path.is_file():
            reference, receipt = _verified_output(work, stage, path, digest)
            ttq.gpu_seconds(receipt)
            if reference["native_engine_version"] != result["native_engine_version"]:
                raise ValueError("Competitor and projected-full evaluation used different native engine versions.")
            return reference, reference["target_identity"]
    path = work / f"projected_full-{panel}.json"
    if not path.is_file():
        return None, None
    receipt = read_json(campaign._allocation_path(work, f"eval-projected_full-{panel}"))
    ttq.gpu_seconds(receipt, artifact=path)
    ttq.gpu_seconds(receipt)
    reference = read_json(path)
    if not reference["complete"] or not reference["passed"]:
        raise ValueError("The projected-full common evaluation is incomplete or failed greedy parity.")
    return reference, reference["identity"]

def summarize(work, method):
    plan = read_json(work / "plan.json")
    campaign._assert_plan_inputs(plan)
    directory = work / "competitors" / method
    digest = sha256_file(work / "plan.json")
    spec = read_json(directory / "spec.json")
    if spec["campaign_sha256"] != digest:
        raise ValueError("Competitor spec does not match the frozen P0 plan.")
    if plan.get("smoke_step_targets"):
        return summarize_smoke(directory, method, spec, plan, digest)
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
            stage = f"eval-{panel}-{point}"
            path = directory / f"{stage}.json"
            if not path.is_file():
                continue
            result, eval_alloc = _verified_output(directory, stage, path, digest)
            common, identity = comparison_reference(work, panel, result, digest)
            if common is None:
                continue
            if (marker["target_identity"] != identity
                    or result["checkpoint_digest"] != checkpoint_digest or result["target_identity"] != identity
                    or result["dataset"] != common["dataset"] or result["dataset"] != plan["validation"][panel]["provenance"]
                    or result["max_new_tokens"] != 128 or result["temperature"] != 0
                    or result["stop_token_ids"] != common["stop_token_ids"]):
                raise ValueError("Competitor evaluation controls differ from the common P0 evaluation.")
            pairs = [verify_sample(sample, reference) for sample, reference in zip(
                result["samples"], common["samples"], strict=True
            )]
            exact_rows = sum(sample["output_tokens"] == reference["target_tokens"]
                             for sample, reference in zip(result["samples"], common["samples"], strict=True))
            panels[panel] = {
                "mean_al": campaign._progress(pairs),
                "token_exact_rows": exact_rows,
                "measured_rows": len(pairs),
                "evaluation_gpu_hours": ttq.gpu_seconds(eval_alloc) / 3600,
            }
            if "speedup" in result:
                panels[panel].update(speedup=result["speedup"],
                                     ar_tokens_per_second=result.get("ar_tokens_per_second"),
                                     sd_tokens_per_second=result.get("sd_tokens_per_second"))
            if "native_engine" in result:
                panels[panel].update(native_engine=result["native_engine"], native_engine_version=result["native_engine_version"])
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


def summarize_smoke(directory, method, spec, plan, digest):
    prep, target = _shared_competitor_preparation(directory, method, spec, plan, digest)
    marker, allocation = _verified_output(directory, "train", directory / "milestones/final.json", digest)
    _verify_marker(plan, marker, target)
    checkpoint_digest = _checkpoints(directory, marker)
    training = read_jsonl(directory / "training_rows.jsonl")
    if (len(training) != 32 or {row["id"] for row in training} != set(plan["eligible_train_ids"])
            or marker["step"] != plan["steps"] or max(row["step"] for row in training) != marker["step"]):
        raise ValueError("Competitor smoke did not consume the frozen 32 training examples exactly once.")
    result = {"method": method, "scope": "development smoke", "training_references": len(training),
              "updates": marker["step"], "stage": "train", "preparation_gpu_seconds": prep,
              "training_gpu_seconds": ttq.gpu_seconds(allocation)}
    stage = "eval-dev-final"
    path = directory / f"{stage}.json"
    if path.is_file():
        scored, receipt = _verified_output(directory, stage, path, digest)
        items = scored["samples"]
        if (scored["checkpoint_digest"] != checkpoint_digest or scored["target_identity"] != marker["target_identity"]
                or scored["dataset"] != plan["validation"]["dev"]["provenance"] or len(items) != plan["panel_size"]
                or any(not row.get("output_tokens") or type(row.get("verify_steps")) is not int
                       or not 1 <= row["verify_steps"] <= len(row["output_tokens"]) for row in items)):
            raise ValueError("Native smoke did not match the frozen checkpoint, prompts and valid verification rounds.")
        exact_rows = sum(row["output_tokens"] == row["target_tokens"] for row in items)
        result.update(
            stage=stage, validation_rows=len(items), token_exact_rows=exact_rows,
            native_engine=scored["native_engine"], native_engine_version=scored["native_engine_version"],
            evaluation_gpu_seconds=ttq.gpu_seconds(receipt),
            mean_al=campaign._progress([(len(row["output_tokens"]), row["verify_steps"]) for row in items]),
        )
        if "speedup" in scored:
            result.update(speedup=scored["speedup"],
                          ar_tokens_per_second=scored.get("ar_tokens_per_second"),
                          sd_tokens_per_second=scored.get("sd_tokens_per_second"))
    write_json(directory / "smoke.json", result)
    return result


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


def builtin_spec(work, method, args):
    plan = read_json(work / "plan.json")
    sources = {*BUILTIN_SOURCES}
    repositories = []
    argv = [sys.executable, str(ROOT / DRIVER)]
    if method == "dflash_edr":
        sources.update(campaign.SOURCES)
        sources.update(("vlm_dflash/edr.py", "vlm_dflash/export/hf.py", "vlm_dflash/export/vllm_bridge.py"))
    else:
        if args.checkout is None:
            raise ValueError(f"{method} requires --checkout at revision {UPSTREAM_REVISIONS[method]}.")
        checkout = args.checkout.resolve()
        repositories.append({"path": str(checkout), "revision": UPSTREAM_REVISIONS[method]})
        argv.extend(["--checkout", str(checkout)])
    for option in ("method_python", "engine_python", "native_engine", "gpu_memory_utilization"):
        if (value := getattr(args, option)) is not None:
            argv.extend(["--" + option.replace("_", "-"), str(value)])
    points = plan["milestones"] or plan.get("smoke_step_targets", {})
    stages = ["train", *(f"eval-{panel}-{point}" for panel in plan["validation"] for point in (*points, "final"))]
    if method in PREPARATION_METHODS:
        stages.insert(0, "prepare")
    spec = {"builtin": method, "repositories": repositories, "assets": {
        str(ROOT / name): sha256_file(ROOT / name) for name in sorted(sources)
    }, "stages": {stage: {"argv": argv, "cwd": str(ROOT), "gpu_count": 1} for stage in stages}}
    with TemporaryDirectory() as temp:
        path = Path(temp) / "spec.json"
        write_json(path, spec)
        register(work, method, path)



def evaluate_projected(work, args):
    """Run a verified projected-full checkpoint through the shared native evaluator."""
    from scripts.p0_competitor_driver import model_context

    plan_path = work / "plan.json"
    plan = read_json(plan_path)
    campaign._assert_plan_inputs(plan)
    campaign._assert_panel_inputs(plan, args.panel)
    arm = "projected_full"
    thresholds = campaign._time_thresholds(work, plan)
    training = campaign._scaled_training(work, plan, arm)
    checkpoint, step, _ = campaign._scaled_checkpoint(work, plan, arm, args.point, training, thresholds)
    if checkpoint is None:
        raise ValueError(f"The projected-full arm has no {args.point}% checkpoint.")
    campaign._verify_scaled_checkpoint(work, plan, arm, checkpoint, step)
    _, _, identity = model_context(plan)
    files = {str(checkpoint.relative_to(work)): sha256_file(checkpoint)}
    name = f"native-{arm}-{args.native_engine or 'vllm'}-{args.panel}-{args.point}"
    output = work / f"{name}.json"
    digest = sha256_file(plan_path)
    request = {
        "campaign_sha256": digest, "plan_path": str(plan_path), "method": arm, "stage": f"eval-{args.panel}-{args.point}",
        "work_dir": str(work), "allocated_gpu_count": 1, "initialization": plan["initialization"],
        "panel": plan["validation"][args.panel], "checkpoint_digest": sha256_json(files),
        "checkpoint": {"step": step, "checkpoint_files": files, "format": "repo_dflash",
                       "target_identity": identity, "initialization": plan["initialization"]},
        "max_new_tokens": 128, "temperature": 0.0, "result_output": str(output),
        **{key: plan[key] for key in (
            "train_rows_path", "train_meta_path", "train_rows_sha256", "train_meta_sha256",
        )},
    }
    request_path = work / "requests" / f"{name}.json"
    write_json(request_path, request)
    argv = [sys.executable, str(ROOT / DRIVER)]
    for option in ("engine_python", "native_engine", "gpu_memory_utilization"):
        if (value := getattr(args, option)) is not None:
            argv.extend(["--" + option.replace("_", "-"), str(value)])
    receipt = campaign._allocation_path(work, name)
    ttq.measure(argv, cwd=ROOT, receipt_path=receipt, gpu_count=1, artifact_dir=work, artifact_pattern=output.name,
                env={**os.environ, "P0_STAGE_REQUEST": str(request_path)})
    _verified_output(work, name, output, digest)

def smoke(args):
    from scripts.benchmark_shared_visual_generate import heldout_panel
    from vlm_dflash.config import load_config
    from vlm_dflash.data.sharegpt import load_sharegpt

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    config, train, panel_path = args.config.resolve(), args.train.resolve(), args.panel.resolve()
    plan_path = work / "plan.json"
    if plan_path.exists():
        plan = read_json(plan_path)
        if (plan.get("smoke_step_targets") is None or plan["config_path"] != str(config)
                or plan["train_rows_path"] != str(train / "regen" / "target_data.jsonl")
                or plan["validation"]["dev"]["path"] != str(panel_path)
                or plan["panel_size"] != args.panel_size):
            raise ValueError("The requested smoke inputs differ from the existing frozen plan.")
    else:
        rows, meta = train / "regen" / "target_data.jsonl", train / "data" / "meta.json"
        examples, _ = load_sharegpt(rows, meta_path=meta)
        seq_length = load_config(config).get("capture", {}).get("seq_length", 2048)
        ids = [row["id"] for row in examples if campaign._eligible(row, seq_length)]
        if len(ids) < 32 or len(set(ids)) != len(ids):
            raise ValueError("Competitor smoke needs 32 eligible rows and unique training IDs.")
        prompts, _, provenance = heldout_panel(panel_path, args.panel_size)
        plan = {
            "config_path": str(config), "config_sha256": sha256_file(config),
            "train_rows_path": str(rows), "train_rows_sha256": sha256_file(rows),
            "train_meta_path": str(meta), "train_meta_sha256": sha256_file(meta),
            "eligible_train_count": 32, "eligible_train_ids": ids[:32],
            "steps": 4, "epochs": 1, "anchors": args.anchors, "grad_accumulation_steps": 8,
            "panel_size": args.panel_size, "initialization": {"mode": "random", "seed": args.seed},
            "milestones": {}, "smoke_step_targets": {"25": 1, "50": 2, "75": 3, "100": 4},
            "validation": {"dev": {"path": str(panel_path), "provenance": provenance,
                                    "fingerprint": campaign._panel_fingerprint(prompts)}},
            "source_sha256": {name: sha256_file(ROOT / name) for name in BUILTIN_SOURCES},
        }
        write_json(plan_path, plan)
    builtin_spec(work, args.method, args)
    if args.method in PREPARATION_METHODS:
        run_stage(work, args.method, "prepare")
    run_stage(work, args.method, "train")
    if not args.train_only:
        run_stage(work, args.method, "eval-dev-final")
    print(json.dumps(summarize(work, args.method), indent=2))


def _builtin_arguments(command):
    command.add_argument("--checkout", type=Path)
    command.add_argument("--method-python")
    command.add_argument("--engine-python")
    command.add_argument("--native-engine", choices=("sglang", "vllm"))
    command.add_argument("--gpu-memory-utilization", type=float)

def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("register", "register-driver", "run", "summarize", "smoke"):
        command = sub.add_parser(name)
        command.add_argument("--work", type=Path, required=True)
        command.add_argument("--method", choices=METHODS, required=True)
        if name == "register":
            command.add_argument("--spec", type=Path, required=True)
        if name == "run":
            command.add_argument("--stage", required=True)
        if name in ("register-driver", "smoke"):
            _builtin_arguments(command)
        if name == "smoke":
            for field in ("config", "train", "panel"):
                command.add_argument("--" + field, type=Path, required=True)
            command.add_argument("--panel-size", type=int, default=32)
            command.add_argument("--anchors", type=int, default=32)
            command.add_argument("--seed", type=int, default=42)
            command.add_argument("--train-only", action="store_true")
    projected = sub.add_parser("evaluate-projected")
    projected.add_argument("--work", type=Path, required=True)
    projected.add_argument("--panel", choices=campaign.PANELS, required=True)
    projected.add_argument("--point", choices=("25", "50", "75", "100", "final"), default="final")
    projected.add_argument("--engine-python")
    projected.add_argument("--native-engine", choices=("sglang", "vllm"))
    projected.add_argument("--gpu-memory-utilization", type=float)
    args = parser.parse_args()
    work = args.work.resolve()
    if args.command == "register":
        register(work, args.method, args.spec)
    elif args.command == "register-driver":
        builtin_spec(work, args.method, args)
    elif args.command == "run":
        run_stage(work, args.method, args.stage)
    elif args.command == "smoke":
        smoke(args)
    elif args.command == "evaluate-projected":
        evaluate_projected(work, args)
    else:
        print(json.dumps(summarize(work, args.method), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
