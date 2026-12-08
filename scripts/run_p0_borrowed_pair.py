#!/usr/bin/env python3
"""Prepare, run, and audit matched visual KV training and time-to-quality campaigns."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import cache
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_shared_visual_generate import heldout_panel
from scripts import p0_time_to_quality as ttq
from vlm_dflash import runtime
from vlm_dflash.config import load_config
from vlm_dflash.data.sharegpt import load_sharegpt, row_image_paths, row_is_multi_turn
from vlm_dflash.target.prompts import PROMPT_HEADROOM_TOKENS
from vlm_dflash.utils import read_json, read_jsonl, sha256_file, sha256_json


PANELS = ("ocrbench", "chartqa", "allava")
ARMS = ("projected", "borrowed")
EVAL_ARMS = {"projected": "projected_budget", "borrowed": "borrowed_sdpa"}
EVAL_BACKENDS = {"projected": "sdpa", "borrowed": "gathered_sdpa"}
SCALED_ARMS = {"projected_full": ("projected_kv", "full", False),
               "projected_topk": ("projected_budget", "topk_attn", False),
               "borrowed_full": ("borrowed_sdpa", "full", True),
               "borrowed_topk": ("borrowed_sdpa", "topk_attn", True)}
MILESTONES = (25, 50, 75, 100)
DEEP_LAYERS = (24, 28, 33)

MIN_TRAIN = 10_000
MIN_PANEL = 100
SOURCES = ("scripts/init_dflash_reference.py", "scripts/benchmark_shared_visual_generate.py", "vlm_dflash/cli.py",
           "vlm_dflash/dflash/train_opd.py", "vlm_dflash/dflash/on_policy.py", "vlm_dflash/serving/shared_visual_proposer.py")
SCALED_SOURCES = ("scripts/run_p0_borrowed_pair.py", "scripts/p0_time_to_quality.py", "scripts/run_p0_competitors.py",
                  "vlm_dflash/target/branch_scoring.py", "vlm_dflash/target/teacher_prefill_cache.py",
                  "vlm_dflash/target/visual_probe.py")


def _sealed_layers(plan):
    return list(plan.get("target_layer_ids", DEEP_LAYERS))


def _panel_fingerprint(panel):
    return sha256_json([(row["id"], [image["sha256"] for image in images]) for row, images in panel])


def _eligible(row, seq_length):
    regen = row.get("regen") or {}
    if row_is_multi_turn(row):
        turns, full, spans = regen.get("turns"), regen.get("full_ids"), regen.get("answer_spans")
        if not (turns and full and spans and turns[-1].get("prompt_ids")):
            raise ValueError(f"Missing regenerated multi-turn inputs for {row.get('id')!r}.")
        if len(turns[-1]["prompt_ids"]) + PROMPT_HEADROOM_TOKENS > seq_length:
            raise ValueError(f"Regenerated prompt exceeds capture.seq_length for {row.get('id')!r}.")
        return any(0 < start < min(end, seq_length, len(full)) for start, end in spans)
    prompt, answer = regen.get("prompt_ids"), regen.get("answer_ids")
    if not prompt or not isinstance(answer, list):
        raise ValueError(f"Missing regenerated prompt/answer tokens for {row.get('id')!r}.")
    if len(prompt) + PROMPT_HEADROOM_TOKENS > seq_length:
        raise ValueError(f"Regenerated prompt exceeds capture.seq_length for {row.get('id')!r}.")
    return bool(answer)


def _source_coverage(rows):
    labels = [" ".join(str(row.get(k, "")) for k in ("dataset", "source", "id")).lower() for row in rows]
    return {"ocr": sum(any(hint in label for hint in ("ocr", "textvqa", "docvqa", "infovqa")) for label in labels),
            "chart": sum("chart" in label for label in labels)}


def _coverage_summary(ids, eligible_ids):
    eligible = set(eligible_ids)
    if not eligible:
        raise ValueError("The planned training workload is empty.")
    width = len(eligible)
    for index in range(0, len(ids), width):
        epoch = ids[index:index + width]
        if set(epoch) - eligible or len(set(epoch)) != len(epoch):
            raise ValueError(f"Training epoch {index // width + 1} recorded an unknown or duplicate supervised ID.")
    epochs, remainder = divmod(len(ids), width)
    return {"references": len(ids), "distinct_references": len(set(ids)), "complete_epochs": epochs,
            "next_epoch_references": remainder}


def _scaled_options(args, eligible_count):
    fields = ("grad_accumulation_steps", "anchors", "epochs", "gpu_hour_budget", "reference_prefill_cache",
              "quality_target", "common_preparation_receipt")
    pavb_mode, pavb_init = getattr(args, "pavb_mode", None), getattr(args, "pavb_init", None)
    kl_weight = getattr(args, "reference_kl_weight", 0.)
    if pavb_init is not None and pavb_mode is None:
        raise ValueError("--pavb-init requires --pavb-mode.")
    if not math.isfinite(kl_weight) or kl_weight < 0:
        raise ValueError("Reference KL weight must be finite and nonnegative.")
    if not (getattr(args, "scaled", False) or getattr(args, "routed_topk", False) or pavb_mode or kl_weight
            or any(getattr(args, name, None) is not None for name in fields)):
        return None
    if args.steps is not None:
        raise ValueError("Scaled P0 uses --epochs to set the optimizer horizon. Omit --steps.")
    accumulation = getattr(args, "grad_accumulation_steps", None)
    anchors = getattr(args, "anchors", None)
    epochs = getattr(args, "epochs", None)
    budget = getattr(args, "gpu_hour_budget", None)
    cache_dir = getattr(args, "reference_prefill_cache", None)
    quality_target = getattr(args, "quality_target", None)
    accumulation = 8 if accumulation is None else accumulation
    anchors = 32 if anchors is None else anchors
    epochs = 1 if epochs is None else epochs
    if min(accumulation, anchors, epochs) < 1:
        raise ValueError("Gradient accumulation, anchors, and epochs must be positive.")
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise ValueError("The GPU-hour budget must be finite and positive.")
    if quality_target is not None and (not math.isfinite(quality_target) or quality_target <= 0):
        raise ValueError("The AL quality target must be finite and positive.")
    refs = eligible_count * epochs
    return {"steps": (refs + accumulation - 1) // accumulation, "planned_training_references": refs,
            "grad_accumulation_steps": accumulation, "anchors": anchors, "epochs": epochs,
            "reference_prefill_cache": str(cache_dir.resolve()) if cache_dir else None,
            "routed_topk": getattr(args, "routed_topk", False),
            "pavb_mode": pavb_mode, "pavb_init": (pavb_init or "draft") if pavb_mode else None,
            "reference_kl_weight": kl_weight,
            "quality_target": quality_target,
            "milestones": {str(pct): budget * (pct / 100) for pct in MILESTONES} if budget is not None else {}}


def _scaled_commands(config, train_root, work, args, options, validation):
    layers = list(map(str, _sealed_layers(options)))
    init = work / "random-init.pt"
    common = ["--config", str(config), "--set", "drafter.attention_backend=sdpa", "--set", f"train.seed={args.seed}",
              "--set", f"train.grad_accumulation_steps={options['grad_accumulation_steps']}"]
    commands = {"init": ["scripts/init_dflash_reference.py", *common, "--seed", str(args.seed), "--output", str(init)]}
    train = ["-m", "vlm_dflash", "train-opd", *common, "--dataset-run", str(train_root), "--checkpoint", str(init),
             "--objective", "reference_ce", "--teacher-hidden-capture", "selected",
             "--visual-route-layers", *layers, "--anchors", str(options["anchors"]),
             "--steps", str(options["steps"])]
    if options["reference_prefill_cache"]:
        train.extend(["--reference-prefill-cache", options["reference_prefill_cache"]])
        if options["reference_kl_weight"]:
            train.append("--reference-cache-final-hidden")
        commands["prepare-reference-cache"] = [*train, "--run-dir", str(work / "cache-preparation"),
            "--borrowed-visual-layers", *layers, "--borrowed-visual-budget", "0", "--visual-selection", "full",
            "--borrowed-anchor-execution", "packed", "--prepare-reference-prefill-cache"]
    if options["reference_kl_weight"]:
        train.extend(["--reference-kl-weight", str(options["reference_kl_weight"])])
    eval_stages = {}
    for arm, (key, selection, borrowed) in SCALED_ARMS.items():
        budget = str(args.visual_budget) if selection == "topk_attn" else "0"
        controls = ["--visual-selection", selection]
        if borrowed:
            controls.extend(["--borrowed-visual-layers", *layers, "--borrowed-anchor-execution", "packed",
                             "--borrowed-visual-budget", budget])
        elif selection == "topk_attn":
            controls.extend(["--projected-visual-budget", budget])
        routed_topk = options["routed_topk"] and selection == "topk_attn"
        if borrowed and (routed_topk or options["pavb_mode"]):
            controls.append("--borrowed-frozen-visual-backward")
        if not borrowed and routed_topk:
            controls.append("--projected-topk-vela-attn")
        if borrowed and options["pavb_mode"]:
            controls.extend(["--pavb-mode", options["pavb_mode"], "--pavb-init", options["pavb_init"]])
        commands[f"train-{arm}"] = [*train, "--run-dir", str(work / arm), "--save-every", "500", *controls]
        eval_controls = ["--visual-selection", selection]
        if selection == "topk_attn":
            eval_controls.extend(["--visual-limit", budget])
        for panel, panel_plan in validation.items():
            for milestone in (*options["milestones"], "final"):
                stage = f"eval-{arm}-{panel}" if milestone == "final" else f"eval-{arm}-{panel}-{milestone}"
                eval_stages[stage] = {"arm": arm, "panel": panel, "milestone": milestone}
                commands[stage] = ["scripts/benchmark_shared_visual_generate.py", *common,
                    "--dataset-run", panel_plan["path"], "--output", str(work / f"{stage.removeprefix('eval-')}.json"),
                    "--target-layer-ids", *layers, "--visual-route-layers", *layers, "--limit", str(args.panel_size), "--new-tokens", "128",
                    "--draft-attention-backend", "sdpa", "--warmup", "0", *eval_controls, "--arms", key]
    return commands, eval_stages


def prepare(args):
    config, train_root, work = (p.resolve() for p in (args.config, args.train, args.work))
    manifest = work / "plan.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    cfg = load_config(config)
    if cfg["drafter"]["num_hidden_layers"] != 3:
        raise ValueError("P0 requires three draft layers.")
    target_layers = list(getattr(args, "layers", None) or DEEP_LAYERS)
    if len(set(target_layers)) != 3 or len(target_layers) != 3 or min(target_layers) < 0:
        raise ValueError("P0 requires three distinct nonnegative target layer IDs.")
    layers = list(map(str, target_layers))
    seq_length = int(cfg.get("capture", {}).get("seq_length", 2048))
    rows_path, meta = train_root / "regen/target_data.jsonl", train_root / "data/meta.json"
    rows, media = load_sharegpt(rows_path, meta_path=meta)
    eligible = [row for row in rows if _eligible(row, seq_length)]
    eligible_ids = [row.get("id") for row in eligible]
    if None in eligible_ids or len({row.get("id") for row in rows}) != len(rows):
        raise ValueError("P0 requires unique training sample IDs.")
    min_train_rows = int(getattr(args, "min_train_rows", None) or MIN_TRAIN)
    if min_train_rows < 1 or min_train_rows > MIN_TRAIN:
        raise ValueError(f"--min-train-rows must be between 1 and the {MIN_TRAIN:,}-row P0 floor.")
    if len(eligible_ids) < min_train_rows:
        raise ValueError(f"P0 needs {min_train_rows:,} eligible regenerated image-text rows. Found {len(eligible_ids):,}.")
    coverage = _source_coverage(eligible)
    if not all(coverage.values()):
        raise ValueError("P0 training needs OCR and Chart rows identified in dataset, source or ID metadata.")
    digest = cache(sha256_file)
    train_media = {digest(path.resolve()) for row in rows for path in row_image_paths(row, media)}
    validation = {}
    for panel_name in PANELS:
        path = getattr(args, panel_name).resolve()
        prompt_rows, _, provenance = heldout_panel(path, args.panel_size)
        panel_images = {image["sha256"] for _, images in prompt_rows for image in images}
        if train_media & panel_images:
            raise ValueError(f"P0 train and {panel_name} share image bytes.")
        validation[panel_name] = {"path": str(path), "provenance": provenance, "fingerprint": _panel_fingerprint(prompt_rows)}
    scaled = _scaled_options(args, len(eligible_ids))
    if scaled and any(not row_image_paths(row, media) for row in eligible):
        raise ValueError("Scaled P0 requires an image for every eligible regenerated training row.")
    steps = scaled["steps"] if scaled else args.steps if args.steps is not None else len(eligible_ids)
    if not scaled and steps < min_train_rows:
        raise ValueError(f"At least {min_train_rows:,} one-reference updates are needed for P0.")
    init = work / "random-init.pt"
    common = ["--config", str(config), "--set", "drafter.attention_backend=sdpa", "--set", f"train.seed={args.seed}"]
    commands = {"init": ["scripts/init_dflash_reference.py", *common, "--seed", str(args.seed), "--output", str(init)]}
    flags = {
        "projected": ["--projected-visual-budget", str(args.visual_budget)],
        "borrowed": ["--borrowed-visual-budget", str(args.visual_budget), "--borrowed-visual-layers", *layers,
                     "--borrowed-anchor-execution", "packed"],
    }
    for arm in ARMS:
        commands[f"train-{arm}"] = ["-m", "vlm_dflash", "train-opd", *common,
            "--dataset-run", str(train_root), "--checkpoint", str(init), "--run-dir", str(work / arm),
            "--objective", "reference_ce", "--teacher-hidden-capture", "selected", "--set", "train.grad_accumulation_steps=1",
            "--steps", str(steps), "--save-every", "500", *flags[arm]]
        for name, panel in validation.items():
            commands[f"eval-{arm}-{name}"] = ["scripts/benchmark_shared_visual_generate.py", *common,
                "--dataset-run", panel["path"], "--checkpoint", str(work / arm / "train/ckpt_final.pt"),
                "--output", str(work / f"{arm}-{name}.json"), "--visual-limit", str(args.visual_budget),
                "--target-layer-ids", *layers, "--visual-route-layers", *layers, "--limit", str(args.panel_size), "--new-tokens", "128",
                "--draft-attention-backend", "sdpa", "--warmup", "0", "--arms", EVAL_ARMS[arm]]
    plan = {"eligible_train_count": len(eligible_ids), "min_train_rows": min_train_rows,
            "train_rows_sha256": digest(rows_path), "train_meta_sha256": digest(meta),
            "train_rows_path": str(rows_path), "train_meta_path": str(meta), "ocr_chart_coverage": coverage,
            "config_path": str(config), "config_sha256": digest(config),
            "source_sha256": {path: digest(ROOT / path) for path in SOURCES},
            "validation": validation, "steps": steps, "visual_budget": args.visual_budget,
            "panel_size": args.panel_size, "target_layer_ids": target_layers, "initialization": {"mode": "random", "seed": args.seed}, "commands": commands}
    if scaled:
        scaled["target_layer_ids"] = target_layers
        commands, eval_stages = _scaled_commands(config, train_root, work, args, scaled, validation)
        plan.update(scaled, commands=commands, evaluation_stages=eval_stages, eligible_train_ids=eligible_ids)
        plan["source_sha256"].update({path: digest(ROOT / path) for path in SCALED_SOURCES})
        if scaled["pavb_mode"]:
            from vlm_dflash.dflash.train_opd import _source_digest

            plan["training_dataset_sha256"] = _source_digest(rows_path, meta, rows, media)
            plan["source_sha256"].update({path: digest(ROOT / path) for path in (
                "vlm_dflash/dflash/post_attention_value_bridge.py", "vlm_dflash/dflash/draft_model.py",
                "vlm_dflash/dflash/visual_sharded_attention.py", "vlm_dflash/dflash/_visual_sharded_triton.py",
                "vlm_dflash/serving/shared_visual_kv.py",
            )})
        common_receipt = getattr(args, "common_preparation_receipt", None)
        if common_receipt is not None:
            receipt = common_receipt.resolve()
            plan["common_preparation_receipt"] = {"path": str(receipt), "sha256": digest(receipt)}
            _common_preparation_seconds(plan)
    work.mkdir(parents=True, exist_ok=True)
    with manifest.open("x") as output:
        json.dump(plan, output, indent=2, sort_keys=True)
        output.write("\n")
    print(manifest)


def _assert_plan_inputs(plan):
    if (sha256_file(plan["config_path"]) != plan["config_sha256"]
            or any(sha256_file(plan[f"train_{kind}_path"]) != plan[f"train_{kind}_sha256"] for kind in ("rows", "meta"))
            or any(sha256_file(ROOT / path) != digest for path, digest in plan["source_sha256"].items())):
        raise ValueError("The planned training manifest or source changed.")
    if expected := plan.get("training_dataset_sha256"):
        from vlm_dflash.dflash.train_opd import _source_digest

        rows_path, meta_path = Path(plan["train_rows_path"]), Path(plan["train_meta_path"])
        rows, media = load_sharegpt(rows_path, meta_path=meta_path)
        if _source_digest(rows_path, meta_path, rows, media) != expected:
            raise ValueError("The planned training image bytes changed.")


def _assert_panel_inputs(plan, panel):
    panel_plan = plan["validation"][panel]
    prompts, _, provenance = heldout_panel(Path(panel_plan["path"]), plan["panel_size"])
    if provenance != panel_plan["provenance"] or _panel_fingerprint(prompts) != panel_plan["fingerprint"]:
        raise ValueError("The planned held-out split changed.")


def _allocation_path(work, stage):
    return work / "allocations" / f"{stage}.json"


def _common_preparation_seconds(plan):
    receipt = plan.get("common_preparation_receipt")
    if receipt is None:
        return 0.0
    if sha256_file(receipt["path"]) != receipt["sha256"]:
        raise ValueError("The common regeneration allocation receipt changed.")
    allocation = read_json(receipt["path"])
    ttq.gpu_seconds(allocation, artifact=Path(plan["train_rows_path"]))
    return ttq.gpu_seconds(allocation)


def _shared_preparation(work, plan):
    common = _common_preparation_seconds(plan)
    if not plan["reference_prefill_cache"]:
        return {"wall_seconds": 0.0, "gpu_seconds": common}
    path = Path(plan["reference_prefill_cache"]) / "manifest.json"
    manifest = read_json(path)
    if manifest.get("committed") is not True or not 0 < manifest["wall_seconds"] < math.inf:
        raise ValueError("The shared reference preparation manifest is incomplete or does not record its duration.")
    receipt = read_json(_allocation_path(work, "prepare-reference-cache"))
    ttq.gpu_seconds(receipt, artifact=path)
    return {"wall_seconds": manifest["wall_seconds"], "gpu_seconds": common + ttq.gpu_seconds(receipt)}


def _time_thresholds(work, plan):
    prep = _shared_preparation(work, plan)
    budgets = [plan["milestones"][str(pct)] for pct in MILESTONES if str(pct) in plan["milestones"]]
    return dict(zip(map(str, MILESTONES), ttq.training_clock(budgets, shared_gpu_seconds=prep["gpu_seconds"],
                                                          train_gpu_count=1)))


def _time_flags(work, plan):
    targets = _time_thresholds(work, plan)
    if not targets:
        return []
    return ["--time-budget-seconds", str(targets["100"]), "--time-milestones-seconds", *map(str, targets.values())]


def _run_scaled_stage(work, plan, stage, command, *, env=None):
    if stage == "init":
        subprocess.run(command, cwd=ROOT, check=True, env=env)
        return
    cfg = load_config(plan["config_path"])
    train_device = str((cfg.get("train") or {}).get("device", "cuda:0")).strip()
    if runtime.device_type(train_device) not in ("cuda", "npu"):
        raise ValueError("Scaled accelerator-hour measurements require a CUDA or NPU training allocation.")
    artifact_dir = artifact_pattern = None
    if stage == "prepare-reference-cache":
        artifact_dir, artifact_pattern = Path(plan["reference_prefill_cache"]), "manifest.json"
    elif stage.startswith("train-"):
        command.extend(_time_flags(work, plan))
        artifact_dir, artifact_pattern = work / stage.removeprefix("train-") / "train", "ckpt_*.pt"
    elif stage.startswith("eval-"):
        evaluation = plan["evaluation_stages"][stage]
        _assert_panel_inputs(plan, evaluation["panel"])
        arm, milestone = evaluation["arm"], evaluation["milestone"]
        training = _scaled_training(work, plan, arm)
        path, step, _ = _scaled_checkpoint(work, plan, arm, milestone, training, _time_thresholds(work, plan))
        if path is None:
            raise ValueError(f"The {arm} arm has no checkpoint at {milestone}% of the budget; evaluate final instead.")
        _verify_scaled_checkpoint(work, plan, arm, path, step)
        command.extend(["--checkpoint", str(path)])
        artifact_dir, artifact_pattern = work, f"{stage.removeprefix('eval-')}.json"
    ttq.measure(command, cwd=ROOT, receipt_path=_allocation_path(work, stage), gpu_count=1,
                artifact_dir=artifact_dir, artifact_pattern=artifact_pattern, env=env)


def run_stage(work, stage, *, resume=False, env=None):
    work = work.resolve()
    plan = read_json(work / "plan.json")
    _assert_plan_inputs(plan)
    if stage not in plan["commands"]:
        raise ValueError(f"Unknown P0 stage {stage!r}. Check the commands in plan.json.")
    command = [sys.executable, *plan["commands"][stage]]
    if resume:
        if not stage.startswith("train-"):
            raise ValueError("Only training stages can resume.")
        command.append("--resume")
    if "evaluation_stages" in plan:
        _run_scaled_stage(work, plan, stage, command, env=env)
        return
    if stage.startswith("eval-"):
        _, arm, panel = stage.split("-")
        _verified_training(work, plan, arm)
        _assert_panel_inputs(plan, panel)
    subprocess.run(command, cwd=ROOT, check=True, env=env)


VISIBLE_ENV = {"cuda": "CUDA_VISIBLE_DEVICES", "npu": "ASCEND_RT_VISIBLE_DEVICES"}


def _parallel_backend(plan=None):
    """The accelerator that --devices tokens address. CPU is not a valid lane."""
    if plan is not None and "config_path" in plan:
        cfg = load_config(plan["config_path"])
        for section in ("train", "target"):
            configured = (cfg.get(section) or {}).get("device")
            if configured:
                kind = runtime.device_type(configured)
                if kind not in VISIBLE_ENV:
                    raise ValueError("Parallel P0 stages require a CUDA or NPU training device.")
                return kind
    for kind, name in VISIBLE_ENV.items():
        if name in os.environ:
            return kind
    if runtime.cuda_available():
        return "cuda"
    if runtime.npu_available():
        return "npu"
    return "cuda"


def _visible_device_count(kind, visible_count):
    if visible_count is not None:
        return visible_count
    if kind == "npu":
        import torch

        return torch.npu.device_count() if runtime.npu_available() else 0
    import torch

    return torch.cuda.device_count()


def _lane_environments(devices, plan=None):
    """Export one accelerator per lane using the backend the plan was dispatched on.

    ``_parallel_devices`` already validated the plan config; if a caller stubbed
    it (tests or custom dispatchers) fall back to the exported allocation.
    """
    try:
        env_name = VISIBLE_ENV[_parallel_backend(plan)]
    except (FileNotFoundError, KeyError, ValueError):
        env_name = VISIBLE_ENV["npu" if "ASCEND_RT_VISIBLE_DEVICES" in os.environ else "cuda"]
    return [{**os.environ, env_name: token} for token in devices]


def _parallel_devices(devices, plan=None, *, visible_count=None):
    kind = _parallel_backend(plan)
    env_name = VISIBLE_ENV[kind]
    inherited = os.environ.get(env_name)
    visible_count = _visible_device_count(kind, visible_count)
    allocated = inherited.split(",") if inherited is not None else None
    defaults = allocated if allocated is not None else [str(index) for index in range(visible_count)]
    selected = list(devices) if devices else defaults[:len(SCALED_ARMS)]
    uuid = r"|(?:GPU|MIG)-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}" if kind == "cuda" else ""
    token_pattern = rf"(?:0|[1-9][0-9]*{uuid})"
    if not selected or any(not re.fullmatch(token_pattern, token, re.IGNORECASE) for token in selected):
        suffix = " indices or GPU/MIG UUIDs." if kind == "cuda" else f" {kind.upper()} indices."
        raise ValueError(f"Supply visible{suffix}")
    if any(token.isdecimal() for token in selected) and not all(token.isdecimal() for token in selected):
        raise ValueError(f"Use either indices or UUIDs throughout to avoid aliases for the same {kind} device.")
    if len(set(selected)) != len(selected):
        raise ValueError(f"{kind.upper()} tokens must be unique so each active arm has a different device.")
    if (len(selected) > min(visible_count, len(SCALED_ARMS))
            or (allocated is not None and not set(selected).issubset(allocated))
            or (allocated is None and any(token.isdecimal() and int(token) >= visible_count for token in selected))):
        raise ValueError(f"Requested tokens do not fit the active {kind.upper()} allocation.")
    if plan is not None and "config_path" in plan:
        cfg = load_config(plan["config_path"])
        for section in ("train", "target"):
            configured = (cfg.get(section) or {}).get("device")
            if configured is None:
                continue
            text = str(configured).strip().lower()
            index = text.split(":", 1)[1] if ":" in text else None
            if runtime.device_type(text) != kind or index not in (None, "0"):
                raise ValueError(
                    f"Parallel stages each expose one {kind} device; configure train and target "
                    f"as {kind} or {kind}:0."
                )
    return selected


def _check_completed_training(work, plan, arm):
    training = _scaled_training(work, plan, arm)
    path = work / arm / "train/ckpt_final.pt"
    ttq.gpu_seconds(training["receipt"], artifact=path)
    ttq.gpu_seconds(training["receipt"])


def _evaluate_arm(work, plan, arm, env):
    thresholds = _time_thresholds(work, plan)
    training = _scaled_training(work, plan, arm)
    for stage, case in plan["evaluation_stages"].items():
        if case["arm"] != arm:
            continue
        path, _, _ = _scaled_checkpoint(work, plan, arm, case["milestone"], training, thresholds)
        if path is None:
            continue
        result = work / f"{stage.removeprefix('eval-')}.json"
        if result.is_file():
            data = read_json(result)
            if not (data.get("complete") and data.get("passed")):
                raise ValueError(f"Incomplete evaluation at {result}. Move it aside before retrying.")
            receipt = read_json(_allocation_path(work, stage))
            ttq.gpu_seconds(receipt, artifact=result)
            ttq.gpu_seconds(receipt)
        else:
            run_stage(work, stage, env=env)


def run_all(work, devices=(), *, evaluate=False, arms=()):
    """Run independent arms on allocated accelerators with shared preparation and stage receipts."""
    selected_arms = tuple(arms) if arms else tuple(SCALED_ARMS)
    if len(set(selected_arms)) != len(selected_arms) or any(arm not in SCALED_ARMS for arm in selected_arms):
        raise ValueError("Select distinct scaled P0 arms.")
    work = work.resolve()
    plan = read_json(work / "plan.json")
    _assert_plan_inputs(plan)
    if "evaluation_stages" not in plan:
        raise ValueError("Parallel dispatch needs a scaled P0 plan.")
    devices = _parallel_devices(devices, plan)
    environments = _lane_environments(devices, plan)
    with (work / ".dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (work / "random-init.pt").is_file():
            run_stage(work, "init", env=environments[0])
        if "prepare-reference-cache" in plan["commands"]:
            if _allocation_path(work, "prepare-reference-cache").is_file():
                _shared_preparation(work, plan)
            else:
                run_stage(work, "prepare-reference-cache", env=environments[0])

        def train_lane(arms, env):
            for arm in arms:
                path = work / arm / "train"
                if (path / "train_summary.json").is_file() and (path / "ckpt_final.pt").is_file():
                    _check_completed_training(work, plan, arm)
                else:
                    run_stage(work, f"train-{arm}", resume=(path / "opd_last.pt").is_file(), env=env)
                if evaluate:
                    _evaluate_arm(work, plan, arm, env)

        assignments = [selected_arms[index::len(devices)] for index in range(len(devices))]
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            tasks = [pool.submit(train_lane, arms, env) for arms, env in zip(assignments, environments, strict=True)]
            for future in tasks:
                future.result()


def _scaled_training(work, plan, arm):
    directory = work / arm / "train"
    rows = read_jsonl(directory / "train_log.jsonl")
    summary = read_json(directory / "train_summary.json")
    if (not rows or [row["step"] for row in rows] != list(range(1, len(rows) + 1))
            or len(rows) > plan["steps"] or len(rows) != summary["stopped_at"]
            or summary["stop_reason"] not in ("steps", "time_budget")
            or (summary["stop_reason"] == "steps" and len(rows) != plan["steps"])):
        raise ValueError(f"The {arm} training journal does not match the planned optimizer horizon.")
    accumulation = plan["grad_accumulation_steps"]
    workload = [(item["id"], item["anchor_count"], item["supervised_reference_slots"])
                for row in rows for item in row["micro_batches"]]
    if (any(len(row["micro_batches"]) != accumulation for row in rows)
            or any(not 0 < anchors <= plan["anchors"] or slots < anchors for _, anchors, slots in workload)):
        raise ValueError(f"The {arm} training journal disagrees with the planned batch or supervision.")
    coverage = _coverage_summary([item[0] for item in workload], plan["eligible_train_ids"])
    if summary["stop_reason"] == "steps" and coverage["complete_epochs"] < plan["epochs"]:
        raise ValueError(f"The {arm} arm finished its scheduler horizon without completing all planned epochs.")
    return {"rows": rows, "summary": summary, "workload": workload,
            "receipt": read_json(_allocation_path(work, f"train-{arm}"))}


def _scaled_checkpoint(work, plan, arm, milestone, training, thresholds):
    directory = work / arm / "train"
    if milestone == "final":
        path = directory / "ckpt_final.pt"
        ttq.gpu_seconds(training["receipt"], artifact=path)
        return path, len(training["rows"]), ttq.gpu_seconds(training["receipt"])
    target = thresholds[milestone]
    entries = [item for row in training["rows"] for item in row.get("time_milestones", ())
               if item["target_seconds"] == target]
    if not entries:
        return None, None, None
    (entry,) = entries
    step = entry["step"]
    name = f"ckpt_step{step:07d}.pt"
    elapsed = training["rows"][step - 1]["completed_update_wall_seconds"]
    previous_elapsed = training["rows"][step - 2]["completed_update_wall_seconds"] if step > 1 else 0.0
    if (entry["checkpoint"] != name or not previous_elapsed < target <= elapsed
            or entry["completed_update_wall_seconds"] != elapsed):
        raise ValueError(f"The {arm}/{milestone} checkpoint does not match its synchronized update threshold.")
    path = directory / name
    return path, step, ttq.gpu_seconds(training["receipt"], artifact=path)


def _verify_scaled_checkpoint(work, plan, arm, path, step):
    import torch

    checkpoint = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    parent = checkpoint["base_checkpoint"]
    options = checkpoint["on_policy_training"]
    _, selection, borrowed = SCALED_ARMS[arm]
    borrowed_options = options.get("borrowed_visual_kv")
    invalid_borrowed = (not borrowed_options or borrowed_options["visual_budget"] != (0 if selection == "full" else plan["visual_budget"])
                        or borrowed_options["target_layer_ids"] != _sealed_layers(plan)
                        or borrowed_options["anchor_execution"] != "packed") if borrowed else borrowed_options is not None
    expected_projected = plan["visual_budget"] if not borrowed and selection == "topk_attn" else None
    routed_topk = bool(plan.get("routed_topk")) and selection == "topk_attn"
    mode = plan.get("pavb_mode") if borrowed else None
    expected_pavb = ({"mode": mode, "initialization": plan["pavb_init"], "trainable": "all", "distill": False} if mode else None)
    frozen_backward = bool((borrowed_options or {}).get("frozen_visual_backward"))
    expected_cache = sha256_file(Path(plan["reference_prefill_cache"]) / "manifest.json") if plan["reference_prefill_cache"] else None
    if (parent["initialization"] != plan["initialization"] or parent["sha256"] != sha256_file(work / "random-init.pt")
            or options["initial_step"] != 0 or checkpoint["step"] != step
            or checkpoint["objective_profile"] != "reference_ce" or options["steps"] != plan["steps"]
            or options["anchors"] != plan["anchors"] or options["references_per_update"] != plan["grad_accumulation_steps"]
            or options.get("visual_selection") != selection or options.get("projected_visual_budget") != expected_projected
            or (selection == "topk_attn" and "target_layer_ids" in plan
                and options.get("visual_route_layers") != _sealed_layers(plan))
            or bool(options.get("projected_topk_vela_attn")) != (not borrowed and routed_topk)
            or frozen_backward != (borrowed and (routed_topk or mode is not None))
            or options.get("pavb") != expected_pavb
            or options.get("reference_kl_weight", 0.) != plan.get("reference_kl_weight", 0.)
            or (plan.get("training_dataset_sha256") is not None
                and checkpoint["feature_source_digest"] != plan["training_dataset_sha256"])
            or invalid_borrowed
            or options.get("reference_prefill_cache_sha256") != expected_cache):
        raise ValueError(f"The {arm} weights do not match their planned training settings and initialization.")
    return {"step": checkpoint["step"], "sha256": sha256_file(path), "identity": checkpoint["identity"],
            "feature_source_digest": checkpoint["feature_source_digest"], "config_sha256": options["config_sha256"]}


def _verified_training(work, plan, arm):
    import torch

    directory = work / arm / "train"
    rows = read_jsonl(directory / "train_log.jsonl")
    workload = [(item["id"], item["anchor_count"], item["supervised_reference_slots"])
                for row in rows for item in row["micro_batches"] if item.get("supervised_reference_slots", 0) > 0]
    supervised_ids = {row[0] for row in workload}
    count = len(supervised_ids)
    min_train_rows = int(plan.get("min_train_rows", MIN_TRAIN))
    if count < min_train_rows or [row["step"] for row in rows] != list(range(1, plan["steps"] + 1)):
        raise ValueError(f"The {arm} arm recorded {count:,} distinct supervised training rows in {len(rows):,} updates.")
    references = {row["id"]: row for row in read_jsonl(plan["train_rows_path"])}
    if supervised_ids - references.keys() or not all(_source_coverage(references[key] for key in supervised_ids).values()):
        raise ValueError(f"The {arm} supervised references lack recorded OCR/Chart coverage or dataset provenance.")
    path = directory / "ckpt_final.pt"
    checkpoint = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    parent, options = checkpoint["base_checkpoint"], checkpoint["on_policy_training"]
    if (parent["initialization"] != plan["initialization"] or parent["sha256"] != sha256_file(work / "random-init.pt")
            or options["initial_step"] != 0 or checkpoint["step"] != plan["steps"]
            or checkpoint["objective_profile"] != "reference_ce"):
        raise ValueError(f"The {arm} weights do not follow the planned random initialization and training horizon.")
    borrowed = options.get("borrowed_visual_kv")
    if arm == "projected":
        if borrowed is not None or options.get("projected_visual_budget") != plan["visual_budget"]:
            raise ValueError("The Projected-KV checkpoint does not use the planned budget.")
    elif (not borrowed or borrowed["visual_budget"] != plan["visual_budget"]
          or borrowed["target_layer_ids"] != _sealed_layers(plan) or borrowed.get("anchor_execution") != "packed"):
        raise ValueError("The Borrowed-KV checkpoint does not use the planned deep layers and budget.")
    return checkpoint["feature_source_digest"], sha256_json(workload), options["config_sha256"], sha256_file(path)


def _progress(rows):
    return sum(row[0] for row in rows) / sum(row[1] for row in rows)


def _scaled_eval(work, plan, arm, panel, milestone, checkpoint):
    stage = f"eval-{arm}-{panel}" if milestone == "final" else f"eval-{arm}-{panel}-{milestone}"
    path = work / f"{stage.removeprefix('eval-')}.json"
    receipt_path = _allocation_path(work, stage)
    if not path.is_file() or not receipt_path.is_file():
        return None
    report = read_json(path)
    if not report["complete"]:
        return None
    key, selection, borrowed = SCALED_ARMS[arm]
    panel_plan = plan["validation"][panel]
    expected_budget = plan["visual_budget"] if selection == "topk_attn" else None
    if (not report["passed"] or report["checkpoint"]["step"] != checkpoint["step"]
            or report["checkpoint"]["sha256"] != checkpoint["sha256"] or report["identity"] != checkpoint["identity"]
            or report["arms"] != [key] or report["native_kv_target_layer_ids"] != _sealed_layers(plan)
            or report["max_new_tokens"] != 128 or report["measured_pairs_per_prompt"] != 1
            or report["visual_selection"] != selection or report["borrowed_visual_limit"] != expected_budget
            or report["dataset"] != panel_plan["provenance"] or len(report["samples"]) != plan["panel_size"]
            or _panel_fingerprint([(row, row["images"]) for row in report["samples"]]) != panel_plan["fingerprint"]):
        raise ValueError(f"P0 evaluation controls differ for {arm}/{panel}/{milestone}.")
    signature, result = [], []
    backend = ("pavb_reference" if plan.get("pavb_mode") else "gathered_sdpa") if borrowed else "sdpa"
    backends = [backend] * 3
    for sample in report["samples"]:
        pair, = sample["pairs"]
        rollout = pair[key]
        if (rollout["tokens"] != sample["target_tokens"] or not rollout["cache_geometry_verified"]
                or rollout["draft_attention_backends"] != backends or rollout["new_tokens"] != len(rollout["tokens"])
                or rollout["verify_steps"] <= 0):
            raise ValueError(f"P0 rollout did not match AR or the planned attention backend for {arm}/{panel}/{milestone}.")
        signature.append((sample["id"], sample["images"], sample["prompt_tokens"], sample["prompt_token_ids_sha256"],
                          sample["target_tokens"]))
        result.append((rollout["new_tokens"], rollout["verify_steps"]))
    counts = {"new_tokens": sum(item[0] for item in result), "verify_steps": sum(item[1] for item in result)}
    counts["mean_al"] = _progress(result)
    if selection == "topk_attn" and plan.get("pavb_mode"):
        route = [sample.get("selected_visual_positions_sha256") for sample in report["samples"]]
        if any(not value for value in route) or report.get("visual_route_layers") != _sealed_layers(plan):
            raise ValueError(f"P0 evaluation did not seal the planned Top-K route for {arm}/{panel}/{milestone}.")
        counts["selected_visual_route_sha256"] = sha256_json(route)
    receipt = read_json(receipt_path)
    ttq.gpu_seconds(receipt, artifact=path)
    counts["evaluation_gpu_hours"] = ttq.gpu_seconds(receipt) / 3600
    return counts, signature, result


def _paired_quality_delta(projected, borrowed):
    if any(panel not in projected or panel not in borrowed for panel in PANELS):
        return None
    panel_results, distributions = {}, []
    for index, panel in enumerate(PANELS):
        reference, treatment = projected[panel], borrowed[panel]
        count = len(reference)
        rng = random.Random(42 + index)
        draws = []
        for _ in range(4000):
            indices = rng.choices(range(count), k=count)
            draws.append(_progress([reference[i] for i in indices]) - _progress([treatment[i] for i in indices]))
        distributions.append(draws)
        ordered = sorted(draws)
        panel_results[panel] = {"delta": _progress(reference) - _progress(treatment),
                                "paired_image_95pct": [ordered[100], ordered[3899]]}
    pooled = sorted(sum(draw) / len(PANELS) for draw in zip(*distributions, strict=True))
    return {"panels": panel_results, "macro_delta": sum(p["delta"] for p in panel_results.values()) / len(PANELS),
            "macro_paired_image_95pct": [pooled[100], pooled[3899]]}


def _summarize_scaled(work, plan):
    _assert_plan_inputs(plan)
    report = {"quality_metric": "macro mean generated tokens per speculative verification round across held-out panels",
              "requested_epochs": plan["epochs"], "planned_training_references": plan["planned_training_references"],
              "target_al": plan["quality_target"], "arms": {}, "paired_comparisons": {}}
    cache_enabled = bool(plan["reference_prefill_cache"])
    if cache_enabled and not _allocation_path(work, "prepare-reference-cache").is_file():
        return {**report, "status": "awaiting_shared_preparation"}
    prep = _shared_preparation(work, plan)
    report.update(shared_preparation_wall_seconds=prep["wall_seconds"], shared_preparation_gpu_hours=prep["gpu_seconds"] / 3600)
    thresholds = _time_thresholds(work, plan)
    scalars, expected_checkpoint, expected_workload = {}, None, None
    signatures, route_digests = {}, {}
    init_sha = sha256_file(work / "random-init.pt") if (work / "random-init.pt").is_file() else None
    report["initial_checkpoint_sha256"] = init_sha
    for arm in SCALED_ARMS:
        directory = work / arm / "train"
        if not (directory / "train_summary.json").is_file():
            report["arms"][arm] = {"status": "awaiting_training"}
            continue
        training = _scaled_training(work, plan, arm)
        all_work = training["workload"]
        if expected_workload is not None:
            paired_length = min(len(all_work), len(expected_workload))
            if all_work[:paired_length] != expected_workload[:paired_length]:
                raise ValueError(f"The {arm} arm used a different supervised sample order or amount of supervision.")
        if expected_workload is None or len(all_work) > len(expected_workload):
            expected_workload = all_work
        points = {}
        for milestone in (*thresholds, "final"):
            nominal = plan["milestones"].get(milestone)
            path, step, allocation = _scaled_checkpoint(work, plan, arm, milestone, training, thresholds)
            if path is None:
                points[milestone] = {"status": "budget_checkpoint_not_reached", "budget_gpu_hours": nominal}
                continue
            checkpoint = _verify_scaled_checkpoint(work, plan, arm, path, step)
            comparison = {key: checkpoint[key] for key in ("identity", "feature_source_digest", "config_sha256")}
            if expected_checkpoint is not None and comparison != expected_checkpoint:
                raise ValueError("The P0 checkpoints used different teachers, configs or feature sources.")
            expected_checkpoint = comparison
            update_seconds = training["rows"][step - 1]["completed_update_wall_seconds"]
            train_hours = (prep["gpu_seconds"] + allocation) / 3600
            workload = all_work[:step * plan["grad_accumulation_steps"]]
            point = {"optimizer_updates": step, "checkpoint_sha256": checkpoint["sha256"], "budget_gpu_hours": nominal,
                     "training_gpu_hours": allocation / 3600, "allocated_gpu_hours_to_checkpoint": train_hours,
                     "completed_update_wall_seconds": update_seconds, "gpu_hour_budget_overshoot":
                         max(0.0, train_hours - nominal) if nominal is not None else None,
                     "coverage": _coverage_summary([item[0] for item in workload], plan["eligible_train_ids"]),
                     "panels": {}}
            for panel in PANELS:
                evaluated = _scaled_eval(work, plan, arm, panel, milestone, checkpoint)
                if evaluated is None:
                    continue
                counts, signature, paired_rows = evaluated
                if panel in signatures and signature != signatures[panel]:
                    raise ValueError(f"P0 samples used different prompts or target outputs for {panel}.")
                signatures[panel] = signature
                route_digest = counts.get("selected_visual_route_sha256")
                if route_digest is not None and route_digests.setdefault(panel, route_digest) != route_digest:
                    raise ValueError(f"P0 Top-K arms used different visual positions for {panel}.")
                point["panels"][panel] = counts
                scalars.setdefault(milestone, {}).setdefault(arm, {})[panel] = paired_rows
            if len(point["panels"]) == len(PANELS):
                point["macro_mean_al"] = sum(item["mean_al"] for item in point["panels"].values()) / len(PANELS)
                point["gpu_hours_through_evaluation"] = train_hours + sum(
                    item["evaluation_gpu_hours"] for item in point["panels"].values())
            point["status"] = "evaluated" if len(point["panels"]) == len(PANELS) else "awaiting_evaluation"
            points[milestone] = point
        target = plan["quality_target"]
        reached = [{"milestone": milestone, "macro_mean_al": point["macro_mean_al"],
                    "allocated_gpu_hours_to_checkpoint": point["allocated_gpu_hours_to_checkpoint"],
                    "gpu_hours_through_evaluation": point["gpu_hours_through_evaluation"]}
                   for milestone, point in points.items() if target is not None and point.get("macro_mean_al", -math.inf) >= target]
        report["arms"][arm] = {"status": "trained", "stop_reason": training["summary"]["stop_reason"], "points": points,
                              "first_measured_quality_target": min(reached, key=lambda p: p["allocated_gpu_hours_to_checkpoint"], default=None)}
    pairs = {"full_projection_minus_full_borrowed": ("projected_full", "borrowed_full"),
             "topk_projection_minus_topk_borrowed": ("projected_topk", "borrowed_topk"),
             "full_projection_minus_topk_projection": ("projected_full", "projected_topk")}
    for milestone, arms in scalars.items():
        comparisons = {name: _paired_quality_delta(arms[left], arms[right]) for name, (left, right) in pairs.items()
                       if left in arms and right in arms}
        report["paired_comparisons"][milestone] = {key: result for key, result in comparisons.items() if result is not None}
    return report


def summarize(work):
    plan = read_json(work / "plan.json")
    if "evaluation_stages" in plan:
        from scripts.run_p0_competitors import summarize_registered

        result = _summarize_scaled(work, plan)
        result["competitors"] = summarize_registered(work.resolve())
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return
    verified = {arm: _verified_training(work, plan, arm) for arm in ARMS}
    if verified["projected"][:3] != verified["borrowed"][:3]:
        raise ValueError("The paired jobs used different configs, sources, reference order or supervision work.")
    metrics, panels_draws = {}, []
    for panel_index, panel in enumerate(PANELS):
        arms, paired = {}, None
        for arm in ARMS:
            report = read_json(work / f"{arm}-{panel}.json")
            key = EVAL_ARMS[arm]
            if (not report["passed"] or not report["complete"] or report["checkpoint"]["step"] != plan["steps"]
                    or report["checkpoint"]["sha256"] != verified[arm][3]
                    or report["arms"] != [key] or report["native_kv_target_layer_ids"] != _sealed_layers(plan)
                    or report["max_new_tokens"] != 128 or report["measured_pairs_per_prompt"] != 1
                    or report["borrowed_visual_limit"] != plan["visual_budget"]
                    or report["dataset"] != plan["validation"][panel]["provenance"]
                    or _panel_fingerprint([(row, row["images"]) for row in report["samples"]]) != plan["validation"][panel]["fingerprint"]
                    or len(report["samples"]) != plan["panel_size"]):
                raise ValueError(f"P0 evaluation controls differ for {arm}/{panel}.")
            signature = [(row["id"], row["target_tokens"], row["images"]) for row in report["samples"]]
            if paired is not None and signature != paired:
                raise ValueError(f"P0 arms used different inputs or target outputs for {panel}.")
            paired = signature
            arms[arm] = []
            for sample in report["samples"]:
                pair, = sample["pairs"]
                rollout = pair[key]
                if (rollout["tokens"] != sample["target_tokens"] or not rollout["cache_geometry_verified"]
                        or rollout["draft_attention_backends"] != [EVAL_BACKENDS[arm]] * 3):
                    raise ValueError(f"P0 rollout did not match AR or its planned attention backend for {arm}/{panel}.")
                arms[arm].append((rollout["new_tokens"], rollout["verify_steps"]))
        scores = {arm: _progress(rows) for arm, rows in arms.items()}
        rng, count = random.Random(42 + panel_index), len(arms["projected"])
        deltas = []
        for _ in range(4000):
            indices = rng.choices(range(count), k=count)
            rates = {arm: _progress([rows[i] for i in indices]) for arm, rows in arms.items()}
            deltas.append(rates["projected"] - rates["borrowed"])
        panels_draws.append(deltas)
        ordered = sorted(deltas)
        metrics[panel] = {**scores, "projected_minus_borrowed": scores["projected"] - scores["borrowed"],
                          "paired_image_95pct": [ordered[100], ordered[3899]]}
    macro = {arm: sum(result[arm] for result in metrics.values()) / len(PANELS) for arm in ARMS}
    gap = macro["projected"] - macro["borrowed"]
    pooled = sorted(sum(draw) / len(PANELS) for draw in zip(*panels_draws, strict=True))
    decision = "within_0.03" if gap <= .03 else "pivot_over_0.1" if gap > .1 else "unresolved"
    print(json.dumps({"panels": metrics, "macro": {**macro, "projected_minus_borrowed": gap,
          "paired_image_95pct": [pooled[100], pooled[3899]], "point_estimate_decision": decision}},
          indent=2, sort_keys=True, allow_nan=False))


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("prepare")
    for name in ("config", "train", *PANELS, "work"):
        create.add_argument(f"--{name}", type=Path, required=True)
    create.add_argument("--steps", type=int)
    create.add_argument("--min-train-rows", type=int, default=MIN_TRAIN,
                        help="Supervised-reference floor; lower only for an explicitly declared reduced campaign.")
    create.add_argument("--scaled", action="store_true", help="Launch the full-context and attention top-k matrix.")
    create.add_argument("--grad-accumulation-steps", type=int)
    create.add_argument("--anchors", type=int)
    create.add_argument("--epochs", type=int)
    create.add_argument("--gpu-hour-budget", type=float, help="Charge shared preparation to each arm and evaluate four budget milestones.")
    create.add_argument("--reference-prefill-cache", type=Path)
    create.add_argument("--common-preparation-receipt", type=Path,
                        help="Measured GPU allocation that produced the shared regenerated references.")
    create.add_argument("--quality-target", type=float, help="Prespecify the held-out macro AL threshold for time to quality.")
    create.add_argument("--layers", type=int, nargs=3, metavar="ID",
                        help="Target layers for borrowed KV and matched Top-K routing. Defaults to 24 28 33.")
    create.add_argument("--visual-budget", type=int, default=128)
    create.add_argument("--routed-topk", action="store_true",
                        help="Use atomic Routed VelaAttn and frozen visual backward for the corresponding Top-K arms.")
    create.add_argument("--pavb-mode", choices=("per_head", "cross_head"),
                        help="Equip both scaled borrowed arms with the selected value bridge.")
    create.add_argument("--pavb-init", choices=("draft", "target"), help="Donor of the initial bridge projections.")
    create.add_argument("--reference-kl-weight", type=float, default=0., help="Use the same CE/KL objective in all scaled arms.")
    create.add_argument("--panel-size", type=int, default=MIN_PANEL)
    create.add_argument("--seed", type=int, default=42)
    execute = sub.add_parser("run")
    execute.add_argument("--work", type=Path, required=True)
    execute.add_argument("--stage", required=True, help="Stage name from the prepared plan.json.")
    execute.add_argument("--resume", action="store_true")
    parallel = sub.add_parser("run-all", help="Run scaled P0 arms in parallel, binding one GPU per active arm.")
    parallel.add_argument("--work", type=Path, required=True)
    parallel.add_argument("--devices", nargs="+", default=(),
                          help="Accelerator tokens from the active CUDA/NPU allocation.")
    parallel.add_argument("--arms", nargs="+", choices=tuple(SCALED_ARMS), default=(),
                          help="Run only these scaled arms. Defaults to all four.")
    parallel.add_argument("--evaluate", action="store_true", help="Also evaluate final and reached milestone checkpoints.")
    collect = sub.add_parser("summarize")
    collect.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.visual_budget < 1 or args.panel_size < MIN_PANEL:
            parser.error("Use a positive visual budget and at least 100 image-disjoint examples per panel.")
        prepare(args)
    elif args.command == "run":
        run_stage(args.work, args.stage, resume=args.resume)
    elif args.command == "run-all":
        run_all(args.work, args.devices, evaluate=args.evaluate, arms=args.arms)
    else:
        summarize(args.work)


if __name__ == "__main__":
    main()
