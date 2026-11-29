#!/usr/bin/env python3
"""Prepare, execute and audit the from-scratch borrowed/projected KV comparison."""

from argparse import ArgumentParser
from functools import cache
import json
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_shared_visual_generate import heldout_panel
from vlm_dflash.config import load_config
from vlm_dflash.data.sharegpt import load_sharegpt, row_image_paths, row_is_multi_turn
from vlm_dflash.utils import read_json, read_jsonl, sha256_file, sha256_json


PANELS = ("ocrbench", "chartqa", "allava")
ARMS = ("projected", "borrowed")
EVAL_ARMS = {"projected": "projected_budget", "borrowed": "borrowed_sdpa"}
EVAL_BACKENDS = {"projected": "sdpa", "borrowed": "gathered_sdpa"}
MIN_TRAIN = 10_000
MIN_PANEL = 100
SOURCES = ("scripts/init_dflash_reference.py", "scripts/benchmark_shared_visual_generate.py", "vlm_dflash/cli.py",
           "vlm_dflash/dflash/train_opd.py", "vlm_dflash/dflash/on_policy.py", "vlm_dflash/serving/shared_visual_proposer.py")


def _panel_fingerprint(panel):
    return sha256_json([(row["id"], [image["sha256"] for image in images]) for row, images in panel])


def _eligible(row, seq_length):
    regen = row.get("regen") or {}
    if row_is_multi_turn(row):
        turns, full, spans = regen.get("turns"), regen.get("full_ids"), regen.get("answer_spans")
        if not (turns and full and spans and turns[-1].get("prompt_ids")):
            raise ValueError(f"Missing regenerated multi-turn inputs for {row.get('id')!r}.")
        if len(turns[-1]["prompt_ids"]) + 8 > seq_length:
            raise ValueError(f"Regenerated prompt exceeds capture.seq_length for {row.get('id')!r}.")
        return any(0 < start < min(end, seq_length, len(full)) for start, end in spans)
    prompt, answer = regen.get("prompt_ids"), regen.get("answer_ids")
    if not prompt or not isinstance(answer, list):
        raise ValueError(f"Missing regenerated prompt/answer tokens for {row.get('id')!r}.")
    if len(prompt) + 8 > seq_length:
        raise ValueError(f"Regenerated prompt exceeds capture.seq_length for {row.get('id')!r}.")
    return bool(answer)


def _source_coverage(rows):
    labels = [" ".join(str(row.get(k, "")) for k in ("dataset", "source", "id")).lower() for row in rows]
    return {"ocr": sum(any(hint in label for hint in ("ocr", "textvqa", "docvqa", "infovqa")) for label in labels),
            "chart": sum("chart" in label for label in labels)}


def prepare(args):
    config, train_root, work = (p.resolve() for p in (args.config, args.train, args.work))
    manifest = work / "plan.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    cfg = load_config(config)
    if cfg["drafter"]["num_hidden_layers"] != 3:
        raise ValueError("The P0 [24,28,33] mapping requires three draft layers.")
    seq_length = int(cfg.get("capture", {}).get("seq_length", 2048))
    rows_path, meta = train_root / "regen/target_data.jsonl", train_root / "data/meta.json"
    rows, media = load_sharegpt(rows_path, meta_path=meta)
    eligible = [row for row in rows if _eligible(row, seq_length)]
    eligible_ids = {row.get("id") for row in eligible}
    if None in eligible_ids or len({row.get("id") for row in rows}) != len(rows):
        raise ValueError("P0 requires unique training sample IDs.")
    if len(eligible_ids) < MIN_TRAIN:
        raise ValueError(f"P0 needs {MIN_TRAIN:,} eligible regenerated image-text rows. Found {len(eligible_ids):,}.")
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
    steps = args.steps if args.steps is not None else len(eligible_ids)
    if steps < MIN_TRAIN:
        raise ValueError(f"At least {MIN_TRAIN:,} one-reference updates are needed for P0.")
    init = work / "random-init.pt"
    common = ["--config", str(config), "--set", "drafter.attention_backend=sdpa", "--set", f"train.seed={args.seed}"]
    commands = {"init": ["scripts/init_dflash_reference.py", *common, "--seed", str(args.seed), "--output", str(init)]}
    flags = {
        "projected": ["--projected-visual-budget", str(args.visual_budget)],
        "borrowed": ["--borrowed-visual-budget", str(args.visual_budget), "--borrowed-visual-layers", "24", "28", "33",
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
                "--target-layer-ids", "24", "28", "33", "--limit", str(args.panel_size), "--new-tokens", "128",
                "--draft-attention-backend", "sdpa", "--warmup", "0", "--arms", EVAL_ARMS[arm]]
    plan = {"eligible_train_count": len(eligible_ids), "train_rows_sha256": digest(rows_path), "train_meta_sha256": digest(meta),
            "train_rows_path": str(rows_path), "train_meta_path": str(meta), "ocr_chart_coverage": coverage,
            "config_path": str(config), "config_sha256": digest(config),
            "source_sha256": {path: digest(ROOT / path) for path in SOURCES},
            "validation": validation, "steps": steps, "visual_budget": args.visual_budget,
            "panel_size": args.panel_size, "initialization": {"mode": "random", "seed": args.seed}, "commands": commands}
    work.mkdir(parents=True, exist_ok=True)
    with manifest.open("x") as output:
        json.dump(plan, output, indent=2, sort_keys=True)
        output.write("\n")
    print(manifest)


def run_stage(work, stage, *, resume=False):
    work = work.resolve()
    plan = read_json(work / "plan.json")
    if (sha256_file(plan["config_path"]) != plan["config_sha256"]
            or any(sha256_file(plan[f"train_{kind}_path"]) != plan[f"train_{kind}_sha256"] for kind in ("rows", "meta"))
            or any(sha256_file(ROOT / path) != digest for path, digest in plan["source_sha256"].items())):
        raise ValueError("The planned training manifest or source changed.")
    if stage.startswith("eval-"):
        _, arm, panel = stage.split("-")
        _verified_training(work, plan, arm)
        panel_plan = plan["validation"][panel]
        prompts, _, provenance = heldout_panel(Path(panel_plan["path"]), plan["panel_size"])
        if provenance != panel_plan["provenance"] or _panel_fingerprint(prompts) != panel_plan["fingerprint"]:
            raise ValueError("The planned held-out split changed.")
    command = plan["commands"][stage]
    if resume:
        if not stage.startswith("train-"):
            raise ValueError("Only training stages can resume.")
        command = [*command, "--resume"]
    subprocess.run([sys.executable, *command], cwd=ROOT, check=True)


def _verified_training(work, plan, arm):
    import torch

    directory = work / arm / "train"
    rows = read_jsonl(directory / "train_log.jsonl")
    workload = [(item["id"], item["anchor_count"], item["supervised_reference_slots"])
                for row in rows for item in row["micro_batches"] if item.get("supervised_reference_slots", 0) > 0]
    supervised_ids = {row[0] for row in workload}
    count = len(supervised_ids)
    if count < MIN_TRAIN or [row["step"] for row in rows] != list(range(1, plan["steps"] + 1)):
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
          or borrowed["target_layer_ids"] != [24, 28, 33] or borrowed.get("anchor_execution") != "packed"):
        raise ValueError("The Borrowed-KV checkpoint does not use the planned deep layers and budget.")
    return checkpoint["feature_source_digest"], sha256_json(workload), options["config_sha256"], sha256_file(path)


def _progress(rows):
    return sum(row[0] for row in rows) / sum(row[1] for row in rows)


def summarize(work):
    plan = read_json(work / "plan.json")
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
                    or report["arms"] != [key] or report["native_kv_target_layer_ids"] != [24, 28, 33]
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
    create.add_argument("--visual-budget", type=int, default=128)
    create.add_argument("--panel-size", type=int, default=MIN_PANEL)
    create.add_argument("--seed", type=int, default=42)
    execute = sub.add_parser("run")
    execute.add_argument("--work", type=Path, required=True)
    execute.add_argument("--stage", required=True, choices=("init", *(f"train-{arm}" for arm in ARMS),
                                                           *(f"eval-{arm}-{panel}" for arm in ARMS for panel in PANELS)))
    execute.add_argument("--resume", action="store_true")
    collect = sub.add_parser("summarize")
    collect.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.visual_budget < 1 or args.panel_size < MIN_PANEL:
            parser.error("Use a positive visual budget and at least 100 image-disjoint examples per panel.")
        prepare(args)
    elif args.command == "run":
        run_stage(args.work, args.stage, resume=args.resume)
    else:
        summarize(args.work)


if __name__ == "__main__":
    main()
