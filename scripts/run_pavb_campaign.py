#!/usr/bin/env python3
"""Prepare and measure the warm-start PAVB experiment on a frozen image split."""

import argparse
import fcntl
from functools import cache
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import p0_time_to_quality as ttq
from scripts.benchmark_shared_visual_generate import heldout_panel
from scripts.run_p0_borrowed_pair import PANELS, _eligible, _panel_fingerprint, _parallel_devices, _source_coverage
from vlm_dflash.config import load_config
from vlm_dflash.data.sharegpt import load_sharegpt, row_image_paths
from vlm_dflash.dflash.train_opd import _source_digest
from vlm_dflash.utils import read_json, read_jsonl, sha256_file, write_json

ARMS = ("projected_topk", "query_only", "per_head", "cross_head", "distilled_cross_head")
SOURCES = (
    "scripts/run_pavb_campaign.py", "scripts/benchmark_shared_visual_generate.py", "scripts/p0_time_to_quality.py",
    "vlm_dflash/cli.py",
    "vlm_dflash/dflash/post_attention_value_bridge.py", "vlm_dflash/dflash/draft_model.py", "vlm_dflash/dflash/train_opd.py",
    "vlm_dflash/dflash/on_policy.py", "vlm_dflash/dflash/visual_sharded_attention.py", "vlm_dflash/dflash/_visual_sharded_triton.py",
    "vlm_dflash/serving/shared_visual_kv.py", "vlm_dflash/serving/shared_visual_proposer.py",
    "vlm_dflash/target/teacher_prefill_cache.py", "vlm_dflash/target/branch_scoring.py", "vlm_dflash/target/visual_probe.py",
)


def build_stages(*, work, config, train, checkpoint, panels, layers, steps, distill_steps, anchors, accumulation,
                 seed, kl_weight, visual_budget, panel_sizes, max_new_tokens, reference_cache,
                 compact_reference_cache=False):
    if compact_reference_cache and reference_cache is None:
        raise ValueError("--compact-reference-cache requires --reference-cache.")
    common = ["--config", str(config), "--set", "drafter.attention_backend=sdpa",
              "--set", "train.device=cuda:0", "--set", "target.device=cuda:0",
              "--set", f"train.seed={seed}", "--set", f"train.grad_accumulation_steps={accumulation}"]
    layer_args = list(map(str, layers))
    select = ["--visual-selection", "topk_attn", "--visual-route-layers", *layer_args]
    train_base = ["-m", "vlm_dflash", "train-opd", *common, "--dataset-run", str(train),
                  "--objective", "reference_ce", "--teacher-hidden-capture", "selected", "--anchors", str(anchors),
                  "--save-every", "500"]
    if reference_cache is not None:
        train_base.extend(["--reference-prefill-cache", str(reference_cache)])
        if kl_weight:
            train_base.append("--reference-cache-final-hidden")
        if compact_reference_cache:
            train_base.append("--reference-cache-compact-topk")
    projected = ["--projected-visual-budget", str(visual_budget)]
    borrowed = ["--borrowed-visual-layers", *layer_args, "--borrowed-anchor-execution", "packed",
                "--borrowed-frozen-visual-backward", "--borrowed-visual-budget", str(visual_budget)]
    target_init = ["--pavb-mode", "cross_head", "--pavb-init", "target"]
    stages = {}

    def train_stage(name, count, flags, *, start=checkpoint, dependencies=None, kl=True):
        path = work / name
        command = [*train_base, *select, "--steps", str(count), "--checkpoint", str(start),
                   "--run-dir", str(path), *flags]
        if kl and kl_weight:
            command.extend(["--reference-kl-weight", str(kl_weight)])
        stages[name] = {"command": command, "artifact": str(path / "train/ckpt_final.pt"),
                        "dependencies": (["prepare-cache"] if reference_cache is not None else [])
                        if dependencies is None else dependencies, "kind": "train"}

    if reference_cache is not None:
        cache_selection = select if compact_reference_cache else [
            "--visual-selection", "full", "--visual-route-layers", *layer_args,
        ]
        cache_arm = projected if compact_reference_cache else [*borrowed[:-1], "0"]
        stages["prepare-cache"] = {
            "command": [*train_base, *cache_selection,
                        "--steps", "1", "--checkpoint", str(checkpoint), "--run-dir", str(work / "cache-preparation"),
                        *cache_arm, "--prepare-reference-prefill-cache"],
            "artifact": str(reference_cache / "manifest.json"), "dependencies": [], "kind": "cache",
        }
    train_stage("projected_topk", steps, projected)
    train_stage("query_only", steps, [*borrowed, "--pavb-trainable", "query"])
    train_stage("per_head", steps, [*borrowed, "--pavb-mode", "per_head"])
    train_stage("cross_head", steps, [*borrowed, *target_init])
    train_stage("calibrate", distill_steps, [*borrowed, *target_init, "--pavb-trainable", "bridge", "--pavb-distill"], kl=False)
    train_stage("distilled_cross_head", steps, borrowed, start=Path(stages["calibrate"]["artifact"]),
                dependencies=["calibrate"])
    stages["distilled_cross_head"]["previous_update_budget_stage"] = "calibrate"

    for arm in ARMS:
        backend = "projected_budget" if arm == "projected_topk" else "borrowed_sdpa"
        for name, path in panels.items():
            stage = f"eval-{arm}-{name}"
            output = work / "eval" / f"{arm}-{name}.json"
            stages[stage] = {
                "command": ["scripts/benchmark_shared_visual_generate.py", *common, *select, "--dataset-run", str(path),
                            "--checkpoint", stages[arm]["artifact"], "--output", str(output), "--target-layer-ids", *layer_args,
                            "--visual-limit", str(visual_budget), "--new-tokens", str(max_new_tokens), "--limit", str(panel_sizes[name]),
                            "--warmup", "0", "--draft-attention-backend", "sdpa", "--arms", backend],
                "artifact": str(output), "dependencies": [arm], "kind": "eval", "panel": name,
            }
    return stages


def prepare(args):
    import torch

    work, config, train, checkpoint = (p.resolve() for p in (args.work, args.config, args.train, args.checkpoint))
    if (work / "plan.json").exists():
        raise FileExistsError(work / "plan.json")
    original = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
    if (original.get("algorithm", "dflash") != "dflash"
            or original["draft_config"]["dflash_config"].get("pavb")
            or original.get("on_policy_training", {}).get("borrowed_visual_kv")):
        raise ValueError("Warm-start G0 requires a projected DFlash checkpoint.")
    if len(args.layers) != original["draft_config"]["num_hidden_layers"] or min(args.layers) < 0:
        raise ValueError("Specify one zero-based borrowed layer per draft layer in the checkpoint.")
    cfg = load_config(config)
    rows_path, meta_path = train / "regen/target_data.jsonl", train / "data/meta.json"
    rows, media = load_sharegpt(rows_path, meta_path=meta_path)
    eligible = [row for row in rows if _eligible(row, cfg.get("capture", {}).get("seq_length", 2048))]
    if not eligible or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("G0 needs nonempty regenerated references with unique IDs.")
    digest = cache(sha256_file)
    occupied = {digest(p.resolve()) for row in rows for p in row_image_paths(row, media)}
    panels, heldout = {}, {}
    for name in PANELS:
        path = getattr(args, name).resolve()
        selected, _, provenance = heldout_panel(path, args.panel_size)
        hashes = {image["sha256"] for _, images in selected for image in images}
        if occupied & hashes:
            raise ValueError(f"G0 found image overlap between {name} and another split.")
        occupied.update(hashes)
        panels[name] = path
        heldout[name] = {"path": str(path), "provenance": provenance, "fingerprint": _panel_fingerprint(selected),
                         "sample_count": len(selected)}
    panel_sizes = {name: spec["sample_count"] for name, spec in heldout.items()}
    coverage = _source_coverage(eligible)
    reference_cache = args.reference_cache.resolve() if args.reference_cache else None
    if reference_cache is not None and (
        work.is_relative_to(reference_cache) or reference_cache.exists()
    ):
        raise ValueError("Use a fresh, dedicated reference-cache path outside the plan's parent directories.")
    steps = args.steps or math.ceil(len(eligible) * args.epochs / args.accumulation)
    stages = build_stages(
        work=work, config=config, train=train, checkpoint=checkpoint, panels=panels, layers=args.layers,
        steps=steps, distill_steps=args.distill_steps, anchors=args.anchors, accumulation=args.accumulation,
        seed=args.seed, kl_weight=args.kl_weight, visual_budget=args.visual_budget, panel_sizes=panel_sizes,
        max_new_tokens=args.max_new_tokens, reference_cache=reference_cache,
        compact_reference_cache=getattr(args, "compact_reference_cache", False),
    )
    plan = {
        "stages": stages, "frozen_inputs": {str(p): digest(p) for p in (config, checkpoint, rows_path, meta_path)},
        "source_sha256": {p: digest(ROOT / p) for p in SOURCES},
        "train_root": str(train), "training_dataset_sha256": _source_digest(rows_path, meta_path, rows, media),
        "heldout": heldout, "heldout_examples": sum(panel_sizes.values()),
        "warm_start_step": original.get("step"), "eligible_train": len(eligible),
        "ocr_chart_coverage": coverage, "panel_size": args.panel_size, "max_new_tokens": args.max_new_tokens,
        "visual_budget": args.visual_budget, "layers": args.layers, "update_seconds_cap": args.update_seconds_cap,
        "distill_steps": args.distill_steps,
        "anchors": args.anchors, "references_per_update": args.accumulation,
    }
    write_json(work / "plan.json", plan)
    print(work / "plan.json")


def _receipt(work, stage):
    return work / "allocations" / f"{stage}.json"


def _completed(work, plan, name):
    output = Path(plan["stages"][name]["artifact"])
    receipt = _receipt(work, name)
    if not output.is_file() or not receipt.is_file():
        return False
    attempts = read_json(receipt)["attempts"]
    if not attempts or attempts[-1]["returncode"] != 0:
        return False
    ttq.gpu_seconds({"attempts": attempts}, artifact=output)
    return True


def _validate_frozen_inputs(plan):
    if any(sha256_file(path) != digest for path, digest in plan["frozen_inputs"].items()):
        raise ValueError("G0 config, initial weights or regenerated data changed since prepare.")
    if any(sha256_file(ROOT / path) != digest for path, digest in plan["source_sha256"].items()):
        raise ValueError("G0 source changed since prepare.")
    train = Path(plan["train_root"])
    rows_path, meta_path = train / "regen/target_data.jsonl", train / "data/meta.json"
    rows, media = load_sharegpt(rows_path, meta_path=meta_path)
    if _source_digest(rows_path, meta_path, rows, media) != plan["training_dataset_sha256"]:
        raise ValueError("G0 training image bytes changed since prepare.")


def _archive_failed_stage(work, name, stage):
    receipt = _receipt(work, name)
    attempts = read_json(receipt)["attempts"] if receipt.is_file() else ()
    artifact = Path(stage["artifact"])
    if stage["kind"] == "train":
        partial = artifact.parent.parent
    else:
        partial = artifact.parent if stage["kind"] == "cache" else artifact
    if not partial.exists():
        return
    if not attempts:
        raise FileExistsError(f"Stage {name} points to existing output without an allocation receipt: {partial}")
    if attempts[-1]["returncode"] in (None, 0):
        return
    if stage["kind"] == "train" and artifact.with_name("opd_last.pt").exists():
        return
    archived = partial.with_name(f"{partial.name}.attempt{len(attempts)}-{time.time_ns()}")
    partial.rename(archived)


def _run_stage(work, plan, name, env):
    stage = plan["stages"][name]
    if _completed(work, plan, name):
        return
    pending = [prior for prior in stage["dependencies"] if not _completed(work, plan, prior)]
    if pending:
        raise ValueError(f"Run {', '.join(pending)} before {name}.")
    command, artifact = [sys.executable, *stage["command"]], Path(stage["artifact"])
    if stage["kind"] == "eval":
        spec = plan["heldout"][stage["panel"]]
        panel, _, provenance = heldout_panel(Path(spec["path"]), spec.get("sample_count", plan.get("panel_size")))
        if provenance != spec["provenance"] or _panel_fingerprint(panel) != spec["fingerprint"]:
            raise ValueError(f"Held-out panel changed before {name}.")
    if stage["kind"] == "train":
        cap = plan["update_seconds_cap"]
        prior = stage.get("previous_update_budget_stage")
        if cap is not None and prior is not None:
            summary = read_json(Path(plan["stages"][prior]["artifact"]).with_name("train_summary.json"))
            if summary["stopped_at"] != plan["distill_steps"]:
                raise ValueError("The update budget ran out before the planned bridge-only calibration ended.")
            cap -= summary["completed_update_wall_seconds"]
        if cap is not None:
            if cap <= 0:
                raise ValueError("No update budget remains for the joint CE/KL stage.")
            command.extend(["--time-budget-seconds", str(cap)])
        if artifact.with_name("opd_last.pt").exists():
            command.append("--resume")
    _archive_failed_stage(work, name, stage)
    ttq.measure(command, cwd=ROOT, receipt_path=_receipt(work, name), gpu_count=1,
                artifact_dir=artifact.parent, artifact_pattern=artifact.name, env=env)


def run(work, plan, names, device):
    _validate_frozen_inputs(plan)
    selected, = _parallel_devices([device])
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": selected}
    for name in names:
        lock_path = _receipt(work, name).with_suffix(".stage.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _run_stage(work, plan, name, env)


def _score(pairs):
    return sum(tokens for tokens, _ in pairs) / sum(rounds for _, rounds in pairs)


def _verify_training(plan, stage):
    import torch

    item = plan["stages"][stage]
    command, path = item["command"], Path(item["artifact"])

    def option(flag, default=None):
        return command[command.index(flag) + 1] if flag in command else default

    record = read_json(path.with_name("train_summary.json"))
    checkpoint = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    options = record["run"]["options"]
    mode = "cross_head" if stage == "distilled_cross_head" else option("--pavb-mode")
    trainable = option("--pavb-trainable", "all")
    initializer = "checkpoint" if stage == "distilled_cross_head" else option("--pavb-init", "draft" if mode else None)
    expected_pavb = ({"mode": mode, "initialization": initializer, "trainable": trainable,
                      "distill": "--pavb-distill" in command} if mode or trainable != "all" else None)
    borrowed = options.get("borrowed_visual_kv")
    visual_matched = (options.get("projected_visual_budget") == plan["visual_budget"] and borrowed is None
                      if stage == "projected_topk" else
                      borrowed is not None and borrowed["target_layer_ids"] == plan["layers"]
                      and borrowed["visual_budget"] == plan["visual_budget"]
                      and borrowed.get("anchor_execution") == "packed"
                      and borrowed.get("frozen_visual_backward") is True)
    base_sha = sha256_file(option("--checkpoint"))
    cache = plan["stages"].get("prepare-cache")
    cache_sha = sha256_file(cache["artifact"]) if cache is not None else None
    if (not visual_matched or options.get("pavb") != expected_pavb
            or options["visual_selection"] != "topk_attn" or options["visual_route_layers"] != plan["layers"]
            or options["objective"] != "reference_ce" or options["steps"] != int(option("--steps"))
            or options["anchors"] != plan["anchors"] or record["references_per_update"] != plan["references_per_update"]
            or options.get("reference_prefill_cache_sha256") != cache_sha
            or options.get("reference_kl_weight", 0.) != float(option("--reference-kl-weight", "0"))
            or checkpoint["step"] != record["stopped_at"] or checkpoint["base_checkpoint"].get("sha256") != base_sha
            or record["run"]["draft_checkpoint_sha256"] != base_sha
            or record["run"]["dataset_sha256"] != plan["training_dataset_sha256"]):
        raise ValueError(f"G0 {stage} checkpoint or training settings differ from the planned experiment.")


def summarize(work, plan):
    _validate_frozen_inputs(plan)
    pending = [stage for stage in plan["stages"] if not _completed(work, plan, stage)]
    if pending:
        raise ValueError(f"G0 is missing verified output or allocation for {', '.join(pending)}.")
    for name, stage in plan["stages"].items():
        if stage["kind"] == "train":
            _verify_training(plan, name)
    panel_sizes = {name: plan["heldout"][name].get("sample_count", plan.get("panel_size")) for name in PANELS}
    result = {"eligible_train": plan["eligible_train"], "ocr_chart_coverage": plan["ocr_chart_coverage"],
              "panel_sample_counts": panel_sizes, "heldout_examples": sum(panel_sizes.values()), "arms": {}}
    baseline, panel_inputs = {}, {}
    for arm in ARMS:
        panels, delta_draws = {}, []
        for index, panel in enumerate(PANELS):
            stage = plan["stages"][f"eval-{arm}-{panel}"]
            report = read_json(stage["artifact"])
            backend = "projected_budget" if arm == "projected_topk" else "borrowed_sdpa"
            samples = report["samples"]
            fingerprint = _panel_fingerprint([(row, row["images"]) for row in samples])
            if (not report["complete"] or not report["passed"] or len(samples) != panel_sizes[panel]
                    or report["checkpoint"]["sha256"] != sha256_file(plan["stages"][arm]["artifact"])
                    or report["visual_selection"] != "topk_attn" or report["borrowed_visual_limit"] != plan["visual_budget"]
                    or report["visual_route_layers"] != plan["layers"]
                    or report["native_kv_target_layer_ids"] != plan["layers"] or report["max_new_tokens"] != plan["max_new_tokens"]
                    or report["dataset"] != plan["heldout"][panel]["provenance"]
                    or fingerprint != plan["heldout"][panel]["fingerprint"] or report["arms"] != [backend]):
                raise ValueError(f"The attempted {arm}/{panel} evaluation differs from the frozen contract.")
            identity = [(row["id"], row["prompt_token_ids_sha256"], row["selected_visual_positions_sha256"],
                         row["target_tokens"]) for row in samples]
            if arm == "projected_topk":
                panel_inputs[panel] = identity
            elif identity != panel_inputs[panel]:
                raise ValueError(f"Paired prompts, selected visual positions or AR tokens differ on {panel}.")
            pairs = []
            for sample in samples:
                measured, = sample["pairs"]
                r = measured[backend]
                if r["tokens"] != sample["target_tokens"] or not r["cache_geometry_verified"] or r["verify_steps"] < 1:
                    raise ValueError(f"The {arm}/{panel} rollout failed parity or cache ownership.")
                pairs.append((len(r["tokens"]), r["verify_steps"]))
            if arm == "projected_topk":
                baseline[panel] = pairs
            ref = baseline[panel]
            rng = random.Random(42 + index)
            draws = []
            for _ in range(4000):
                draw = rng.choices(range(len(pairs)), k=len(pairs))
                draws.append(_score([pairs[i] for i in draw]) - _score([ref[i] for i in draw]))
            delta_draws.append(draws)
            panels[panel] = {"al": _score(pairs), "delta_al": _score(pairs) - _score(ref)}
        ci = sorted(sum(draw) / len(PANELS) for draw in zip(*delta_draws, strict=True))
        dependencies = [arm] + (["calibrate"] if arm == "distilled_cross_head" else [])
        if "prepare-cache" in plan["stages"]:
            dependencies.append("prepare-cache")
        seconds = sum(ttq.gpu_seconds(read_json(_receipt(work, name))) for name in dependencies)
        journals = [row for stage in dependencies if stage != "prepare-cache"
                    for row in read_jsonl(Path(plan["stages"][stage]["artifact"]).with_name("train_log.jsonl"))]
        learned = {m["id"] for row in journals for m in row["micro_batches"] if m.get("supervised_reference_slots", 0)}
        result["arms"][arm] = {
            "panels": panels, "macro_al": sum(s["al"] for s in panels.values()) / len(PANELS),
            "macro_delta_al": sum(s["delta_al"] for s in panels.values()) / len(PANELS),
            "macro_delta_95pct": [ci[100], ci[3899]], "allocated_train_gpu_seconds": seconds,
            "distinct_supervised_references": len(learned),
        }
    write_json(work / "summary.json", result)
    print(work / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    for name in ("work", "config", "train", "checkpoint", *PANELS):
        prep.add_argument(f"--{name}", type=Path, required=True)
    prep.add_argument("--layers", nargs="+", type=int, default=[24, 28, 33])
    prep.add_argument("--reference-cache", type=Path)
    prep.add_argument("--compact-reference-cache", action="store_true",
                      help="Store only the visual rows shared by the fixed Top-K training arms")
    prep.add_argument("--steps", type=int)
    prep.add_argument("--update-seconds-cap", type=float)
    prep.add_argument("--kl-weight", type=float, default=0.3)
    prep.add_argument("--panel-size", type=int, help="Evaluate this many examples per panel. Defaults to all frozen examples.")
    for name, value in (("epochs", 2), ("distill-steps", 500), ("anchors", 32), ("accumulation", 8), ("seed", 42),
                        ("visual-budget", 128), ("max-new-tokens", 128)):
        prep.add_argument(f"--{name}", type=int, default=value)
    execute = sub.add_parser("run")
    execute.add_argument("--work", type=Path, required=True)
    execute.add_argument("--stages", nargs="+")
    execute.add_argument("--device", required=True, help="A single CUDA index or UUID from the assigned allocation")
    report = sub.add_parser("summarize")
    report.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        if args.compact_reference_cache and args.reference_cache is None:
            parser.error("--compact-reference-cache requires --reference-cache.")
        counts = (args.epochs, args.steps if args.steps is not None else 1, args.distill_steps, args.anchors,
                  args.accumulation, args.visual_budget, args.max_new_tokens)
        if (min(counts) < 1 or not math.isfinite(args.kl_weight) or args.kl_weight < 0
                or (args.panel_size is not None and args.panel_size < 1)
                or args.update_seconds_cap is not None and
                (not math.isfinite(args.update_seconds_cap) or args.update_seconds_cap <= 0)):
            parser.error("Use positive run sizes and update budget and a finite nonnegative KL weight.")
        prepare(args)
    else:
        work = args.work.resolve()
        plan = read_json(work / "plan.json")
        if args.action == "run":
            run(work, plan, args.stages or tuple(plan["stages"]), args.device)
        else:
            summarize(work, plan)


if __name__ == "__main__":
    main()
