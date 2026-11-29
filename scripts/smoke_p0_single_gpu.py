#!/usr/bin/env python3
"""Exercise cached full/routed P0 arms and step milestones on a prepared dev panel."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
LAYERS = ["24", "28", "33"]
MILESTONES = (2, 4, 6, 8)


def execute(arguments, log):
    started = time.perf_counter()
    with log.open("x") as output:
        subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, stdout=output,
                       stderr=subprocess.STDOUT, check=True)
    return time.perf_counter() - started


def run(args):
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    start = work / "random-init.pt"
    config, dataset = args.config.resolve(), args.dataset_run.resolve()
    prepare = work / "teacher-cache"
    common = ["--config", config, "--set", "drafter.attention_backend=sdpa"]
    initialize_seconds = execute(["scripts/init_dflash_reference.py", *common, "--seed", 42, "--output", start],
                                 work / "initialize.log")
    train = ["-m", "vlm_dflash", "train-opd", *common, "--dataset-run", dataset, "--checkpoint", start,
             "--objective", "reference_ce", "--teacher-hidden-capture", "selected", "--anchors", 32,
             "--steps", MILESTONES[-1], "--set", "train.grad_accumulation_steps=8", "--save-weights-only",
             "--reference-prefill-cache", prepare]
    borrowed = ["--borrowed-visual-layers", *LAYERS, "--borrowed-anchor-execution", "packed"]
    preparation_seconds = execute([*train, *borrowed, "--borrowed-visual-budget", 0, "--visual-selection", "full",
                                   "--prepare-reference-prefill-cache", "--run-dir", work / "preparation"],
                                  work / "preparation.log")
    (work / "preparation-seconds.json").write_text(json.dumps(
        {"initialization": initialize_seconds, "preparation": preparation_seconds}) + "\n")
    all_metrics = {}
    for name, key, selection, flags in (
        ("projected-full", "projected_kv", "full", []),
        ("projected-topk", "projected_budget", "topk_attn", ["--projected-visual-budget", args.top_k]),
        ("borrowed-full", "borrowed_sdpa", "full", [*borrowed, "--borrowed-visual-budget", 0]),
        ("borrowed-topk", "borrowed_sdpa", "topk_attn", [*borrowed, "--borrowed-visual-budget", args.top_k]),
    ):
        directory = work / name
        print(f"Training {name}", flush=True)
        start_clock = time.time()
        train_seconds = execute([*train, *flags, "--visual-selection", selection, "--run-dir", directory,
                                 "--checkpoint-milestone-steps", *MILESTONES], work / f"{name}.train.log")
        checkpoints = directory / "train"
        journal = [json.loads(line) for line in (checkpoints / "train_log.jsonl").read_text().splitlines()]
        if len(journal) != MILESTONES[-1] or any(
            len(update["micro_batches"]) != 8 or any(batch.get("teacher_prefill_cache") != "hit"
                                                    for batch in update["micro_batches"]) for update in journal
        ):
            raise ValueError(f"{name} did not complete eight eight-reference updates from the shared cache.")
        evaluation = ["scripts/benchmark_shared_visual_generate.py", *common, "--dataset-run", dataset, "--arms", key,
                      "--visual-selection", selection, "--target-layer-ids", *LAYERS, "--draft-attention-backend", "sdpa",
                      "--limit", args.limit, "--new-tokens", args.new_tokens, "--warmup", 0]
        if selection == "topk_attn":
            evaluation.extend(["--visual-limit", args.top_k])
        points = []
        for step in MILESTONES:
            checkpoint = checkpoints / f"ckpt_step{step:07d}.pt"
            report = work / f"{name}.step{step}.json"
            seconds = execute([*evaluation, "--checkpoint", checkpoint, "--output", report],
                              work / f"{name}.step{step}.log")
            measured = json.loads(report.read_text())
            if not measured["passed"] or measured["checkpoint"]["step"] != step:
                raise ValueError(f"Invalid greedy parity or checkpoint in {report}")
            points.append({
                "step": step, "train_seconds_through_checkpoint": checkpoint.stat().st_mtime - start_clock,
                "training_update_seconds": journal[step - 1]["completed_update_wall_seconds"],
                "allocated_gpu_hours": (preparation_seconds + checkpoint.stat().st_mtime - start_clock) / 3600,
                "al": measured["summary"][key]["mean_al"], "evaluation_seconds": seconds,
                "new_tokens": measured["summary"][key]["new_tokens"], "sample_count": len(measured["samples"]),
            })
        all_metrics[name] = {"train_wall_seconds": train_seconds, "points": points}
        (work / "summary.json").write_text(json.dumps({
            "scope": "development smoke with 32 references, eight updates per arm, step milestones",
            "preparation_seconds_charged_per_arm": preparation_seconds, "arms": all_metrics,
        }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset-run", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=128)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--new-tokens", type=int, default=32)
    run(parser.parse_args())
