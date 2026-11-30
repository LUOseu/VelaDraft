#!/usr/bin/env python3
"""Measure single-request greedy proposal trees against native HF generation."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median

import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlm_dflash import runtime
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import apply_overrides, load_config
from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
from vlm_dflash.data.sharegpt import load_sharegpt
from vlm_dflash.dflash.draft_model import verify_sdpa_backend_parity
from vlm_dflash.eval.run import (
    check_checkpoint_algorithm,
    check_checkpoint_head,
    prepare_prompts,
)
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.serving.proposal_tree import ProposalTreeConfig
from vlm_dflash.serving.visual_round import VisualRoundConfig
from vlm_dflash.target.load import load_target
from vlm_dflash.utils import sha256_file, write_json


@torch.inference_mode()
def measure_decoding(model, draft, prompts, *, tree, device, new_tokens, warmup, repeats, margin=None,
                     visual=None, borrowed_layers=None, capture_decisions=False, capture_calibration=False):
    """Return raw synchronized timings and native calls for every arm and request."""
    arms = ("ar", "linear", "tree_sequential", "tree_packed")
    eos = model.generation_config.eos_token_id
    stop_ids = [eos] if isinstance(eos, int) else eos

    def measure(inputs, arm):
        calls = []

        def record_call(_, args, kwargs):
            ids = args[0] if args else kwargs["input_ids"]
            calls.append(ids.shape[1])

        input_ids = inputs["input_ids"]
        hook = model.register_forward_pre_hook(record_call, with_kwargs=True)
        try:
            runtime.synchronize(device)
            start = time.perf_counter()
            if arm == "ar":
                output = model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False, repetition_penalty=1.0)
                stats = None
            else:
                output, stats = draft.spec_generate(
                    model, input_ids, new_tokens, stop_ids, 0.0,
                    target_kwargs={key: value for key, value in inputs.items() if key != "input_ids"},
                    return_stats=True,
                    proposal_tree=None if arm == "linear" else tree,
                    sequential_target_verification=arm == "tree_sequential",
                    strict_parallel_margin=None if arm == "tree_sequential" else margin,
                    visual_round_config=visual,
                    borrowed_visual_layers=borrowed_layers,
                    capture_decision_trace=capture_decisions,
                    capture_verification_margins=capture_calibration,
                    capture_verifier_round_timing=capture_calibration,
                )
            runtime.synchronize(device)
            elapsed = time.perf_counter() - start
        finally:
            hook.remove()
        if not calls or (stats is not None and stats["target_forward_calls"] != len(calls)):
            raise RuntimeError(f"{arm}: native model calls disagree with the verifier counters.")
        return {
            "seconds": elapsed,
            "tokens": output[0, input_ids.shape[1]:].tolist(),
            "target_query_rows_per_call": calls,
            "target_forward_calls": len(calls),
            "target_decode_rows": sum(calls[1:]),
            "verification": stats,
        }

    records = []
    with verify_sdpa_backend_parity():
        for index, prompt in enumerate(prompts):
            for offset in range(warmup + repeats):
                rotation = (index + offset) % len(arms)
                order = arms[rotation:] + arms[:rotation]
                results = {arm: measure(prompt["inputs"], arm) for arm in order}
                if offset >= warmup:
                    for result in results.values():
                        result["exact"] = result["tokens"] == results["ar"]["tokens"]
                    records.append({"id": prompt["id"], "repeat": offset - warmup, "order": order, "arms": results})

    summary = {}
    for arm in arms:
        runs = [record["arms"][arm] for record in records]
        events = [event for run in runs if run["verification"] for event in run["verification"]["acceptance_events"]]
        summary[arm] = {
            "exact": sum(run["exact"] for run in runs),
            "runs": len(runs),
            "median_seconds": median(run["seconds"] for run in runs),
            "generated_tokens": sum(len(run["tokens"]) for run in runs),
            "target_forward_calls": sum(run["target_forward_calls"] for run in runs),
            "target_decode_rows": sum(run["target_decode_rows"] for run in runs),
            "draft_tokens_accepted": sum(event["accepted_tokens"] for event in events),
            "tree_extra_nodes": sum(event["tree_nodes"] - event["tree_depth"] - 1 for event in events
                                    if "tree_nodes" in event),
            "tree_accepted_non_spine": sum(event.get("tree_accepted_non_spine", 0) for event in events),
            "guard_fallback_rounds": sum(run["verification"]["strict_fallback_rounds"]
                                         for run in runs if run["verification"]),
        }
    return records, summary


def run(args):
    if min(args.limit, args.new_tokens, args.repeats) < 1 or args.warmup < 0:
        raise ValueError("Use positive prompt, token and repeat counts and a nonnegative warmup count.")
    if args.output.exists():
        raise FileExistsError(args.output)
    tree = ProposalTreeConfig(args.max_nodes, args.branch_factor)
    visual = (VisualRoundConfig(tuple(args.visual_layers), top_k=args.visual_top_k, sink_tokens=args.visual_sinks)
              if args.visual_layers else None)
    borrowed_layers = tuple(args.borrowed_visual_layers) if args.borrowed_visual_layers else None
    device = torch.device(args.device)
    cfg = apply_overrides(load_config(args.config), args.set)
    algorithm = get_algorithm(cfg.get("algorithm"))
    if algorithm.name not in {"dflash", "dflash2"}:
        raise ValueError("The HF proposal tree supports DFlash and DFlash2 checkpoints.")
    if args.capture_calibration and algorithm.name != "dflash":
        raise ValueError("Mode calibration uses the fixed-anchor DFlash unary margins.")
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    draft, checkpoint = algorithm.load_decoder(args.checkpoint)
    assert_identity(identity_from_contract(contract), checkpoint["identity"], "proposal tree checkpoint")
    check_checkpoint_algorithm(args.checkpoint.name, checkpoint, algorithm)
    model, processor = load_target(cfg, contract, device=args.device)
    tied_head = model.lm_head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    check_checkpoint_head(args.checkpoint.name, checkpoint, tied_head)
    del checkpoint
    draft.to(device=device, dtype=model.lm_head.weight.dtype).eval()
    draft.config._attn_implementation = "sdpa"
    run_data = args.dataset_run / "data"
    rows, media = load_sharegpt(run_data / f"{args.split}.jsonl", meta_path=run_data / "meta.json")
    if not rows:
        raise ValueError(f"The {args.split!r} split contains no prompts.")
    prompts = prepare_prompts(model, processor, rows[:args.limit], media, max_new_tokens=args.new_tokens,
                              device=device, label="proposal tree smoke")
    records, summary = measure_decoding(
        model, draft, prompts, tree=tree, device=device, new_tokens=args.new_tokens,
        warmup=args.warmup, repeats=args.repeats, margin=args.strict_margin, visual=visual, borrowed_layers=borrowed_layers,
        capture_decisions=args.capture_decision_trace, capture_calibration=args.capture_calibration,
    )
    write_json(args.output, {
        "device": runtime.device_name(device),
        "target": contract["target"],
        "dtype": str(model.dtype),
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
        "algorithm": algorithm.name,
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "max_new_tokens": args.new_tokens,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "tree": asdict(tree),
        "strict_margin": args.strict_margin,
        "visual_readout": asdict(visual) if visual is not None else None,
        "borrowed_visual_layers": borrowed_layers,
        "capture_decision_trace": args.capture_decision_trace,
        "capture_calibration": args.capture_calibration,
        "split": args.split,
        "summary": summary,
        "records": records,
    })
    return 0 if all(arm["exact"] == arm["runs"] for arm in summary.values()) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-run", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-nodes", type=int, default=12)
    parser.add_argument("--branch-factor", type=int, default=2)
    parser.add_argument("--strict-margin", type=float)
    parser.add_argument("--visual-layers", type=int, nargs="+")
    parser.add_argument("--visual-top-k", type=int, default=32)
    parser.add_argument("--visual-sinks", type=int, default=0)
    parser.add_argument("--borrowed-visual-layers", type=int, nargs="+")
    parser.add_argument("--capture-decision-trace", action="store_true",
                        help="Record per-token target logits and decisions for divergence diagnosis.")
    parser.add_argument("--capture-calibration", action="store_true",
                        help="Record DFlash draft margins, offered shape, and per-round target forward time.")
    parser.add_argument("--split", choices=("data", "val"), default="val")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--set", action="append", default=[])
    raise SystemExit(run(parser.parse_args()))
