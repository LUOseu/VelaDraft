#!/usr/bin/env python3
"""Compare VelaDraft stages with paired Qwen3-VL slot histories and greedy decode."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_dflash import runtime
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import apply_overrides, load_config
from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
from vlm_dflash.data.sharegpt import load_sharegpt, row_image_paths
from vlm_dflash.eval.run import (
    _stops,
    _target_head_is_tied,
    check_checkpoint_algorithm,
    check_checkpoint_head,
    prepare_prompts,
)
from vlm_dflash.eval.slot_oracle import (
    diagnose_prompt,
    draft_proposal_width,
    summarize_oracle,
)
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.target.load import load_target, require_single_device_target
from vlm_dflash.utils import log, sha256_file, sha256_json, write_json


def _checkpoint_arg(value):
    label, separator, path = value.partition("=")
    if not separator or not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Use a stage label and local checkpoint path, e.g. stage1=run/train/ckpt_final.pt.")
    return label, Path(path).expanduser().resolve()


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-run", type=Path, help="Prepared run containing data/val.jsonl and data/meta.json")
    source.add_argument("--panel-jsonl", type=Path, help="External held-out ShareGPT panel, such as ALLaVA or OCRBench")
    parser.add_argument("--split", default="val", help="Prepared run split (default val)")
    parser.add_argument("--meta", type=Path, help="Panel media metadata (default meta.json next to the JSONL)")
    parser.add_argument("--panel", help="Panel name to record in the readout")
    parser.add_argument("--checkpoint", action="append", type=_checkpoint_arg, required=True, metavar="STAGE=PATH")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=16, help="Maximum prompts from the panel in file order")
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--anchors", type=int, default=8, help="Maximum evenly spaced target anchors per prompt")
    parser.add_argument("--top-k", type=int, help="Unary diagnostic budget (default 16, DFlash2 uses its served top-K)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Positive softmax temperature for 1−TV")
    parser.add_argument("--teacher-mode", choices=("serial", "tree"), default="serial")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args(argv)
    if min(args.limit, args.new_tokens - 1, args.anchors) < 1 or (args.top_k is not None and args.top_k < 1):
        parser.error("Use positive limit, anchors and top-k, and at least two new tokens.")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("The overlap temperature must be finite and positive.")
    if len({label for label, _ in args.checkpoint}) != len(args.checkpoint):
        parser.error("Checkpoint stage labels must be distinct.")
    for _, path in args.checkpoint:
        if not path.is_file():
            parser.error(f"Checkpoint file does not exist: {path}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    return args


def _load_panel(args):
    split = args.split.removesuffix(".jsonl")
    rows_path = (args.panel_jsonl or args.dataset_run / "data" / f"{split}.jsonl").expanduser().resolve()
    meta_path = (args.meta or rows_path.parent / "meta.json").expanduser().resolve()
    rows, media_dir = load_sharegpt(rows_path, meta_path=meta_path)
    if not rows:
        raise ValueError(f"The held-out panel {rows_path} contains no rows.")
    selected = rows[:args.limit]
    media_dir = media_dir.resolve()
    media = sorted({path.resolve() for row in selected for path in row_image_paths(row, media_dir)})
    provenance = {
        "name": args.panel or rows_path.stem,
        "split": split if args.dataset_run else None,
        "rows_path": str(rows_path),
        "meta_path": str(meta_path),
        "rows_sha256": sha256_file(rows_path),
        "meta_sha256": sha256_file(meta_path),
        "row_count": len(rows),
        "selected_row_ids": [row.get("id") for row in selected],
        "media": [
            {"path": str(path.relative_to(media_dir)) if path.is_relative_to(media_dir) else str(path),
             "sha256": sha256_file(path)}
            for path in media
        ],
    }
    provenance["panel_sha256"] = sha256_json({key: provenance[key] for key in (
        "rows_sha256", "meta_sha256", "selected_row_ids", "media"
    )})
    return selected, media_dir, provenance


def main(argv=None):
    args = _parse_args(argv)
    cfg = apply_overrides(load_config(args.config), args.set)
    require_single_device_target(cfg, "slot Oracle")
    algorithm = get_algorithm(cfg.get("algorithm"))
    if algorithm.name not in {"dflash", "dflare", "dflash2", "dspark"}:
        raise ValueError("The slot Oracle supports DFlash, DFlare, DFlash2 and DSpark checkpoints.")
    dspark = algorithm.name == "dspark"
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    if contract["target"]["model_type"] != "qwen3_vl":
        raise ValueError("The slot Oracle uses a Qwen3-VL branch teacher.")
    rows, media_dir, panel = _load_panel(args)
    target, processor = load_target(cfg, contract, device=args.device)
    device = target.get_input_embeddings().weight.device
    stop_ids = set(_stops(target))
    target_identity = identity_from_contract(contract)
    target_tied = _target_head_is_tied(target)
    prompts = prepare_prompts(target, processor, rows, media_dir, max_new_tokens=args.new_tokens,
                              device=device, label=f"slot Oracle ({panel['name']})")
    checkpoint_results = {}
    comparison = None
    for label, path in args.checkpoint:
        log(f"slot Oracle: {label} on {len(prompts)} prompts")
        draft, meta = algorithm.load_decoder(path)
        check_checkpoint_algorithm(label, meta, algorithm)
        check_checkpoint_head(label, meta, target_tied)
        identity_verified = meta.get("identity") is not None
        if identity_verified:
            assert_identity(target_identity, meta["identity"], f"slot Oracle vs {label}")
        if (meta.get("on_policy_training") or {}).get("borrowed_visual_kv"):
            raise ValueError(f"{label} requires borrowed visual KV. This readout uses full-context checkpoints.")
        selector = getattr(draft, "candidate_selector", None)
        default_k = selector.top_k if selector is not None else 16
        top_k = args.top_k if args.top_k is not None else default_k
        if selector is not None and top_k != selector.top_k:
            raise ValueError(f"{label} serves selector_top_k={selector.top_k}, conflicting with --top-k {top_k}.")
        proposal_width = draft_proposal_width(draft)
        design = (draft.block_size, top_k, proposal_width)
        if comparison is not None and comparison != design:
            raise ValueError("Paired checkpoints must agree on block size, proposal width and diagnostic top-K.")
        comparison = design
        proposal_rule = "trunk_top1"
        if selector is not None:
            proposal_rule = "predecessor_conditioned_candidate_selector"
        elif dspark and draft.markov_head is not None:
            proposal_rule = "predecessor_conditioned_full_vocab_markov"
        checkpoint_results[label] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "step": meta.get("step"),
            "objective_profile": meta.get("objective_profile"),
            "base_checkpoint_sha256": (meta.get("base_checkpoint") or {}).get("sha256"),
            "checkpoint_attention_backend": meta.get("attention_backend"),
            "target_identity_verified": identity_verified,
            ("diagnostic_top_k" if dspark else "actual_top_k"): top_k,
            "proposal_rule": proposal_rule,
        }
        if dspark:
            checkpoint_results[label].update(
                proposal_width=proposal_width,
                sample_from_anchor=draft.sample_from_anchor,
                markov_rank=draft.markov_rank,
                markov_head_type=draft.markov_head_type,
            )
        del meta
        draft.to(device=device, dtype=target.get_input_embeddings().weight.dtype).eval()
        # The dense anchor mask and the cached greedy comparator use one common
        # draft backend across stages, including flex-attention training outputs.
        draft.config._attn_implementation = "sdpa"
        samples = [diagnose_prompt(
            target, draft, entry, max_new_tokens=args.new_tokens, max_anchors=args.anchors, top_k=top_k,
            temperature=args.temperature, teacher_mode=args.teacher_mode, stop_ids=stop_ids,
        ) for entry in prompts]
        oracle, deployed = summarize_oracle(samples, block_size=draft.block_size, proposal_width=proposal_width)
        checkpoint_results[label].update(oracle_summary=oracle, deployed_greedy=deployed, records=samples)
        del draft, selector

    write_json(args.output, {
        "format": "vela-slot-oracle-v1",
        "upstream_issue": "https://github.com/vllm-project/speculators/issues/1142",
        "panel": panel,
        "target_identity": target_identity,
        "algorithm": algorithm.name,
        "config_sha256": sha256_file(args.config),
        "effective_config_sha256": sha256_json(cfg),
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
        "device": runtime.device_name(device),
        "dtype": str(target.dtype),
        "target_attention_backend": target.config.text_config._attn_implementation,
        "draft_attention_backend": "sdpa",
        "block_size": comparison[0],
        "max_new_tokens": args.new_tokens,
        "max_anchors_per_prompt": args.anchors,
        "stop_token_ids": sorted(stop_ids),
        "teacher_mode": args.teacher_mode,
        "temperature": args.temperature,
        "protocol": {
            "anchors": "Same evenly spaced generated target-greedy anchors for every stage, starting with the first target token.",
            "slot": "Zero-based suffix position after the known anchor token.",
            "teacher_forced": ("Target and proposal head use target-greedy reference predecessors." if dspark
                               else "Target and selector are evaluated with target-greedy reference predecessors."),
            "self_draft": (
                "Target and proposal head use draft predecessors through the first proposed stop token or budget."
                if dspark else "Target and selector are evaluated on the draft proposal history, "
                "through the first proposed stop token or budget."
            ),
            "one_minus_tv": (
                "Full-vocabulary unary draft and target probability overlap on the same prefix."
                if dspark else "Full-vocabulary trunk and target probability overlap conditional on the specified "
                "same prefix, before selector reranking."
            ),
            "trunk_topK_hit": "Rescored target argmax appears in the uninjected trunk top-K.",
            "selector_hit": "The deployed DFlash2 selector picks the rescored target argmax. Plain top-1 drafters have a null selector metric.",
            "selector_one_minus_tv": "DFlash2 selector softmax on the served candidate set against the full-vocabulary target softmax.",
            "target_candidate_mass": "Sum of the full-vocabulary target probabilities on those candidates.",
            "reference_token_id": "Recorded target-only greedy token at the same output offset, when the reference reaches that offset.",
            "accepted_prefix": "Consecutive self-draft hits from slot zero. Later self-draft observations describe counterfactual histories.",
            "paired_history_deltas": "Differences use only slots covered by both paths at the same anchor.",
            "deployed_greedy": "Actual HF spec_generate with temperature zero and sequential target verification. MAL is output progress tokens per verifier round.",
            **({
                "proposal_width": "Number of drafted suffix positions per round before applying the stop or output budget.",
                "markov_one_minus_tv": "Full-vocabulary Markov-corrected draft and target probability overlap on the same prefix.",
                "confidence_probability": "Sigmoid of the confidence-head logit on the same predecessor history.",
            } if dspark else {}),
        },
        "checkpoints": checkpoint_results,
    })
    log(f"slot Oracle: wrote {args.output}")
    return 0 if all(stage["oracle_summary"]["anchors"] and stage["deployed_greedy"]["token_exact"]
                    for stage in checkpoint_results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
