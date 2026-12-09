#!/usr/bin/env python3
"""Compare projected and borrowed visual KV in real HF DFlash greedy generation."""

from __future__ import annotations

import argparse
import sys
import time
from functools import cache
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlm_dflash import runtime
from vlm_dflash.adapters import adapter_for_model
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import apply_overrides, load_config
from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
from vlm_dflash.data.sharegpt import load_sharegpt, row_image_names, row_image_paths
from vlm_dflash.dflash.draft_model import build_target_layer_ids
from vlm_dflash.dflash.factory import model_attention_implementation
from vlm_dflash.eval.accept import summarize_samples
from vlm_dflash.eval.run import (
    _stops, _target_head_is_tied, check_checkpoint_algorithm, check_checkpoint_feature_mode,
    check_checkpoint_head, prepare_prompts,
)
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.target.load import load_target, require_single_device_target
from vlm_dflash.target.branch_scoring import prefill_prompt_route
from vlm_dflash.utils import sha256_file, sha256_json, write_json

ARMS = ("projected_kv", "borrowed_kv")
PROJECTED_BUDGET = "projected_budget"
BORROWED_REFERENCE = "borrowed_sdpa"
BORROWED_CANDIDATE = "borrowed_candidate"
BORROWED_BIAS = "borrowed_bias"
SOURCES = (
    "scripts/benchmark_shared_visual_generate.py",
    "vlm_dflash/dflash/draft_model.py",
    "vlm_dflash/dflash/factory.py",
    "vlm_dflash/eval/accept.py",
    "vlm_dflash/eval/run.py",
    "vlm_dflash/serving/shared_visual_proposer.py",
    "vlm_dflash/serving/shared_visual_kv.py",
    "vlm_dflash/serving/_shared_visual_kv_triton.py",
    "vlm_dflash/target/branch_scoring.py",
    "vlm_dflash/target/visual_probe.py",
)


def heldout_panel(dataset_run: Path, limit: int | None):
    data_dir = dataset_run / "data"
    train_path, val_path = data_dir / "data.jsonl", data_dir / "val.jsonl"
    train, train_media = load_sharegpt(train_path)
    validation, val_media = load_sharegpt(val_path)
    digest = cache(sha256_file)
    train_images = {
        digest(path.resolve())
        for row in train if row_image_names(row)
        for path in row_image_paths(row, train_media)
    }
    panel, selected, validation_images = [], set(), set()
    for row in validation:
        if not row_image_names(row):
            continue
        paths = [path.resolve() for path in row_image_paths(row, val_media)]
        images = [{"path": str(path), "sha256": digest(path)} for path in paths]
        hashes = {image["sha256"] for image in images}
        if hashes & train_images:
            raise ValueError(f"Validation row {row.get('id')!r} shares image bytes with the prepared training split.")
        validation_images.update(hashes)
        if (limit is None or len(panel) < limit) and not hashes & selected:
            panel.append((row, images))
            selected.update(hashes)
    if limit is not None and len(panel) < limit:
        raise ValueError(f"Requested {limit} distinct validation prompts, found {len(panel)} with disjoint media.")
    if limit is None and not panel:
        raise ValueError("No distinct validation prompts with disjoint media.")
    provenance = {
        "prepared_run": str(dataset_run.resolve()),
        "train_sha256": digest(train_path.resolve()),
        "validation_sha256": digest(val_path.resolve()),
        "meta_sha256": digest((data_dir / "meta.json").resolve()),
        "train_image_count": len(train_images),
        "validation_image_count": len(validation_images),
        "selected_image_count": len(selected),
        "train_validation_image_overlap": 0,
        "selection": "validation file order, greedily selecting rows with distinct image bytes",
    }
    return panel, val_media, provenance


VERIFICATION_MODES = ("sequential", "parallel", "strict_parallel")


@torch.inference_mode()
def measure_rollout(model, draft, adapter, prompt, *, max_new_tokens, stop_ids, visual_tokens,
                    borrowed_layers=None, borrowed_positions=None, visual_round_config=None, projected_positions=None,
                    borrowed_reference=False, borrowed_logit_biases=None, verification="sequential",
                    strict_parallel_margin=None):
    inputs = prompt["inputs"]
    input_ids = inputs["input_ids"]
    device = input_ids.device
    target_kwargs = adapter.forward_kwargs_from_inputs(inputs)
    extra = {}
    if borrowed_layers is not None:
        extra["borrowed_visual_layers"] = borrowed_layers
        if borrowed_positions is not None:
            extra["borrowed_visual_positions"] = borrowed_positions
    if visual_round_config is not None:
        extra["visual_round_config"] = visual_round_config
    if projected_positions is not None:
        extra["projected_visual_positions"] = projected_positions
    if borrowed_reference:
        extra["borrowed_visual_reference"] = True
    if borrowed_logit_biases is not None:
        extra["borrowed_visual_logit_biases"] = borrowed_logit_biases
    if verification not in VERIFICATION_MODES:
        raise ValueError(f"verification must be one of {VERIFICATION_MODES}, got {verification!r}.")
    sequential = verification == "sequential"
    margin = strict_parallel_margin if verification == "strict_parallel" else None
    if verification == "strict_parallel" and (margin is None or not margin > 0):
        raise ValueError("strict_parallel requires a positive strict_parallel_margin.")
    cache_rows = []

    def observe_cache(_module, _args, kwargs, _out):
        # Get length metadata without retaining any tensor or synchronizing.
        cache_rows.append([layer.get_seq_length() for layer in kwargs["past_key_values"].layers])

    hook = draft.register_forward_hook(observe_cache, with_kwargs=True)
    try:
        runtime.synchronize(device)
        baseline = runtime.memory_allocated(device)
        peak_available = runtime.reset_peak_memory_stats(device)
        start = time.perf_counter()
        output_ids, stats = draft.spec_generate(
            target=model, input_ids=input_ids, target_kwargs=target_kwargs,
            max_new_tokens=max_new_tokens, stop_token_ids=stop_ids, temperature=0.0,
            return_stats=True, sequential_target_verification=sequential,
            strict_parallel_margin=margin, **extra,
        )
        runtime.synchronize(device)
        wall = time.perf_counter() - start
        peak = runtime.max_memory_allocated(device) if peak_available else None
    finally:
        hook.remove()

    prompt_len = prompt["prompt_len"]
    tokens = output_ids[0, prompt_len:].tolist()
    # A PAVB checkpoint borrows its target K/V even when the caller passes no layers.
    pavb = (getattr(draft.config, "dflash_config", None) or {}).get("pavb")
    text_only_cache = borrowed_layers is not None or pavb is not None
    local_prompt_rows = prompt_len - (visual_tokens if text_only_cache else 0)
    if projected_positions is not None:
        local_prompt_rows = prompt_len - visual_tokens + int((projected_positions >= 0).sum())
    events = stats["acceptance_events"]
    verified = len(cache_rows) == len(events) == int(stats["verify_steps"]) and bool(cache_rows) and all(
        lengths == [local_prompt_rows + int(event["generated_position"]) - 1 + draft.block_size] * len(draft.layers)
        for lengths, event in zip(cache_rows, events, strict=True)
    )
    return {
        "tokens": tokens,
        "token_exact": tokens == prompt["tokens"],
        "verification": verification,
        "strict_parallel_margin": margin,
        "strict_parallel_rounds": float(stats.get("strict_parallel_rounds", 0.0) or 0.0),
        "strict_fallback_rounds": float(stats.get("strict_fallback_rounds", 0.0) or 0.0),
        "strict_min_decision_margin": stats.get("strict_min_decision_margin"),
        "new_tokens": len(tokens),
        "verify_steps": int(stats["verify_steps"]),
        "target_forward_calls": int(stats["target_forward_calls"]),
        "accepted_tokens": int(stats["accepted_tokens"]),
        "draft_tokens": int(stats["draft_tokens"]),
        "acceptance_events": events,
        "wall_seconds": wall,
        "target_prefill_seconds": float(stats["target_prefill_seconds"]),
        "target_verify_seconds": float(stats["target_verify_seconds"]),
        "draft_seconds": float(stats["draft_seconds"]),
        "baseline_allocated_bytes": baseline,
        "peak_allocated_bytes": peak,
        "peak_increment_allocated_bytes": peak - baseline if peak is not None and baseline is not None else None,
        "first_draft_cache_rows": cache_rows[0] if cache_rows else None,
        "cache_geometry_verified": verified,
        "draft_attention_backends": [layer.self_attn.last_attention_backend_info["effective_backend"]
                                     for layer in draft.layers] if cache_rows else [],
    }


@torch.inference_mode()
def run(args) -> int:
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, media_dir, data_provenance = heldout_panel(args.dataset_run, args.limit)
    cfg = apply_overrides(load_config(args.config), args.set)
    if args.device is None:
        args.device = str((cfg.get("target") or {}).get("device") or "cuda:0")
    require_single_device_target(cfg, "shared visual generation")
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    identity = identity_from_contract(contract)
    algorithm = get_algorithm("dflash")
    algorithm.configure_verify_backend(False)
    draft, checkpoint = algorithm.load_decoder(args.checkpoint)
    draft_backend = getattr(args, "draft_attention_backend", None)
    if draft_backend is not None:
        draft.config._attn_implementation = model_attention_implementation(draft_backend)
    check_checkpoint_algorithm(args.checkpoint.name, checkpoint, algorithm)
    assert_identity(identity, checkpoint["identity"], "shared visual generation checkpoint")
    model, processor = load_target(cfg, contract, device=args.device)
    check_checkpoint_head(args.checkpoint.name, checkpoint, _target_head_is_tied(model))
    dtype = model.get_input_embeddings().weight.dtype
    device = next(model.parameters()).device
    draft.to(device=device, dtype=dtype).eval()
    checkpoint_provenance = {
        "path": str(args.checkpoint.resolve()), "sha256": sha256_file(args.checkpoint), "step": checkpoint.get("step"),
        "feature_mode": check_checkpoint_feature_mode(args.checkpoint.name, checkpoint),
        "attention_backend": checkpoint.get("attention_backend"),
    }
    del checkpoint
    adapter = adapter_for_model(model)
    stop_ids = _stops(model)
    num_layers = len(model.model.language_model.layers)
    sources = args.target_layer_ids
    if sources is None:
        sources = (draft.target_layer_ids if len(draft.target_layer_ids) == len(draft.layers) else
                   build_target_layer_ids(num_layers, len(draft.layers)))
    mapping = tuple(sources)
    if len(mapping) != len(draft.layers) or any(not 0 <= layer < num_layers for layer in mapping):
        raise ValueError("Supply one in-range native target KV layer per draft layer.")
    arms = tuple(getattr(args, "arms", ARMS))
    verification = getattr(args, "verification", "sequential")
    strict_margin = getattr(args, "strict_margin", None) if verification == "strict_parallel" else None
    if verification not in VERIFICATION_MODES:
        raise ValueError(f"verification must be one of {VERIFICATION_MODES}, got {verification!r}.")
    if verification == "strict_parallel" and (strict_margin is None or not strict_margin > 0):
        raise ValueError("strict_parallel requires a positive --strict-margin.")
    visual_selection = getattr(args, "visual_selection", "prefix")
    route_layers = tuple(getattr(args, "visual_route_layers", (24, 28, 33)))
    candidate_mapping = tuple(getattr(args, "compare_target_layer_ids", None) or ())
    biases = getattr(args, "visual_logit_biases", None)
    if BORROWED_CANDIDATE in arms and (len(candidate_mapping) != len(draft.layers)
                                       or any(not 0 <= layer < num_layers for layer in candidate_mapping)):
        raise ValueError("Supply one in-range candidate target KV layer per draft layer.")
    report = {
        "scope": f"Single-request greedy HF rollout with live target prefill, draft and {verification} target "
                 "verification.",
        "timing_scope": "Synchronized wall time of each spec_generate call with stats and per-round draft cache "
                        "length observations. Includes target vision/prefill and all generated tokens.",
        "target_only_scope": "Synchronized HF model.generate on the same prepared inputs.",
        "memory_scope": "PyTorch allocated bytes on the selected device, with target, draft and the single prepared "
                        "prompt resident at baseline. Peaks reset per speculative request.",
        "preprocessing_scope": "Image loading, preprocessing, input transfer and post-run reporting are outside timing.",
        "verification": verification,
        "strict_parallel_margin": strict_margin,
        "checkpoint": checkpoint_provenance,
        "dataset": data_provenance,
        "identity": identity,
        "config_path": str(args.config.resolve()),
        "config_file_sha256": sha256_file(args.config),
        "effective_config_sha256": sha256_json(cfg),
        "config_overrides": args.set,
        "source_sha256": {path: sha256_file(ROOT / path) for path in SOURCES},
        "device": str(device),
        "device_backend": runtime.device_type(device),
        "device_name": runtime.device_name(device),
        "dtype": str(dtype),
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "torch_npu": runtime.package_version("torch_npu"),
        "transformers": version("transformers"),
        "target_attention_backend": model.config._attn_implementation,
        "draft_attention_backend": draft.config._attn_implementation,
        "block_size": draft.block_size,
        "max_new_tokens": args.new_tokens,
        "stop_token_ids": stop_ids,
        "native_kv_target_layer_ids": list(mapping),
        "projected_feature_target_layer_ids": list(draft.target_layer_ids),
        "borrowed_visual_limit": args.visual_limit,
        "visual_selection": visual_selection,
        "visual_route_layers": list(route_layers) if visual_selection == "topk_attn" else None,
        "warmup_pairs_per_prompt": args.warmup,
        "measured_pairs_per_prompt": args.repeats,
        "samples": [],
        "complete": False,
    }
    if arms != ARMS:
        report["arms"] = list(arms)
    if BORROWED_CANDIDATE in arms:
        report["candidate_native_kv_target_layer_ids"] = list(candidate_mapping)
    if BORROWED_BIAS in arms:
        report["visual_logit_biases"] = biases
    write_json(args.output, report)
    for index, (row, images) in enumerate(panel):
        prompt, = prepare_prompts(
            model, processor, [row], media_dir, max_new_tokens=args.new_tokens, device=device, label="shared visual"
        )
        visual_positions = prompt["inputs"]["input_ids"][0].eq(model.config.image_token_id).nonzero().flatten()
        if not visual_positions.numel():
            raise ValueError(f"Validation row {prompt['id']!r} produced no image tokens.")
        positions = None if args.visual_limit is None else visual_positions[:args.visual_limit]
        route_seconds = 0.0
        if visual_selection == "topk_attn":
            inputs = prompt["inputs"]
            route_inputs = {"input_ids": inputs["input_ids"], **adapter.forward_kwargs_from_inputs(inputs)}
            if "attention_mask" in inputs:
                route_inputs["attention_mask"] = inputs["attention_mask"]
            runtime.synchronize(device)
            started = time.perf_counter()
            state = prefill_prompt_route(model, route_inputs, inputs["input_ids"].size(1) - 1, route_layers,
                                         hidden_layer_ids=())
            positions = state.visual_ranking[:args.visual_limit].sort().values
            runtime.synchronize(device)
            route_seconds = time.perf_counter() - started
            del state
        sample = {
            "id": prompt["id"],
            "images": images,
            "prompt_tokens": prompt["prompt_len"],
            "prompt_visual_tokens": visual_positions.numel(),
            "borrowed_visual_tokens": visual_positions.numel() if positions is None else positions.numel(),
            "target_tokens": prompt["tokens"],
            "prompt_token_ids_sha256": sha256_json(prompt["inputs"]["input_ids"][0].tolist()),
            "selected_visual_positions_sha256": sha256_json(positions.tolist()) if positions is not None else None,
            "route_preparation_seconds": route_seconds,
            "target_wall_seconds": prompt["wall_seconds"],
            "pairs": [],
        }
        for repeat in range(-args.warmup, args.repeats):
            offset = (index + repeat) % len(arms)
            order = arms[offset:] + arms[:offset]
            pair = {"order": list(order)}
            for arm in order:
                borrowed = arm in ("borrowed_kv", BORROWED_REFERENCE, BORROWED_CANDIDATE, BORROWED_BIAS)
                arm_mapping = candidate_mapping if arm == BORROWED_CANDIDATE else mapping
                pair[arm] = measure_rollout(
                    model, draft, adapter, prompt, max_new_tokens=args.new_tokens, stop_ids=stop_ids,
                    visual_tokens=visual_positions.numel(), borrowed_layers=arm_mapping if borrowed else None,
                    borrowed_positions=positions if borrowed else None,
                    projected_positions=positions if arm == PROJECTED_BUDGET else None,
                    borrowed_reference=arm == BORROWED_REFERENCE,
                    borrowed_logit_biases=biases if arm == BORROWED_BIAS else None,
                    verification=verification, strict_parallel_margin=strict_margin,
                )
            if repeat >= 0:
                sample["pairs"].append(pair)
        report["samples"].append(sample)
        write_json(args.output, report)
        del prompt, visual_positions, positions

    summary = {}
    for arm in arms:
        runs = [pair[arm] for sample in report["samples"] for pair in sample["pairs"]]
        peaks = [m["peak_increment_allocated_bytes"] for m in runs if m["peak_increment_allocated_bytes"] is not None]
        entry = {
            **summarize_samples(runs, draft.block_size),
            "token_exact": all(m["token_exact"] for m in runs),
            "exact_prompts": sum(m["token_exact"] for m in runs),
            "cache_geometry_verified": all(m["cache_geometry_verified"] for m in runs),
            "median_wall_seconds": median(m["wall_seconds"] for m in runs),
            "median_peak_increment_allocated_bytes": median(peaks) if peaks else None,
            "max_peak_increment_allocated_bytes": max(peaks) if peaks else None,
        }
        if verification == "strict_parallel":
            rounds = sum(m["strict_parallel_rounds"] for m in runs)
            fallbacks = sum(m["strict_fallback_rounds"] for m in runs)
            margins = [m["strict_min_decision_margin"] for m in runs
                       if m["strict_min_decision_margin"] is not None]
            entry["strict_parallel"] = {
                "rounds": rounds, "fallbacks": fallbacks,
                "fallback_rate": (fallbacks / rounds) if rounds else None,
                "min_decision_margin": min(margins) if margins else None,
            }
        summary[arm] = entry
    report["summary"] = summary
    report["complete"] = True
    report["passed"] = all(arm["token_exact"] and arm["cache_geometry_verified"] for arm in summary.values())
    write_json(args.output, report)
    return 0 if report["passed"] else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Matching target and DFlash YAML config.")
    parser.add_argument("--dataset-run", required=True, type=Path, help="Prepared run with data/data.jsonl and data/val.jsonl.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Local published DFlash training checkpoint.")
    parser.add_argument("--output", "--out", required=True, type=Path, help="New JSON report path.")
    parser.add_argument("--device", default=None,
                        help="Device hosting both target and draft. Defaults to target.device from --config.")
    parser.add_argument("--limit", type=int, default=16, help="Number of image-disjoint validation prompts.")
    parser.add_argument("--new-tokens", "--max-new-tokens", type=int, default=32, help="Greedy generation cap per request.")
    parser.add_argument("--target-layer-ids", type=int, nargs="+", help="Ordered native KV source layer per draft layer.")
    parser.add_argument("--compare-target-layer-ids", type=int, nargs="+", help="Alternative mapping for borrowed_candidate.")
    parser.add_argument("--visual-logit-biases", type=float, nargs="+", help="Per-layer offsets for borrowed_bias.")
    parser.add_argument("--draft-attention-backend", choices=("flex_attention", "sdpa"),
                        help="Override the projected arm's checkpoint attention backend.")
    parser.add_argument("--visual-limit", type=int, help="Borrow the first N prompt image positions. Default uses all.")
    parser.add_argument("--visual-selection", choices=("full", "topk_attn", "prefix"), default="prefix")
    parser.add_argument("--visual-route-layers", type=int, nargs="+", default=(24, 28, 33))
    parser.add_argument("--arms", choices=(*ARMS, PROJECTED_BUDGET, BORROWED_REFERENCE, BORROWED_CANDIDATE, BORROWED_BIAS),
                        nargs="+", default=ARMS,
                        help="Include projected_budget to project the same positions selected by --visual-limit.")
    parser.add_argument("--warmup", type=int, default=1, help="Number of discarded warmup pairs per prompt.")
    parser.add_argument("--repeats", type=int, default=1, help="Measured pairs per prompt.")
    parser.add_argument("--verification", choices=VERIFICATION_MODES, default="sequential",
                        help="Target verification mode; parallel/strict measure the fast path without mixing tables.")
    parser.add_argument("--strict-margin", type=float, default=2.0,
                        help="Greedy logit-margin floor that triggers a sequential fallback in strict_parallel.")
    parser.add_argument("--set", action="append", default=[], help="Override a resolved config value with key=value.")
    args = parser.parse_args()
    if min(args.limit, args.repeats, args.new_tokens) < 1 or args.warmup < 0:
        parser.error("limit, repeats and new-tokens must be positive and warmup must be nonnegative")
    if args.verification != "strict_parallel" and "--strict-margin" in sys.argv:
        parser.error("--strict-margin requires --verification strict_parallel")
    if args.verification == "strict_parallel" and not args.strict_margin > 0:
        parser.error("--strict-margin must be positive")
    if args.visual_limit is not None and args.visual_limit < 0:
        parser.error("visual-limit must be nonnegative")
    if (args.visual_selection == "full" and args.visual_limit is not None
            or args.visual_selection == "topk_attn" and not args.visual_limit):
        parser.error("Full selection uses no limit, while Top-K selection requires a positive limit.")
    if len(set(args.arms)) != len(args.arms) or (PROJECTED_BUDGET in args.arms and args.visual_limit is None):
        parser.error("arms must be unique and projected_budget requires --visual-limit")
    if BORROWED_CANDIDATE in args.arms and args.compare_target_layer_ids is None:
        parser.error("borrowed_candidate requires --compare-target-layer-ids")
    if BORROWED_CANDIDATE not in args.arms and args.compare_target_layer_ids is not None:
        parser.error("--compare-target-layer-ids requires the borrowed_candidate arm")
    if (BORROWED_BIAS in args.arms) != (args.visual_logit_biases is not None):
        parser.error("Specify borrowed_bias and --visual-logit-biases together")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
