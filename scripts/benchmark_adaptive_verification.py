#!/usr/bin/env python3
"""Calibrate drafted widths on real verifier calls and test held-out greedy output."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from dataclasses import asdict
from functools import cache
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_branch_teacher import _synchronized
from scripts.benchmark_shared_visual_generate import heldout_panel
from vlm_dflash import runtime
from vlm_dflash.adapters import adapter_for_model
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import apply_overrides, load_config
from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
from vlm_dflash.data.sharegpt import (
    load_sharegpt,
    row_image_names,
    row_image_paths,
    row_is_multi_turn,
)
from vlm_dflash.dflash.draft_model import build_target_layer_ids
from vlm_dflash.dflash.factory import load_checkpoint
from vlm_dflash.dflash.on_policy import draft_anchor_states
from vlm_dflash.dflash.train_opd import build_target_inputs, eligible_anchors
from vlm_dflash.eval.run import _stops, prepare_prompts
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.serving.calibrated_verification import (
    VerificationObservation,
    VerificationRequest,
    VerifierCostProfile,
    fit_verification_calibration,
    select_verification_widths,
)
from vlm_dflash.serving.verify_budget import (
    allocate_verifier_budget,
    estimate_prefix_survival,
)
from vlm_dflash.serving.visual_round import VisualRoundConfig
from vlm_dflash.target.branch_scoring import _PrefixCache, prefill_branch_teacher
from vlm_dflash.target.load import load_target, require_single_device_target
from vlm_dflash.target.sample_capture import prepare_sample_record
from vlm_dflash.utils import sha256_file, sha256_json, write_json

LIVE_ARMS = ("projected_full", "borrowed_static", "borrowed_live", "borrowed_live_adaptive")


def _profile_target(model, draft, rows, media, processor, seq_length, device, count):
    times = []
    width = draft.block_size - 1
    for row in rows:
        if row_is_multi_turn(row):
            continue
        prepared = prepare_sample_record(processor, row, media, seq_length=seq_length)
        candidates = eligible_anchors(prepared["meta"]["loss_mask"], width)
        if not candidates.numel():
            continue
        anchor = int(candidates[candidates.numel() // 2])
        inputs = build_target_inputs(model, prepared, device)
        state = prefill_branch_teacher(model, inputs)
        draft_state = draft_anchor_states(
            draft,
            model,
            state,
            inputs["input_ids"],
            torch.tensor([anchor], device=device),
            horizon=width,
            backend="sdpa",
        )
        proposed = model.lm_head(draft_state).argmax(-1)
        tokens = torch.cat((inputs["input_ids"][:, anchor : anchor + 1], proposed), dim=-1)
        pos = state.position_ids[:, :, anchor : anchor + 1] + torch.arange(width + 1, device=device)
        durations = {}
        for cap in range(width + 1):

            def verify(cap=cap, state=state, pos=pos, tokens=tokens, anchor=anchor):
                suffix = model.model.language_model(
                    input_ids=tokens[:, : cap + 1],
                    position_ids=pos[:, :, : cap + 1],
                    past_key_values=_PrefixCache(state.past_key_values, anchor),
                    use_cache=False,
                    return_dict=True,
                )
                return model.lm_head(suffix.last_hidden_state)

            verify()
            durations[cap] = [_synchronized(verify, device)[1] for _ in range(3)]
        times.append({"id": row["id"], "prefix_tokens": anchor, "seconds": durations})
        if len(times) >= count:
            break
    if not times:
        raise ValueError("No calibration sequence admits a full draft block.")
    return times, {k: median(t for row in times for t in row["seconds"][k]) for k in range(width + 1)}


def _fit(calibration):
    events = [
        (row["visual_tokens"], event) for row in calibration for event in row["events"] if event["draft_tokens"]
    ]
    if not events:
        raise ValueError("The calibration panel has no offered draft slots.")
    visual_cut = median([row["visual_tokens"] for row in calibration])
    margin_cut = median(event["draft_margins"][0] for _, event in events)

    def observation(event):
        return event["draft_tokens"], event["accepted_tokens"]

    pooled = estimate_prefix_survival([observation(ev) for _, ev in events])
    tables = {}
    for vision in (False, True):
        for margin in (False, True):
            subset = [
                observation(ev)
                for n, ev in events
                if (n >= visual_cut) == vision and (ev["draft_margins"][0] >= margin_cut) == margin
            ]
            # A small stratum backs off to a training-only pooled estimate.
            tables[(vision, margin)] = estimate_prefix_survival(subset) if len(subset) >= 8 else pooled
    return visual_cut, margin_cut, tables


def _live_generate(model, draft, adapter, prompt, max_new_tokens, stop_ids, verification, **options):
    return draft.spec_generate(
        model, prompt["inputs"]["input_ids"], max_new_tokens, stop_ids, 0.0,
        target_kwargs=adapter.forward_kwargs_from_inputs(prompt["inputs"]), **verification, **options,
    )


def _profile_live_verifier(model, draft, adapter, prompt, *, device, max_width, repeats, verification, live_options):
    """Time native target calls between the first and second draft forwards."""
    rounds = 0
    calls = []
    pending = None

    def next_round(_module, _args):
        nonlocal rounds
        rounds += 1

    def begin(_module, args, kwargs):
        nonlocal pending
        if rounds == 1:
            prefix = int(kwargs["past_key_values"].get_seq_length())
            pending = (prefix, args[0].size(1), runtime.TimingRun.start(device))

    def finish(_module, _args, _output):
        nonlocal pending
        if pending is not None:
            prefix, query_width, timer = pending
            timer.stop()
            calls.append((prefix, query_width, timer))
            pending = None

    handles = (
        draft.register_forward_pre_hook(next_round), model.register_forward_pre_hook(begin, with_kwargs=True),
        model.register_forward_hook(finish),
    )
    samples = {width: [] for width in range(max_width + 1)}
    try:
        for repeat in range(repeats):
            order = samples if repeat % 2 == 0 else reversed(samples)
            for width in order:
                rounds = 0
                calls.clear()
                _live_generate(
                    model, draft, adapter, prompt, width + 1, None, verification, **live_options,
                    verification_policy=lambda margins, offered: offered,
                )
                if not calls or calls[0][0] != prompt["prompt_len"]:
                    raise RuntimeError("The verifier profile did not observe the first target verification round.")
                samples[width].append([
                    {"prefix_tokens": prefix, "query_tokens": query_width, "seconds": timer.elapsed_seconds()}
                    for prefix, query_width, timer in calls
                ])
    finally:
        for handle in handles:
            handle.remove()
    return samples


def _prompt_bucket(length, size):
    start = length // size * size
    return f"{start}-{start + size - 1}"


def _live_calibration_rows(args):
    heldout, heldout_media, provenance = heldout_panel(args.dataset_run, args.limit)
    train, train_media = load_sharegpt(args.dataset_run / "data" / "data.jsonl")
    holdout_ids = {row["id"] for row, _ in heldout}
    digest = cache(sha256_file)
    panel, selected_images, selected_ids = [], set(), set()
    count = max(args.calibration, args.profile_images)
    for row in train:
        if not row_image_names(row) or row["id"] in selected_ids:
            continue
        if row["id"] in holdout_ids:
            raise ValueError(f"Calibration and hold-out share request ID {row['id']!r}.")
        images = {digest(path.resolve()) for path in row_image_paths(row, train_media)}
        if images & selected_images:
            continue
        panel.append(row)
        selected_images.update(images)
        selected_ids.add(row["id"])
        if len(panel) == count:
            break
    if len(panel) != count:
        raise ValueError(f"Requested {count} image-disjoint calibration rows, found {len(panel)}.")
    return panel, train_media, heldout, heldout_media, provenance


def _live_rollout(model, draft, adapter, prompt, args, device, stop_ids, verification, **options):
    runtime.synchronize(device)
    baseline = runtime.memory_allocated(device)
    record_peak = runtime.reset_peak_memory_stats(device)
    (result, stats), seconds = _synchronized(
        lambda: _live_generate(
            model, draft, adapter, prompt, args.new_tokens, stop_ids, verification, return_stats=True, **options,
        ), device,
    )
    peak = runtime.max_memory_allocated(device) if record_peak else None
    tokens = result[0, prompt["prompt_len"]:].tolist()
    return {
        **stats, "seconds": seconds, "tokens": tokens, "exact": tokens == prompt["tokens"],
        "peak_increment_allocated_bytes": peak - baseline if peak is not None and baseline is not None else None,
    }


def _round_overhead_by_bucket(calibration, bucket_size):
    """Amortize measured non-target wall time across completed calibration rounds."""
    observations = defaultdict(list)
    for row in calibration:
        rounds = row["verify_steps"]
        if rounds > 0:
            residual = row["seconds"] - row["target_prefill_seconds"] - row["target_verify_seconds"]
            observations[_prompt_bucket(row["prompt_tokens"], bucket_size)].append(max(0.0, residual) / rounds)
    return {bucket: median(values) for bucket, values in observations.items()}


def _run_live_visual(args, model, draft, processor, device, checkpoint_sha, stop_ids):
    if args.profile_repeats < 1 or args.repeats < 1 or args.warmup < 0 or args.context_bucket_size < 1:
        raise ValueError("Live profiling requires positive repeat and bucket sizes and nonnegative warmup.")
    if model.config.model_type != "qwen3_vl" or draft.block_size < 2:
        raise ValueError("Live visual verification requires Qwen3-VL and a DFlash block with at least two positions.")
    if args.new_tokens < 2:
        raise ValueError("Live width calibration requires room for at least one drafted slot.")
    model.eval()
    verification = {"sequential_target_verification": args.verification_mode == "sequential"}
    if args.verification_mode == "strict":
        verification["strict_parallel_margin"] = args.strict_parallel_margin
    layers = len(model.model.language_model.layers)
    mapping = args.target_layer_ids or (
        draft.target_layer_ids if len(draft.target_layer_ids) == len(draft.layers)
        else build_target_layer_ids(layers, len(draft.layers))
    )
    if len(mapping) != len(draft.layers) or any(not 0 <= layer < layers for layer in mapping):
        raise ValueError("The target KV mapping needs one in-range layer per draft layer.")
    visual = VisualRoundConfig(tuple(args.visual_layer_ids or draft.target_layer_ids), args.visual_top_k,
                               args.visual_sinks, args.visual_key_chunk)
    borrowed = {"borrowed_visual_layers": tuple(mapping)}
    live = {**borrowed, "visual_round_config": visual}
    adapter = adapter_for_model(model)
    cal_rows, cal_media, heldout, heldout_media, provenance = _live_calibration_rows(args)
    cal_prompts = prepare_prompts(model, processor, cal_rows, cal_media, max_new_tokens=args.new_tokens,
                                 device=device, label="live visual calibration")
    calibration = [
        {"id": prompt["id"], "prompt_tokens": prompt["prompt_len"],
         **_live_rollout(model, draft, adapter, prompt, args, device, stop_ids, verification,
                         **live, capture_verification_margins=True)}
        for prompt in cal_prompts[:args.calibration]
    ]
    identity = sha256_json({"data": provenance, "checkpoint": checkpoint_sha, "layers": list(mapping),
                            "visual": asdict(visual), "verification": verification, "calibration": calibration})
    calibration_fit = fit_verification_calibration(
        (VerificationObservation(ev["prior_visual_mass"], ev["draft_margins"][0] if ev["draft_margins"] else None,
                                 ev["draft_tokens"], ev["accepted_tokens"])
         for row in calibration for ev in row["acceptance_events"]),
        calibration_id=identity, min_at_risk=args.min_at_risk,
    )
    hardware = runtime.device_name(device) or str(device)
    max_width = min(draft.block_size - 1, args.new_tokens - 1)
    raw_profiles, samples = [], defaultdict(lambda: defaultdict(list))
    for prompt in cal_prompts[:args.profile_images]:
        bucket = _prompt_bucket(prompt["prompt_len"], args.context_bucket_size)
        raw = _profile_live_verifier(model, draft, adapter, prompt, device=device, max_width=max_width,
                                     repeats=args.profile_repeats, verification=verification, live_options=live)
        for width, repeats in raw.items():
            samples[bucket][width].extend(sum(call["seconds"] for call in calls) for calls in repeats)
        raw_profiles.append({"id": prompt["id"], "context_bucket": bucket, "target_calls": raw})
    compare_overhead = getattr(args, "compare_round_overhead", False)
    include_overhead = getattr(args, "profile_include_round_overhead", False)
    use_overhead = include_overhead or compare_overhead
    measured_overheads = _round_overhead_by_bucket(calibration, args.context_bucket_size) if use_overhead else {}
    if use_overhead and set(samples) - set(measured_overheads):
        raise ValueError("Round overhead requires a fixed-width calibration rollout in each profiled bucket.")

    def profiles_for(overheads):
        return {
            bucket: VerifierCostProfile(
                hardware, 1, bucket,
                sha256_json({"calibration": identity, "costs": costs, "round_overhead_s": overheads.get(bucket)}),
                {width: median(values) + overheads.get(bucket, 0.) for width, values in costs.items()},
            )
            for bucket, costs in samples.items()
        }

    profiles = profiles_for(measured_overheads if include_overhead and not compare_overhead else {})
    round_profiles = profiles_for(measured_overheads) if compare_overhead else {}
    arms = LIVE_ARMS + (("borrowed_live_adaptive_round",) if compare_overhead else ())
    del cal_prompts
    source_files = (
        "scripts/benchmark_adaptive_verification.py", "vlm_dflash/dflash/draft_model.py",
        "vlm_dflash/serving/visual_round.py", "vlm_dflash/serving/calibrated_verification.py",
        "vlm_dflash/serving/shared_visual_proposer.py", "vlm_dflash/serving/shared_visual_kv.py",
        "vlm_dflash/serving/_shared_visual_kv_triton.py", "vlm_dflash/adapters/base.py",
    )
    report = {
        "scope": "Single-request HF Qwen3-VL DFlash, with image-disjoint calibration and held-out requests.",
        "profile_scope": "Sum of actual target forwards in the first verification round at each fixed offered width. "
                         "Buckets use initial prompt length. Each mode retains its actual calls and fallback."
                         + (" The round-cost profile adds measured amortized non-target wall time from calibration."
                            if use_overhead else ""),
        "timing_scope": "Synchronized spec_generate wall time, including prefill, readout and scheduling.",
        "device": str(device), "hardware": hardware, "dtype": str(model.dtype), "torch": str(torch.__version__),
        "transformers": version("transformers"), "target_attention_backend": model.config._attn_implementation,
        "draft_attention_backend": draft.config._attn_implementation, "verification": args.verification_mode,
        "verification_options": verification, "max_new_tokens": args.new_tokens, "visual": asdict(visual),
        "borrowed_layers": list(mapping), "checkpoint_sha256": checkpoint_sha, "config": str(args.config),
        "config_overrides": args.set, "data": provenance, "calibration": calibration,
        "calibration_fit": calibration_fit.to_payload(), "raw_verifier_profiles": raw_profiles,
        "verifier_profiles": {bucket: p.to_payload() for bucket, p in profiles.items()},
        **({"round_cost_profiles": {bucket: p.to_payload() for bucket, p in round_profiles.items()}}
           if compare_overhead else {}),
        "round_overhead_seconds_by_bucket": measured_overheads,
        "source_sha256": {path: sha256_file(ROOT / path) for path in source_files},
        "warmup": args.warmup, "repeats": args.repeats, "profile_repeats": args.profile_repeats,
        "context_bucket_size": args.context_bucket_size, "selected_heldout_rows": len(heldout),
        "heldout": [], "unsupported_context_buckets": [], "complete": False, "passed": False,
    }
    write_json(args.output, report)
    for index, (row, images) in enumerate(heldout):
        prompt, = prepare_prompts(model, processor, [row], heldout_media, max_new_tokens=args.new_tokens,
                                  device=device, label="live visual held-out")
        bucket = _prompt_bucket(prompt["prompt_len"], args.context_bucket_size)
        if bucket not in profiles:
            report["unsupported_context_buckets"].append({"id": prompt["id"], "context_bucket": bucket})
            continue
        ids = prompt["inputs"]["input_ids"][0]
        image_rows = ids.eq(model.config.image_token_id)
        if "attention_mask" in prompt["inputs"]:
            image_rows &= prompt["inputs"]["attention_mask"][0].bool()
        positions = image_rows.nonzero().flatten()[:visual.top_k]
        fixed = torch.nn.functional.pad(positions, (0, visual.top_k - positions.numel()), value=-1)
        sample = {"id": prompt["id"], "images": images, "prompt_tokens": prompt["prompt_len"],
                  "context_bucket": bucket, "target_tokens": prompt["tokens"],
                  "target_wall_seconds": prompt["wall_seconds"], "pairs": []}
        for repeat in range(-args.warmup, args.repeats):
            rotation = (index + repeat) % len(arms)
            order = arms[rotation:] + arms[:rotation]
            pair, schedules = {"order": order}, {}

            def policy_for(arm, profile):
                schedule = schedules[arm] = []

                def policy(margins, offered, prior_visual_mass):
                    request = VerificationRequest(prior_visual_mass, margins[0], 0, offered)
                    decision = select_verification_widths(
                        calibration_fit, [request], capacity=offered, hardware=hardware,
                        context_bucket=profile.context_bucket, profile=profile,
                    )
                    width = decision.allocation.widths[0]
                    schedule.append({"eligible_width": offered, "selected_width": width,
                                     "prediction": asdict(decision.predictions[0])})
                    return width

                return policy

            options = {
                "projected_full": {}, "borrowed_static": {**borrowed, "borrowed_visual_positions": fixed},
                "borrowed_live": live,
                "borrowed_live_adaptive": {
                    **live, "visual_verification_policy": policy_for("borrowed_live_adaptive", profiles[bucket]),
                },
            }
            if compare_overhead:
                options["borrowed_live_adaptive_round"] = {
                    **live, "visual_verification_policy": policy_for("borrowed_live_adaptive_round", round_profiles[bucket]),
                }
            for arm in order:
                pair[arm] = _live_rollout(model, draft, adapter, prompt, args, device, stop_ids, verification,
                                           **options[arm])
            for arm, schedule in schedules.items():
                pair[arm]["schedule"] = schedule
            if repeat >= 0:
                sample["pairs"].append(pair)
        report["heldout"].append(sample)
        write_json(args.output, report)
    report["summary"] = {}
    for arm in arms:
        runs = [pair[arm] for sample in report["heldout"] for pair in sample["pairs"]]
        report["summary"][arm] = {
            "runs": len(runs), "exact_runs": sum(item["exact"] for item in runs),
            "median_wall_seconds": median(item["seconds"] for item in runs) if runs else None,
            **{name: sum(item.get(name, 0.) for item in runs) for name in (
                "target_forward_calls", "verify_steps", "draft_tokens", "accepted_tokens", "visual_readout_seconds",
            )},
        }
    report["complete"] = len(report["heldout"]) == len(heldout)
    report["passed"] = report["complete"] and all(row["exact"] for row in calibration) and all(
        item["exact_runs"] == item["runs"] for item in report["summary"].values()
    )
    write_json(args.output, report)
    return 0 if report["passed"] else 1


@torch.inference_mode()
def run(args):
    if min(args.profile_images, args.calibration, args.limit, args.new_tokens) < 1:
        raise ValueError("Use positive calibration, profile and hold-out sizes.")
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device(args.device)
    runtime.seed_all(42, device)
    cfg = apply_overrides(load_config(args.config), getattr(args, "set", []))
    live_mode = getattr(args, "live_visual_rounds", False)
    if live_mode:
        require_single_device_target(cfg, "live visual verification benchmark")
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    draft, ckpt = load_checkpoint(args.checkpoint)
    assert_identity(identity_from_contract(contract), ckpt["identity"], "adaptive verification checkpoint")
    del ckpt
    model, processor = load_target(cfg, contract, device=args.device)
    draft.to(device=device, dtype=model.lm_head.weight.dtype).eval()
    draft.config._attn_implementation = "sdpa"
    # Match the main HF parity harness's target attention backend. Its
    # speed-oriented default can otherwise flip BF16 near-ties.
    get_algorithm("dflash").configure_verify_backend(False)
    stop_ids = _stops(model)
    if live_mode:
        return _run_live_visual(args, model, draft, processor, device, sha256_file(args.checkpoint), stop_ids)
    root = args.dataset_run
    reg, media = load_sharegpt(root / "regen/target_data.jsonl", meta_path=root / "data/meta.json")
    cal, _ = load_sharegpt(root / "data/data.jsonl")
    holdout, _ = load_sharegpt(root / "data/val.jsonl")
    cal = cal[: args.calibration]
    holdout = holdout[: args.limit]
    if {row["id"] for row in cal} & {row["id"] for row in holdout}:
        raise ValueError("Calibration and hold-out rows must be disjoint.")

    def evaluate_prompt(prepared, **extra):
        kwargs = dict(prepared["inputs"])
        ids = kwargs.pop("input_ids")
        (out, counters), elapsed = _synchronized(
            lambda: draft.spec_generate(
                model,
                ids,
                max_new_tokens=args.new_tokens,
                stop_token_ids=stop_ids,
                temperature=0.0,
                target_kwargs=kwargs,
                return_stats=True,
                sequential_target_verification=True,
                **extra,
            ),
            device,
        )
        tokens = out[0, ids.size(1) :].tolist()
        return {
            "seconds": elapsed,
            "verify_steps": counters["verify_steps"],
            "target_calls": counters["target_forward_calls"],
            "accepted": counters["accepted_tokens"],
            "offered": counters["draft_tokens"],
            "events": counters["acceptance_events"],
            "tokens": tokens,
            "exact": tokens == prepared["tokens"],
        }

    prompts = prepare_prompts(
        model, processor, cal, media, max_new_tokens=args.new_tokens, device=device, label="budget calibration"
    )
    calibration = [
        {
            "id": prompt["id"],
            "visual_tokens": int(prompt["inputs"]["input_ids"].eq(model.config.image_token_id).sum()),
            **evaluate_prompt(prompt, capture_verification_margins=True),
        }
        for prompt in prompts
    ]
    profile, cost = _profile_target(
        model, draft, reg, media, processor, cfg["capture"]["seq_length"], device, args.profile_images
    )
    vision_cut, margin_cut, tables = _fit(calibration)
    prompts = prepare_prompts(
        model, processor, holdout, media, max_new_tokens=args.new_tokens, device=device, label="budget hold-out"
    )
    samples = []
    for i, prompt in enumerate(prompts):
        vision = int(prompt["inputs"]["input_ids"].eq(model.config.image_token_id).sum())

        def policy(margins, capacity, vision=vision):
            p = tables[(vision >= vision_cut, margins[0] >= margin_cut)].conditional_success
            return allocate_verifier_budget([p], capacity, cost).widths[0]

        order = ("full", "adaptive") if i % 2 == 0 else ("adaptive", "full")
        record = {"id": prompt["id"], "order": order, "visual_tokens": vision, "target_tokens": prompt["tokens"]}
        for arm in order:
            record[arm] = evaluate_prompt(prompt, **({"verification_policy": policy} if arm == "adaptive" else {}))
        samples.append(record)
    summary = {}
    for arm in ("full", "adaptive"):
        runs = [s[arm] for s in samples]
        summary[arm] = {
            metric: sum(x[metric] for x in runs)
            for metric in ("seconds", "verify_steps", "offered", "accepted", "exact", "target_calls")
        }
    write_json(
        args.output,
        {
            "scope": "Single-request HF greedy verification. Width planning uses measured one-forward target costs; "
            "hold-out output uses the same sequential parity verifier in both arms.",
            "device": runtime.device_name(device),
            "torch": str(torch.__version__),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "calibration": calibration,
            "heldout": samples,
            "visual_cutoff_prompt_tokens": vision_cut,
            "first_slot_margin_cutoff": margin_cut,
            "prefix_calibration": {str(k): asdict(v) for k, v in tables.items()},
            "raw_parallel_target_profile": profile,
            "parallel_verifier_cost_seconds": cost,
            "summary": summary,
        },
    )
    return 0 if all(summary[arm]["exact"] == len(samples) for arm in summary) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-run", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--profile-images", type=int, default=6)
    parser.add_argument("--calibration", type=int, default=12)
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--live-visual-rounds", action="store_true", help="Measure live Q/K visual routes and widths.")
    parser.add_argument("--verification-mode", choices=("parallel", "sequential", "strict"), default="parallel",
                        help="Verifier used throughout live calibration, profiling and hold-out runs.")
    parser.add_argument("--strict-parallel-margin", type=float, default=0.02)
    parser.add_argument("--visual-layer-ids", type=int, nargs="+")
    parser.add_argument("--target-layer-ids", type=int, nargs="+", help="Ordered borrowed KV layers for live mode.")
    parser.add_argument("--visual-top-k", type=int, default=32)
    parser.add_argument("--visual-sinks", type=int, default=2)
    parser.add_argument("--visual-key-chunk", type=int, default=1024)
    parser.add_argument("--profile-repeats", type=int, default=1)
    cost = parser.add_mutually_exclusive_group()
    cost.add_argument("--profile-include-round-overhead", action="store_true",
                      help="add calibration wall time outside target prefill and verification, per round")
    cost.add_argument("--compare-round-overhead", action="store_true",
                      help="pair verifier-only and round-cost policies on the same calibration and requests")
    parser.add_argument("--context-bucket-size", type=int, default=4096)
    parser.add_argument("--min-at-risk", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=0, help="Discarded warmup repetitions of all live arms per prompt.")
    parser.add_argument("--repeats", type=int, default=1, help="Measured repetitions of all live arms per prompt.")
    parser.add_argument("--set", action="append", default=[], help="Override a YAML config value with key=value.")
    raise SystemExit(run(parser.parse_args()))
