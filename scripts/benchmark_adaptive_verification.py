#!/usr/bin/env python3
"""Calibrate drafted widths on real verifier calls and test held-out greedy output."""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import median

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_branch_teacher import _synchronized
from vlm_dflash import runtime
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import load_config
from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
from vlm_dflash.data.sharegpt import load_sharegpt, row_is_multi_turn
from vlm_dflash.dflash.factory import load_checkpoint
from vlm_dflash.dflash.on_policy import draft_anchor_states
from vlm_dflash.dflash.train_opd import build_target_inputs, eligible_anchors
from vlm_dflash.eval.run import _stops, prepare_prompts
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.serving.verify_budget import allocate_verifier_budget, estimate_prefix_survival
from vlm_dflash.target.branch_scoring import _PrefixCache, prefill_branch_teacher
from vlm_dflash.target.load import load_target
from vlm_dflash.target.sample_capture import prepare_sample_record
from vlm_dflash.utils import sha256_file, write_json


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

            def verify(cap=cap, state=state, pos=pos, tokens=tokens):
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


@torch.inference_mode()
def run(args):
    if min(args.profile_images, args.calibration, args.limit, args.new_tokens) < 1:
        raise ValueError("Use positive calibration, profile and hold-out sizes.")
    if args.output.exists():
        raise FileExistsError(args.output)
    device = torch.device(args.device)
    runtime.seed_all(42, device)
    cfg = load_config(args.config)
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    draft, ckpt = load_checkpoint(args.checkpoint)
    assert_identity(identity_from_contract(contract), ckpt["identity"], "adaptive verification checkpoint")
    del ckpt
    model, processor = load_target(cfg, contract, device=args.device)
    draft.to(device=device, dtype=model.lm_head.weight.dtype).eval()
    draft.config._attn_implementation = "sdpa"
    root = args.dataset_run
    reg, media = load_sharegpt(root / "regen/target_data.jsonl", meta_path=root / "data/meta.json")
    cal, _ = load_sharegpt(root / "data/data.jsonl")
    holdout, _ = load_sharegpt(root / "data/val.jsonl")
    cal = cal[: args.calibration]
    holdout = holdout[: args.limit]
    if {row["id"] for row in cal} & {row["id"] for row in holdout}:
        raise ValueError("Calibration and hold-out rows must be disjoint.")
    # Match the main HF parity harness's target attention backend. Its
    # speed-oriented default can otherwise flip BF16 near-ties.
    get_algorithm("dflash").configure_verify_backend(False)
    stop_ids = _stops(model)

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
    raise SystemExit(run(parser.parse_args()))
