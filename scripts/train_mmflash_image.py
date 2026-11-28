#!/usr/bin/env python3
"""Continue VelaDraft DFlash with the MMFlash image loss on Qwen3-VL."""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_dflash import runtime
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import apply_overrides, load_config
from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
from vlm_dflash.data.sharegpt import load_sharegpt, row_image_names, row_is_multi_turn, row_question
from vlm_dflash.dflash.factory import load_checkpoint, model_attention_implementation
from vlm_dflash.dflash.mmflash_image import block_loss, masked_targets, paired_answer_positions, paired_kl_entropy, visual_grounding
from vlm_dflash.dflash.on_policy import draft_anchor_states
from vlm_dflash.dflash.train import _clone_tree, _make_optimizer_and_scheduler
from vlm_dflash.dflash.train_opd import (
    _atomic_link_checkpoint, _atomic_save, _shared_training_device, _source_digest, eligible_anchors,
    exclusive_run_directory, next_supervised_example, validate_opd_config,
)
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.target.load import load_target
from vlm_dflash.target.prompts import render_conversation, strip_image_placeholder
from vlm_dflash.target.sample_capture import finalize_prepared_records, prepare_sample_record
from vlm_dflash.utils import append_jsonl, sha256_file, sha256_json, write_json, write_jsonl


_PAPER = "https://arxiv.org/html/2611.18482v1#S4.SS2"
_ARMS = {"mmflash": (1.0, 0.5), "chain": (0.0, 0.5), "ce": (0.0, 1.0)}


@torch.inference_mode()
def _text_final_hidden(model, ids, query_positions, device):
    ids = ids.unsqueeze(0).to(device)
    output = model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
    return output.last_hidden_state[0].index_select(0, query_positions.to(device))


@torch.inference_mode()
def _score_response(head, image_hidden, text_hidden, chunk_rows):
    chunks = []
    for image, text in zip(image_hidden.split(chunk_rows), text_hidden.split(chunk_rows), strict=True):
        chunks.append(paired_kl_entropy(head(image.to(text.device)), head(text)))
    return tuple(torch.cat(part).cpu() for part in zip(*chunks, strict=True))


def prepare_teacher_cache(model, processor, rows, media_dir, *, seq_length, layer_ids, merge_size, device,
                          chunk_rows, horizon):
    """Capture one image and one text-only verifier forward for every scored response."""
    cache, measurements, divergences, entropies = [], [], [], []
    image_id, video_id = model.config.image_token_id, model.config.video_token_id
    dtype = model.lm_head.weight.dtype
    runtime.synchronize(device)
    prep_start = time.perf_counter()
    for row_index, row in enumerate(rows):
        start = time.perf_counter()
        if row_is_multi_turn(row) or len(row_image_names(row)) != 1:
            raise ValueError(f"Sample {row.get('id')!r} must have one image and one user question.")
        prepared = prepare_sample_record(processor, row, media_dir, seq_length=seq_length)
        meta = prepared["meta"]
        image_ids = prepared["full_ids"]
        messages = [{"role": "user", "content": [{"type": "text", "text": strip_image_placeholder(row_question(row))}]}]
        text_render = render_conversation(processor, messages, add_generation_prompt=True)
        text_prompt = processor(text=[text_render], return_tensors="pt")
        text_ids, image_queries, text_queries = paired_answer_positions(prepared, text_prompt["input_ids"][0])
        if text_prompt.get("pixel_values") is not None or ((text_ids == image_id) | (text_ids == video_id)).any():
            raise ValueError(f"Sample {row.get('id')!r} contains image or video tokens in the text-only input.")
        anchors = eligible_anchors(meta["loss_mask"], horizon)
        record = {"meta": meta}
        measurement = {
            "row_index": row_index,
            "id": row.get("id"),
            "image_prompt_length": meta["prompt_len"],
            "text_prompt_length": text_ids.numel() - meta["answer_len"],
            "answer_ids": image_ids[meta["prompt_len"]:].tolist(),
            "image_query_positions": image_queries.tolist(),
            "text_query_positions": text_queries.tolist(),
            "answer_truncated": meta["truncated"],
            "available_anchors": anchors.numel(),
            "preprocess_seconds": time.perf_counter() - start,
            "image_capture_seconds": 0.0,
            "text_forward_seconds": 0.0,
            "kl_entropy_seconds": 0.0,
        }
        kl = entropy = torch.empty(0)
        if image_queries.numel():
            start = time.perf_counter()
            (captured,) = finalize_prepared_records(
                model, [prepared], layer_ids=layer_ids, image_token_id=image_id, merge_size=merge_size, dtype=dtype,
                store_final_hidden=True, tokenizer=processor.tokenizer,
            )
            image_hidden = captured.pop("final_hidden").index_select(0, image_queries)
            if anchors.numel():
                record.update(input_ids=captured["input_ids"], hidden=captured["hidden"], position3=captured["position3"])
            del captured
            runtime.synchronize(device)
            measurement["image_capture_seconds"] = time.perf_counter() - start

            start = time.perf_counter()
            text_hidden = _text_final_hidden(model, text_ids, text_queries, device)
            runtime.synchronize(device)
            measurement["text_forward_seconds"] = time.perf_counter() - start

            start = time.perf_counter()
            kl, entropy = _score_response(model.lm_head, image_hidden, text_hidden, chunk_rows)
            del image_hidden, text_hidden
            if not torch.isfinite(kl).all() or not torch.isfinite(entropy).all():
                raise ValueError(f"Sample {row.get('id')!r} has nonfinite teacher KL or entropy.")
            runtime.synchronize(device)
            measurement["kl_entropy_seconds"] = time.perf_counter() - start
        cache.append(record)
        measurements.append(measurement)
        divergences.append(kl)
        entropies.append(entropy)

    start = time.perf_counter()
    if not any(row["available_anchors"] for row in measurements):
        raise ValueError("The regenerated training set contains no usable fixed-horizon anchors.")
    full_kl = torch.cat(divergences)
    grounding = visual_grounding(full_kl, torch.cat(entropies)).split([values.numel() for values in divergences])
    for record, measurement, kl, entropy, g in zip(cache, measurements, divergences, entropies, grounding, strict=True):
        record["grounding"] = g
        measurement.update(kl_image_to_text=kl.tolist(), image_entropy=entropy.tolist(), grounding=g.tolist())
    cdf_seconds = time.perf_counter() - start
    prep_seconds = time.perf_counter() - prep_start
    forward_calls = sum(bool(row["answer_ids"]) for row in measurements)
    timing = {
        "wall_seconds": prep_seconds,
        **{key: sum(row[key] for row in measurements) for key in (
            "preprocess_seconds", "image_capture_seconds", "text_forward_seconds", "kl_entropy_seconds",
        )},
        "cdf_seconds": cdf_seconds,
        "image_forward_calls": forward_calls,
        "text_forward_calls": forward_calls,
        "scored_response_tokens": full_kl.numel(),
        "eligible_rows": sum(bool(row["available_anchors"]) for row in measurements),
        "rows": len(cache),
    }
    return cache, measurements, timing


def _sample_loss(model, draft, record, candidates, generator, *, args, backend, drafter_config):
    device = model.lm_head.weight.device
    count = min(args.anchors, candidates.numel())
    order = torch.randperm(candidates.numel(), device=device, generator=generator)
    anchors = candidates.to(device)[order[:count]].sort().values
    ids = record["input_ids"].to(device=device, dtype=torch.long)
    position_ids = record["position3"].to(device=device, dtype=torch.long).unsqueeze(1)
    # On CPU, copy=True also changes capture's inference-only tensor into normal storage.
    features = record["hidden"].to(device, copy=True).unsqueeze(0)
    states = draft_anchor_states(
        draft, model, SimpleNamespace(position_ids=position_ids), ids[None], anchors, horizon=args.horizon,
        backend=backend, backward_mode=drafter_config.get("vela_backward", "atomic"),
        contiguous_context=bool(drafter_config.get("vela_contiguous_context", False)), context_features=features,
    )
    labels, grounding = masked_targets(
        ids, anchors, record["grounding"].to(device), prompt_length=record["meta"]["prompt_len"], horizon=args.horizon,
    )
    logits = model.lm_head(states.flatten(0, 1)).float()
    nll = F.cross_entropy(logits, labels.flatten(), reduction="none").reshape_as(grounding)
    alpha, smoothing = _ARMS[args.arm]
    return block_loss(nll, grounding, alpha=alpha, smoothing=smoothing), {
        "id": record["meta"].get("sample_id"), "available_anchors": candidates.numel(), "anchor_count": count,
        "student_proposal_slots": count * args.horizon, "reference_length": ids.numel(), "anchor_positions": anchors,
    }


def _run(args):
    if any(path.name != ".opd.lock" for path in args.run_dir.iterdir()):
        raise FileExistsError("Use a fresh directory for the MMFlash image continuation.")
    cfg = apply_overrides(load_config(args.config), args.set)
    if get_algorithm(cfg.get("algorithm")).name != "dflash":
        raise ValueError("The MMFlash image port requires a DFlash config and checkpoint.")
    backend = validate_opd_config(cfg)
    device = _shared_training_device(cfg)
    train, drafter_cfg = cfg.get("train") or {}, cfg["drafter"]
    accumulation = int(train.get("grad_accumulation_steps", 1))
    lr = float(train.get("lr", 6e-4))
    if accumulation < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Provide positive gradient accumulation and a finite positive train.lr.")
    seed = int(train.get("seed", 42))
    runtime.seed_all(seed, device)
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    if contract["target"]["model_type"] != "qwen3_vl":
        raise ValueError("The paired image teacher is scoped to Qwen3-VL.")
    teacher_identity = identity_from_contract(contract)
    draft, original = load_checkpoint(args.checkpoint)
    assert_identity(teacher_identity, original["identity"], "MMFlash image checkpoint")
    if original.get("algorithm", "dflash") != "dflash" or draft.block_size != int(drafter_cfg["block_size"]):
        raise ValueError("The DFlash checkpoint must agree with the configured block size.")
    args.horizon = draft.block_size - 1 if args.horizon is None else args.horizon
    if not 1 <= args.horizon < draft.block_size:
        raise ValueError("The proposal horizon must lie in [1, block_size - 1].")
    if draft.sample_from_anchor or draft.inference_in_block_causal or draft.visual_conditioning_enabled:
        raise ValueError("The MMFlash image port requires a fixed anchor and a bidirectional full-context block.")

    model, processor = load_target(cfg, contract, device=str(device))
    model.eval().requires_grad_(False)
    dtype = model.lm_head.weight.dtype
    if str(dtype).removeprefix("torch.") != train.get("draft_dtype", "bfloat16") or model.get_input_embeddings().weight.dtype != dtype:
        raise ValueError("Use matching train.draft_dtype and target.dtype for the shared target embedding and LM head.")
    draft.config._attn_implementation = model_attention_implementation(backend)

    dataset_dir = args.dataset_run
    rows_file, meta_file = dataset_dir / "regen" / "target_data.jsonl", dataset_dir / "data" / "meta.json"
    rows, media_dir = load_sharegpt(rows_file, meta_path=meta_file)
    alpha, smoothing = _ARMS[args.arm]
    objective = {
        "scope": "MMFlash image loss on the VelaDraft Qwen3-VL DFlash backbone",
        "paper": _PAPER, "arm": args.arm, "alpha": alpha, "lambda": smoothing,
        "reduction": "sum over masked slots, mean over sampled anchors, mean over references in an update",
        "grounding": "inclusive corpus CDF of full-vocabulary KL(image || text) times exp(-image entropy)",
        "cdf_population": "all retained regenerated response tokens, including responses with no eligible anchor",
    }
    lineage = {"path": str(args.checkpoint.resolve()), "sha256": sha256_file(args.checkpoint), "step": original.get("step")}
    plan = {
        "target_identity": teacher_identity, "dataset_sha256": _source_digest(rows_file, meta_file, rows, media_dir),
        "config_sha256": sha256_json(cfg), "initial_checkpoint": lineage, "objective": objective,
        "steps": args.steps, "anchors": args.anchors, "horizon": args.horizon, "teacher_chunk_rows": args.chunk_rows,
        "seed": seed, "references_per_update": accumulation, "training_attention_backend": backend,
    }
    cache, scores, prep = prepare_teacher_cache(
        model, processor, rows, media_dir, seq_length=int((cfg.get("capture") or {}).get("seq_length", 2048)),
        layer_ids=draft.target_layer_ids, merge_size=contract["image"].get("merge_size"), device=device,
        chunk_rows=args.chunk_rows, horizon=args.horizon,
    )
    directory = args.run_dir / "train"
    directory.mkdir()
    write_json(args.run_dir / "contract.json", contract)
    write_json(args.run_dir / "config.json", cfg)
    write_jsonl(directory / "teacher_cache_log.jsonl", scores)
    write_json(directory / "teacher_cache_summary.json", {"run": plan, **prep})
    shutil.copyfile(args.checkpoint, directory / "ckpt_init.pt")

    preserved = ("format", "algorithm", "draft_config", "head", "identity", "mask_token_id", "block_size",
                 "target_layer_ids", "capture_layer_ids")
    metadata = {key: original[key] for key in preserved if key in original}
    inference_backend = model_attention_implementation(original.get("inference_attention_backend", original.get("attention_backend")))
    metadata.update(
        base_checkpoint=lineage, training_plan_digest=sha256_json(plan),
        objective_profile=f"mmflash_image_{args.arm}", mmflash_image_training=plan,
        attention_backend=inference_backend, inference_attention_backend=inference_backend,
        training_attention_backend=backend, num_anchors=args.anchors, feature_mode="offline",
        feature_backend="huggingface", feature_source_digest=plan["dataset_sha256"],
    )
    del original, scores
    draft.to(device=device, dtype=dtype).train()
    pairs = [(p, torch.nn.Parameter(p.detach().float().clone())) for p in draft.parameters() if p.requires_grad]
    masters = [master for _, master in pairs]
    optimizer, scheduler = _make_optimizer_and_scheduler(masters, train, args.steps, device)
    charged_preparation = prep["wall_seconds"] if args.charge_preparation else 0.0
    elapsed, cursor = 0.0, 0
    milestones, milestone_log, update_log = sorted(set(args.time_milestones_seconds)), [], []
    budget_reached = False
    print(f"MMFlash {args.arm}: {prep['scored_response_tokens']} scored tokens, {prep['wall_seconds']:.3f}s teacher preparation.", flush=True)
    for step in range(1, args.steps + 1):
        runtime.synchronize(device)
        peak_reset = runtime.reset_peak_memory_stats(device)
        start = time.perf_counter()
        generator = torch.Generator(device=device).manual_seed(seed + 1_000_003 * step)
        optimizer.zero_grad(set_to_none=True)
        draft.zero_grad(set_to_none=True)
        lr_used = scheduler.get_last_lr()[0]
        batches = []
        for _ in range(accumulation):
            cursor, index, record, candidates = next_supervised_example(
                range(len(cache)), cursor, seed, cache.__getitem__, "off_policy_tv", args.horizon,
            )
            loss, counts = _sample_loss(model, draft, record, candidates, generator, args=args, backend=backend,
                                        drafter_config=drafter_cfg)
            (loss / accumulation).backward()
            batches.append({**counts, "row_index": index, "loss": float(loss.detach())})
        for parameter, master in pairs:
            master.grad = None if parameter.grad is None else parameter.grad.detach().float()
        norm = torch.nn.utils.clip_grad_norm_(masters, float(train.get("max_grad_norm", 1.0)), error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            for parameter, master in pairs:
                parameter.copy_(master)
        runtime.synchronize(device)
        wall_seconds = time.perf_counter() - start
        for batch in batches:
            batch["anchor_positions"] = batch["anchor_positions"].tolist()
        previous_clock = charged_preparation + elapsed if step > 1 else 0.0
        elapsed += wall_seconds
        clock = charged_preparation + elapsed
        per_step_checkpoint = directory / f"ckpt_step{step:07d}.pt"
        crossed = [
            {"target_seconds": value, "budget_clock_seconds": clock, "completed_update_wall_seconds": elapsed,
             "overshoot_seconds": clock - value, "step": step, "checkpoint": per_step_checkpoint.name}
            for value in milestones if previous_clock < value <= clock
        ]
        record = {
            "step": step, "wall_seconds": wall_seconds, "completed_update_wall_seconds": elapsed,
            "budget_clock_seconds": clock, "time_milestones": crossed, "lr_used": lr_used, "grad_norm": float(norm),
            "peak_allocated_bytes": runtime.max_memory_allocated(device) if peak_reset else None,
            "cursor": cursor, "micro_batches": batches,
        }
        append_jsonl(directory / "train_log.jsonl", record)
        update_log.append(record)
        print(f"MMFlash {args.arm} {step}/{args.steps}: loss={batches[-1]['loss']:.5f}, {wall_seconds:.3f}s", flush=True)
        if crossed:
            _atomic_save({**metadata, "step": step, "model": _clone_tree(draft.state_dict()), "time_milestones": crossed},
                         per_step_checkpoint)
            milestone_log.extend(crossed)
        budget_reached = args.time_budget_seconds is not None and clock >= args.time_budget_seconds
        if budget_reached:
            break

    final = directory / "ckpt_final.pt"
    if per_step_checkpoint.is_file():
        _atomic_link_checkpoint(per_step_checkpoint, final)
    else:
        _atomic_save({**metadata, "step": step, "model": _clone_tree(draft.state_dict())}, final)
    peaks = [r["peak_allocated_bytes"] for r in update_log if r["peak_allocated_bytes"] is not None]
    write_json(directory / "train_summary.json", {
        "run": plan, "teacher_preparation": prep, "updates": step, "stopped_at": step,
        "completed_update_wall_seconds": elapsed, "preparation_plus_update_wall_seconds": prep["wall_seconds"] + elapsed,
        "budget_clock_seconds": clock, "charged_preparation_seconds": charged_preparation,
        "time_budget_seconds": args.time_budget_seconds,
        "time_budget_overshoot_seconds": max(0.0, clock - args.time_budget_seconds) if args.time_budget_seconds is not None else None,
        "stop_reason": "time_budget" if budget_reached else "steps",
        "time_milestones_seconds": milestones, "time_milestones": milestone_log,
        "peak_allocated_bytes": max(peaks) if peaks else None, "checkpoint_sha256": sha256_file(final),
        "end": update_log[-1],
    })
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-run", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Published DFlash continuation starting weights.")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=int, help="Planned optimizer updates and scheduler horizon.")
    parser.add_argument("--anchors", type=int, default=4)
    parser.add_argument("--horizon", type=int, help="Masked slots after each anchor, defaults to block size minus one.")
    parser.add_argument("--chunk-rows", type=int, default=64, help="Response rows per paired full-vocabulary projection.")
    parser.add_argument("--arm", choices=_ARMS, default="mmflash")
    parser.add_argument("--time-budget-seconds", type=float, help="Stop after the completed update that crosses the budget.")
    parser.add_argument("--time-milestones-seconds", type=float, nargs="+", default=())
    parser.add_argument("--charge-preparation", action="store_true", help="Charge the one-time paired cache prep to the time clock.")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    if min(args.steps, args.anchors, args.chunk_rows) < 1:
        parser.error("--steps, --anchors and --chunk-rows must be positive.")
    thresholds = list(args.time_milestones_seconds)
    if args.time_budget_seconds is not None:
        thresholds.append(args.time_budget_seconds)
    if any(not math.isfinite(value) or value <= 0 for value in thresholds):
        parser.error("Time budgets and milestones must be finite and positive.")
    with exclusive_run_directory(args.run_dir):
        return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
