#!/usr/bin/env python3
"""Time exact serial and packed branches with real Qwen3-VL and draft proposals."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path
from statistics import median

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlm_dflash import runtime
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import apply_overrides, load_config
from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
from vlm_dflash.data.sharegpt import load_sharegpt
from vlm_dflash.dflash.on_policy import SelectorDraftBlock, draft_anchor_states, sample_proposals
from vlm_dflash.dflash.train_opd import build_target_inputs, eligible_anchors, next_training_row
from vlm_dflash.dspark.on_policy import MarkovDraftBlock
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.target.branch_scoring import prefill_branch_teacher, score_teacher_branches
from vlm_dflash.target.load import load_target
from vlm_dflash.target.sample_capture import prepare_sample_record
from vlm_dflash.utils import sha256_file, write_json


def _literal_branches(model, inputs, anchors, tokens, split_paths):
    """Score each branch from a separately computed multimodal prefix."""
    width = tokens.size(1)
    results = []
    for anchor, proposal, split in zip(anchors.tolist(), tokens, split_paths, strict=True):
        prefix = anchor + 1
        call = dict(inputs)
        suffix = 0 if split else width - 1
        call["input_ids"] = torch.cat((inputs["input_ids"][:, :prefix], proposal[None, :suffix]), dim=-1)
        types = inputs.get("mm_token_type_ids")
        if types is not None:
            call["mm_token_type_ids"] = torch.nn.functional.pad(types[:, :prefix], (0, suffix))
        mask = inputs.get("attention_mask")
        if mask is not None:
            call["attention_mask"] = torch.nn.functional.pad(mask[:, :prefix], (0, suffix), value=1)
        state = prefill_branch_teacher(model, call)
        if split:
            # A generated media control ID is a text embedding during native
            # cached decoding. Keep it outside multimodal placeholder matching.
            positions = state.position_ids[..., -1:] + torch.arange(1, width, device=proposal.device)
            result = model.model.language_model(
                input_ids=proposal[None, :-1],
                position_ids=positions,
                past_key_values=state.past_key_values,
                use_cache=True,
                return_dict=True,
            )
            results.append(torch.cat((state.hidden_states[-1][0, -1:], result.last_hidden_state[0]), dim=0))
            del result
        else:
            results.append(state.hidden_states[-1][0, -width:].clone())
        # The next independent prefill must not keep this branch's full trunk live.
        del state
    return torch.stack(results)


def _synchronized(fn, device):
    runtime.synchronize(device)
    start = time.perf_counter()
    result = fn()
    runtime.synchronize(device)
    return result, time.perf_counter() - start


def _parity(head, reference, candidate, chunk=32):
    expected = reference.float()
    actual = candidate.float()
    errors = (expected - actual).abs()
    matches = 0
    comparison_slots = 0
    margins = []
    for ref, val in zip(reference.flatten(0, 1).split(chunk), candidate.flatten(0, 1).split(chunk), strict=True):
        logits = head(ref).float()
        top = logits.topk(2, dim=-1).values
        equal = logits.argmax(-1) == head(val).argmax(-1)
        matches += int(equal.sum())
        comparison_slots += equal.numel()
        margins.extend((top[:, 0] - top[:, 1])[~equal].tolist())
    return {
        "max_abs_hidden": float(errors.max()),
        "relative_l2_hidden": float(errors.norm() / expected.norm()),
        "head_argmax_equal": matches,
        "head_slots": comparison_slots,
        "reference_margins_at_mismatch": margins,
    }


@torch.no_grad()
def run(args):
    if min(args.limit, args.anchors, args.branches, args.repeats, args.horizon) < 1 or args.warmup < 0:
        raise ValueError("Positive measurements, anchors, branches, and horizon are required.")
    cfg = apply_overrides(load_config(args.config), args.set)
    device = torch.device(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    trunk_file = args.dataset_run / "regen" / "target_data.jsonl"
    rows, media = load_sharegpt(trunk_file, meta_path=args.dataset_run / "data" / "meta.json")
    algorithm = get_algorithm(cfg.get("algorithm"))
    if algorithm.name not in {"dflash", "dflare", "dflash2", "dspark"}:
        raise ValueError("The branch benchmark supports DFlash, DFlare, DFlash2 and DSpark.")
    draft, checkpoint = algorithm.load_decoder(args.checkpoint)
    if checkpoint.get("algorithm", "dflash") != algorithm.name or draft.block_size != int(cfg["drafter"]["block_size"]):
        raise ValueError("The checkpoint and benchmark config must agree on algorithm and block size.")
    proposal_slots = draft.block_size - int(not draft.sample_from_anchor)
    if args.horizon > proposal_slots:
        raise ValueError(f"The checkpoint supports a proposal horizon in [1, {proposal_slots}].")
    assert_identity(identity_from_contract(contract), checkpoint["identity"], "branch benchmark checkpoint")
    del checkpoint
    model, processor = load_target(cfg, contract, device=args.device)
    model.eval().requires_grad_(False)
    draft.to(device=device, dtype=model.get_input_embeddings().weight.dtype).eval()
    draft.config._attn_implementation = "sdpa"
    selector = getattr(draft, "candidate_selector", None)
    markov = getattr(draft, "markov_head", None)
    proposal_rule = "unary_full_vocabulary"
    if selector is not None:
        proposal_rule = "dflash2_candidate_selector"
    elif markov is not None:
        proposal_rule = "dspark_markov"
    modes = ("serial", "tree", "literal") if args.include_repeated_prefill else ("serial", "tree")
    windows = []
    skipped = []
    dtype = model.get_input_embeddings().weight.dtype
    tolerance = 1e-4 if dtype == torch.float32 else 0.025
    seq_length = int((cfg.get("capture") or {}).get("seq_length", 2048))

    for offset in range(len(rows)):
        row = rows[next_training_row(offset, len(rows), args.seed)]
        prepared = prepare_sample_record(processor, row, media, seq_length=seq_length)
        eligible = eligible_anchors(prepared["meta"]["loss_mask"], args.horizon)
        if eligible.numel() < args.anchors:
            skipped.append(row.get("id"))
            continue
        generator = torch.Generator(device=device).manual_seed(args.seed + 1009 * offset)
        indices = torch.randperm(eligible.numel(), generator=torch.Generator().manual_seed(args.seed + offset))
        anchors = eligible[indices[: args.anchors]].sort().values.to(device)
        inputs = build_target_inputs(model, prepared, device)
        init = prefill_branch_teacher(model, inputs)
        states = draft_anchor_states(
            draft, model, init, inputs["input_ids"], anchors, horizon=args.horizon, backend="vela_attn"
        )
        if selector is not None:
            block = SelectorDraftBlock.project(model.lm_head, selector, states, temperature=1.0, chunk_rows=64)
            proposals = block.sample(inputs["input_ids"][0, anchors], branches=args.branches, generator=generator)
            del block
        elif markov is not None:
            block = MarkovDraftBlock(model.lm_head, markov, None, states, 1.0, 64, 0.0)
            proposals = block.sample(inputs["input_ids"][0, anchors], branches=args.branches, generator=generator)
            del block
        else:
            proposals = sample_proposals(
                model.lm_head, states, temperature=1.0, branches=args.branches, chunk_rows=64, generator=generator
            )
        proposals = proposals.flatten(0, 1)
        del init, states
        repeated = anchors.repeat_interleave(args.branches)
        predecessors = proposals[:, :-1]
        split_paths = (predecessors.eq(model.config.image_token_id) |
                       predecessors.eq(model.config.video_token_id)).any(-1).tolist()
        # Preserve one literal full multimodal reference per image. Its
        # timings are archival and separated from the cached comparator.
        def literal_forward():
            return _literal_branches(model, inputs, repeated, proposals, split_paths)

        literal, literal_s = _synchronized(literal_forward, device)
        pairs = []
        parity = {}
        vision_calls = 0

        def count_vision(*_):
            nonlocal vision_calls
            vision_calls += 1

        with model.model.visual.register_forward_pre_hook(count_vision):
            for repeat in range(-args.warmup, args.repeats):
                start = (offset + repeat) % len(modes)
                order = modes[start:] + modes[:start]
                record = {"order": list(order)}
                for mode in order:
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    before = vision_calls
                    if mode == "literal":
                        value, wall = _synchronized(literal_forward, device)
                        timing = {"combined_s": wall}
                    else:
                        state, prefill_s = _synchronized(lambda: prefill_branch_teacher(model, inputs), device)
                        value, score_s = _synchronized(
                            lambda: score_teacher_branches(model, state, repeated, proposals, mode=mode), device
                        )
                        timing = {"prefill_s": prefill_s, "score_s": score_s, "combined_s": prefill_s + score_s}
                        del state
                    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
                    if repeat == 0:
                        parity[mode] = _parity(model.lm_head, literal, value)
                    record[mode] = {**timing, "vision_forward_calls": vision_calls - before,
                                    "peak_allocated_bytes": peak}
                    del value
                if repeat >= 0:
                    pairs.append(record)
        windows.append(
            {
                "id": row["id"],
                "input_tokens": inputs["input_ids"].numel(),
                "vision_tokens": int(inputs["input_ids"].eq(model.config.image_token_id).sum()),
                "anchors": repeated.tolist(),
                "proposal_tokens": proposals.tolist(),
                "literal_split_paths": sum(split_paths),
                "unshared_suffix_tokens": repeated.numel() * (args.horizon - 1),
                "tree_nodes": len(
                    {
                        (a, *seq[:j])
                        for a, seq in zip(repeated.tolist(), proposals.tolist(), strict=True)
                        for j in range(1, args.horizon)
                    }
                ),
                "parity": parity,
                "literal_reference_s": literal_s,
                "pairs": pairs,
            }
        )
        print(
            f"branches {len(windows)}/{args.limit} {row['id']} parity={parity['tree']['relative_l2_hidden']:.5f}",
            flush=True,
        )
        if len(windows) >= args.limit:
            break
    if not windows:
        raise ValueError("No references admit the requested anchor and proposal geometry.")
    comparisons = {mode: [sample["parity"][mode] for sample in windows] for mode in modes}
    totals = {}
    for mode, numeric in comparisons.items():
        observations = [p[mode] for sample in windows for p in sample["pairs"]]
        totals[mode] = {key: sum(r[key] for r in observations) for key in ("combined_s", "vision_forward_calls")}
        totals[mode]["combined_median_ms"] = 1000 * median(r["combined_s"] for r in observations)
        if mode != "literal":
            totals[mode].update({key: sum(r[key] for r in observations) for key in ("prefill_s", "score_s")})
            totals[mode]["score_median_ms"] = 1000 * median(r["score_s"] for r in observations)
        totals[mode]["max_hidden_relative_l2"] = max(p["relative_l2_hidden"] for p in numeric)
        totals[mode]["max_hidden_absolute"] = max(p["max_abs_hidden"] for p in numeric)
        totals[mode]["argmax_equal"] = sum(p["head_argmax_equal"] for p in numeric)
        totals[mode]["head_slots"] = sum(p["head_slots"] for p in numeric)
    files = [
        Path(__file__).resolve(),
        ROOT / "vlm_dflash/target/branch_scoring.py",
        ROOT / "vlm_dflash/dflash/on_policy.py",
        ROOT / "vlm_dflash/dflash/train_opd.py",
    ]
    if selector is not None:
        files.append(ROOT / "vlm_dflash/dflash2/selector.py")
    if markov is not None:
        files.extend(ROOT / name for name in ("vlm_dflash/dspark/heads.py", "vlm_dflash/dspark/on_policy.py"))
    passed = all(
        math.isfinite(t["max_hidden_relative_l2"]) and t["max_hidden_relative_l2"] <= tolerance
        for t in totals.values()
    )
    write_json(
        args.output,
        {
            "device": runtime.device_name(device),
            "torch": str(torch.__version__),
            "dtype": str(dtype),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "reference_sha256": sha256_file(trunk_file),
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "scope": "Real draft proposals scored by frozen dense Qwen3-VL. Clock includes vision and text prefill.",
            "algorithm": algorithm.name,
            "proposal_rule": proposal_rule,
            "image_media_prepared_outside_timing": True,
            "skipped_rows": skipped,
            "images": len(windows),
            "relative_l2_tolerance": tolerance,
            "passed": passed,
            "summary": totals,
            "samples": windows,
        },
    )
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-run", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", default=16, type=int)
    parser.add_argument("--anchors", default=4, type=int)
    parser.add_argument("--branches", default=2, type=int)
    parser.add_argument("--horizon", default=7, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--warmup", default=1, type=int)
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--include-repeated-prefill", action="store_true",
                        help="Time full vision and text prefill independently for each branch in the same paired windows.")
    parser.add_argument("--set", action="append", default=[])
    raise SystemExit(run(parser.parse_args()))
