#!/usr/bin/env python3
"""Measure serial and tree teachers on the same native Qwen3-VL video proposals."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from importlib.metadata import version
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_branch_teacher import _literal_branches, _parity, _synchronized
from scripts.capture_video_features import chunked_vision_rope, encode_video, read_sampled_video
from vlm_dflash import runtime
from vlm_dflash.config import load_config
from vlm_dflash.dflash.factory import load_checkpoint
from vlm_dflash.dflash.on_policy import draft_anchor_states, sample_proposals
from vlm_dflash.dflash.train_opd import eligible_anchors
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.target.branch_scoring import prefill_branch_teacher, score_teacher_branches
from vlm_dflash.target.load import load_target
from vlm_dflash.target.sample_capture import extend_mm_token_type_ids
from vlm_dflash.utils import read_json, sha256_file, sha256_json, write_json

SOURCES = (
    "scripts/benchmark_video_branch_teacher.py", "scripts/benchmark_branch_teacher.py",
    "scripts/capture_video_features.py", "vlm_dflash/target/branch_scoring.py", "vlm_dflash/dflash/on_policy.py",
)


def prepare(processor, model, paths, identity):
    frames, metadata, reference_path = paths
    ref = read_json(reference_path)
    pixels, video_metadata, source = read_sampled_video(frames, metadata, ref["source"]["selected_frames"])
    if (ref["model_fingerprint"] != identity["model_fingerprint"]
            or any(source[key] != ref["source"][key] for key in ("video_sha256", "frames_sha256", "sample_id"))):
        raise ValueError("Video capture and sampled frames must match the target and source identities.")
    inputs = dict(encode_video(processor, pixels, video_metadata, ref["question"]))
    prompt = inputs["input_ids"]
    if (sha256_json(prompt[0].tolist()) != ref["prompt_ids_sha256"]
            or inputs["video_grid_thw"].tolist() != ref["video_grid_thw"]
            or int(prompt.eq(model.config.video_token_id).sum()) != ref["video_tokens"]):
        raise ValueError("Native processor inputs differ from the reference capture.")
    answer = prompt.new_tensor(ref["answer_ids"])[None]
    ids = torch.cat((prompt, answer), dim=1)
    if ids.numel() != ref["sequence_tokens"]:
        raise ValueError("Reference answer length differs from the captured sequence.")
    inputs.update(
        input_ids=ids, attention_mask=torch.ones_like(ids),
        mm_token_type_ids=extend_mm_token_type_ids(inputs["mm_token_type_ids"], ids.size(1)),
    )
    return {key: value.to(model.device) for key, value in inputs.items()}, ref, sha256_file(reference_path)


def measure_case(model, processor, draft, paths, identity, args):
    device = model.device
    inputs, reference, reference_sha = prepare(processor, model, paths, identity)
    ids = inputs["input_ids"]
    init = prefill_branch_teacher(model, inputs)
    coords = init.position_ids[:, 0].to(torch.int32).cpu().contiguous()
    mrope_sha = hashlib.sha256(coords.numpy().tobytes()).hexdigest()
    if mrope_sha != reference["position3_sha256"]:
        raise ValueError("Teacher MRoPE positions differ from the native capture.")
    candidates = eligible_anchors(torch.arange(ids.numel()) >= reference["prompt_tokens"], args.horizon)
    if len(candidates) < args.anchors:
        raise ValueError("The capture does not contain the requested number of supervised anchors.")
    selection = torch.randperm(len(candidates), generator=torch.Generator().manual_seed(args.seed))[:args.anchors]
    anchors = candidates[selection].sort().values.to(device)
    states = draft_anchor_states(draft, model, init, ids, anchors, horizon=args.horizon, backend="vela_attn")
    proposals = sample_proposals(
        model.lm_head, states, temperature=1.0, branches=args.branches, chunk_rows=64,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    ).flatten(0, 1)
    del init, states
    anchors = anchors.repeat_interleave(args.branches)
    prefixes = proposals[:, :-1]
    split = (prefixes.eq(model.config.image_token_id) | prefixes.eq(model.config.video_token_id)).any(-1).tolist()
    literal, literal_s = _synchronized(lambda: _literal_branches(model, inputs, anchors, proposals, split), device)
    counts = {"vision_calls": 0, "text_calls": 0}

    def count_vision(*_):
        counts["vision_calls"] += 1

    def count_text(*_):
        counts["text_calls"] += 1

    modes = ("serial", "tree")
    comparisons, pairs = {}, []
    with (
        model.model.visual.register_forward_pre_hook(count_vision),
        model.model.language_model.register_forward_pre_hook(count_text),
    ):
        for repeat in range(-args.warmup, args.repeats):
            order = modes if repeat % 2 == 0 else modes[::-1]
            pair = {"order": order}
            for mode in order:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                counts.update(vision_calls=0, text_calls=0)
                state, prefill_s = _synchronized(lambda: prefill_branch_teacher(model, inputs), device)
                value, suffix_s = _synchronized(
                    partial(score_teacher_branches, model, state, anchors, proposals, mode=mode), device
                )
                del state
                logits, head_s = _synchronized(partial(model.lm_head, value), device)
                del logits
                pair[mode] = {
                    **counts, "prefill_s": prefill_s, "suffix_s": suffix_s, "head_s": head_s,
                    "total_s": prefill_s + suffix_s + head_s,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                }
                if repeat == 0:
                    comparisons[mode] = _parity(model.lm_head, literal, value)
                del value
            if repeat >= 0:
                pairs.append(pair)
    branches = list(zip(anchors.tolist(), proposals.tolist()))
    tree_nodes = len({(a, *seq[:depth]) for a, seq in branches for depth in range(1, args.horizon)})
    return {
        "sample_id": reference["source"]["sample_id"], "video_sha256": reference["source"]["video_sha256"],
        "video_tokens": reference["video_tokens"], "sequence_tokens": ids.numel(), "prompt_tokens": reference["prompt_tokens"],
        "prompt_ids_sha256": reference["prompt_ids_sha256"], "mrope_sha256": mrope_sha, "reference_sha256": reference_sha,
        "anchors": anchors.tolist(), "proposal_tokens": proposals.tolist(),
        "unshared_suffix_tokens": len(branches) * (args.horizon - 1), "tree_nodes": tree_nodes,
        "literal_split_branches": sum(split), "literal_reference_s": literal_s, "comparisons": comparisons, "pairs": pairs,
    }


@torch.no_grad()
def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    contract = read_json(args.contract)
    identity = identity_from_contract(contract)
    model, processor = load_target(load_config(args.config), contract, device=args.device)
    model.eval().requires_grad_(False)
    draft, metadata = load_checkpoint(args.checkpoint)
    if metadata.get("algorithm", "dflash") != "dflash" or not 2 <= args.horizon < draft.block_size:
        raise ValueError("Use fixed-anchor DFlash and a horizon between two and block_size minus one.")
    assert_identity(identity, metadata["identity"], "video branch benchmark checkpoint")
    del metadata
    dtype = model.get_input_embeddings().weight.dtype
    draft.to(device=model.device, dtype=dtype).eval()
    draft.config._attn_implementation = "sdpa"
    report = {
        "complete": False, "device": runtime.device_name(model.device), "dtype": str(dtype),
        "torch": str(torch.__version__), "transformers": version("transformers"),
        "target_attention_backend": model.config.text_config._attn_implementation,
        "target_identity": identity, "checkpoint_sha256": sha256_file(args.checkpoint),
        "source_sha256": {name: sha256_file(ROOT / name) for name in SOURCES},
        "options": {name: getattr(args, name) for name in
                    ("anchors", "branches", "horizon", "seed", "warmup", "repeats", "vision_rope_chunk_rows")},
        "scope": "Native video teacher including one vision/text prefill, suffix scoring and frozen head projection.",
        "cases": [],
    }
    with chunked_vision_rope(args.vision_rope_chunk_rows):
        for paths in args.case:
            result = measure_case(model, processor, draft, paths, identity, args)
            report["cases"].append(result)
            write_json(args.output, report)
            print(f"{result['sample_id']} {result['video_tokens']} {result['comparisons']}", flush=True)
    report["complete"] = True
    write_json(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "contract", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--case", required=True, action="append", nargs=3, type=Path,
                        metavar=("FRAMES", "MEDIA", "CAPTURE_SUMMARY"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--anchors", type=int, default=4)
    parser.add_argument("--branches", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--vision-rope-chunk-rows", type=int, default=0)
    args = parser.parse_args()
    if min(args.anchors, args.branches, args.repeats) < 1 or min(args.warmup, args.vision_rope_chunk_rows) < 0:
        parser.error("Positive anchors, branches and repeats plus nonnegative warmup and vision chunk are required.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
