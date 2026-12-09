#!/usr/bin/env python3
"""Compare full projection and equal-budget borrowed K/V policies on a native video."""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
from statistics import median
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_shared_visual_generate import measure_rollout
from scripts.capture_video_features import encode_video, read_sampled_video
from vlm_dflash import runtime
from vlm_dflash.adapters import adapter_for_model
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import load_config
from vlm_dflash.dflash.factory import load_checkpoint, model_attention_implementation
from vlm_dflash.eval.run import _stops
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.serving.visual_round import VisualRoundConfig
from vlm_dflash.target.load import load_target
from vlm_dflash.utils import read_json, sha256_file, sha256_json, write_json


ARMS = ("projected_full", "borrowed_stride", "borrowed_live")
SOURCES = (
    "scripts/benchmark_shared_visual_video.py", "scripts/benchmark_shared_visual_generate.py",
    "scripts/capture_video_features.py", "vlm_dflash/dflash/draft_model.py",
    "vlm_dflash/adapters/qwen3_vl.py", "vlm_dflash/serving/shared_visual_proposer.py",
    "vlm_dflash/serving/visual_round.py", "vlm_dflash/serving/_shared_visual_kv_triton.py",
)


@torch.inference_mode()
def benchmark(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    contract = read_json(args.contract)
    cfg = load_config(args.config)
    identity = identity_from_contract(contract)
    get_algorithm("dflash").configure_verify_backend(False)
    pixels, video_meta, media = read_sampled_video(args.frames, args.media_metadata, args.frame_count)
    target, processor = load_target(cfg, contract, device=args.device)
    if target.config.model_type != "qwen3_vl":
        raise ValueError("Native video rollout requires Qwen3-VL.")
    draft, metadata = load_checkpoint(args.checkpoint)
    if metadata.get("algorithm", "dflash") != "dflash":
        raise ValueError("Native video rollout uses a fixed-anchor DFlash checkpoint.")
    assert_identity(identity, metadata["identity"], "native video benchmark checkpoint")
    if args.draft_attention_backend:
        draft.config._attn_implementation = model_attention_implementation(args.draft_attention_backend)
    dtype = target.get_input_embeddings().weight.dtype
    device = target.device
    draft.to(device=device, dtype=dtype).eval()
    del metadata
    layers = tuple(draft.target_layer_ids) if args.target_layers is None else tuple(args.target_layers)
    if len(layers) != len(draft.layers):
        raise ValueError("Provide one native target attention layer per draft layer.")
    adapter = adapter_for_model(target)
    processed = encode_video(processor, pixels, video_meta, args.question)
    del pixels
    inputs = {key: value.to(device) for key, value in processed.items() if torch.is_tensor(value)}
    prompt_len = inputs["input_ids"].shape[1]
    positions = inputs["input_ids"][0].eq(target.config.video_token_id).nonzero().flatten()
    stride = positions[::args.stride]
    if not stride.numel():
        raise ValueError("The model did not receive any video tokens.")
    live = VisualRoundConfig(tuple(args.observer_layers), top_k=stride.numel(), sink_tokens=min(4, stride.numel()))
    stop_ids = _stops(target)
    runtime.synchronize(device)
    start = time.perf_counter()
    ar = target.generate(
        input_ids=inputs["input_ids"], **adapter.forward_kwargs_from_inputs(inputs), do_sample=False, use_cache=True,
        return_dict_in_generate=False, max_new_tokens=args.new_tokens,
    )[0, prompt_len:].tolist()
    runtime.synchronize(device)
    ar_seconds = time.perf_counter() - start
    prompt = {"inputs": inputs, "prompt_len": prompt_len, "tokens": ar}
    stride_rows = stride.tolist()
    available = set(positions.tolist())
    report = {
        "complete": False, "scope": "one native video input, one request, HF greedy sequential verification",
        "media": media, "question": args.question, "prompt_tokens": prompt_len,
        "video_grid_thw": inputs["video_grid_thw"].tolist(), "video_tokens": positions.numel(),
        "prompt_ids_sha256": sha256_json(inputs["input_ids"][0].tolist()),
        "target_only_tokens": ar, "target_only_wall_seconds": ar_seconds, "max_new_tokens": args.new_tokens,
        "target_checkpoint": identity, "draft_checkpoint_sha256": sha256_file(args.checkpoint),
        "target_kv_layers": list(layers), "observer_layers": list(live.layer_ids),
        "max_visual_rows_per_borrowed_round": live.top_k, "static_stride": args.stride, "static_rows": stride_rows,
        "verification": "sequential target verification with the same HF attention backend as AR",
        "target_attention_backend": target.config._attn_implementation,
        "draft_attention_backend": draft.config._attn_implementation,
        "warmup": args.warmup, "repeats": args.repeats, "device": runtime.device_name(device),
        "draft_dtype": str(dtype), "torch": str(torch.__version__), "transformers": version("transformers"),
        "source_sha256": {name: sha256_file(ROOT / name) for name in SOURCES}, "pairs": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    for repeat in range(-args.warmup, args.repeats):
        order = ARMS if repeat % 2 == 0 else ARMS[::-1]
        pair = {"order": list(order)}
        for arm in order:
            rollout = measure_rollout(
                target, draft, adapter, prompt, max_new_tokens=args.new_tokens, stop_ids=stop_ids,
                visual_tokens=positions.numel(), borrowed_layers=None if arm == "projected_full" else layers,
                borrowed_positions=stride if arm == "borrowed_stride" else None,
                visual_round_config=live if arm == "borrowed_live" else None,
            )
            if arm == "borrowed_live":
                events = rollout["acceptance_events"]
                rollout["native_visual_route_verified"] = bool(events) and all(
                    len(event["visual_slots"]) == live.top_k
                    and len(set(event["visual_slots"])) == live.top_k
                    and set(event["visual_slots"]).issubset(available)
                    for event in events
                )
            pair[arm] = rollout
        if repeat >= 0:
            report["pairs"].append(pair)
            write_json(args.output, report)
    summary = {}
    for arm in ARMS:
        rows = [pair[arm] for pair in report["pairs"]]
        rounds = sum(row["verify_steps"] for row in rows)
        peaks = [row["peak_allocated_bytes"] for row in rows if row["peak_allocated_bytes"] is not None]
        summary[arm] = {
            "median_wall_seconds": median(row["wall_seconds"] for row in rows),
            "median_target_prefill_seconds": median(row["target_prefill_seconds"] for row in rows),
            "median_draft_seconds": median(row["draft_seconds"] for row in rows),
            "median_target_verify_seconds": median(row["target_verify_seconds"] for row in rows),
            "median_peak_allocated_bytes": median(peaks) if peaks else None,
            "accepted_drafts_per_round": sum(row["accepted_tokens"] for row in rows) / rounds if rounds else None,
            "strict_token_matches": sum(row["token_exact"] for row in rows),
            "cache_geometry_verified": all(row["cache_geometry_verified"] for row in rows),
        }
    summary["borrowed_live"]["native_visual_route_verified"] = all(
        pair["borrowed_live"]["native_visual_route_verified"] for pair in report["pairs"]
    )
    passed = (
        all(row["strict_token_matches"] == args.repeats and row["cache_geometry_verified"] for row in summary.values())
        and summary["borrowed_live"]["native_visual_route_verified"]
    )
    report.update(complete=True, passed=passed, summary=summary)
    write_json(args.output, report)
    return passed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "contract", "checkpoint", "frames", "media-metadata", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--frame-count", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--target-layers", type=int, nargs="+")
    parser.add_argument("--draft-attention-backend", choices=("flex_attention", "sdpa"))
    parser.add_argument("--observer-layers", type=int, nargs="+", default=[24, 32])
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--require-parity", action="store_true",
                        help="Exit unsuccessfully after archiving a failed token or cache-geometry check.")
    args = parser.parse_args(argv)
    if min(args.new_tokens, args.stride, args.repeats) < 1 or args.warmup < 0:
        parser.error("Use positive new-token, stride and repeat counts and a nonnegative warmup.")
    if not benchmark(args) and args.require_parity:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
