#!/usr/bin/env python3
"""Measure held-out native video acceptance against strict HF greedy decoding."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_shared_visual_generate import measure_rollout
from vlm_dflash import runtime
from vlm_dflash.adapters import adapter_for_model
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import load_config
from vlm_dflash.dflash.factory import load_checkpoint
from vlm_dflash.eval.accept import summarize_samples
from vlm_dflash.eval.run import _stops, _target_head_is_tied, check_checkpoint_algorithm, check_checkpoint_head
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.target.load import load_target
from vlm_dflash.target.video_inputs import encode_video, load_video_panel, read_sampled_video
from vlm_dflash.utils import read_json, read_jsonl, sha256_file, sha256_json, write_json


SOURCE_HASH_KEYS = ("video_sha256", "frames_sha256")


def source_fingerprints(source):
    result = {key: source.get(key) for key in SOURCE_HASH_KEYS}
    if any(not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
           for value in result.values()):
        raise ValueError("Each video requires source and decoded-frame SHA-256 fingerprints.")
    return result


def heldout_rows(panel, training):
    seen = {key: {source_fingerprints(row["reference"]["source"])[key] for row in training}
            for key in SOURCE_HASH_KEYS}
    rows = []
    ids = set()
    for row in read_jsonl(panel):
        for key in ("id", "frames", "media_metadata", "question"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Held-out video rows require a nonempty {key}.")
        view = row["frame_count"]
        if type(view) is not int or view < 2 or row["id"] in ids:
            raise ValueError("Use unique held-out IDs and at least two video frames.")
        ids.add(row["id"])
        frames = (panel.parent / row["frames"]).resolve()
        metadata = (panel.parent / row["media_metadata"]).resolve()
        fingerprints = source_fingerprints(read_json(metadata))
        if any(fingerprints[key] in seen[key] for key in SOURCE_HASH_KEYS):
            raise ValueError(f"Training and held-out video sources overlap for {row['id']!r}.")
        rows.append({**row, "frames": frames, "media_metadata": metadata, "fingerprints": fingerprints})
    if not rows:
        raise ValueError("The held-out video panel is empty.")
    return rows


def aggregate(samples, block_size):
    summary = summarize_samples(samples, block_size)
    rejections = [0] * (block_size - 1)
    for sample in samples:
        for event in sample["acceptance_events"]:
            if event["accepted_tokens"] < event["draft_tokens"]:
                rejections[event["accepted_tokens"]] += 1
    return {**summary, "first_rejections_per_slot": rejections,
            "token_exact_samples": sum(sample["token_exact"] for sample in samples)}


@torch.inference_mode()
def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    training, training_digest = load_video_panel(args.training_panel)
    rows = heldout_rows(args.video_panel, training)
    contract = read_json(args.contract)
    identity = identity_from_contract(contract)
    algorithm = get_algorithm("dflash")
    algorithm.configure_verify_backend(False)
    draft, metadata = load_checkpoint(args.checkpoint)
    check_checkpoint_algorithm(args.checkpoint.name, metadata, algorithm)
    assert_identity(identity, metadata["identity"], "native video benchmark checkpoint")
    continuation = metadata.get("on_policy_training")
    if continuation and (continuation.get("reference_source") != "native_video"
                         or metadata.get("feature_source_digest") != training_digest):
        raise ValueError("The continued checkpoint must belong to the supplied native video training panel.")
    borrowed = (continuation or {}).get("borrowed_visual_kv")
    if borrowed is not None:
        layers, budget = borrowed.get("target_layer_ids"), borrowed.get("visual_budget")
        if (borrowed.get("selection") != "first_prefix_visual_rows" or not isinstance(layers, list)
                or len(layers) != len(draft.layers) or any(type(i) is not int or i < 0 for i in layers)
                or type(budget) is not int or budget < 1):
            raise ValueError("The checkpoint must record one native visual layer per draft layer and a positive row budget.")
    target, processor = load_target(load_config(args.config), contract, device=args.device)
    if target.config.model_type != "qwen3_vl":
        raise ValueError("Native video acceptance requires Qwen3-VL.")
    check_checkpoint_head(args.checkpoint.name, metadata, _target_head_is_tied(target))
    dtype = target.get_input_embeddings().weight.dtype
    device = target.device
    draft.to(device=device, dtype=dtype).eval()
    adapter = adapter_for_model(target)
    stops = _stops(target)
    report = {
        "complete": False, "heldout_panel_sha256": sha256_file(args.video_panel),
        "checkpoint_sha256": sha256_file(args.checkpoint), "checkpoint_step": metadata.get("step"),
        "continuation": continuation, "training_panel_digest": training_digest,
        "training_video_sha256": sorted({row["reference"]["source"]["video_sha256"] for row in training}),
        "target_identity": identity, "target_attention_backend": target.config.text_config._attn_implementation,
        "verification": "hf_greedy_sequential", "block_size": draft.block_size, "max_new_tokens": args.new_tokens,
        "device": runtime.device_name(device), "torch": str(torch.__version__), "draft_dtype": str(dtype), "samples": [],
    }
    if borrowed is not None:
        report["borrowed_visual_kv"] = borrowed
    del metadata
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for row in rows:
        pixels, video_metadata, source = read_sampled_video(row["frames"], row["media_metadata"], row["frame_count"])
        if source_fingerprints(source) != row["fingerprints"]:
            raise ValueError(f"Held-out media changed after reading the panel for {row['id']!r}.")
        processed = encode_video(processor, pixels, video_metadata, row["question"])
        del pixels
        inputs = {key: value.to(device) for key, value in processed.items() if torch.is_tensor(value)}
        ids = inputs["input_ids"]
        visual_positions = ids[0].eq(target.config.video_token_id).nonzero().flatten()
        n_visual = visual_positions.numel()
        if n_visual <= 0:
            raise ValueError("Native acceptance needs real video placeholders.")
        runtime.synchronize(device)
        start = time.perf_counter()
        target_ids = target.generate(
            input_ids=ids, **adapter.forward_kwargs_from_inputs(inputs), do_sample=False, use_cache=True,
            return_dict_in_generate=False, max_new_tokens=args.new_tokens,
        )[0, ids.size(1):].tolist()
        runtime.synchronize(device)
        target_wall = time.perf_counter() - start
        rollout = measure_rollout(
            target, draft, adapter, {"inputs": inputs, "prompt_len": ids.size(1), "tokens": target_ids},
            max_new_tokens=args.new_tokens, stop_ids=stops, visual_tokens=n_visual,
            borrowed_layers=None if borrowed is None else tuple(borrowed["target_layer_ids"]),
            borrowed_positions=None if borrowed is None else visual_positions[:borrowed["visual_budget"]],
        )
        report["samples"].append({
            "id": row["id"], **row["fingerprints"], "source_sample_id": source["sample_id"],
            "prompt_ids_sha256": sha256_json(ids[0].tolist()), "prompt_tokens": ids.size(1), "video_tokens": n_visual,
            "ar_tokens": target_ids, "ar_wall_seconds": target_wall, **rollout,
        })
        write_json(args.output, report)
        print(f"{row['id']} video={n_visual} tokens={rollout['new_tokens']} "
              f"rounds={rollout['verify_steps']} exact={rollout['token_exact']}", flush=True)
    report["summary"] = aggregate(report["samples"], draft.block_size)
    report["complete"] = True
    write_json(args.output, report)
    return all(row["token_exact"] and row["cache_geometry_verified"] for row in report["samples"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("config", "contract", "checkpoint", "training-panel", "video-panel", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--require-token-exact", action="store_true")
    args = parser.parse_args()
    if args.new_tokens < 1:
        parser.error("Use a positive output token budget.")
    if not run(args) and args.require_token_exact:
        raise SystemExit(1)
