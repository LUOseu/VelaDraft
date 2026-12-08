#!/usr/bin/env python3
"""Capture Qwen3-VL-8B single-image Borrowed visual K/V for offline PAVB training.

For each selected regenerated image-text row this runs one teacher-forced
forward of the frozen target and extracts:

  * the contract capture-layer text hidden taps, for rows that are not images;
  * the native post-RoPE K/V at the requested borrowed layers, for the image
    token rows only, recorded by a ``DynamicCache`` during the same forward.

Every sample is written as its own borrowed-feature store (the same layout the
video capture and the training CLI already consume) and the stores are then
hard-linked together into one combined directory.

The NPU path is the production target. ``--device cpu`` exists only to measure
operator coverage; the summary always records the device that actually ran.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from contextlib import contextmanager

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vlm_dflash import runtime
from vlm_dflash.config import load_config
from vlm_dflash.contract import contract_capture_layer_ids
from vlm_dflash.data.sharegpt import row_is_multi_turn
from vlm_dflash.dflash.borrowed_features import (
    BorrowedFeatureDataset,
    combine_borrowed_feature_stores,
    write_borrowed_feature_sample,
)
from vlm_dflash.provenance import identity_from_contract
from vlm_dflash.target.capture import save_target_head
from vlm_dflash.target.load import load_target
from vlm_dflash.target.sample_capture import (
    forward_and_capture_batch,
    prepare_sample_record,
    storage_dtype,
)
from vlm_dflash.utils import read_json, write_json


@contextmanager
def measured(readings, name, device):
    runtime.synchronize(device)
    runtime.reset_peak_memory_stats(device)
    started = time.perf_counter()
    yield
    runtime.synchronize(device)
    readings[name] = {
        "seconds": round(time.perf_counter() - started, 4),
        "peak_allocated_bytes": runtime.max_memory_allocated(device),
    }


def eligible(row, seq_length):
    """A single-image, single-turn row with a replayable regenerated answer."""
    if row_is_multi_turn(row):
        return False
    conversations = row.get("conversations") or []
    images = row.get("images") or []
    if len(conversations) != 2 or len(images) != 1:
        return False
    if str(conversations[0].get("from", "")).lower() not in ("human", "user"):
        return False
    if str(conversations[1].get("from", "")).lower() not in ("gpt", "assistant", "model"):
        return False
    regen = row.get("regen") or {}
    prompt, answer = regen.get("prompt_ids"), regen.get("answer_ids")
    if not prompt or not answer or len(answer) < 8:
        return False
    return len(prompt) + 8 <= seq_length


def select_rows(data_path, media_dir, *, limit, stride, offset, seq_length):
    """Deterministically walk the regenerated rows, keeping eligible samples."""
    selected, scanned, rejected = [], 0, 0
    with open(data_path, encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if len(selected) >= limit:
                break
            if index % stride != offset % stride:
                continue
            scanned += 1
            row = json.loads(line)
            if not eligible(row, seq_length):
                rejected += 1
                continue
            if not (media_dir / row["images"][0]).is_file():
                rejected += 1
                continue
            selected.append(row)
    if len(selected) < limit:
        raise RuntimeError(
            f"Only {len(selected)} eligible rows found scanning every {stride} rows from offset "
            f"{offset % stride}; lower --stride or raise the scan window."
        )
    return selected, {"lines_scanned": scanned, "rejected": rejected}


def capture_summary_row(record, seconds, peak):
    keys = sorted(record["visual_kv"])
    key, value = record["visual_kv"][keys[0]]
    return {
        "sample_id": record["sample_id"],
        "seq_tokens": int(record["input_ids"].numel()),
        "prompt_len": int(record["prompt_len"]),
        "answer_len": int(record["answer_len"]),
        "truncated": bool(record.get("truncated", False)),
        "image_tokens": int(record["n_image_tokens"]),
        "text_rows": int(record["text_positions"].numel()),
        "visual_kv_layers": keys,
        "visual_kv_shape": list(key.shape),
        "visual_kv_dtype": str(key.dtype).removeprefix("torch."),
        "visual_value_shape": list(value.shape),
        "capture_seconds": seconds,
        "peak_allocated_bytes": peak,
    }


def run_capture(args):
    config = load_config(args.config)
    contract = read_json(args.contract)
    device = torch.device(args.device)
    if contract["target"]["model_type"] != "qwen3_vl":
        raise ValueError("Borrowed image capture requires a Qwen3-VL contract.")
    borrowed_layers = list(args.borrowed_visual_layers)
    if len(set(borrowed_layers)) != 3 or min(borrowed_layers) < 0:
        raise ValueError("--borrowed-visual-layers needs three distinct nonnegative layer IDs.")
    if args.visual_shards < 1:
        raise ValueError("--visual-shards must be positive.")
    out = args.out
    if out.exists():
        raise FileExistsError(out)

    seq_length = args.seq_length
    dtype = storage_dtype(args.storage_dtype or config.get("capture", {}).get("dtype", "bfloat16"))
    capture_layers = contract_capture_layer_ids(contract)
    image_token_id = int(contract["tokens"]["image_token_id"])
    merge_size = contract["image"].get("merge_size")
    hidden_size = int(contract["text"]["hidden_size"])
    rows, scan = select_rows(
        args.data, args.media_dir, limit=args.limit, stride=args.stride,
        offset=args.offset, seq_length=seq_length,
    )
    print(f"selected {len(rows)} rows ({scan})", flush=True)

    readings = {}
    with measured(readings, "load_target", device):
        model, processor = load_target(config, contract, device=str(device))
    if model.config.model_type != "qwen3_vl":
        raise ValueError("The loaded target is not a Qwen3-VL model.")
    if getattr(model.config.vision_config, "spatial_merge_size", merge_size) != merge_size:
        raise ValueError("Contract merge size disagrees with the target vision config.")
    input_width = hidden_size * len(capture_layers)

    head_dir = out.parent / f".{out.name}-head"
    head_dir.mkdir(parents=True, exist_ok=True)
    head_path = head_dir / "target_head.pt"
    with measured(readings, "save_target_head", device):
        save_target_head(model, head_dir, dtype, contract)

    sample_reports = []
    sample_dirs = []
    prepare_seconds = 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    samples_root = None if args.summary_only else out / "samples"
    if samples_root is not None:
        samples_root.mkdir()

    runtime.synchronize(device)
    runtime.reset_peak_memory_stats(device)
    loop_started = time.perf_counter()
    with torch.inference_mode():
        for number, row in enumerate(rows):
            sample_id = row["id"]
            prepare_started = time.perf_counter()
            prepared = prepare_sample_record(processor, row, args.media_dir, seq_length=seq_length)
            prepare_seconds += time.perf_counter() - prepare_started
            started = time.perf_counter()
            record = forward_and_capture_batch(
                model, [prepared], capture_layers, image_token_id, dtype,
                merge_size=merge_size, hidden_capture="selected",
                borrowed_visual_layers=borrowed_layers,
            )[0]
            runtime.synchronize(device)
            seconds = round(time.perf_counter() - started, 4)
            record.update(prepared["meta"])
            peak = runtime.max_memory_allocated(device)

            if record["n_image_tokens"] != record["n_image_tokens_expected"]:
                raise RuntimeError(f"Image token count mismatch for {sample_id}")
            if record["position3"].shape != (3, record["input_ids"].numel()):
                raise RuntimeError(f"MRoPE positions do not cover the full sequence for {sample_id}")
            if record["text_hidden"].shape != (record["text_positions"].numel(), input_width):
                raise RuntimeError(f"Text hidden taps have the wrong shape for {sample_id}")
            if set(record["visual_kv"]) != set(borrowed_layers):
                raise RuntimeError(f"Borrowed K/V layers are incomplete for {sample_id}")
            key, value = record["visual_kv"][borrowed_layers[0]]
            expected_visual = (record["visual_positions"].numel(),) + tuple(key.shape[1:])
            if key.shape != expected_visual or value.shape != expected_visual:
                raise RuntimeError(f"Borrowed K/V do not cover the image rows for {sample_id}")
            if not torch.isfinite(record["text_hidden"]).all() or any(
                not torch.isfinite(tensor).all()
                for pair in record["visual_kv"].values() for tensor in pair
            ):
                raise RuntimeError(f"Capture produced non-finite tensors for {sample_id}")

            summary = capture_summary_row(record, seconds, peak)
            sample_reports.append(summary)
            print(json.dumps({key: summary[key] for key in (
                "sample_id", "seq_tokens", "image_tokens", "capture_seconds")}), flush=True)

            if args.summary_only:
                continue
            sample_dir = samples_root / f"sample-{number:05d}"
            sample_dir.mkdir()
            try:
                os.link(head_path, sample_dir / "target_head.pt")
            except OSError:
                shutil.copyfile(head_path, sample_dir / "target_head.pt")
            write_borrowed_feature_sample(sample_dir, record, {
                "identity": identity_from_contract(contract),
                "capture_layer_ids": capture_layers,
                "borrowed_layer_ids": borrowed_layers,
                "hidden_size": hidden_size,
                "storage_dtype": str(dtype).removeprefix("torch."),
                "visual_token_ids": [image_token_id],
            }, visual_shards=args.visual_shards)
            sample_dirs.append(sample_dir)

    runtime.synchronize(device)
    readings["capture_loop"] = {
        "seconds": round(time.perf_counter() - loop_started, 4),
        "peak_allocated_bytes": runtime.max_memory_allocated(device),
    }
    report = {
        "artifact": "q3vl8b-borrowed-images-v1",
        "contract": str(args.contract),
        "data": str(args.data),
        "device": runtime.device_name(device),
        "dtype": str(dtype).removeprefix("torch."),
        "model_fingerprint": contract["target"]["model_fingerprint"],
        "capture_layer_ids": capture_layers,
        "borrowed_layer_ids": borrowed_layers,
        "visual_token_ids": [image_token_id],
        "visual_shards": args.visual_shards,
        "hidden_size": hidden_size,
        "text_hidden_width": input_width,
        "seq_length": seq_length,
        "scan": scan,
        "num_samples": len(sample_reports),
        "samples": sample_reports,
        "timing": readings,
        "prepare_seconds_total": round(prepare_seconds, 4),
        "torch": str(torch.__version__),
        "summary_only": bool(args.summary_only),
    }
    if sample_reports:
        report.update(
            image_tokens_min=min(item["image_tokens"] for item in sample_reports),
            image_tokens_max=max(item["image_tokens"] for item in sample_reports),
            seq_tokens_min=min(item["seq_tokens"] for item in sample_reports),
            seq_tokens_max=max(item["seq_tokens"] for item in sample_reports),
            capture_seconds_mean=round(
                sum(item["capture_seconds"] for item in sample_reports) / len(sample_reports), 4),
            peak_allocated_bytes_max=max(
                (item["peak_allocated_bytes"] or 0) for item in sample_reports) or None,
        )
    if not args.summary_only:
        combined = out / "features"
        combine_borrowed_feature_stores(combined, sample_dirs)
        data = BorrowedFeatureDataset(combined)
        if len(data) != len(sample_reports):
            raise RuntimeError("Combined borrowed store lost samples.")
        report.update(features=str(combined), features_digest=data.digest,
                      features_num_samples=len(data))
        for sample_dir in sample_dirs:
            shutil.rmtree(sample_dir)
        samples_root.rmdir()
    shutil.rmtree(head_dir)
    write_json(out / "capture_summary.json", report)
    print(json.dumps({key: report[key] for key in (
        "num_samples", "device", "image_tokens_min", "image_tokens_max",
        "capture_seconds_mean", "peak_allocated_bytes_max") if key in report}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="regenerated target_data.jsonl")
    parser.add_argument("--media-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--stride", type=int, default=512, help="scan every Nth line")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seq-length", type=int, default=2048)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--storage-dtype", choices=("bfloat16", "float16"),
                        help="defaults to capture.dtype from the config")
    parser.add_argument("--borrowed-visual-layers", type=int, nargs=3, default=[17, 25, 33])
    parser.add_argument("--visual-shards", type=int, default=8)
    parser.add_argument("--summary-only", action="store_true",
                        help="measure only; write the summary without feature shards")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.limit < 1 or args.stride < 1 or args.seq_length < 16:
        parser.error("--limit and --stride must be positive and --seq-length at least 16.")
    run_capture(args)


if __name__ == "__main__":
    main()
