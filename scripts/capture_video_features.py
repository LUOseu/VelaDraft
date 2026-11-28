#!/usr/bin/env python3
"""Capture one native Qwen3-VL video into the offline training feature store."""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from threading import RLock, get_ident
from unittest.mock import patch

import numpy as np
import torch
from transformers.video_utils import VideoMetadata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash import runtime
from vlm_dflash.config import load_config
from vlm_dflash.contract import contract_capture_layer_ids
from vlm_dflash.provenance import identity_from_contract
from vlm_dflash.target.capture import save_target_head
from vlm_dflash.target.load import load_target
from vlm_dflash.target.prompts import render_conversation
from vlm_dflash.target.sample_capture import forward_and_capture, storage_dtype
from vlm_dflash.utils import read_json, sha256_file, sha256_json, write_json, write_jsonl


_vision_rope_patch_lock = RLock()


@contextmanager
def chunked_vision_rope(chunk_rows: int):
    """Run the native elementwise vision RoPE on bounded row ranges."""
    if chunk_rows < 1:
        yield
        return
    from transformers.models.qwen3_vl import modeling_qwen3_vl as hf

    with _vision_rope_patch_lock:
        original = hf.apply_rotary_pos_emb_vision
        owner = get_ident()

        def apply(q, k, cos, sin):
            if len(q) <= chunk_rows or get_ident() != owner:
                return original(q, k, cos, sin)
            q_out, k_out = torch.empty_like(q), torch.empty_like(k)
            for start in range(0, len(q), chunk_rows):
                rows = slice(start, start + chunk_rows)
                q_part, k_part = original(q[rows], k[rows], cos[rows], sin[rows])
                q_out[rows].copy_(q_part)
                k_out[rows].copy_(k_part)
            return q_out, k_out

        with patch.object(hf, "apply_rotary_pos_emb_vision", apply):
            yield


def read_sampled_video(frame_path, meta_path, frame_count=None):
    """Read decoded uint8 RGB frames and preserve their video presentation times."""
    media = read_json(meta_path)
    frames = np.load(frame_path, mmap_mode="r", allow_pickle=False)
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8 or not all(frames.shape):
        raise ValueError("Frames must be a uint8 RGB NumPy array with shape [frames, height, width, 3].")
    total, height, width, _ = frames.shape
    n = total if frame_count is None else frame_count
    if n < 2 or n > total:
        raise ValueError(f"Requested {n} frames from a decoded array with {total}; select between 2 and {total}.")
    if not isinstance(media.get("sample_id"), str) or not media["sample_id"].strip():
        raise ValueError("Media metadata must contain a nonempty sample_id.")
    digest = media.get("video_sha256", "")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Media metadata must contain the source video's SHA-256.")
    duration = float(media["duration_seconds"])
    timestamp = np.asarray(media["timestamps_seconds"], dtype=np.float64)
    indices = media["source_frame_indices"]
    if (not math.isfinite(duration) or duration <= 0 or timestamp.shape != (total,)
            or not np.isfinite(timestamp).all() or timestamp[0] < 0 or timestamp[-1] > duration
            or (np.diff(timestamp) <= 0).any()):
        raise ValueError("Each decoded frame needs one finite, strictly increasing video timestamp.")
    if (len(indices) != total or any(type(idx) is not int or idx < 0 for idx in indices)
            or any(left >= right for left, right in zip(indices, indices[1:]))):
        raise ValueError("Each decoded frame needs one increasing source frame index.")
    offsets = np.linspace(0, total - 1, n).round().astype(np.int64)
    selected = torch.from_numpy(frames[offsets]).permute(0, 3, 1, 2)
    times = timestamp[offsets]
    # The native processor obtains presentation times as indices / fps.
    # Encode PTS using millisecond ticks so variable frame-rate videos keep their timestamps.
    ticks = np.rint(times * 1000).astype(np.int64).tolist()
    video_meta = VideoMetadata(
        total_num_frames=math.ceil(duration * 1000) + 1, fps=1000.0, width=width, height=height,
        duration=duration, frames_indices=ticks, video_backend="predecoded_rgb",
    )
    frames_sha256 = sha256_file(frame_path)
    if media.get("frames_sha256", frames_sha256) != frames_sha256:
        raise ValueError("Decoded frames do not match the SHA-256 in media metadata.")
    source = {**media, "frames_sha256": frames_sha256, "decoded_frames": total, "selected_frames": n,
              "source_frame_indices": [indices[i] for i in offsets], "timestamps_seconds": times.tolist()}
    return selected, video_meta, source


def encode_video(processor, pixels, video_meta, question):
    vp = processor.video_processor
    align = vp.patch_size * vp.merge_size
    if pixels.size(0) % vp.temporal_patch_size or any(side % align for side in pixels.shape[-2:]):
        raise ValueError("Predecoded frames must align to the model's native temporal and spatial patch sizes.")
    text = render_conversation(processor, [{
        "role": "user",
        "content": [{"type": "video"}, {"type": "text", "text": question}],
    }], add_generation_prompt=True)
    return processor(
        text=[text], videos=[pixels], video_metadata=[video_meta],
        do_resize=False, do_sample_frames=False, return_tensors="pt",
    )


@contextmanager
def measured_phase(readings, name, device):
    runtime.synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    yield
    runtime.synchronize(device)
    readings[name] = {
        "seconds": time.perf_counter() - started,
        "peak_allocated_bytes": runtime.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
    }


def put_target_head(model, out, dtype, contract, old_head):
    if old_head is None:
        return save_target_head(model, out, dtype, contract)
    saved = torch.load(old_head, map_location="cpu", mmap=True, weights_only=True)
    tied = contract["head"]["tie_word_embeddings"]
    expected_shape = tuple(model.get_input_embeddings().weight.shape)
    names = ["embed_tokens"] if tied else ["embed_tokens", "lm_head"]
    if (saved.get("model_fingerprint") != contract["target"]["model_fingerprint"]
            or saved.get("tie_word_embeddings") != tied
            or any(name not in saved or saved[name].shape != expected_shape or saved[name].dtype != dtype
                   for name in names)):
        raise ValueError("The reused target head must match the capture contract, dimensions and dtype.")
    dest = out / "target_head.pt"
    try:
        os.link(old_head, dest)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copyfile(old_head, dest)
    return not tied


@contextmanager
def staged_capture_output(out):
    """Publish a completed capture directory in one rename."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as stage:
        store = Path(stage) / "store"
        store.mkdir()
        yield store
        store.rename(out)


def write_store(out, record, model, dtype, contract, layers, report, old_head):
    with staged_capture_output(out) as store:
        feature_dir = store / "features"
        feature_dir.mkdir()
        has_head = put_target_head(model, feature_dir, dtype, contract, old_head)
        shard_name = "shard_000.pt"
        torch.save({"samples": [record]}, feature_dir / shard_name)
        length = record["input_ids"].numel()
        write_jsonl(feature_dir / "index.jsonl", [{
            "sample_id": record["sample_id"], "shard": shard_name, "shard_index": 0,
            "seq_len": length, "prompt_len": record["prompt_len"], "answer_len": record["answer_len"],
            "image_span": list(record["image_span"]), "n_image_tokens": 0,
            "n_video_tokens": record["n_video_tokens"], "video_spans": record["video_spans"],
        }])
        write_json(feature_dir / "manifest.json", {
            "format": "vlm-dflash-features-v1", "schema_version": 2, "identity": identity_from_contract(contract),
            "seq_length": length, "storage_dtype": str(dtype).removeprefix("torch."), "num_samples": 1,
            "num_truncated": 0, "num_multi_turn": 0, "draft_layer_ids": layers, "capture_layer_ids": layers,
            "hidden_size": contract["text"]["hidden_size"], "hidden_layout": "concat_capture_layers",
            "tie_word_embeddings": not has_head, "lm_head_saved": has_head,
            "stores_final_hidden": "final_hidden" in record, "visual_token_ids": [report["video_token_id"]],
            "modality": "video", "source": report["source"], "seq_len_stats": {
                "min": length, "max": length, "mean": float(length),
            },
        })
        report["shard_size_bytes"] = (feature_dir / shard_name).stat().st_size
        report["target_head_sha256"] = sha256_file(feature_dir / "target_head.pt")
        write_json(store / "capture_summary.json", report)


@torch.inference_mode()
def capture(args):
    cfg = load_config(args.config)
    contract = read_json(args.contract)
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("The native video capture entry supports CPU and CUDA.")
    if args.out.exists():
        raise FileExistsError(args.out)
    readings = {}
    with measured_phase(readings, "read_decoded_frames", device):
        pixels, media, source = read_sampled_video(args.frames, args.media_metadata, args.frame_count)
    with measured_phase(readings, "load_model", device):
        model, processor = load_target(cfg, contract, device=str(device))
    if model.config.model_type != "qwen3_vl":
        raise ValueError("Capture native video with a Qwen3-VL target contract.")
    dtype = storage_dtype(cfg.get("capture", {}).get("dtype", "bfloat16"))
    video_id = model.config.video_token_id
    image_id = contract["tokens"]["image_token_id"]
    with measured_phase(readings, "encode_video", device):
        inputs = encode_video(processor, pixels, media, args.question)
        grid = inputs["video_grid_thw"].tolist()
        video_mask = inputs["input_ids"].eq(video_id)
        expected = math.prod(grid[0]) // processor.video_processor.merge_size ** 2
        if len(grid) != 1 or int(video_mask.sum()) != expected or not torch.equal(
            video_mask, inputs["mm_token_type_ids"].ne(0)
        ):
            raise ValueError("The native video grid, token IDs and token-type map disagree.")
    del pixels
    prompt_tokens = inputs["input_ids"].shape[1]
    model_fingerprint = contract["target"]["model_fingerprint"]
    if args.reference is None:
        with measured_phase(readings, "generate_reference", device):
            generated = model.generate(
                **{key: inputs[key].to(device) for key in (
                    "input_ids", "attention_mask", "pixel_values_videos", "video_grid_thw", "mm_token_type_ids",
                )},
                do_sample=False, use_cache=True, return_dict_in_generate=False,
                min_new_tokens=min(24, args.new_tokens), max_new_tokens=args.new_tokens,
            )
            answer = generated[0, prompt_tokens:].cpu()
        del generated
    else:
        reference = read_json(args.reference)
        if (reference["model_fingerprint"] != model_fingerprint or reference["question"] != args.question
                or reference["source"]["video_sha256"] != source["video_sha256"]):
            raise ValueError("The reference must come from the same target, question and source video.")
        answer = torch.tensor(reference["answer_ids"], dtype=torch.long)
    if answer.ndim != 1 or answer.numel() < 2 or not bool(
        ((answer >= 0) & (answer < contract["text"]["vocab_size"]) & (answer != video_id) & (answer != image_id)).all()
    ):
        raise ValueError("The teacher must provide at least two vocabulary tokens outside the visual placeholders.")
    full_ids = torch.cat((inputs["input_ids"][0], answer))
    max_positions = model.config.text_config.max_position_embeddings
    if full_ids.numel() > max_positions:
        raise ValueError(f"Native input length {full_ids.numel()} exceeds target context {max_positions}.")
    layers = contract_capture_layer_ids(contract)
    with measured_phase(readings, "capture_features", device), chunked_vision_rope(args.vision_rope_chunk_rows):
        record = forward_and_capture(
            model, inputs, full_ids, layers, image_id, dtype,
            merge_size=processor.video_processor.merge_size, store_final_hidden=args.store_final_hidden,
            tokenizer=processor.tokenizer, hidden_capture=args.hidden_capture,
        )
    record.update(
        sample_id=source["sample_id"], prompt_len=prompt_tokens, answer_len=answer.numel(),
        loss_mask=torch.arange(full_ids.numel()) >= prompt_tokens, truncated=False,
    )
    if record["n_video_tokens"] != expected or record["position3"].shape != (3, full_ids.numel()):
        raise RuntimeError("Capture has inconsistent video geometry or 3-axis MRoPE positions.")
    if not torch.isfinite(record["hidden"]).all():
        raise RuntimeError("Video feature capture produced non-finite features.")
    # Hash the original storage bytes without converting BF16 or making a
    # second full host copy of a long-context feature tensor.
    hidden_bytes = memoryview(record["hidden"].contiguous().view(torch.uint8).numpy())
    report = {
        "source": source, "model_fingerprint": model_fingerprint, "question": args.question,
        "video_token_id": video_id, "video_grid_thw": grid, "video_tokens": expected,
        "video_span_count": len(record["video_spans"]), "sequence_tokens": full_ids.numel(),
        "prompt_tokens": prompt_tokens, "answer_ids": answer.tolist(), "capture_layers": layers,
        "hidden_capture": args.hidden_capture, "hidden_shape": list(record["hidden"].shape),
        "vision_rope_chunk_rows": args.vision_rope_chunk_rows,
        "hidden_dtype": str(record["hidden"].dtype),
        "hidden_sha256": hashlib.sha256(hidden_bytes).hexdigest(),
        "teacher_answer_source": "this_input" if args.reference is None else sha256_file(args.reference),
        "prompt_ids_sha256": sha256_json(inputs["input_ids"][0].tolist()),
        "position3_sha256": hashlib.sha256(record["position3"].contiguous().numpy().tobytes()).hexdigest(),
        "mrope_axis_ranges": [[int(axis.min()), int(axis.max())] for axis in record["position3"]],
        "timing": readings, "torch": str(torch.__version__), "device": runtime.device_name(device),
    }
    if args.summary_only:
        with staged_capture_output(args.out) as store:
            write_json(store / "capture_summary.json", report)
    else:
        write_store(args.out, record, model, dtype, contract, layers, report, args.target_head)
    print(json.dumps({key: report[key] for key in ("video_tokens", "sequence_tokens", "video_span_count", "timing")}),
          flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True, help="Decoded RGB frame array in NumPy .npy format.")
    parser.add_argument("--media-metadata", type=Path, required=True, help="Source video identity, frame indices and PTS.")
    parser.add_argument("--frame-count", type=int, help="Use an evenly spaced subset of the decoded frames.")
    parser.add_argument("--question", required=True)
    parser.add_argument("--new-tokens", type=int, default=48)
    parser.add_argument("--reference", type=Path, help="Previous capture_summary.json for paired feature-only timing.")
    parser.add_argument("--target-head", type=Path, help="Reuse the same target's compatible offline target_head.pt.")
    parser.add_argument("--store-final-hidden", action="store_true")
    parser.add_argument("--hidden-capture", choices=("all", "selected"), default="selected",
                        help="Retain only requested native hidden states, or use HF's all-layer reference.")
    parser.add_argument("--summary-only", action="store_true",
                        help="Measure and hash the captured tensors without writing feature shards.")
    parser.add_argument("--vision-rope-chunk-rows", type=int, default=0,
                        help="Partition native vision Q/K rotation by row. Zero keeps the original operator call.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.new_tokens < 2 or not args.question.strip():
        parser.error("Use a nonempty video question and allow at least two new tokens.")
    if args.vision_rope_chunk_rows < 0:
        parser.error("--vision-rope-chunk-rows must be nonnegative.")
    capture(args)


if __name__ == "__main__":
    main()
