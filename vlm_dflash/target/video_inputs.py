"""Native Qwen3-VL video inputs for feature capture, continuation and evaluation."""

from __future__ import annotations

import gzip
import math
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import RLock, get_ident
from unittest.mock import patch

import numpy as np
import torch
from transformers.video_utils import VideoMetadata

from .prompts import render_conversation
from ..utils import read_json, read_jsonl, sha256_file, sha256_json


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
    if Path(frame_path).suffix == ".gz":
        # LongVALE records the identity of the uncompressed NumPy payload.
        with gzip.open(frame_path, "rb") as compressed:
            payload = compressed.read()
        frames_sha256 = sha256(payload).hexdigest()
        frames = np.load(BytesIO(payload), allow_pickle=False)
        del payload
    else:
        frames = np.load(frame_path, mmap_mode="r", allow_pickle=False)
        frames_sha256 = sha256_file(frame_path)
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


def load_video_panel(path: Path):
    """Bind the panel and its small manifests in input order for exact resume."""
    panel = read_jsonl(path)
    if not panel:
        raise ValueError("The native video panel is empty.")
    ids, rows, sources = set(), [], []
    for row in panel:
        required = ("id", "frames", "media_metadata", "capture_summary")
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip()
                                            for key in required):
            raise ValueError("Video panel rows require nonempty id, frames, media_metadata and capture_summary.")
        name = row["id"]
        if name in ids:
            raise ValueError(f"Duplicate native video panel ID {name!r}.")
        ids.add(name)
        frames, media, capture = ((path.parent / row[key]).resolve() for key in required[1:])
        reference = read_json(capture)
        if not frames.is_file():
            raise FileNotFoundError(frames)
        sources.append({"id": name, "media_sha256": sha256_file(media), "capture_sha256": sha256_file(capture)})
        rows.append({"id": name, "frames": frames, "media_metadata": media, "capture_summary": capture,
                     "reference": reference})
    # Each capture records the expected frame-file hash. Preparation checks
    # the actual bytes before consuming any reference.
    return rows, sha256_json({"panel_sha256": sha256_file(path), "sources": sources})


def prepare_video_reference(processor, model, row, *, identity):
    """Recreate native processor inputs from a verified capture and recorded answer."""
    ref = row["reference"]
    if ref["model_fingerprint"] != identity["model_fingerprint"]:
        raise ValueError("The native video capture belongs to a different target.")
    captured = ref["source"]
    pixels, metadata, source = read_sampled_video(row["frames"], row["media_metadata"], captured["selected_frames"])
    source_keys = ("sample_id", "video_sha256", "frames_sha256", "source_frame_indices", "timestamps_seconds")
    if any(source[key] != captured[key] for key in source_keys):
        raise ValueError("Native video frames, identity or sampled clock differ from the capture.")
    inputs = dict(encode_video(processor, pixels, metadata, ref["question"]))
    prompt = inputs["input_ids"][0]
    config = model.config
    if (prompt.numel() != ref["prompt_tokens"] or sha256_json(prompt.tolist()) != ref["prompt_ids_sha256"]
            or inputs["video_grid_thw"].tolist() != ref["video_grid_thw"]
            or int(prompt.eq(config.video_token_id).sum()) != ref["video_tokens"]):
        raise ValueError("Native video processor inputs differ from the reference capture.")
    answer = ref["answer_ids"]
    media_tokens = {config.image_token_id, config.video_token_id}
    if (len(answer) < 2 or any(type(token) is not int or not 0 <= token < config.text_config.vocab_size
                              or token in media_tokens for token in answer)):
        raise ValueError("The native video reference needs text answer tokens in the target vocabulary.")
    full = torch.cat((prompt, prompt.new_tensor(answer)))
    if full.numel() != ref["sequence_tokens"] or full.numel() > config.text_config.max_position_embeddings:
        raise ValueError("Native reference sequence length differs from the capture or exceeds target context.")
    return {
        "inputs": inputs,
        "full_ids": full,
        "meta": {"loss_mask": torch.arange(full.numel()) >= prompt.numel(), "video_tokens": ref["video_tokens"]},
    }
