#!/usr/bin/env python3
"""Stage and verify scaled P0 image cohorts and native video feature stores."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import errno
from functools import cache
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vlm_dflash.config import load_config
from vlm_dflash.data.sharegpt import load_sharegpt, row_image_names, row_image_paths, row_is_multi_turn
from vlm_dflash.provenance import identity_from_contract
from vlm_dflash.utils import read_json, read_jsonl, sha256_file, sha256_json, write_json, write_jsonl

PANELS = ("ocrbench", "chartqa", "allava")
TIERS = {"32k": (32_768, 65_536), "64k": (65_536, 131_072), "128k": (131_072, 262_144)}
MIN_TRAIN = 10_000
MIN_PANEL = 100
FORMAT = "vela-p0-assets-v1"
G0_TRAIN_SOURCE_FORMAT = "vela-g0-public-training-input-v1"
REGEN_ROWS = "regen/target_data.jsonl"
REGEN_STATS = "regen/regen_stats.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def fresh_digest():
    # Use a local cache per read/verify operation. Hardlinked target heads are read once.
    digests = {}

    def digest(path):
        info = path.stat()
        key = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        if key not in digests:
            digests[key] = sha256_file(path)
        return digests[key]

    return digest


def file_record(path, digest):
    require(path.is_file() and path.stat().st_size > 0, f"Missing or empty file: {path}")
    return {"sha256": digest(path), "bytes": path.stat().st_size}


def target_key(identity):
    result = tuple(identity.get(key) for key in ("model_fingerprint", "processor_fingerprint"))
    require(all(map(is_sha256, result)), "Missing target model or processor fingerprint.")
    return result


def image_target_key(identity):
    return (*target_key(identity), identity.get("image_min_pixels"), identity.get("image_max_pixels"),
            identity.get("chat_template_kwargs") or {})


def check_campaign_target(identity, config, contract):
    if contract is not None:
        require(image_target_key(identity) == image_target_key(identity_from_contract(contract)),
                "The campaign contract target or preprocessing differs from the native regeneration identity.")
    if config is not None and "target" in config:
        target = config["target"]
        image_bounds = ("image_min_pixels", "image_max_pixels")
        require((target.get("chat_template_kwargs") or {}) == (identity.get("chat_template_kwargs") or {})
                and all(target.get(bound) is None or target[bound] == identity.get(bound) for bound in image_bounds),
                "The campaign config preprocessing differs from the native regeneration identity.")


def rgb_digest(image):
    rgb = image.convert("RGB")
    return hashlib.sha256(f"{rgb.width}x{rgb.height}:RGB:".encode() + rgb.tobytes()).hexdigest()


def image_reader(digest):
    @cache
    def inspect(path):
        with Image.open(path) as image:
            raw = rgb_digest(image)
            oriented = rgb_digest(ImageOps.exif_transpose(image)) if image.getexif().get(274, 1) != 1 else raw
        return {"bytes_sha256": digest(path), "rgb_sha256": raw, "pixels_sha256": oriented}

    return inspect


def unique_ids(rows, label):
    by_id = {}
    for row in rows:
        sample_id = row.get("id")
        require(type(sample_id) in (str, int) and sample_id != "", f"{label} contains an invalid sample ID.")
        require(sample_id not in by_id, f"{label} contains duplicate sample ID {sample_id!r}.")
        by_id[sample_id] = row
    return by_id


def token_ids(ids):
    return isinstance(ids, list) and bool(ids) and all(type(token) is int and token >= 0 for token in ids)


def check_regen(row, seq_length):
    regen = row.get("regen") or {}
    if row_is_multi_turn(row):
        full, turns, spans = (regen.get(k) for k in ("full_ids", "turns", "answer_spans"))
        require(token_ids(full) and turns and spans and len(turns) == len(spans),
                f"Invalid multi-turn regeneration for {row['id']!r}.")
        previous_end = 0
        for turn, (start, end) in zip(turns, spans, strict=True):
            prompt, answer = turn.get("prompt_ids"), turn.get("answer_ids")
            require(token_ids(prompt) and token_ids(answer) and previous_end <= start < end <= len(full)
                    and len(prompt) == start and full[:start] == prompt and full[start:end] == answer,
                    f"Invalid regenerated token span for {row['id']!r}.")
            previous_end = end
        return spans[-1][0] + 8 <= seq_length
    prompt, answer = regen.get("prompt_ids"), regen.get("answer_ids")
    require(token_ids(prompt) and token_ids(answer), f"Invalid regenerated token IDs for {row['id']!r}.")
    return len(prompt) + 8 <= seq_length


def questions(row):
    return [turn.get("value") for turn in row.get("conversations", []) if turn.get("from") in ("human", "user")]


def source_coverage(rows):
    labels = [" ".join(str(row.get(key, "")) for key in ("dataset", "source", "id")).lower() for row in rows]
    return {"ocr": sum(any(hint in label for hint in ("ocr", "textvqa", "docvqa", "infovqa")) for label in labels),
            "chart": sum("chart" in label for label in labels)}


@dataclass
class Candidate:
    row: dict
    media: Path
    source: int
    source_row: int
    original: dict | None = None
    reference: dict | None = None
    image_sha256s: list[str] | None = None
    lineage_images: list[dict] | None = None


def load_training(roots, digest, regenerated=True):
    candidates, receipts, identity = [], [], None
    for root in roots:
        root = root.resolve()
        raw_path, meta_path = root / "data/data.jsonl", root / "data/meta.json"
        originals, media = load_sharegpt(raw_path, meta_path)
        raw = unique_ids(originals, raw_path)
        filenames = ["data/data.jsonl", "data/meta.json"]
        source_path = root / "source_manifest.json"
        if source_path.is_file():
            source_manifest = read_json(source_path)
            if source_manifest.get("format") == G0_TRAIN_SOURCE_FORMAT:
                require(source_manifest.get("split") == "train" and source_manifest.get("selected") == len(raw),
                        f"Pinned training source coverage changed in {root}.")
                for name in (*filenames, "lineage.jsonl"):
                    require(source_manifest["files"].get(name) == file_record(root / name, digest),
                            f"Pinned training source file changed: {root / name}")
                filenames.append(source_path.name)
        prepared = {}
        data_manifest = root / "data/manifest.json"
        if data_manifest.is_file():
            filenames.append("data/manifest.json")
            details = read_json(data_manifest)
            if "rows_sha256" in details and "num_train" in details:
                records = details["rows"]
                if "slice_of" not in details:  # The native chunker retains the parent manifest digest.
                    require(details["rows_sha256"] == sha256_json(records), f"Prepared media manifest changed: {data_manifest}")
                prepared = unique_ids([item for item in records if item.get("split") == "train"], data_manifest)
                require(set(prepared) == set(raw), f"Prepared media manifest IDs differ in {root}.")
        lineage_path = root / "lineage.jsonl"
        lineage = {}
        if lineage_path.is_file():
            filenames.append("lineage.jsonl")
            lineage = unique_ids(read_jsonl(lineage_path), lineage_path)
            require(set(lineage) == set(raw), f"Training image lineage IDs differ in {root}.")
        rows = originals
        if regenerated:
            provenance = root / "provenance.json"
            require(provenance.is_file(), f"Missing regen provenance in {root}.")
            entry = read_json(provenance).get("stages", {}).get("regen", {})
            require(entry.get("code") in ("vlm_dflash.target.regen.run_regen",
                                         "vlm_dflash.target.regen.run_regen (chunked merge)"),
                    f"Missing native regen provenance in {root}.")
            current_identity = entry.get("identity", {})
            key = image_target_key(current_identity)
            require(identity is None or key == image_target_key(identity),
                    f"Training regeneration target identity differs in {root}.")
            identity = identity or current_identity
            rows_path = root / REGEN_ROWS
            rows = read_jsonl(rows_path)
            unique_ids(rows, rows_path)
            stats = read_json(root / REGEN_STATS)
            kept = stats.get("num_kept")
            require(stats == entry.get("stats") and stats.get("greedy") is True
                    and type(kept) is int and len(rows) <= kept
                    and stats.get("num_input") == kept + stats.get("num_skipped", -1)
                    and stats["num_input"] <= len(raw), f"Inconsistent native regen provenance in {root}.")
            if kept != len(rows):
                full_name, freeze_name = "regen/target_data_all.jsonl", "regen/freeze_record.json"
                archive_path, freeze_path = root / full_name, root / freeze_name
                freeze = read_json(freeze_path)
                require(freeze.get("num_kept_total") == kept and freeze.get("num_frozen") == len(rows)
                        and freeze.get("num_dropped_excess") == kept - len(rows)
                        and freeze.get("target_data_all_sha256") == digest(archive_path)
                        and freeze.get("frozen_file_sha256") == digest(rows_path),
                        f"Regeneration freeze receipt differs from the archived artifacts in {root}.")
                archived = unique_ids(read_jsonl(archive_path), archive_path)
                require(len(archived) == kept and all(archived.get(row["id"]) == row for row in rows),
                        f"The frozen rows differ from the native regeneration archive in {root}.")
                filenames += [full_name, freeze_name]
            filenames += [REGEN_ROWS, REGEN_STATS, "provenance.json"]
            filenames += [name for name in ("regen/skipped.jsonl", "regen/stage_manifest.json", "config.json", "contract.json")
                          if (root / name).is_file() and (root / name).stat().st_size > 0]
        meta = read_json(meta_path)
        for index, row in enumerate(rows):
            original = raw.get(row["id"])
            require(original is not None and row_image_names(original) == row_image_names(row)
                    and questions(original) == questions(row), f"Regen row {row['id']!r} does not match its input in {root}.")
            labels = {key: original.get(key) or row.get(key) or meta.get(key)
                      for key in ("source", "dataset") if original.get(key) or row.get(key) or meta.get(key)}
            expected = prepared.get(row["id"], {})
            hashes = expected.get("image_sha256_list") or ([expected["image_sha256"]] if "image_sha256" in expected else None)
            images = lineage.get(row["id"], {}).get("images")
            require(images is None or [image["name"] for image in images] == row_image_names(row),
                    f"Training image lineage names differ for {row['id']!r}.")
            candidates.append(Candidate({**row, **labels}, media, len(receipts), index, {**original, **labels},
                                        image_sha256s=hashes, lineage_images=images))
        receipts.append({"path": str(root), "rows": len(rows),
                         "files": {name: file_record(root / name, digest) for name in filenames}})
    return candidates, receipts, identity


def load_panel(root, name, digest):
    root = root.resolve()
    if (root / "data/val.jsonl").is_file():
        row_path, meta_path = root / "data/val.jsonl", root / "data/meta.json"
        rows, media = load_sharegpt(row_path, meta_path)
        reference_path = root / "data/references.jsonl"
    elif (root / "panel.jsonl").is_file():
        row_path, meta_path = root / "panel.jsonl", root / "meta.json"
        rows, media = load_sharegpt(row_path, meta_path)
        reference_path = root / "references.jsonl"
    elif name == "chartqa" and (root / "chartqa_v2_prompts.jsonl").is_file():
        row_path, meta_path = root / "chartqa_v2_prompts.jsonl", root / "manifest.json"
        rows, media = read_jsonl(row_path), root / "images"
        reference_path = root / "chartqa_v2_targets.jsonl"
    else:
        raise FileNotFoundError(f"No {name} validation JSONL in {root}.")
    unique_ids(rows, row_path)
    files = [row_path]
    if meta_path.is_file():
        meta = read_json(meta_path)
        files.append(meta_path)
        if "panel_sha256" in meta:
            require(meta["panel_sha256"] == digest(row_path), f"Panel rows changed: {row_path}")
        if "references_sha256" in meta:
            require(meta["references_sha256"] == digest(reference_path), f"Panel references changed: {reference_path}")
    else:
        meta = {"source": "ChartQA frozen test export"}
    references = {}
    if reference_path.is_file():
        references = unique_ids(read_jsonl(reference_path), reference_path)
        require(set(references) == {row["id"] for row in rows}, f"Panel/reference IDs differ in {root}.")
        files.append(reference_path)
    candidates = []
    expected_media = unique_ids(meta.get("samples", []), meta_path)
    if expected_media:
        require(set(expected_media) == {row["id"] for row in rows}, f"Panel/media provenance IDs differ in {root}.")
    inherited = root / "panel_manifest.json"
    if inherited.is_file():
        previous = read_json(inherited)
        require(previous.get("panel") == name and previous.get("format") == FORMAT,
                f"Incorrect panel provenance in {inherited}.")
        files.append(inherited)
        for relative, info in previous["files"].items():
            path = root / relative
            require(path.stat().st_size == info["bytes"] and digest(path) == info["sha256"],
                    f"Staged panel file changed: {path}")
    lineage_path = root / "lineage.jsonl"
    lineage = {}
    if lineage_path.is_file():
        lineage = unique_ids(read_jsonl(lineage_path), lineage_path)
        require(set(lineage) == {row["id"] for row in rows}, f"Panel lineage IDs differ in {root}.")
        files.append(lineage_path)
    for index, row in enumerate(rows):
        require(any(isinstance(text, str) and text.replace("<image>", "").strip() for text in questions(row)),
                f"Missing question for {name} row {row['id']!r}.")
        reference = references.get(row["id"])
        digests = {record["image_sha256"] for record in (reference, expected_media.get(row["id"]))
                   if record and "image_sha256" in record}
        require(len(digests) <= 1 and all(map(is_sha256, digests)),
                f"Inconsistent source image digest for {row['id']!r}.")
        entry = lineage.get(row["id"])
        if entry:
            require(entry["row_sha256"] == sha256_json(row)
                    and row_image_names(row) == [image["name"] for image in entry["images"]],
                    f"Staged panel row or image names changed: {row['id']!r}.")
        candidates.append(Candidate(row, media, 0, index, reference=reference,
                                    image_sha256s=list(digests) if digests else None,
                                    lineage_images=entry["images"] if entry else None))
    receipt = {"path": str(root), "rows": len(rows), "source_metadata": meta,
               "files": {str(path.relative_to(root)): file_record(path, digest) for path in files}}
    return candidates, [receipt]


def select_rows(candidates, images, reserved, seq_length=None):
    selected, ids, local = [], set(), set()
    counts = Counter(input=len(candidates), selected=0, duplicate_id=0, duplicate_image=0, evaluation_overlap=0,
                     no_image=0, prompt_too_long=0)
    for candidate in candidates:
        row = candidate.row
        if not row_image_names(row):
            counts["no_image"] += 1
            continue
        if seq_length is not None and not check_regen(row, seq_length):
            counts["prompt_too_long"] += 1
            continue
        files = [(path.resolve(strict=True), images(path.resolve(strict=True)))
                 for path in row_image_paths(row, candidate.media)]
        per_image = [set(variants.values()) for _, variants in files]
        hashes = set().union(*per_image)
        if candidate.image_sha256s is not None:
            require(candidate.image_sha256s == [image["bytes_sha256"] for _, image in files],
                    f"Source image digest differs for {row['id']!r}.")
        if candidate.lineage_images:
            for (_, image), expected in zip(files, candidate.lineage_images, strict=True):
                require(expected.get("bytes_sha256") == image["bytes_sha256"]
                        and all(expected.get(key, value) == value for key, value in image.items()),
                        f"Panel lineage image digest differs for {row['id']!r}.")
        if hashes & reserved:
            counts["evaluation_overlap"] += 1
        elif hashes & local or sum(map(len, per_image)) != len(hashes):
            counts["duplicate_image"] += 1
        elif row["id"] in ids:
            counts["duplicate_id"] += 1
        else:
            ids.add(row["id"])
            local.update(hashes)
            selected.append((candidate, files))
    counts["selected"] = len(selected)
    return selected, local, dict(counts)


def link(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, path)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.EMLINK, errno.ENOTSUP):
            raise
        path.symlink_to(os.path.relpath(source, path.parent))


@contextmanager
def stage_output(out):
    out = out.parent.resolve() / out.name
    require(not out.exists() and not out.is_symlink(), f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as directory:
        stage = Path(directory)
        yield stage
        require(not out.exists() and not out.is_symlink(), f"Output already exists: {out}")
        stage.rename(out)


def put_rows(root, selected, *, train, regenerated):
    rows, inputs, references, lineage = [], [], [], []
    for candidate, images in selected:
        names, records = [], []
        for original_path, hashes in images:
            filename = hashes["bytes_sha256"] + original_path.suffix.lower()
            link(root / "data/media" / filename, original_path)
            names.append(filename)
            records.append({"name": filename, "source_path": str(original_path), **hashes})
        row = {**candidate.row, "images": names}
        rows.append(row)
        if candidate.original is not None:
            inputs.append({**candidate.original, "images": names})
        if candidate.reference is not None:
            reference = candidate.reference
            if len(names) == 1 and "image" in reference:
                reference = {**reference, "image": names[0]}
            references.append(reference)
        lineage.append({"id": row["id"], "row_sha256": sha256_json(row),
                        "source": candidate.source, "source_row": candidate.source_row, "images": records})
    require(not references or len(references) == len(rows), "Incomplete selected panel references.")
    if train:
        write_jsonl(root / "data/data.jsonl", inputs)
        if regenerated:
            write_jsonl(root / REGEN_ROWS, rows)
    else:
        write_jsonl(root / "data/data.jsonl", [])
        write_jsonl(root / "data/val.jsonl", rows)
        if references:
            write_jsonl(root / "data/references.jsonl", references)
    write_json(root / "data/meta.json", {"media_dir": "media", "workflow": FORMAT})
    write_jsonl(root / "lineage.jsonl", lineage)
    # Some valid empty text splits intentionally have zero bytes.
    paths = sorted(path for path in root.rglob("*") if path.is_file() and path.parent.name != "media")
    return {str(path.relative_to(root)): {"sha256": sha256_file(path), "bytes": path.stat().st_size} for path in paths}


def inspect_video(root, tier, digest=None):
    """Read the native single-video store, matching every retained tensor to its capture report."""
    import torch

    digest = digest or fresh_digest()
    feature = root / "features"
    paths = ["capture_summary.json", "features/manifest.json", "features/index.jsonl", "features/target_head.pt"]
    summary = read_json(root / paths[0])
    manifest = read_json(root / paths[1])
    index = read_jsonl(root / paths[2])
    lo, hi = TIERS[tier]
    video_tokens = summary.get("video_tokens", 0)
    require(type(video_tokens) is int and lo <= video_tokens < hi,
            f"Expected {lo:,}–{hi - 1:,} native video tokens for {tier}, found {video_tokens!r} in {root}.")
    require(manifest.get("format") == "vlm-dflash-features-v1" and manifest.get("schema_version") == 2
            and manifest.get("modality") == "video" and manifest.get("hidden_layout") == "concat_capture_layers"
            and manifest.get("num_samples") == len(index) == 1 and manifest.get("num_truncated") == 0,
            f"Expected a persistent native video feature store in {root}.")
    source = summary.get("source", {})
    model, processor = target_key(manifest.get("identity", {}))
    times, frames = source.get("timestamps_seconds", []), source.get("source_frame_indices", [])
    require(source == manifest.get("source") and source.get("sample_id")
            and len(times) == len(frames) == source.get("selected_frames") and len(frames) >= 2
            and all(type(frame) is int and frame >= 0 for frame in frames)
            and all(isinstance(time, (int, float)) and math.isfinite(time) and time >= 0 for time in times)
            and all(left < right for values in (times, frames) for left, right in zip(values, values[1:]))
            and is_sha256(source.get("video_sha256")) and is_sha256(source.get("frames_sha256")),
            f"Invalid native video media provenance in {root}.")
    layers = manifest.get("capture_layer_ids")
    token = summary.get("video_token_id")
    require(summary.get("model_fingerprint") == model and summary.get("question")
            and layers and layers == summary.get("capture_layers") == manifest["identity"].get("capture_layer_ids")
            and type(token) is int and token >= 0 and [token] == manifest.get("visual_token_ids"),
            f"Capture identity or layer metadata mismatch in {root}.")
    entry = index[0]
    shard_name = entry["shard"]
    require(Path(shard_name).name == shard_name and shard_name.endswith(".pt") and shard_name != "target_head.pt"
            and entry.get("shard_index") == 0, f"Invalid native video shard reference in {root}.")
    shard = feature / shard_name
    require(shard.is_file(), f"Missing video shard: {shard}")
    paths.append(f"features/{shard_name}")
    require(shard.stat().st_size == summary.get("shard_size_bytes"), f"Video shard size differs in {root}.")
    head_path = root / paths[3]
    head_file = file_record(head_path, digest)
    require(head_file["sha256"] == summary.get("target_head_sha256"), f"Saved target head digest differs in {root}.")
    head = torch.load(head_path, map_location="cpu", mmap=True, weights_only=True)
    hidden_size, tied = manifest["hidden_size"], manifest["tie_word_embeddings"]
    embed = head.get("embed_tokens")
    require(head.get("model_fingerprint") == model and head.get("tie_word_embeddings") is tied
            and manifest.get("lm_head_saved") is (not tied)
            and isinstance(embed, torch.Tensor) and embed.ndim == 2 and embed.shape[1] == hidden_size
            and str(embed.dtype) == f"torch.{manifest['storage_dtype']}"
            and (tied or (isinstance(head.get("lm_head"), torch.Tensor)
                          and head["lm_head"].shape == embed.shape and head["lm_head"].dtype == embed.dtype)),
            f"Saved target head identity or shape differs in {root}.")
    samples = torch.load(shard, map_location="cpu", mmap=True, weights_only=True)["samples"]
    require(len(samples) == 1, f"Expected exactly one native video record in {shard}.")
    sample = samples[0]
    ids, hidden, pos, mask = (sample[key] for key in ("input_ids", "hidden", "position3", "loss_mask"))
    sequence, prompt, answer = summary["sequence_tokens"], summary["prompt_tokens"], summary["answer_ids"]
    require(ids.ndim == 1 and ids.dtype in (torch.int32, torch.int64)
            and len(ids) > 0 and 0 <= ids.min().item() <= ids.max().item() < embed.shape[0]
            and len(ids) == sequence == manifest.get("seq_length") == entry.get("seq_len")
            and 0 < prompt < sequence and token_ids(answer) and len(answer) >= 2 and prompt + len(answer) == sequence
            and tuple(hidden.shape) == (sequence, hidden_size * len(layers))
            and list(hidden.shape) == summary.get("hidden_shape")
            and str(hidden.dtype) == summary.get("hidden_dtype") == f"torch.{manifest['storage_dtype']}"
            and tuple(pos.shape) == (3, sequence) and pos.dtype == torch.int32
            and tuple(mask.shape) == (sequence,) and mask.dtype == torch.bool
            and not mask[:prompt].any() and mask[prompt:].all() and sample.get("truncated") is False,
            f"Native video record shapes or loss mask differ in {shard}.")
    spans = entry["video_spans"]
    require(sample.get("sample_id") == entry.get("sample_id") == source["sample_id"]
            and sample.get("prompt_len") == entry.get("prompt_len") == prompt
            and sample.get("answer_len") == entry.get("answer_len") == len(answer)
            and sample.get("n_image_tokens") == entry.get("n_image_tokens") == 0
            and sample.get("n_video_tokens") == entry.get("n_video_tokens") == video_tokens
            and [list(span) for span in sample["video_spans"]] == spans
            and spans and len(spans) == summary.get("video_span_count")
            and list(sample["image_span"]) == entry.get("image_span") == spans[0],
            f"Native video index and saved record differ in {root}.")
    grid = summary.get("video_grid_thw", [])
    require(len(grid) == 1 and len(grid[0]) == 3 and all(type(dim) is int and dim > 0 for dim in grid[0]),
            f"Invalid native video patch grid in {root}.")
    time, height, width = grid[0]
    require(time == len(spans) and height % 2 == width % 2 == 0 and len(frames) == 2 * time
            and time * height * width // 4 == video_tokens, f"Invalid native video patch layout in {root}.")
    previous = -1
    for start, end in spans:
        require(previous < start <= end < prompt and end - start + 1 == height * width // 4
                and ids[start:end + 1].eq(token).all(), f"Invalid native video span in {root}.")
        previous = end
    require(ids.eq(token).sum().item() == video_tokens and ids[prompt:].tolist() == answer
            and sha256_json(ids[:prompt].tolist()) == summary.get("prompt_ids_sha256"),
            f"Video prompt or teacher answer tokens differ in {root}.")
    hashes = [hashlib.sha256(memoryview(tensor.contiguous().view(torch.uint8).numpy())).hexdigest()
              for tensor in (hidden, pos)]
    require(hashes == [summary.get("hidden_sha256"), summary.get("position3_sha256")],
            f"Saved tensor digests differ from capture summary in {root}.")
    record = {**entry, "video_tokens": video_tokens, "record_sha256": sha256_json({
        **entry, "hidden_sha256": hashes[0], "position3_sha256": hashes[1],
        "prompt_ids_sha256": summary["prompt_ids_sha256"], "answer_ids": answer,
    })}
    return {
        "tier": tier, "sequence_tokens": sequence, "video_tokens": video_tokens, "capture_layer_ids": layers,
        "model_fingerprint": model, "processor_fingerprint": processor, "sample_id": source["sample_id"],
        "source_video_sha256": source["video_sha256"], "source_frames_sha256": source["frames_sha256"],
        "records": [record],
        "files": {name: head_file if name == paths[3] else file_record(root / name, digest) for name in paths},
    }


def put_video(dest, source, tier, digest):
    record = inspect_video(source, tier, digest)
    for name in record["files"]:
        link(dest / name, (source / name).resolve(strict=True))
    write_json(dest / "capture_manifest.json", record)
    return record


def put_panels(stage, panel_roots, digest, images, panel_min):
    require(set(panel_roots) == set(PANELS), f"Supply all three evaluation panels: {', '.join(PANELS)}.")
    cohorts, reserved = {}, set()
    for panel in PANELS:
        candidates, sources = load_panel(panel_roots[panel], panel, digest)
        selected, hashes, counts = select_rows(candidates, images, reserved)
        require(len(selected) >= panel_min,
                f"{panel} needs {panel_min:,} image-disjoint rows; selected {len(selected):,}.")
        reserved.update(hashes)
        files = put_rows(stage / panel, selected, train=False, regenerated=False)
        cohorts[panel] = {"counts": counts, "sources": sources, "files": files}
    return cohorts, reserved


def prepare(out, train_roots, panel_roots, video_roots, *, seq_length=2048, train_min=MIN_TRAIN, panel_min=MIN_PANEL,
            config=None, contract=None):
    digest = fresh_digest()
    training, train_sources, identity = load_training(train_roots, digest)
    require(identity is not None, "Supply at least one native regeneration run.")
    check_campaign_target(identity, config, contract)
    require(set(video_roots) == set(TIERS), f"Supply all three persistent capture tiers: {', '.join(TIERS)}.")
    images = image_reader(digest)
    with stage_output(out) as stage:
        cohorts, reserved = put_panels(stage, panel_roots, digest, images, panel_min)
        selected, _, counts = select_rows(training, images, reserved, seq_length)
        coverage = source_coverage([item.row for item, _ in selected])
        require(counts["selected"] >= train_min and all(coverage.values()),
                f"P0 needs {train_min:,} eligible regenerated image rows with OCR and Chart coverage. "
                f"Selected {counts['selected']:,}; coverage {coverage}; selection {counts}.")
        files = put_rows(stage / "train", selected, train=True, regenerated=True)
        cohorts["train"] = {"counts": counts, "sources": train_sources, "files": files, "coverage": coverage}
        video = {}
        for tier in TIERS:
            source = video_roots[tier].resolve()
            record = put_video(stage / f"video-{tier}", source, tier, digest)
            require(target_key(record) == target_key(identity), f"Capture {tier} target differs from training regeneration.")
            video[tier] = {**record, "source_root": str(source)}
        manifest = {"format": FORMAT, "target_identity": identity, "seq_length": seq_length, "image_cohorts": cohorts,
                    "video": video, "train_eval_image_overlap": 0, "evaluation_image_overlap": 0,
                    "image_identity": "SHA-256 of original bytes, native decoded RGB and EXIF-oriented decoded RGB"}
        write_json(stage / "manifest.json", manifest)
    return manifest


def verify(root, *, train_min=MIN_TRAIN, panel_min=MIN_PANEL, config=None, contract=None):
    manifest = read_json(root / "manifest.json")
    require(manifest.get("format") == FORMAT, "Unknown P0 asset manifest format.")
    require(manifest.get("train_eval_image_overlap") == manifest.get("evaluation_image_overlap") == 0,
            "P0 manifest must record disjoint evaluation and training images.")
    check_campaign_target(manifest["target_identity"], config, contract)
    if config is not None:
        require(manifest["seq_length"] == int(config.get("capture", {}).get("seq_length", 2048)),
                "P0 asset context differs from the campaign capture.seq_length.")
    cohorts = manifest["image_cohorts"]
    require(set(cohorts) == {*PANELS, "train"} and set(manifest["video"]) == set(TIERS), "Incomplete P0 asset manifest.")
    digest = fresh_digest()
    images = image_reader(digest)
    seen = set()
    for name, cohort in cohorts.items():
        directory = root / name
        for filename, expected in cohort["files"].items():
            path = directory / filename
            require(path.stat().st_size == expected["bytes"] and digest(path) == expected["sha256"],
                    f"Cohort file changed: {path}")
        row_path = directory / (REGEN_ROWS if name == "train" else "data/val.jsonl")
        rows, media = load_sharegpt(row_path, directory / "data/meta.json")
        unique_ids(rows, row_path)
        lineage = read_jsonl(directory / "lineage.jsonl")
        minimum = train_min if name == "train" else panel_min
        require(len(rows) == len(lineage) == cohort["counts"]["selected"] and len(rows) >= minimum,
                f"Invalid cohort count for {name}.")
        if name == "train":
            coverage = source_coverage(rows)
            require(all(coverage.values()) and cohort["coverage"] == coverage, "Invalid training OCR and Chart coverage.")
        for row, entry in zip(rows, lineage, strict=True):
            require(row["id"] == entry["id"] and sha256_json(row) == entry["row_sha256"],
                    f"Cohort row changed: {name}/{row['id']}.")
            if name == "train":
                require(check_regen(row, manifest["seq_length"]), f"Training row {row['id']!r} exceeds context.")
            require(row_image_names(row) and row_image_names(row) == [image["name"] for image in entry["images"]],
                    f"Cohort media index changed: {name}/{row['id']}.")
            for path, image in zip(row_image_paths(row, media), entry["images"], strict=True):
                hashes = images(path.resolve(strict=True))
                require(all(image[key] == value for key, value in hashes.items()),
                        f"Cohort image changed: {path}")
                require(not seen.intersection(hashes.values()), f"Cohorts overlap by image: {path}")
                seen.update(hashes.values())
    for tier, expected in manifest["video"].items():
        directory = root / f"video-{tier}"
        actual = inspect_video(directory, tier, digest)
        require({key: value for key, value in expected.items() if key != "source_root"}
                == actual == read_json(directory / "capture_manifest.json"),
                f"Capture manifest changed: {directory}")
        require(target_key(actual) == target_key(manifest["target_identity"]),
                f"Capture {tier} target differs from training regeneration.")
    return manifest


def stage_panel(out, name, source):
    digest = fresh_digest()
    candidates, sources = load_panel(source, name, digest)
    selected, _, counts = select_rows(candidates, image_reader(digest), set())
    require(len(selected) >= MIN_PANEL, f"{name} needs {MIN_PANEL} image-disjoint rows; selected {len(selected)}.")
    with stage_output(out) as stage:
        files = put_rows(stage, selected, train=False, regenerated=False)
        write_json(stage / "panel_manifest.json", {"format": FORMAT, "panel": name, "counts": counts,
                                                   "sources": sources, "files": files})
    return counts


def fetch_panel(out, name, count):
    """Fetch only selected image members from the pinned author archives."""
    from scripts import prepare_slot_oracle_panels as slot

    require(name in ("allava", "ocrbench"), "Pinned remote evaluation sources are OCRBench and ALLaVA.")
    require(count >= MIN_PANEL, f"Use at least {MIN_PANEL} candidates per P0 panel.")
    downloader = slot.Downloader(max_bytes=max(slot.MAX_TRANSFER_BYTES, count * 2 * slot.MIB))
    if name == "allava":
        prefix_size = min(slot.ALLAVA_ANNOTATION_SIZE, max(4, (count + 24) // 25) * slot.MIB)
        pool_size = max(1_200, count * 15)
        prefix = downloader.fetch(slot.ALLAVA_ANNOTATIONS, slot.ALLAVA_ANNOTATION_SIZE, byte_range=(0, prefix_size))
        require(slot.digest(prefix[:slot.ALLAVA_ANNOTATION_PREFIX]) == slot.ALLAVA_ANNOTATION_PREFIX_SHA256,
                "ALLaVA annotations differ from the pinned prefix.")
        candidates = [slot.allava_sample(index, row) for index, row in enumerate(slot.first_json_rows(prefix, pool_size))]
        media = slot.ALLAVA_ARCHIVE
        metadata = {
            "source": "FreedomIntelligence/ALLaVA-4V", "source_revision": slot.ALLAVA_REVISION,
            "source_split": "allava_laion/instruct", "pool_rows": pool_size,
            "selection": "First image-disjoint matches in images_0.zip in original annotation order.",
            "evaluation_status": "Instruction-pool diagnostic split held out from P0 training.",
            "annotations": {"url": slot.ALLAVA_ANNOTATIONS, "size": slot.ALLAVA_ANNOTATION_SIZE,
                            "prefix_bytes": prefix_size, "prefix_sha256": slot.digest(prefix)},
        }
    else:
        annotations = downloader.fetch(slot.OCRBENCH_ANNOTATIONS, slot.OCRBENCH_ANNOTATION_SIZE,
                                       sha256=slot.OCRBENCH_ANNOTATION_SHA256)
        rows = json.loads(annotations)
        groups = {component: [] for component in slot.OCRBENCH_COMPONENT_COUNTS}
        for index, row in enumerate(rows):
            component = row["type"] if row["type"] in groups else "Text Recognition"
            groups[component].append(slot.ocrbench_sample(index, row, component))
        # Spread across all published components, preserving original ordering inside each one.
        candidates = [sample for samples in zip_longest(*groups.values()) for sample in samples if sample is not None]
        media = slot.OCRBENCH_MEDIA
        metadata = {
            "source": "Yuliang-Liu/MultimodalOCR/OCRBench v1", "source_revision": slot.OCRBENCH_REVISION,
            "source_split": "test", "pool_rows": len(rows), "selection": "Round robin by published component.",
            "annotations": {"url": slot.OCRBENCH_ANNOTATIONS, "size": slot.OCRBENCH_ANNOTATION_SIZE,
                            "sha256": slot.OCRBENCH_ANNOTATION_SHA256},
        }

    def selected(archive):
        from io import BytesIO

        used, identities, ids = set(), set(), set()
        for candidate in candidates:
            member = candidate.archive_member
            if candidate.id in ids or member in used or member not in archive.archive.NameToInfo:
                continue
            used.add(member)
            info = archive.archive.getinfo(member)
            if max(info.file_size, info.compress_size) > slot.MAX_IMAGE_BYTES:
                continue
            content = archive.image(member)
            with Image.open(BytesIO(content)) as image:
                identity = rgb_digest(ImageOps.exif_transpose(image))
            if identity in identities:
                continue
            identities.add(identity)
            ids.add(candidate.id)
            yield candidate, content
            if len(ids) == count:
                return
        raise ValueError(f"Found only {len(ids)} image-disjoint {name} members in the pinned candidate pool.")

    with slot.RemoteZip(downloader, **media) as archive:
        slot.write_panel(out, selected(archive), {**metadata, "media_archive": media})


def stage_regeneration(out, train_roots, panel_roots, config=None, overrides=()):
    digest = fresh_digest()
    # Validate panel coverage before using GPU time and keep the pre-generation records.
    images = image_reader(digest)
    training, sources, _ = load_training(train_roots, digest, regenerated=False)
    with stage_output(out) as stage:
        panels, reserved = put_panels(stage, panel_roots, digest, images, MIN_PANEL)
        selected, _, counts = select_rows(training, images, reserved)
        coverage = source_coverage([candidate.row for candidate, _ in selected])
        require(counts["selected"] >= MIN_TRAIN and all(coverage.values()),
                f"Need at least {MIN_TRAIN:,} distinct training inputs with OCR and Chart before regeneration. "
                f"Selected {counts['selected']:,}; coverage {coverage}.")
        files = put_rows(stage / "train", selected, train=True, regenerated=False)
        manifest = {"format": FORMAT, "training_input": {"counts": counts, "coverage": coverage, "sources": sources,
                                                         "files": files}, "panels": panels}
        write_json(stage / "regeneration_inputs.json", manifest)
    if config is not None:
        command = [sys.executable, str(ROOT / "scripts/generate_target_data.py"), "--config", str(config.resolve()),
                   "--run-dir", str((out / "train").resolve())]
        for override in overrides:
            command.extend(["--set", override])
        subprocess.run(command, cwd=ROOT, check=True)
        manifest["native_regen_stats"] = read_json(out / "train" / REGEN_STATS)
    return manifest


def status(train_roots, panel_roots, video_roots, seq_length, *, config=None, contract=None):
    digest = fresh_digest()
    images, reserved = image_reader(digest), set()
    report = {"ready": False, "panels": {}, "training": {}, "video": {}}
    for name in PANELS:
        if name not in panel_roots:
            report["panels"][name] = {"ready": False, "error": "No source root supplied.", "required": MIN_PANEL}
            continue
        try:
            candidates, _ = load_panel(panel_roots[name], name, digest)
            _, hashes, counts = select_rows(candidates, images, reserved)
            reserved.update(hashes)
            report["panels"][name] = {"ready": counts["selected"] >= MIN_PANEL, **counts,
                                       "deficit": max(0, MIN_PANEL - counts["selected"])}
        except (OSError, KeyError, ValueError) as error:
            report["panels"][name] = {"ready": False, "error": str(error), "required": MIN_PANEL}
    try:
        candidates, _, identity = load_training(train_roots, digest)
        if identity is not None:
            check_campaign_target(identity, config, contract)
        selected, _, counts = select_rows(candidates, images, reserved, seq_length)
        coverage = source_coverage([candidate.row for candidate, _ in selected])
        report["training"] = {"ready": counts["selected"] >= MIN_TRAIN and all(coverage.values()), **counts,
                              "deficit": max(0, MIN_TRAIN - counts["selected"]), "coverage": coverage,
                              "target_identity": identity}
    except (OSError, ValueError) as error:
        report["training"] = {"ready": False, "error": str(error), "required": MIN_TRAIN}
        identity = None
    for tier in TIERS:
        if tier not in video_roots:
            report["video"][tier] = {"ready": False, "error": "No complete native video store supplied.",
                                     "required_video_tokens": TIERS[tier][0]}
            continue
        try:
            capture = inspect_video(video_roots[tier], tier, digest)
            require(identity is None or target_key(capture) == target_key(identity),
                    f"Capture {tier} target differs from training regeneration.")
            report["video"][tier] = {"ready": True, **capture}
        except (OSError, KeyError, RuntimeError, ValueError) as error:
            report["video"][tier] = {"ready": False, "error": str(error), "required_video_tokens": TIERS[tier][0]}
    report["ready"] = bool(report["training"]["ready"] and all(item["ready"] for item in report["panels"].values())
                           and all(item["ready"] for item in report["video"].values()))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="Publish the complete training, evaluation and capture bundle.")
    status_parser = commands.add_parser("status", help="Report counts and missing assets without staging them.")
    regen_parser = commands.add_parser("stage-regeneration", help="Stage raw inputs for native target regeneration.")
    panel_parser = commands.add_parser("stage-panel", help="Stage an independently usable evaluation panel.")
    eval_parser = commands.add_parser("stage-eval", help="Stage the three mutually image-disjoint evaluation panels.")
    fetch_parser = commands.add_parser("fetch-panel", help="Fetch a pinned OCRBench or ALLaVA panel by ZIP byte range.")
    video_parser = commands.add_parser("stage-video", help="Publish one evaluated native video store and its integrity manifest.")
    verify_parser = commands.add_parser("verify", help="Revalidate all staged files, rows and feature tensors.")
    for command in (prepare_parser, status_parser, regen_parser):
        required = command is not status_parser
        command.add_argument("--train", type=Path, action="append", required=required, default=[],
                             help="VelaDraft training run root. Repeat for each source run.")
    for command in (prepare_parser, status_parser, regen_parser, eval_parser):
        for name in PANELS:
            command.add_argument(f"--{name}", type=Path, required=command is not status_parser)
    for command in (prepare_parser, status_parser, verify_parser):
        command.add_argument("--config", type=Path, help="Use the campaign capture.seq_length. Defaults to 2048.")
        command.add_argument("--contract", type=Path, help="Check the resolved campaign target identity.")
    for command in (prepare_parser, status_parser):
        for tier in TIERS:
            command.add_argument(f"--video-{tier}", type=Path, required=command is prepare_parser)
    for command in (prepare_parser, regen_parser, panel_parser, eval_parser, fetch_parser, video_parser):
        command.add_argument("--out", type=Path, required=True)
    regen_parser.add_argument("--config", type=Path,
                              help="Run genuine target regeneration after staging using this config on the current host.")
    regen_parser.add_argument("--set", action="append", default=[], help="Native regeneration config override.")
    panel_parser.add_argument("--name", choices=PANELS, required=True)
    panel_parser.add_argument("--source", type=Path, required=True)
    fetch_parser.add_argument("--name", choices=("ocrbench", "allava"), required=True)
    fetch_parser.add_argument("--count", type=int, default=120)
    video_parser.add_argument("--tier", choices=TIERS, required=True)
    video_parser.add_argument("--source", type=Path, required=True)
    status_parser.add_argument("--output", type=Path, help="Persist the inventory report as JSON.")
    verify_parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config) if args.command in ("prepare", "status", "verify") and args.config else None
        contract = read_json(args.contract) if args.command in ("prepare", "status", "verify") and args.contract else None
        if args.command == "verify":
            manifest = verify(args.root, config=config, contract=contract)
        elif args.command == "fetch-panel":
            fetch_panel(args.out, args.name, args.count)
            print(args.out.resolve(), f"{args.count} image-disjoint {args.name} candidates")
            return 0
        elif args.command == "stage-panel":
            print(args.out.resolve(), stage_panel(args.out, args.name, args.source))
            return 0
        elif args.command == "stage-video":
            with stage_output(args.out) as stage:
                record = put_video(stage, args.source.resolve(), args.tier, fresh_digest())
            print(args.out.resolve(), f"{record['video_tokens']:,} native video tokens")
            return 0
        else:
            panels = {name: path for name in PANELS if (path := getattr(args, name)) is not None}
            if args.command == "stage-eval":
                digest = fresh_digest()
                with stage_output(args.out) as stage:
                    cohorts, _ = put_panels(stage, panels, digest, image_reader(digest), MIN_PANEL)
                    write_json(stage / "evaluation_manifest.json", {"format": FORMAT, "image_cohorts": cohorts,
                                                                   "evaluation_image_overlap": 0})
                print(args.out.resolve(), {name: entry["counts"]["selected"] for name, entry in cohorts.items()})
                return 0
            if args.command == "stage-regeneration":
                require(not args.set or args.config, "--set requires --config for native regeneration.")
                receipt = stage_regeneration(args.out, args.train, panels, args.config, args.set)
                print(args.out.resolve(), receipt["training_input"]["counts"])
                if "native_regen_stats" in receipt:
                    print("Native regenerated rows:", receipt["native_regen_stats"]["num_kept"])
                return 0
            video = {tier: path for tier in TIERS if (path := getattr(args, f"video_{tier}")) is not None}
            seq_length = int((config or {}).get("capture", {}).get("seq_length", 2048))
            require(seq_length > 8, "P0 capture.seq_length must exceed eight tokens.")
            if args.command == "status":
                report = status(args.train, panels, video, seq_length, config=config, contract=contract)
                if args.output:
                    write_json(args.output, report)
                print(json.dumps(report, indent=2))
                return 0 if report["ready"] else 1
            manifest = prepare(args.out, args.train, panels, video, seq_length=seq_length,
                               config=config, contract=contract)
        cohort_sizes = {name: entry["counts"]["selected"] for name, entry in manifest["image_cohorts"].items()}
        capture_sizes = {tier: entry["video_tokens"] for tier, entry in manifest["video"].items()}
        print(f"P0 image rows {cohort_sizes}. Native video tokens {capture_sizes}.")
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
