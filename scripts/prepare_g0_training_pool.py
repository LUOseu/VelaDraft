#!/usr/bin/env python3
"""Freeze real G0 training inputs from pinned public training splits."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_p0_assets import (
    G0_TRAIN_SOURCE_FORMAT,
    PANELS,
    file_record,
    fresh_digest,
    image_reader,
    is_sha256,
    load_panel,
    load_training,
    require,
    rgb_digest,
    select_rows,
    stage_output,
)
from vlm_dflash.utils import sha256_file, sha256_json, write_json, write_jsonl


@dataclass(frozen=True)
class TrainingSource:
    repo: str
    revision: str
    question: str
    answer: str
    count: int
    train_directory: str = "data"
    paired_texts: bool = False
    dataset: str | None = None


SOURCES = {
    "chartqa": TrainingSource("HuggingFaceM4/ChartQA", "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5",
                              "query", "label", 2000),
    "textvqa": TrainingSource("lmms-lab-encoder/textvqa", "9c0699cd19768ac5ab97568f6b3cbac4c0062884",
                              "question", "answers", 4000),
    "vqav2": TrainingSource("lmms-lab-encoder/VQAv2", "32665d35052eb4a6d4414851c3c829a72754915a",
                            "question", "multiple_choice_answer", 4000),
    "docvqa": TrainingSource("lmms-lab-encoder/DocVQA", "539088ef8a8ada01ac8e2e6d4e372586748a265e",
                             "question", "answers", 6000, train_directory="DocVQA"),
    "aokvqa": TrainingSource("HuggingFaceM4/the_cauldron", "847a98a779b1652d65111daf20c972dfcd333605",
                             "user", "assistant", 4000, train_directory="aokvqa", paired_texts=True,
                             dataset="aokvqa"),
}
_CURL = (
    "curl", "--silent", "--show-error", "--fail", "--location", "--connect-timeout", "20",
    "--retry", "2", "--retry-max-time", "120",
)
_TRANSIENT_CURL_ERRORS = {5, 6, 7, 16, 18, 28, 35, 52, 55, 56}
_IMAGE_SUFFIX = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


def read_url(url, *, timeout, options=()):
    time_limit = ("--max-time", str(timeout)) if timeout is not None else ()
    command = [*_CURL, *time_limit, *options, url]
    for attempt in range(5):
        try:
            return subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
        except subprocess.CalledProcessError as error:
            if error.returncode not in _TRANSIENT_CURL_ERRORS or attempt == 4:
                raise
            time.sleep(2 ** attempt)


def hub_endpoint():
    return (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


def train_shards(source):
    url = f"{hub_endpoint()}/api/datasets/{source.repo}/revision/{source.revision}?blobs=true"
    snapshot = json.loads(read_url(url, timeout=45))
    require(snapshot["sha"] == source.revision, f"Source revision changed for {source.repo}.")
    shards = []
    for entry in snapshot["siblings"]:
        name = entry["rfilename"]
        if not name.startswith(f"{source.train_directory}/train-") or not name.endswith(".parquet"):
            continue
        lfs = entry["lfs"]
        require(lfs["size"] == entry["size"] > 0 and is_sha256(lfs["sha256"]),
                f"Invalid LFS metadata for {name}.")
        shards.append({"file": name, "sha256": lfs["sha256"], "bytes": lfs["size"]})
    require(shards, f"No Parquet training shards for {source.repo}.")
    return sorted(shards, key=lambda shard: shard["file"])


def download_shard(source, shard, path):
    size = shard["bytes"]
    existing = path.stat().st_size if path.exists() else 0
    remaining = size - existing
    if remaining > shutil.disk_usage(path.parent).free:
        raise OSError(f"Insufficient scratch space for {source.repo}/{shard['file']} ({size:,} bytes).")
    if remaining > 0:
        url = f"{hub_endpoint()}/datasets/{source.repo}/resolve/{source.revision}/{shard['file']}?download=true"
        # Retry from the current byte offset and cap stalls, so a large shard
        # can finish over a slow but still progressing link.
        read_url(url, timeout=None, options=("--continue-at", "-", "--speed-limit", "8192", "--speed-time", "120",
                                              "--max-filesize", str(size), "--output", str(path)))
    require(path.stat().st_size == size and sha256_file(path) == shard["sha256"],
            f"Downloaded bytes differ from the pinned LFS object for {shard['file']}.")


def train_rows(source, scratch):
    from pyarrow.parquet import ParquetFile

    fields = ["images", "texts"] if source.paired_texts else ["image", source.question, source.answer]
    shard_path = scratch / "active.parquet"
    for shard in train_shards(source):
        print(f"Reading {source.repo}/{shard['file']} ({shard['bytes']:,} bytes)", flush=True)
        download_shard(source, shard, shard_path)
        with ParquetFile(shard_path) as parquet:
            require(set(fields) <= set(parquet.schema_arrow.names),
                    f"Unexpected training columns in {source.repo}/{shard['file']}.")
            offset = 0
            for batch in parquet.iter_batches(columns=fields, batch_size=64):
                for row in batch.to_pylist():
                    yield shard, offset, row
                    offset += 1
        shard_path.unlink()


def frozen_exclusions(heldout, exclude_train):
    digest = fresh_digest()
    images = image_reader(digest)
    reserved, panels = set(), {}
    for name in PANELS:
        candidates, receipts = load_panel(heldout / name, name, digest)
        selected, seen, _ = select_rows(candidates, images, reserved)
        require(len(selected) == len(candidates) > 0, f"Invalid frozen {name} panel.")
        panels[name] = receipts[0]
        reserved.update(seen)
    earlier, receipts, _ = load_training(exclude_train, digest, regenerated=False)
    selected, seen, _ = select_rows(earlier, images, reserved)
    require(len(selected) == len(earlier), "Previously frozen training inputs overlap each other or the held-out panel.")
    reserved.update(seen)
    return reserved, panels, receipts


def image_content(content):
    with Image.open(BytesIO(content)) as image:
        suffix = _IMAGE_SUFFIX.get(image.format)
        if suffix is None:
            return None
        rgb = rgb_digest(image)
        oriented = rgb_digest(ImageOps.exif_transpose(image)) if image.getexif().get(274, 1) != 1 else rgb
    return suffix, {"bytes_sha256": hashlib.sha256(content).hexdigest(),
                    "rgb_sha256": rgb, "pixels_sha256": oriented}


def source_answer(value):
    if isinstance(value, list):
        answers = Counter(answer.strip() for answer in value if isinstance(answer, str) and answer.strip())
        return answers.most_common(1)[0][0] if answers else ""
    return value.strip() if isinstance(value, str) else ""


def source_fields(source, entry):
    if not source.paired_texts:
        return entry[source.question], source_answer(entry[source.answer]), (entry["image"] or {}).get("bytes")
    images, turns = entry["images"] or (), entry["texts"] or ()
    if len(images) == 1 and images[0]:
        for turn in turns:
            question = turn.get(source.question)
            answer = source_answer(turn.get(source.answer))
            if isinstance(question, str) and question.strip() and answer:
                return question, answer, images[0].get("bytes")
    return None, None, None


def prepare_source(out, heldout, source, count, exclude_train=()):
    require(count > 0, "The requested training source size must be positive.")
    reserved, panels, earlier = frozen_exclusions(heldout, exclude_train)
    rows, lineage, used_shards = [], [], {}
    overlap, invalid = 0, 0
    media_bytes = 0
    dataset = source.dataset or source.repo.rsplit("/", 1)[-1].lower()
    with stage_output(out) as stage, TemporaryDirectory(prefix="g0-shard-", dir=stage) as scratch:
        media = stage / "data/media"
        media.mkdir(parents=True)
        with closing(train_rows(source, Path(scratch))) as candidates:
            for shard, index, entry in candidates:
                used_shards[shard["file"]] = shard
                question, answer, content = source_fields(source, entry)
                if not (isinstance(question, str) and question.strip() and answer and content):
                    invalid += 1
                    continue
                try:
                    image = image_content(content)
                except (OSError, Image.DecompressionBombError):
                    image = None
                if image is None:
                    invalid += 1
                    continue
                suffix, hashes = image
                variants = set(hashes.values())
                if reserved & variants:
                    overlap += 1
                    continue
                filename = hashes["bytes_sha256"] + suffix
                (media / filename).write_bytes(content)
                reserved.update(variants)
                media_bytes += len(content)
                sample_id = f"g0-{dataset}-{Path(shard['file']).stem}-{index}"
                row = {"id": sample_id, "images": [filename], "dataset": dataset, "source": source.repo,
                       "conversations": [{"from": "human", "value": "<image>\n" + question.strip()},
                                         {"from": "gpt", "value": answer}]}
                rows.append(row)
                lineage.append({"id": sample_id, "row_sha256": sha256_json(row), "source_shard": shard["file"],
                                "source_row": index, "images": [{"name": filename, **hashes}]})
                if len(rows) % 500 == 0 or len(rows) == count:
                    print(f"Selected {len(rows):,}/{count:,} {dataset} images ({media_bytes:,} bytes)", flush=True)
                if len(rows) == count:
                    break
        require(len(rows) == count,
                f"{source.repo} supplied {len(rows):,} eligible image-distinct inputs out of {count:,} requested.")
        write_jsonl(stage / "data/data.jsonl", rows)
        write_json(stage / "data/meta.json", {"media_dir": "media", "dataset": dataset, "source": source.repo})
        write_jsonl(stage / "lineage.jsonl", lineage)
        digest = fresh_digest()
        source_record = asdict(source)
        for key, default in (("train_directory", "data"), ("paired_texts", False), ("dataset", None)):
            if source_record[key] == default:
                del source_record[key]
        write_json(stage / "source_manifest.json", {
            "format": G0_TRAIN_SOURCE_FORMAT,
            "source": source_record,
            "split": "train",
            "selected": len(rows),
            "overlap_skipped": overlap,
            "invalid_skipped": invalid,
            "media_bytes": media_bytes,
            "shards": list(used_shards.values()),
            "heldout": panels,
            "exclude_train": earlier,
            "files": {name: file_record(stage / name, digest)
                      for name in ("data/data.jsonl", "data/meta.json", "lineage.jsonl")},
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-train", type=Path, action="append", default=[])
    parser.add_argument("--count", type=int, help="Override the source's G0 image count.")
    args = parser.parse_args()
    source = SOURCES[args.source]
    prepare_source(args.out, args.heldout, source, source.count if args.count is None else args.count, args.exclude_train)
    print(args.out.resolve())


if __name__ == "__main__":
    main()
