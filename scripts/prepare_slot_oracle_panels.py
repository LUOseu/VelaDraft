#!/usr/bin/env python3
"""Prepare 16-image ALLaVA and OCRBench v1 panels from pinned author releases."""

from __future__ import annotations

import argparse
import codecs
import hashlib
import io
import json
import sys
import tempfile
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_dflash.utils import sha256_file, write_json, write_jsonl

MIB = 1024**2
PANEL_SIZE = 16
MAX_TRANSFER_BYTES = 64 * MIB
MAX_IMAGE_BYTES = 8 * MIB
# Fixed header plus up to 65535 bytes each of filename and extra data.
MAX_ZIP_LOCAL_HEADER = 30 + 2 * 65535

ALLAVA_REPO = "https://huggingface.co/datasets/FreedomIntelligence/ALLaVA-4V"
ALLAVA_REVISION = "0fd42fce5c047d387a4bb5318d588eae9a9797f0"
ALLAVA_ROOT = f"{ALLAVA_REPO}/resolve/{ALLAVA_REVISION}/allava_laion"
ALLAVA_ANNOTATIONS = f"{ALLAVA_ROOT}/ALLaVA-Instruct-LAION-4V.json"
ALLAVA_ANNOTATION_SIZE = 536_502_661
ALLAVA_ANNOTATION_PREFIX = 131_072
ALLAVA_ANNOTATION_PREFIX_SHA256 = "6a18debcd91ae69a3327ff59eb6f800c73d34cd7c8a66cbc4eb3a8f2283400c4"
ALLAVA_POOL_SIZE = 100

OCRBENCH_REPO = "https://github.com/Yuliang-Liu/MultimodalOCR"
OCRBENCH_REVISION = "e274aff1ac7564c2d7b96b2d61b6c6f48eb891ac"
OCRBENCH_ANNOTATIONS = ("https://raw.githubusercontent.com/Yuliang-Liu/MultimodalOCR/"
                        f"{OCRBENCH_REVISION}/OCRBench/OCRBench/OCRBench.json")
OCRBENCH_ANNOTATION_SIZE = 296_682
OCRBENCH_ANNOTATION_SHA256 = "df75957e75ea052e9f38f2c67a4f6676103998517345cf49ef7d03b62c835864"
OCRBENCH_ARCHIVE = ("https://drive.usercontent.google.com/download?"
                    "id=1a3VRJx3V3SdOmPr7499Ky0Ug8AwqGUHO&export=download&confirm=t")
OCRBENCH_COMPONENT_COUNTS = {
    "Text Recognition": 4,
    "Scene Text-centric VQA": 3,
    "Doc-oriented VQA": 3,
    "Key Information Extraction": 3,
    "Handwritten Mathematical Expression Recognition": 3,
}


@dataclass(frozen=True)
class Sample:
    id: str
    source_id: str | int
    source_row: int
    dataset_name: str
    task: str
    component: str
    question: str
    answers: list[str]
    source_image_path: str
    archive_member: str


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Downloader:
    def __init__(self, max_bytes=None):
        self.received = 0
        self.max_bytes = MAX_TRANSFER_BYTES if max_bytes is None else max_bytes
        if self.max_bytes <= 0:
            raise ValueError("max_bytes must be positive.")

    def fetch(self, url, file_size, *, byte_range=None, sha256=None, etag=None):
        headers = {"Accept-Encoding": "identity"}
        expected_size = file_size
        if byte_range is not None:
            start, end = byte_range
            if not 0 <= start < end <= file_size:
                raise ValueError(f"Invalid range [{start}, {end}) for {url}.")
            headers["Range"] = f"bytes={start}-{end - 1}"
            expected_size = end - start
        if self.received + expected_size > self.max_bytes:
            budget = (f"{self.max_bytes // MIB} MiB"
                      if self.max_bytes >= MIB and self.max_bytes % MIB == 0 else f"{self.max_bytes} B")
            raise ValueError(f"Exceeded the {budget} download budget.")

        with urlopen(Request(url, headers=headers), timeout=45) as response:
            if byte_range is not None:
                expected_range = f"bytes {start}-{end - 1}/{file_size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                    raise ValueError(f"Expected HTTP 206 and Content-Range {expected_range} for {url}.")
            if etag is not None and response.headers.get("ETag") != etag:
                raise ValueError(f"Archive ETag changed for {url}.")
            data = response.read(expected_size + 1)
        self.received += len(data)
        if len(data) != expected_size or (sha256 is not None and digest(data) != sha256):
            raise ValueError(f"Unexpected length or SHA-256 for {url}.")
        return data


class RemoteZip(io.RawIOBase):
    """Expose one verified ZIP directory and individual member ranges to zipfile."""

    def __init__(self, downloader, url, size, tail_start, tail_sha256, etag=None):
        super().__init__()
        self.downloader = downloader
        self.url = url
        self.size = size
        self.etag = etag
        self.offset = 0
        self.cache_start = tail_start
        self.cache = downloader.fetch(url, size, byte_range=(tail_start, size), sha256=tail_sha256, etag=etag)
        self.archive = zipfile.ZipFile(self)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: self.size}[whence]
        if origin + offset < 0:
            raise OSError("Seek before the start of the ZIP archive.")
        self.offset = origin + offset
        return self.offset

    def read(self, size=-1):
        start = self.offset
        end = self.size if size < 0 else min(self.size, start + size)
        if start >= end:
            return b""
        if start < self.cache_start or end > self.cache_start + len(self.cache):
            self._fetch_range(start, end)
        self.offset = end
        return self.cache[start - self.cache_start:end - self.cache_start]

    def _fetch_range(self, start, end):
        self.cache = self.downloader.fetch(self.url, self.size, byte_range=(start, end), etag=self.etag)
        self.cache_start = start

    def image(self, member):
        info = self.archive.getinfo(member)
        if info.is_dir() or max(info.file_size, info.compress_size) > MAX_IMAGE_BYTES:
            raise ValueError(f"Unexpected type or size for ZIP member {member!r}.")
        start = info.header_offset
        end = min(self.size, start + MAX_ZIP_LOCAL_HEADER + info.compress_size)
        self._fetch_range(start, end)
        return self.archive.read(info)

    def close(self):
        if hasattr(self, "archive"):
            self.archive.close()
        super().close()


ALLAVA_ARCHIVE = {
    "url": f"{ALLAVA_ROOT}/image_chunks/images_0.zip",
    "size": 9_278_660_594,
    "tail_start": 9_273_949_123,
    "tail_sha256": "0cc0e975b504fedd17a01a5e2482a23c16e137088db143d12cdd5d0fa2928e72",
    "etag": '"6f7383154edc9b493d4c93ef4cc88824dc76d7d8cad8ae2966d691034ca70a01"',
}
OCRBENCH_MEDIA = {
    "url": OCRBENCH_ARCHIVE,
    "size": 109_105_033,
    "tail_start": 108_979_309,
    "tail_sha256": "d0fcc207a622ada7b73df23ca9c370165b3cbd78d14e88c6718807c0e33c1ccb",
}


def first_json_rows(prefix, count):
    text = codecs.getincrementaldecoder("utf-8")().decode(prefix).lstrip()
    decoder = json.JSONDecoder()
    for index in range(count):
        if not text.startswith("[" if index == 0 else ","):
            raise ValueError(f"Expected a JSON array entry at annotation row {index}.")
        row_text = text[1:].lstrip()
        row, end = decoder.raw_decode(row_text)
        yield row
        text = row_text[end:].lstrip()


def allava_sample(index, row):
    user, assistant = row["conversations"]
    if (user["from"], assistant["from"]) != ("human", "gpt") or not row["image"].startswith("allava_laion/"):
        raise ValueError(f"Unexpected format in ALLaVA row {index}.")
    return Sample(
        id=row["id"], source_id=row["id"], source_row=index, dataset_name="ALLaVA-Instruct-LAION-4V",
        task="Visual Instruction QA", component="Visual Instruction QA", question=user["value"],
        answers=[assistant["value"]], source_image_path=row["image"],
        archive_member=row["image"].removeprefix("allava_laion/"),
    )


def ocrbench_sample(index, row, component):
    answers = row["answers"]
    return Sample(
        id=f"{row['dataset_name']}:{row['id']}", source_id=row["id"], source_row=index,
        dataset_name=row["dataset_name"], task=row["type"], component=component,
        question=f"<image>\n{row['question']}", answers=[answers] if isinstance(answers, str) else answers,
        source_image_path=row["image_path"], archive_member=f"OCRBench_Images/{row['image_path']}",
    )


def ocrbench_candidates(rows):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        task = row["type"]
        component = task if task in OCRBENCH_COMPONENT_COUNTS else "Text Recognition"
        groups[component].append(ocrbench_sample(index, row, component))
    # Pick the middle row of each equal-width stratum in original annotation order.
    for component, count in OCRBENCH_COMPONENT_COUNTS.items():
        group = groups[component]
        for index in range(count):
            yield group[(2 * index + 1) * len(group) // (2 * count)]


def write_panel(destination, samples, provenance):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp_dir:
        staging = Path(temp_dir) / "panel"
        media_dir = staging / "media"
        media_dir.mkdir(parents=True)
        rows, references, records = [], [], []
        ids, image_digests = set(), set()
        media_bytes = 0
        for sample, image_bytes in samples:
            image_sha256 = digest(image_bytes)
            if sample.id in ids or image_sha256 in image_digests:
                raise ValueError(f"Duplicate panel ID or image bytes for source row {sample.source_row}.")
            ids.add(sample.id)
            image_digests.add(image_sha256)
            media_bytes += len(image_bytes)
            if media_bytes > MAX_TRANSFER_BYTES:
                raise ValueError(f"Exceeded the {MAX_TRANSFER_BYTES // MIB} MiB panel media budget.")
            with Image.open(io.BytesIO(image_bytes)) as image:
                image.load()
                width, height = image.size
            if (not sample.question.replace("<image>", "").strip()
                    or not sample.answers or not all(answer.strip() for answer in sample.answers)):
                raise ValueError(f"Empty question or answer for source row {sample.source_row}.")
            image_name = f"{sample.source_row:04d}{PurePosixPath(sample.source_image_path).suffix}"
            (media_dir / image_name).write_bytes(image_bytes)
            rows.append({"id": sample.id, "images": [image_name],
                         "conversations": [{"from": "human", "value": sample.question}]})
            references.append({"id": sample.id, "task": sample.task, "dataset_name": sample.dataset_name,
                               "answers": sample.answers})
            records.append({"id": sample.id, "source_id": sample.source_id, "source_row": sample.source_row,
                            "dataset_name": sample.dataset_name, "task": sample.task, "component": sample.component,
                            "source_image_path": sample.source_image_path, "archive_member": sample.archive_member,
                            "image": image_name, "image_sha256": image_sha256, "image_bytes": len(image_bytes),
                            "width": width, "height": height})
        write_jsonl(staging / "panel.jsonl", rows)
        write_jsonl(staging / "references.jsonl", references)
        write_json(staging / "meta.json", {
            "format": "vela-slot-oracle-panel-v1", "media_dir": "media", **provenance,
            "panel_sha256": sha256_file(staging / "panel.jsonl"),
            "references_sha256": sha256_file(staging / "references.jsonl"), "samples": records,
        })
        staging.rename(destination)


def prepare_allava(downloader, destination):
    prefix = downloader.fetch(ALLAVA_ANNOTATIONS, ALLAVA_ANNOTATION_SIZE,
                              byte_range=(0, ALLAVA_ANNOTATION_PREFIX), sha256=ALLAVA_ANNOTATION_PREFIX_SHA256)
    with RemoteZip(downloader, **ALLAVA_ARCHIVE) as archive:
        members = set(archive.archive.namelist())
        candidates = [allava_sample(index, row) for index, row in enumerate(first_json_rows(prefix, ALLAVA_POOL_SIZE))]
        matches = [sample for sample in candidates if sample.archive_member in members]
        if len(matches) < PANEL_SIZE:
            raise ValueError(f"Found only {len(matches)} ALLaVA image matches in the pinned archive shard.")
        selected = ((sample, archive.image(sample.archive_member)) for sample in matches[:PANEL_SIZE])
        write_panel(destination, selected, {
            "source": "FreedomIntelligence/ALLaVA-4V",
            "source_card": f"{ALLAVA_REPO}/blob/{ALLAVA_REVISION}/README.md",
            "source_revision": ALLAVA_REVISION,
            "source_split": "allava_laion/instruct",
            "evaluation_status": "Sample of the released instruction-training pool. No official held-out split.",
            "selection": (f"First {PANEL_SIZE} exact image-path matches in images_0.zip, in original annotation order, "
                          f"from the first {ALLAVA_POOL_SIZE} annotation rows."),
            "pool_rows": ALLAVA_POOL_SIZE, "pool_archive_matches": len(matches),
            "reference_kind": "GPT-4V instruction response. Open-ended diagnostic reference.",
            "annotations": {"url": ALLAVA_ANNOTATIONS, "size": ALLAVA_ANNOTATION_SIZE,
                            "prefix_bytes": ALLAVA_ANNOTATION_PREFIX, "prefix_sha256": ALLAVA_ANNOTATION_PREFIX_SHA256},
            "media_archive": ALLAVA_ARCHIVE,
        })


def prepare_ocrbench(downloader, destination):
    data = downloader.fetch(OCRBENCH_ANNOTATIONS, OCRBENCH_ANNOTATION_SIZE, sha256=OCRBENCH_ANNOTATION_SHA256)
    rows = json.loads(data)
    with RemoteZip(downloader, **OCRBENCH_MEDIA) as archive:
        selected = ((sample, archive.image(sample.archive_member)) for sample in ocrbench_candidates(rows))
        write_panel(destination, selected, {
            "source": "Yuliang-Liu/MultimodalOCR/OCRBench v1",
            "source_card": f"{OCRBENCH_REPO}/blob/{OCRBENCH_REVISION}/OCRBench/README.md",
            "source_revision": OCRBENCH_REVISION,
            "source_split": "test",
            "evaluation_status": "Pilot sample of the authors' published OCRBench v1 test set.",
            "selection": "Midpoints of equal-width strata in annotation order within each official component.",
            "component_sample_counts": OCRBENCH_COMPONENT_COUNTS, "pool_rows": len(rows),
            "reference_kind": "Published OCRBench v1 answers and aliases, with original case and whitespace.",
            "annotations": {"url": OCRBENCH_ANNOTATIONS, "size": OCRBENCH_ANNOTATION_SIZE,
                            "sha256": OCRBENCH_ANNOTATION_SHA256},
            "media_archive": OCRBENCH_MEDIA,
        })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=("allava", "ocrbench", "both"), default="both")
    args = parser.parse_args(argv)
    downloader = Downloader()
    sources = {"allava": prepare_allava, "ocrbench": prepare_ocrbench}
    selected = sources if args.dataset == "both" else (args.dataset,)
    for name in selected:
        destination = args.output_dir / name
        sources[name](downloader, destination)
        print(f"Wrote {name} to {destination}", flush=True)
    print(f"Downloaded {downloader.received:,} bytes in bounded reads.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
