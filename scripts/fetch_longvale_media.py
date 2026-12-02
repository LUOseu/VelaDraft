#!/usr/bin/env python3
"""Materialize selected videos from a frozen LongVALE media index."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import mmap
import os
from pathlib import Path, PurePosixPath
import re
from shutil import disk_usage
import sys
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_p0_assets import stage_output
from scripts.prepare_slot_oracle_panels import Downloader, MAX_ZIP_LOCAL_HEADER, RemoteZip
from vlm_dflash.utils import read_json, read_jsonl, sha256_file, write_json


def copy_member(archive, member, destination):
    """Read just one local-header and payload range, then validate ZIP CRC on extraction."""
    start = member.header_offset
    end = min(archive.size, start + MAX_ZIP_LOCAL_HEADER + member.compress_size)
    capacity = end - start
    if capacity + member.file_size > disk_usage(destination.parent).free:
        raise OSError(f"Insufficient space for one streamed ZIP member in {destination.parent}.")
    request = Request(archive.url, headers={"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"})
    expected = f"bytes {start}-{end - 1}/{archive.size}"
    with tempfile.TemporaryFile(dir=destination.parent) as payload, urlopen(request, timeout=45) as response:
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError(f"Expected HTTP 206 and Content-Range {expected}.")
        remaining = capacity
        while remaining:
            block = response.read(min(1 << 20, remaining))
            if not block:
                raise ValueError(f"Truncated ZIP member range for {member.filename}.")
            payload.write(block)
            remaining -= len(block)
        if response.read(1):
            raise ValueError(f"ZIP member range exceeds its declared length for {member.filename}.")
        payload.flush()
        previous = archive.cache_start, archive.cache
        with mmap.mmap(payload.fileno(), 0, access=mmap.ACCESS_READ) as segment:
            archive.cache_start, archive.cache = start, segment
            try:
                with tempfile.TemporaryDirectory(dir=destination.parent) as staged:
                    temporary = Path(staged) / destination.name
                    checksum = hashlib.sha256()
                    with archive.archive.open(member) as video, temporary.open("wb") as output:
                        for chunk in iter(lambda: video.read(1 << 20), b""):
                            checksum.update(chunk)
                            output.write(chunk)
                    if temporary.stat().st_size != member.file_size:
                        raise ValueError(f"Extracted size changed for {member.filename}.")
                    temporary.replace(destination)
            finally:
                archive.cache_start, archive.cache = previous
    return checksum.hexdigest(), capacity


def run(args):
    endpoint = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    receipt = read_json(args.inventory)
    revision = receipt.get("source_revision", "")
    if (receipt.get("source") != "ttgeng233/LongVALE" or not re.fullmatch(r"[a-f0-9]{40}", revision)
            or sha256_file(args.index) != receipt.get("candidate_index_sha256")):
        raise ValueError("The LongVALE index does not match the frozen source receipt.")
    rows = read_jsonl(args.index)
    indexed = {row["video_id"]: row for row in rows}
    if len(indexed) != len(rows) or len(rows) != receipt["candidates"]:
        raise ValueError("The LongVALE index contains duplicate or missing videos.")
    if args.limit is not None and not 1 <= args.limit <= len(rows):
        raise ValueError("Select at least one video, up to the size of the frozen index.")
    selected = args.video_id if args.video_id is not None else [row["video_id"] for row in rows[:args.limit]]
    if len(selected) != len(set(selected)) or any(vid not in indexed for vid in selected):
        raise ValueError("Select distinct video IDs present in the frozen LongVALE index.")
    archives = {entry["file"]: entry for entry in receipt["indexed_train_archives"]}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".longvale-fetch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        published = []
        for vid in selected:
            row = indexed[vid]
            if (not re.fullmatch(r"[A-Za-z0-9_-]{11}", vid)
                    or PurePosixPath(row["member"]).name != f"{vid}.mp4"
                    or not re.fullmatch(r"raw_videos_train/LongVALE_train_7240_part_\d+\.zip", row["archive"])):
                raise ValueError(f"Unexpected source paths for LongVALE video {vid!r}.")
            pinned = archives[row["archive"]]
            source = {**row, "source_revision": revision, "archive_lfs_sha256": pinned["lfs_sha256"]}
            directory = args.out / vid
            if directory.is_dir():
                saved = read_json(directory / "source.json")
                video = directory / "video.mp4"
                if (any(saved.get(key) != value for key, value in source.items())
                        or saved.get("video_sha256") != sha256_file(video) or video.stat().st_size != row["bytes"]):
                    raise ValueError(f"Published LongVALE media changed for {vid!r}.")
            else:
                name = quote(row["archive"], safe="/")
                url = f"{endpoint}/datasets/ttgeng233/LongVALE/resolve/{revision}/{name}"
                size = pinned["bytes"]
                with RemoteZip(Downloader(), url, size, max(0, size - 131072), None) as archive:
                    member = archive.archive.getinfo(row["member"])
                    if (member.file_size, member.compress_size, f"{member.CRC:08x}") != (
                        row["bytes"], row["compressed_bytes"], row["crc32"],
                    ):
                        raise ValueError(f"LongVALE member metadata changed for {vid!r}.")
                    with stage_output(directory) as staged:
                        digest, transferred = copy_member(archive, member, staged / "video.mp4")
                        saved = {**source, "video_sha256": digest, "member_range_bytes": transferred}
                        write_json(staged / "source.json", saved)
            published.append(saved)
            print(f"LongVALE/{vid} {saved['video_sha256']}", flush=True)
        write_json(args.out / "manifest.json", {"status": "candidate media", "source_revision": revision,
                                                "candidate_index_sha256": receipt["candidate_index_sha256"],
                                                "videos": published})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--video-id", action="append")
    select.add_argument("--limit", type=int, help="Take the first N candidates in frozen order.")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
