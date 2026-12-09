#!/usr/bin/env python3
"""Decode evenly spaced RGB frames with FFmpeg and retain their exact timestamps."""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash.utils import read_json, sha256_file, write_json


def probe_video(path):
    def probe(*flags):
        result = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0", *flags,
            "-show_entries", "stream=codec_name,width,height,avg_frame_rate,nb_frames,nb_read_frames,duration:format=duration",
            "-of", "json", str(path),
        ], check=True, capture_output=True, text=True)
        report = json.loads(result.stdout)
        stream, = report["streams"]
        return stream, report["format"]

    stream, container = probe()
    count = stream.get("nb_frames")
    if not count or count == "N/A":
        stream, container = probe("-count_frames")
        count = stream["nb_read_frames"]
    duration = stream.get("duration")
    if not duration or duration == "N/A":
        duration = container["duration"]
    return stream, int(count), float(duration)


def fps_passthrough_args(version_text):
    """FFmpeg 5.0 renamed ``-vsync 0`` to ``-fps_mode passthrough``."""
    match = re.search(r"ffmpeg version (\d+)\.", version_text)
    if match is None:
        raise ValueError(f"Unrecognized FFmpeg version banner: {version_text.splitlines()[0]}")
    return ["-fps_mode", "passthrough"] if int(match.group(1)) >= 5 else ["-vsync", "0"]


def decode_video(path, out, count, source_count, height, width, log, passthrough):
    start_to_end, samples_to_end = source_count - 1, count - 1
    # Invert the spacing at each source frame, then check its nearest selected
    # index. An expression with one term per selected frame hits FFmpeg's limit.
    nearest_sample = f"floor((2*n*{samples_to_end}+{start_to_end})/{2 * start_to_end})"
    nearest_frame = f"floor((2*{nearest_sample}*{start_to_end}+{samples_to_end})/{2 * samples_to_end})"
    # Preserve aspect ratio with a centered, patch-aligned crop.
    filters = (f"select='eq(n,{nearest_frame})',scale={width}:{height}:force_original_aspect_ratio=increase:flags=bilinear,"
               f"crop={width}:{height},showinfo")
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "info", "-nostdin", "-threads", "4", "-i", str(path),
        "-map", "0:v:0", "-an", "-sn", "-filter_threads", "2", "-vf", filters, *passthrough,
        "-frames:v", str(count), "-c:v", "rawvideo", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]
    shape = (count, height, width, 3)
    frames = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=shape)
    frame_bytes = width * height * 3
    with log.open("wb") as stderr, subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr) as ffmpeg:
        for i in range(count):
            data = ffmpeg.stdout.read(frame_bytes)
            if len(data) != frame_bytes:
                raise RuntimeError(f"FFmpeg ended at frame {i}: {log.read_text(errors='replace')[-2000:]}")
            frames[i] = np.frombuffer(data, dtype=np.uint8).reshape(shape[1:])
        if ffmpeg.wait() != 0:
            raise RuntimeError(f"FFmpeg failed: {log.read_text(errors='replace')[-2000:]}")
    frames.flush()
    output = log.read_text(errors="replace")
    time_base = re.findall(r"config in time_base:\s*(\d+/\d+)", output)
    pts = re.findall(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:", output)
    if len(time_base) != 1 or [int(index) for index, _ in pts] != list(range(count)):
        raise RuntimeError("FFmpeg did not report exactly one timestamp per selected frame.")
    seconds = [float(Fraction(time_base[0]) * int(value)) for _, value in pts]
    if seconds[0] < 0 or any(left >= right for left, right in zip(seconds, seconds[1:])):
        raise RuntimeError("Expected nonnegative, strictly increasing video presentation timestamps.")
    return seconds


def sample(args):
    if args.frames_out.exists() or args.metadata_out.exists():
        raise FileExistsError("Use fresh frame and metadata output paths.")
    source = {} if args.source_info is None else read_json(args.source_info)
    digest = sha256_file(args.video)
    if source.get("video_sha256", digest) != digest:
        raise ValueError("The requested source checksum disagrees with the video bytes.")
    started = time.perf_counter()
    if args.reuse_probe:
        if source.get("video_sha256") != digest:
            raise ValueError("Reusing a probe requires a source-info SHA-256 for this video.")
        stream = source["source_video_stream"]
        frame_total, duration = int(source["source_total_frames"]), float(source["duration_seconds"])
    else:
        stream, frame_total, duration = probe_video(args.video)
    if args.count > frame_total:
        raise ValueError(f"Requested {args.count} distinct frames from a {frame_total}-frame stem.")
    source_span, sample_span = frame_total - 1, args.count - 1
    indices = [(2 * i * source_span + sample_span) // (2 * sample_span) for i in range(args.count)]
    args.frames_out.parent.mkdir(parents=True, exist_ok=True)
    args.metadata_out.parent.mkdir(parents=True, exist_ok=True)
    version = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True).stdout
    passthrough = fps_passthrough_args(version)
    with tempfile.TemporaryDirectory(prefix=".video-frames-", dir=args.frames_out.parent) as stage:
        folder = Path(stage)
        array = folder / "frames.npy"
        times = decode_video(args.video, array, args.count, frame_total, args.height, args.width, folder / "decoder.log",
                             passthrough)
        if times[-1] > duration:
            raise RuntimeError("Decoded timestamps extend beyond the declared video duration.")
        metadata = {
            **source, "sample_id": args.sample_id, "video_sha256": digest,
            "duration_seconds": duration, "source_total_frames": frame_total,
            "source_video_stream": stream, "source_frame_indices": indices, "timestamps_seconds": times,
            "decoded_shape": [args.count, args.height, args.width, 3], "frames_sha256": sha256_file(array),
            "decoder": version.splitlines()[0], "spatial_transform": "bilinear aspect-preserving scale and center crop",
            "decode_seconds": time.perf_counter() - started, "reused_probe": args.reuse_probe,
        }
        array.rename(args.frames_out)
    write_json(args.metadata_out, metadata)
    print(json.dumps({key: metadata[key] for key in (
        "sample_id", "duration_seconds", "source_total_frames", "decoded_shape", "decode_seconds",
    )}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--source-info", type=Path, help="JSON annotation and archive provenance for a benchmark video.")
    parser.add_argument("--reuse-probe", action="store_true",
                        help="Use source-info's verified SHA-256, stream, frame count and duration from ffprobe.")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--frames-out", type=Path, required=True)
    parser.add_argument("--metadata-out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.count < 2 or min(args.height, args.width) < 2 or not args.sample_id.strip():
        parser.error("Choose a sample ID, at least two frames and positive RGB dimensions.")
    sample(args)


if __name__ == "__main__":
    main()
