"""Build a source-disjoint video generation panel from the cached native media."""

from argparse import ArgumentParser, Namespace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.sample_video_frames import sample
from vlm_dflash.utils import read_json, sha256_file, write_json, write_jsonl


def prepare(directory, mme, sav, training_capture):
    directory.mkdir(parents=True, exist_ok=False)
    probes = read_json(mme / "native_media_probe.json")
    selection = read_json(mme / "selection.json")
    write_json(directory / "source-selection.json", selection)
    origins = {row["video_id"]: row for row in selection["additional_videos"]}
    train = read_json(training_capture)["source"]["video_sha256"]
    question = "Describe the most important visible events in chronological order in complete sentences."
    rows = [{"id": "sav", "frames": str(sav / "sav-frames.npy"), "media_metadata": str(sav / "sav-media.json"),
             "frame_count": 128, "question": question}]
    for name in ("163", "355"):
        source = mme / f"{name}.mp4"
        origin = origins[name]
        if sha256_file(source) != origin["video_sha256"] or origin["video_sha256"] == train:
            raise ValueError(f"Unexpected held-out media bytes for {name}.")
        probe = probes[name]
        source_info = directory / f"{name}-source.json"
        write_json(source_info, {
            "video_sha256": origin["video_sha256"], "source_total_frames": probe["frames"],
            "duration_seconds": probe["duration_seconds"], "source_video_stream": {"avg_frame_rate": str(probe["fps"])},
        })
        frames = directory / f"{name}-frames.npy"
        metadata = directory / f"{name}-media.json"
        sample(Namespace(
            video=source, sample_id=f"Video-MME/{name}", count=128, height=384, width=704,
            frames_out=frames, metadata_out=metadata, source_info=source_info, reuse_probe=True,
        ))
        rows.append({"id": name, "frames": str(frames), "media_metadata": str(metadata),
                     "frame_count": 128, "question": question})
    write_jsonl(directory / "eval.jsonl", rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("directory", "mme", "sav", "training_capture"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.directory, args.mme, args.sav, args.training_capture)
