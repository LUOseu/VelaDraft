"""CPU-only content and media verification for the A800 benchmark data."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.velaserve_suite.a800 import ASSET_HASHES, read
from scripts.velaserve_suite.phase6_pool import write_status
from scripts.velaserve_suite.workloads import VIDEO_IDS, image_assets
from vlm_dflash.utils import sha256_file


def verify_media(data, reference):
    import decord
    from pyarrow.parquet import ParquetFile

    base = data / "videomme"
    annot = base / "annotations.parquet"
    with ParquetFile(annot) as source:
        pairs = source.read(columns=["video_id", "videoID"]).to_pylist()
    official = {item["videoID"]: item["video_id"] for item in pairs}
    clips = {}
    for path in sorted((base / "videos").glob("*.mp4")):
        name = path.stem
        video_id = name if name in VIDEO_IDS else official[name]
        if video_id in clips:
            raise ValueError(f"Duplicate Video-MME media for {video_id}.")
        sha = sha256_file(path)
        if name in VIDEO_IDS and sha != reference["videos"][name]:
            raise ValueError(f"Reference video SHA-256 differs for {name}.")
        reader = decord.VideoReader(str(path), ctx=decord.cpu(0), width=512, height=256, num_threads=2)
        frames = len(reader)
        sample_indices = sorted(set((0, frames // 2, frames - 1)))
        if frames < 1 or tuple(reader.get_batch(sample_indices).shape) != (len(sample_indices), 256, 512, 3):
            raise ValueError(f"Could not decode the selected CPU frame geometry for {name}.")
        clips[video_id] = {"name": path.name, "sha256": sha, "frames": frames,
                           "fps": reader.get_avg_fps(), "sampled_frame_indices": sample_indices,
                           "eligible_visual_tokens": [size for size in (8192, 16384, 32768, 65536, 131072)
                                                      if frames >= size // 64]}
    if any(name not in clips or clips[name]["frames"] < 1024 for name in VIDEO_IDS):
        raise ValueError("The four matched Video-MME clips must all admit 64K.")
    if not any(item["frames"] >= 2048 for item in clips.values()):
        raise ValueError("At least one official clip must admit 128K.")
    return clips


def verify_assets(root):
    from vlm_dflash.export.sglang_bridge import _check_weight_layout, _verify_target

    data = root / "data"
    target = data / "target8b"
    formal = data / "formal-g0"
    reference = read(root / "reference-assets.json")
    hashes = dict(ASSET_HASHES)
    for name, value in reference["target"].items():
        if hashes.setdefault(f"target8b/{name}", value) != value:
            raise ValueError(f"Target reference conflicts with the campaign pin for {name}.")
    for relative, expected in hashes.items():
        if sha256_file(data / relative) != expected:
            raise ValueError(f"Asset SHA-256 mismatch for {relative}.")
    if any(reference["target"].get(name) is None for name in (
        "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "chat_template.json",
        "model.safetensors.index.json",
    )):
        raise ValueError("The reference must cover tokenizer and model-index files.")
    index = read(target / "model.safetensors.index.json")
    shards = sorted(set(index["weight_map"].values()))
    if len(shards) != 4 or any(name not in reference["target"] for name in shards):
        raise ValueError("Expected four reference-verified target shards.")
    formal_config = read(formal / "config.json")
    bridge = read(formal / "bridge.json")
    contract = read(formal / "target_contract.json")
    _verify_target(target, bridge, contract)
    tensors = _check_weight_layout(formal / "model.safetensors", formal_config)
    if (bridge["weights_sha256"] != hashes["formal-g0/model.safetensors"] or
            bridge["sglang_pin"] != "0.5.23" or bridge["pavb"]["mode"] != "cross_head" or
            bridge["visual_target_layer_ids"] != [24, 28, 33] or tensors != 45):
        raise ValueError("The PAVB draft is outside the formal-g0 native contract.")
    image_keys = ("id", "dataset", "media_sha256", "question_sha256", "width", "height")
    images = [{key: row[key] for key in image_keys} for row in image_assets(data / "heldout", count=96)]
    if images != reference["images"]:
        raise ValueError("The held-out image identities or their ordered prompts differ from the A6000 run.")
    inventory = verify_media(data, reference)
    write_status(root / "video-inventory.json", inventory)
    record = {
        "asset_checksums": hashes, "images": images, "videos": inventory, "shards": shards,
        "target_index_tensors": len(index["weight_map"]),
        "text_context_limit": read(target / "config.json")["text_config"]["max_position_embeddings"],
        "formal_g0_contract": {"model_fingerprint": contract["target"]["model_fingerprint"],
                               "processor_fingerprint": contract["target"]["processor_fingerprint"],
                               "weight_tensors": tensors, "visual_target_layer_ids": [24, 28, 33]},
    }
    extra = target / "video_preprocessor_config.json"
    if extra.is_file():
        record["video_processor_config"] = {"sha256": sha256_file(extra), "settings": read(extra)}
    write_status(root / "asset-preflight.json", record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = verify_assets(args.root)
    print(f"Verified {len(result['shards'])} weight shards, {len(result['images'])} images, "
          f"and {len(result['videos'])} official videos.")
