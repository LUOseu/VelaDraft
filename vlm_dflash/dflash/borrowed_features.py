"""Offline native visual K/V, partitioned independently of shared text taps."""

from __future__ import annotations

import argparse
import errno
import os
from pathlib import Path
import shutil
import tempfile

import torch

from ..utils import read_json, read_jsonl, sha256_file, sha256_json, write_json, write_jsonl


FEATURE_FORMAT = "vlm-dflash-borrowed-visual-features-v1"
_TEXT_TENSORS = ("input_ids", "loss_mask", "position3", "text_positions", "text_hidden")


def _file_record(root, path):
    return {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _part_interval(rows, rank, parts):
    return rows * rank // parts, rows * (rank + 1) // parts


def write_borrowed_feature_sample(directory, record, manifest, *, visual_shards=4):
    """Write one sample to a caller-owned staging directory with its frozen head."""
    root = Path(directory)
    if visual_shards < 1:
        raise ValueError("Borrowed feature stores need at least one visual shard.")
    layers = manifest["borrowed_layer_ids"]
    visual_kv = record["visual_kv"]
    visual_positions = record["visual_positions"]
    text_positions = record["text_positions"]
    seq_len = record["input_ids"].numel()
    visual_rows = visual_positions.numel()
    if not visual_rows or set(layers) != visual_kv.keys():
        raise ValueError("A borrowed feature sample needs visual rows and every requested K/V layer.")
    if (not torch.equal(torch.cat((visual_positions, text_positions)).sort().values, torch.arange(seq_len))
            or torch.any(visual_positions[1:] <= visual_positions[:-1])
            or torch.any(text_positions[1:] <= text_positions[:-1])
            or visual_positions[-1] >= record["prompt_len"]):
        raise ValueError("The text and visual rows must partition the original sequence in order.")
    key = visual_kv[layers[0]][0]
    if key.ndim != 3 or key.size(0) != visual_rows or any(
        tensor.shape != key.shape or tensor.dtype != key.dtype or tensor.device.type != "cpu"
        for pair in visual_kv.values() for tensor in pair
    ):
        raise ValueError("Native visual K/V layers must share the [visual rows, KV heads, head dim] layout and dtype.")
    position3 = record["position3"]
    text_width = manifest["hidden_size"] * len(manifest["capture_layer_ids"])
    if (record["input_ids"].shape != (seq_len,) or record["loss_mask"].shape != (seq_len,)
            or position3.shape != (3, seq_len) or record["text_hidden"].shape != (text_positions.numel(), text_width)
            or record["prompt_len"] + record["answer_len"] != seq_len):
        raise ValueError("Borrowed text taps must align to the original prompt and positions.")
    metadata = {name: value for name, value in record.items() if name not in ("visual_positions", "visual_kv")}
    torch.save(metadata, root / "text.pt")
    shard_files = []
    for part in range(visual_shards):
        start, stop = _part_interval(visual_rows, part, visual_shards)
        path = root / f"visual-{part:03d}.pt"
        # Saving a slice directly retains its original unpartitioned storage.
        shard = {layer: tuple(tensor[start:stop].clone() for tensor in pair) for layer, pair in visual_kv.items()}
        torch.save({"visual_positions": visual_positions[start:stop].clone(), "visual_kv": shard}, path)
        shard_files.append(_file_record(root, path))
    write_jsonl(root / "index.jsonl", [{
        "sample_id": record["sample_id"], "seq_len": seq_len, "visual_rows": visual_rows,
        "prompt_len": record["prompt_len"], "answer_len": record["answer_len"],
        "text_file": _file_record(root, root / "text.pt"), "visual_files": shard_files,
    }])
    write_json(root / "manifest.json", {
        **manifest, "format": FEATURE_FORMAT, "num_samples": 1, "visual_shards": visual_shards,
        "visual_kv_shape": list(key.shape[1:]), "visual_kv_dtype": str(key.dtype).removeprefix("torch."),
        "target_head": _file_record(root, root / "target_head.pt"),
    })


class BorrowedFeatureDataset:
    """Load shared text metadata and just the visual partition owned by this context rank."""

    def __init__(self, features_dir, *, rank=0, world_size=1):
        self.dir = Path(features_dir)
        self.manifest = read_json(self.dir / "manifest.json")
        self.rows = read_jsonl(self.dir / "index.jsonl")
        if self.manifest.get("format") != FEATURE_FORMAT or len(self.rows) != self.manifest.get("num_samples"):
            raise ValueError("Invalid borrowed visual feature manifest or sample count.")
        self.visual_shards = self.manifest["visual_shards"]
        if world_size < 1 or not 0 <= rank < world_size or self.visual_shards % world_size:
            raise ValueError("Context world size must divide the physical visual shard count and include the local rank.")
        self.shard_start, self.shard_stop = _part_interval(self.visual_shards, rank, world_size)
        identity = {key: value for key, value in self.manifest["identity"].items() if key != "target_model_path"}
        self.digest = sha256_json({"manifest": {**self.manifest, "identity": identity}, "index": self.rows})

    def __len__(self):
        return len(self.rows)

    def _load(self, entry):
        path = self.dir / entry["path"]
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Borrowed feature file size mismatch at {path}.")
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)

    def metadata(self, index):
        """Read neutral sample tensors and text hidden rows without opening visual files."""
        row = self.rows[index]
        metadata = self._load(row["text_file"])
        if metadata["sample_id"] != row["sample_id"] or metadata["input_ids"].numel() != row["seq_len"]:
            raise ValueError("Borrowed feature metadata does not match the index row.")
        return metadata

    def __getitem__(self, index):
        return self.load(index)

    def load(self, index, *, pin_memory=False):
        row = self.rows[index]
        metadata = self.metadata(index)
        if len(row["visual_files"]) != self.visual_shards:
            raise ValueError("Wrong number of files for the borrowed visual partition.")
        parts = []
        layers = self.manifest["borrowed_layer_ids"]
        for part_index in range(self.shard_start, self.shard_stop):
            part = self._load(row["visual_files"][part_index])
            start, stop = _part_interval(row["visual_rows"], part_index, self.visual_shards)
            expected_shape = (stop - start, *self.manifest["visual_kv_shape"])
            if (part["visual_positions"].shape != (stop - start,) or part["visual_kv"].keys() != set(layers)
                    or any(tensor.shape != expected_shape
                           or str(tensor.dtype).removeprefix("torch.") != self.manifest["visual_kv_dtype"]
                           for pair in part["visual_kv"].values() for tensor in pair)):
                raise ValueError("Borrowed visual tensor shape or layer integrity check failed.")
            parts.append(part)

        def pack(tensors):
            if len(tensors) == 1:
                return tensors[0].pin_memory() if pin_memory else tensors[0]
            if pin_memory:
                first = tensors[0]
                shape = (sum(tensor.size(0) for tensor in tensors), *first.shape[1:])
                return torch.cat(tensors, out=torch.empty(shape, dtype=first.dtype, pin_memory=True))
            return torch.cat(tensors)

        if pin_memory:
            for name in _TEXT_TENSORS:
                metadata[name] = metadata[name].pin_memory()
        metadata["visual_positions"] = pack([part["visual_positions"] for part in parts])
        metadata["visual_kv"] = {
            layer: tuple(pack([part["visual_kv"][layer][index] for part in parts]) for index in (0, 1))
            for layer in layers
        }
        return metadata


def combine_borrowed_feature_stores(directory, sources):
    """Assemble standalone captures in the caller's sample order without copying same-volume tensors."""
    output = Path(directory)
    if output.exists():
        raise FileExistsError(output)
    stores = [BorrowedFeatureDataset(source) for source in sources]
    if not stores:
        raise ValueError("Provide at least one borrowed feature store.")
    manifest = stores[0].manifest
    common = ("identity", "capture_layer_ids", "borrowed_layer_ids", "hidden_size", "storage_dtype",
              "visual_token_ids", "visual_shards", "visual_kv_shape", "visual_kv_dtype", "target_head")
    if any(store.manifest.get(name) != manifest.get(name) for store in stores for name in common):
        raise ValueError("Borrowed feature stores need matching identity, layer layout, shard count and target head.")
    sample_ids = [row["sample_id"] for store in stores for row in store.rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate borrowed sample ID in the combined feature store.")

    def link_file(source, dest, entry):
        relative = entry["path"]
        path = dest / Path(relative).name
        original = source / relative
        if original.stat().st_size != entry["bytes"]:
            raise ValueError(f"Borrowed feature file size mismatch at {original}.")
        try:
            os.link(original, path)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            shutil.copyfile(original, path)
        return {**entry, "path": path.relative_to(stage).as_posix()}

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as staging:
        stage = Path(staging) / "features"
        stage.mkdir()
        link_file(stores[0].dir, stage, manifest["target_head"])
        rows = []
        for store in stores:
            for row in store.rows:
                dest = stage / f"sample-{len(rows):05d}"
                dest.mkdir()
                rows.append({
                    **row, "text_file": link_file(store.dir, dest, row["text_file"]),
                    "visual_files": [link_file(store.dir, dest, part) for part in row["visual_files"]],
                })
        write_jsonl(stage / "index.jsonl", rows)
        write_json(stage / "manifest.json", {**manifest, "num_samples": len(rows)})
        stage.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=combine_borrowed_feature_stores.__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args(argv)
    combine_borrowed_feature_stores(args.out, args.sources)


if __name__ == "__main__":
    main()
