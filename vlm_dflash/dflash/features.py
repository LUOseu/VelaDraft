"""Read captured feature shards and collate training batches."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from ..target.visual_probe import PROBE_TENSORS
from ..utils import read_json, read_jsonl, sha256_file, sha256_json

#: Content digest version for feature stores. Bumping this refuses exact
#: resume across the change instead of silently comparing digests from two
#: different schemes (see ``offline_feature_digest``).
OFFLINE_DIGEST_VERSION = "vlm-dflash-offline-store-digest-v2"


def offline_feature_digest(features_dir: str | Path) -> str:
    """Content digest over everything a training run consumes from a store.

    Covers the actual shard bytes, the index, the frozen head and the
    content-bearing manifest fields; absolute paths and timestamps stay out so
    the same store copied to another directory keeps its identity, while a
    changed shard, swapped head or edited index changes it.
    """
    features_dir = Path(features_dir)
    store = FeatureStore(features_dir)
    manifest = {key: value for key, value in store.manifest.items() if key != "identity"}
    identity = dict(store.manifest.get("identity") or {})
    identity.pop("target_model_path", None)
    shard_names = sorted({row["shard"] for row in store.rows})
    return sha256_json(
        {
            "version": OFFLINE_DIGEST_VERSION,
            "manifest": manifest,
            "identity": identity,
            "index_sha256": sha256_file(features_dir / "index.jsonl"),
            "shards": {name: sha256_file(features_dir / name) for name in shard_names},
            "target_head_sha256": sha256_file(features_dir / "target_head.pt"),
        }
    )


def capture_layer_layout(manifest: dict, contract_hidden_size: int | None = None) -> tuple[list[int], int | None]:
    """Ordered capture layer list + per-layer hidden size from a feature manifest.

    Stores written before ``capture_layer_ids`` / ``hidden_size`` existed
    captured exactly the draft routing (the old code's single layout), so the
    fallbacks describe a fact about the old format rather than a guess. The
    per-layer hidden size falls back to the live contract's text hidden size,
    which the identity gate has already pinned to the store's target.
    """
    raw = manifest.get("capture_layer_ids") or manifest.get("draft_layer_ids")
    if not raw:
        raise ValueError("feature manifest has no capture_layer_ids/draft_layer_ids layer list.")
    layer_ids = [int(layer) for layer in raw]
    hidden = manifest.get("hidden_size") or contract_hidden_size
    return layer_ids, (int(hidden) if hidden is not None else None)


def select_capture_layers(
    hidden: torch.Tensor,
    capture_layer_ids: list[int],
    context_layer_ids: list[int],
) -> torch.Tensor:
    """Slice a concatenated capture tensor to a method's ordered layer subset.

    The store layout is ``[batch, sequence, len(capture_layer_ids) * H]`` with
    the layers in ``capture_layer_ids`` order. Splitting on ``H`` depends on the
    recorded list (never on guessing the layout from the shape): a duplicate or
    unknown layer id fails loud with a recapture hint instead of silently
    reinterpreting channels.
    """
    capture = [int(layer) for layer in capture_layer_ids]
    context = [int(layer) for layer in context_layer_ids]
    if context == capture:
        return hidden
    if len(set(capture)) != len(capture):
        raise ValueError(
            f"capture_layer_ids {capture} contain duplicates; the concatenated layout cannot be "
            "split safely. Recapture with a unique, strictly increasing layer list."
        )
    if hidden.shape[-1] % len(capture) != 0:
        raise ValueError(
            f"captured feature width {hidden.shape[-1]} is not divisible by {len(capture)} capture "
            f"layers; the store layout does not match its manifest. Recapture the features."
        )
    per_layer = hidden.shape[-1] // len(capture)
    index = {layer: position for position, layer in enumerate(capture)}
    missing = [layer for layer in context if layer not in index]
    if missing:
        raise ValueError(
            f"method needs target layers {missing} but the feature store captured {capture}. "
            "Recapture with drafter.capture_layer_ids set to a superset of the method's layers."
        )
    if not context:
        raise ValueError("context_layer_ids must not be empty.")
    chunks = hidden.split(per_layer, dim=-1)
    return torch.cat([chunks[index[layer]] for layer in context], dim=-1)


class FeatureStore:
    """Random access over ``features/shard_*.pt`` described by ``index.jsonl``."""

    def __init__(self, features_dir: str | Path, *, mmap: bool = False, mmap_cache_shards: int = 1):
        if type(mmap_cache_shards) is not int or mmap_cache_shards < 1:
            raise ValueError("offline_feature_mmap_cache_shards must be a positive integer.")
        if mmap_cache_shards > 1 and not mmap:
            raise ValueError("offline_feature_mmap_cache_shards > 1 requires mmap.")
        self.dir = Path(features_dir)
        self.rows = read_jsonl(self.dir / "index.jsonl")
        self.manifest = read_json(self.dir / "manifest.json")
        self.mmap = mmap
        self.mmap_cache_shards = mmap_cache_shards
        self._shards = OrderedDict()
        self._cache_hits = 0
        self._shard_loads = 0

    def __len__(self) -> int:
        return len(self.rows)

    def _load_shard(self, name: str):
        if name in self._shards:
            self._cache_hits += 1
            self._shards.move_to_end(name)
            return self._shards[name]

        path = self.dir / name
        use_mmap = False
        if self.mmap:
            # Older pickle shards are readable, but their tensor data has to
            # be allocated eagerly. Keep at most one such shard per store.
            with path.open("rb") as file:
                use_mmap = file.read(4) == b"PK\x03\x04"
        shard = torch.load(path, map_location="cpu", weights_only=False, mmap=use_mmap)
        self._shard_loads += 1
        if not use_mmap:
            self._shards.clear()
        elif len(self._shards) == self.mmap_cache_shards:
            self._shards.popitem(last=False)
        self._shards[name] = shard
        return shard

    def cache_info(self) -> dict[str, int]:
        """Return process-local shard references held by this store and lookup counts."""
        return {"capacity_shards": self.mmap_cache_shards, "resident_shards": len(self._shards),
                "hits": self._cache_hits, "loads": self._shard_loads}

    def get(self, index: int) -> dict:
        row = self.rows[index]
        shard = self._load_shard(row["shard"])
        return shard["samples"][row["shard_index"]]


class FeatureDataset(Dataset):
    def __init__(self, features_dir: str | Path, *, mmap: bool = False, mmap_cache_shards: int = 1):
        self.store = FeatureStore(features_dir, mmap=mmap, mmap_cache_shards=mmap_cache_shards)
        self.image_token_id = None
        declared = self.store.manifest.get("visual_token_ids", [])
        if not isinstance(declared, list) or any(type(value) is not int or value < 0 for value in declared):
            raise ValueError("Feature manifest visual_token_ids must be a list of nonnegative integer token IDs.")
        self.visual_token_ids = tuple(declared)

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, index: int) -> dict:
        record = self.store.get(index)
        item = {
            "input_ids": record["input_ids"].to(torch.long),
            "loss_mask": record["loss_mask"].to(torch.float32),
            "hidden": record["hidden"],
            "position3": record["position3"].to(torch.long),
            "image_span": tuple(record["image_span"]),
            "sample_id": record["sample_id"],
        }
        if self.visual_token_ids:
            item["visual_token_ids"] = self.visual_token_ids
        # Capture-v2 stores additionally carry the target's final hidden state
        # (the teacher signal for distillation trainers). Old stores return None.
        if record.get("final_hidden") is not None:
            item["final_hidden"] = record["final_hidden"]
        # Multi-image / multi-turn records additionally carry the full span and
        # turn bookkeeping; v1 stores (and their online equivalents) lack them.
        if record.get("image_spans") is not None:
            item["image_spans"] = [tuple(span) for span in record["image_spans"]]
            item["n_turns"] = int(record.get("n_turns", 1))
        if record.get("turn_spans") is not None:
            item["turn_spans"] = [tuple(span) for span in record["turn_spans"]]
        probe = self.store.manifest.get("visual_probe")
        if probe is not None or "visual_probe_fingerprint" in record:
            if not probe or record.get("visual_probe_fingerprint") != probe["fingerprint"]:
                raise ValueError("Visual probe fingerprint differs between feature record and store manifest.")
            item.update({key: record[key] for key in PROBE_TENSORS})
            item["visual_probe_fingerprint"] = probe["fingerprint"]
        return item


def collate_features(batch: list[dict], image_token_id: int) -> dict:
    """Pad a batch of variable-length feature records for the trainer module."""
    lengths = [item["input_ids"].numel() for item in batch]
    max_len = max(lengths)
    size = len(batch)
    hidden_size = batch[0]["hidden"].shape[-1]
    input_ids = torch.zeros(size, max_len, dtype=torch.long)
    loss_mask = torch.zeros(size, max_len, dtype=torch.float32)
    hidden = torch.zeros(size, max_len, hidden_size, dtype=batch[0]["hidden"].dtype)
    position3 = torch.zeros(3, size, max_len, dtype=torch.long)
    # Only a fully capture-v2 batch carries the distillation teacher signal;
    # mixed batches would silently train JetSpec on zeros for part of the batch.
    has_final_hidden = all(item.get("final_hidden") is not None for item in batch)
    final_hidden = None
    if has_final_hidden:
        final_size = batch[0]["final_hidden"].shape[-1]
        final_hidden = torch.zeros(size, max_len, final_size, dtype=batch[0]["final_hidden"].dtype)
    for row, item in enumerate(batch):
        length = lengths[row]
        input_ids[row, :length] = item["input_ids"]
        loss_mask[row, :length] = item["loss_mask"]
        hidden[row, :length] = item["hidden"]
        position3[:, row, :length] = item["position3"]
        if has_final_hidden:
            final_hidden[row, :length] = item["final_hidden"]
    # The historical training key represents visual positions, including video
    # placeholders declared by the store. Padding has no source modality.
    image_mask = input_ids == image_token_id
    for row, item in enumerate(batch):
        additional_ids = item.get("visual_token_ids")
        if additional_ids:
            tokens = input_ids[row, :lengths[row]]
            image_mask[row, :lengths[row]] |= torch.isin(tokens, tokens.new_tensor(additional_ids))
        if image_token_id == 0:
            image_mask[row, lengths[row]:] = False
    collated = {
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "hidden": hidden,
        "position3": position3,
        "image_mask": image_mask,
        "lengths": torch.tensor(lengths, dtype=torch.long),
    }
    if final_hidden is not None:
        collated["final_hidden"] = final_hidden
    fingerprints = {item.get("visual_probe_fingerprint") for item in batch}
    if fingerprints != {None}:
        if len(fingerprints) != 1:
            raise ValueError("Cannot collate feature records with different visual probe fingerprints.")
        collated["visual_probe_fingerprint"] = fingerprints.pop()
        for key in PROBE_TENSORS:
            indexed = key in ("probe_positions", "visual_topk_indices")
            values = [item[key].long() if indexed else item[key] for item in batch]
            collated[key] = pad_sequence(values, batch_first=True, padding_value=-1 if indexed else 0)
    return collated
