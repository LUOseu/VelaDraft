"""Build a multi-capture FeatureStore view without copying the captured shards."""

import argparse
import hashlib
import json
from pathlib import Path


def link(stores, out, view_ids=None):
    if len(stores) < 2:
        raise ValueError("Provide at least two captured stores.")
    if view_ids is not None and (
        len(view_ids) != len(stores) or len(set(view_ids)) != len(stores) or not all(view_ids)
    ):
        raise ValueError("Provide one distinct, nonempty view ID per captured store.")
    manifests = [json.loads((store / "manifest.json").read_text()) for store in stores]
    base = manifests[0]
    fields = ("format", "schema_version", "identity", "storage_dtype", "draft_layer_ids", "capture_layer_ids",
              "hidden_size", "hidden_layout", "tie_word_embeddings", "lm_head_saved", "stores_final_hidden",
              "visual_token_ids", "modality")
    if any(manifest[field] != base[field] for manifest in manifests[1:] for field in fields):
        raise ValueError("Video feature layouts or target identities differ.")
    head = stores[0] / "target_head.pt"
    if not all(head.samefile(store / "target_head.pt") for store in stores[1:]):
        raise ValueError("The captured stores must share one frozen target head.")
    rows, shards, origins = [], [], {}
    for index, store in enumerate(stores):
        row, = map(json.loads, (store / "index.jsonl").read_text().splitlines())
        shard = (store / row["shard"]).resolve(strict=True)
        shard_name = f"shard_{index:03d}.pt"
        shards.append((shard_name, shard))
        row = {**row, "shard": shard_name}
        if view_ids is not None:
            row["capture_view_id"] = view_ids[index]
        rows.append(row)
        origins[row.get("capture_view_id", row["sample_id"])] = hashlib.sha256(
            (store / "manifest.json").read_bytes()
        ).hexdigest()
    if len(origins) != len(stores):
        raise ValueError("Provide distinct captured samples.")
    out.mkdir(parents=True, exist_ok=False)
    for name, source in shards:
        (out / name).symlink_to(source)
    (out / "target_head.pt").symlink_to(head.resolve())
    lengths = [row["seq_len"] for row in rows]
    manifest = {**base, "seq_length": max(m["seq_length"] for m in manifests),
                "num_samples": len(rows), "num_truncated": sum(m["num_truncated"] for m in manifests),
                "num_multi_turn": sum(m["num_multi_turn"] for m in manifests),
                "source": {"capture_manifests_sha256": origins},
                "seq_len_stats": {"min": min(lengths), "max": max(lengths), "mean": sum(lengths) / len(lengths)}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (out / "index.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, nargs="+", required=True)
    parser.add_argument("--view-ids", nargs="+", help="distinct IDs for captures of the same source clips")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    link(args.features, args.out, args.view_ids)
