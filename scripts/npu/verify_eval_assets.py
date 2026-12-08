#!/usr/bin/env python3
"""Independently recompute the zero-overlap receipt for frozen NPU evaluation assets.

Reads the three panel manifests and the paired training pool, re-hashes every
training image, and writes ``zero_overlap_receipt.json`` next to the aggregate
manifest. Exits nonzero when any panel-panel or panel-training image hash
collides or a panel is incomplete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

CHUNK = 8 * 1024 * 1024
PANELS = ("chartqa", "docvqa", "textvqa")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--panel-size", type=int, default=160)
    args = parser.parse_args(argv)
    root = args.root.resolve()

    panels = {}
    for name in PANELS:
        manifest = json.loads((root / "panels" / name / "manifest.json").read_text())
        panels[name] = {row["image_sha256"]: row["id"] for row in manifest["rows"]}
        if len(panels[name]) != args.panel_size:
            raise SystemExit(f"{name}: {len(panels[name])} distinct image hashes, need {args.panel_size}.")

    pairwise = {}
    names = sorted(panels)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            pairwise[f"{first}~{second}"] = len(set(panels[first]) & set(panels[second]))

    pool_manifest_path = root / "train_pool" / "train_pool_manifest.json"
    pool_manifest = json.loads(pool_manifest_path.read_text())
    media_dir = Path(pool_manifest["media_dir"])
    rows = [json.loads(line) for line in (root / "train_pool" / "regen" / "target_data.jsonl").open()]
    train_digests = {row["id"]: sha256_file(media_dir / str(row["images"][0])) for row in rows}
    panel_hashes = set().union(*(set(items) for items in panels.values()))
    panel_overlap = sorted(set(train_digests.values()) & panel_hashes)

    receipt = {
        "panel_counts": {name: len(items) for name, items in panels.items()},
        "pairwise_panel_image_overlap": pairwise,
        "pairwise_panel_overlap_total": sum(pairwise.values()),
        "panel_train_image_overlap": len(panel_overlap),
        "overlapping_train_image_sha256": panel_overlap[:8],
        "train_rows": len(train_digests),
        "unique_train_images": len(set(train_digests.values())),
        "duplicate_train_images": len(train_digests) - len(set(train_digests.values())),
        "method": "independent SHA-256 of raw image bytes read from the frozen panel and training artifacts",
        "hashes": {
            rel: sha256_file(root / rel) for rel in (
                "manifest.json", "model_manifest.json", "train_pool/train_pool_manifest.json",
                "train_pool/regen/target_data.jsonl",
                *(f"panels/{name}/manifest.json" for name in PANELS))
        },
    }
    receipt["verified"] = (receipt["pairwise_panel_overlap_total"] == 0
                           and receipt["panel_train_image_overlap"] == 0
                           and receipt["duplicate_train_images"] == 0)
    write_json(root / "zero_overlap_receipt.json", receipt)
    print(json.dumps({key: receipt[key] for key in (
        "panel_counts", "pairwise_panel_overlap_total", "panel_train_image_overlap",
        "train_rows", "duplicate_train_images", "verified")}, indent=2))
    return 0 if receipt["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
