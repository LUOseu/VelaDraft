#!/usr/bin/env python3
"""Freeze a 50K–67K multi-domain image pool on the original G0 split."""

import argparse
import fcntl
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import prepare_g0_training_pool as sources
from scripts.prepare_p0_assets import (
    G0_TRAIN_SOURCE_FORMAT, PANELS, file_record, fresh_digest, load_training, stage_output, stage_regeneration,
)
from vlm_dflash.utils import read_json, read_jsonl, sha256_json, write_json, write_jsonl

BASE = {"chartqa": 2000, "textvqa": 4000, "vqav2": 4000}
# Materialize reasoning before adding more VQAv2 so a shared COCO image can
# serve the scarcer reasoning domain while both packs remain image-disjoint.
DOMAINS = {"docvqa": 6000, "aokvqa": 4000, "chartqa": 8000, "textvqa": 10000}


def build_plan(g0, heldout, size):
    targets = {**DOMAINS, "vqav2": size - sum(DOMAINS.values())}
    roots = [g0 / name for name in BASE]
    train, receipts, _ = load_training(roots, fresh_digest(), regenerated=False)
    counts = Counter(candidate.row["dataset"] for candidate in train)
    if counts != BASE:
        raise ValueError(f"Expected the original 10K G0 source cohorts, found {dict(counts)}.")
    for path, name in zip(roots, BASE, strict=True):
        spec = read_json(path / "source_manifest.json")["source"]
        source = sources.SOURCES[name]
        if (spec["repo"], spec["revision"]) != (source.repo, source.revision):
            raise ValueError(f"The G0 {name} source no longer matches its pinned upstream data.")
    panels = {}
    for panel in PANELS:
        _, receipt = sources.load_panel(heldout / panel, panel, fresh_digest())
        panels[panel] = receipt[0]
    return {"format": "vela-g2-frozen-training-pool-plan-v1", "size": size, "base_roots": list(map(str, roots)),
            "base_receipts": receipts, "base_ids_sha256": sha256_json([candidate.row["id"] for candidate in train]),
            "heldout": panels, "targets": targets,
            "additional": {name: target - counts[name] for name, target in targets.items()},
            "source_revisions": {name: sources.SOURCES[name].revision for name in targets},
            "pinned_train_shards": {name: sources.train_shards(sources.SOURCES[name]) for name in targets}}


def prepare(args):
    out, g0, heldout = (p.resolve() for p in (args.out, args.g0_sources, args.heldout))
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".pool.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _prepare(args, out, g0, heldout)


def stage_regeneration_extension(staged, extension, training, base_size):
    rows = training[base_size:]
    lineage = read_jsonl(staged / "train/lineage.jsonl")[base_size:]
    if [row["id"] for row in rows] != [entry["id"] for entry in lineage]:
        raise ValueError("The extension rows and source image lineage differ.")
    metadata = {"media_dir": str(staged / "train/data/media")}
    existing = extension.is_dir()
    with (nullcontext(extension) if existing else stage_output(extension)) as root:
        inputs, meta_path = root / "data/data.jsonl", root / "data/meta.json"
        if not existing:
            write_jsonl(inputs, rows)
            write_json(meta_path, metadata)
        elif read_jsonl(inputs) != rows or read_json(meta_path) != metadata:
            raise ValueError("The extension-only inputs changed after materialization.")
        lineage_path = root / "lineage.jsonl"
        if not lineage_path.is_file():
            pending = lineage_path.with_suffix(".jsonl.tmp")
            write_jsonl(pending, lineage)
            pending.replace(lineage_path)
        elif read_jsonl(lineage_path) != lineage:
            raise ValueError("The extension image lineage changed after materialization.")
        digest = fresh_digest()
        manifest = {"format": G0_TRAIN_SOURCE_FORMAT, "scope": "g2-regeneration-extension", "split": "train",
                    "selected": len(rows), "excluded_base_prefix": base_size,
                    "files": {str(path.relative_to(root)): file_record(path, digest)
                              for path in (inputs, meta_path, lineage_path)}}
        manifest_path = root / "source_manifest.json"
        if not manifest_path.is_file():
            write_json(manifest_path, manifest)
        elif read_json(manifest_path) != manifest:
            raise ValueError("The extension source manifest changed after materialization.")


def _prepare(args, out, g0, heldout):
    plan = build_plan(g0, heldout, args.size)
    plan_path = out / "plan.json"
    if plan_path.is_file():
        if read_json(plan_path) != plan:
            raise ValueError("Source receipts, held-out inputs or cohort settings changed. Use a new output directory.")
    else:
        write_json(plan_path, plan)
    if args.plan_only:
        print(plan_path)
        return
    roots = list(map(Path, plan["base_roots"]))
    for name, count in plan["additional"].items():
        path = out / "sources" / name
        source = sources.SOURCES[name]
        if not path.exists():
            sources.prepare_source(path, heldout, source, count, exclude_train=roots)
        candidates, _, _ = load_training([path], fresh_digest(), regenerated=False)
        receipt = read_json(path / "source_manifest.json")
        pinned = {item["file"]: item for item in plan["pinned_train_shards"][name]}
        if (len(candidates) != count or any(item.row["dataset"] != name for item in candidates)
                or any(item != pinned.get(item["file"]) for item in receipt["shards"])
                or receipt["source"]["revision"] != source.revision):
            raise ValueError(f"The materialized {name} cohort differs from its frozen G2 plan.")
        roots.append(path)
    staged = out / "regeneration-inputs"
    report = (read_json(staged / "regeneration_inputs.json") if staged.is_dir() else
              stage_regeneration(staged, roots, {name: heldout / name for name in PANELS}))
    digest = fresh_digest()
    if any(file_record(staged / "train" / name, digest) != record
           for name, record in report["training_input"]["files"].items()):
        raise ValueError("The staged regeneration inputs changed after materialization.")
    training = read_jsonl(staged / "train/data/data.jsonl")
    actual = Counter(row["dataset"] for row in training)
    if actual != plan["targets"] or report["training_input"]["counts"]["selected"] != args.size:
        raise ValueError(f"The held-out-exclusive pool does not satisfy the frozen domain quotas: {dict(actual)}.")
    base_size = sum(BASE.values())
    if sha256_json([row["id"] for row in training[:base_size]]) != plan["base_ids_sha256"]:
        raise ValueError("The staged pool changed the original G0 prefix order.")
    extension = out / "regeneration-extension"
    stage_regeneration_extension(staged, extension, training, base_size)
    write_json(out / "training_pool.json", {"unique_inputs": args.size, "domains": dict(actual),
                                            "prepared_run": str(staged / "train"),
                                            "regeneration_extension": str(extension),
                                            "regeneration_extension_manifest": str(extension / "source_manifest.json"),
                                            "base_prefix_inputs": base_size,
                                            "training_input": report["training_input"]})
    print(out / "training_pool.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g0-sources", required=True, type=Path, help="Directory with chartqa, textvqa and vqav2 G0 source receipts")
    parser.add_argument("--heldout", required=True, type=Path, help="Directory with the three original G0 held-out panels")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--size", type=int, default=50000)
    parser.add_argument("--plan-only", action="store_true", help="Freeze source revisions, shard hashes and domain quotas without downloading images")
    args = parser.parse_args()
    if not 50000 <= args.size <= 67000:
        parser.error("Use between 50,000 and 67,000 unique G2 references.")
    prepare(args)


if __name__ == "__main__":
    main()
