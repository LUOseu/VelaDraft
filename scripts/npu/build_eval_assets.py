#!/usr/bin/env python3
"""Freeze zero-leakage NPU evaluation panels, a matched training subset, and the model manifest.

Run on the shared-disk host with a CPU-only Python that has pyarrow:

    nice -n 19 /opt/veladraft-env/bin/python scripts/npu/build_eval_assets.py \
        --assets-root /data/veladraft/assets \
        --shared-run /data/veladraft/results/shared_data \
        --out /data/veladraft/npu_v2/agents_eval

No accelerator is used. Panels are three 160-image, mutually hash-disjoint
held-out sets (ChartQA / DocVQA / TextVQA). The paired training subset reuses
real Qwen3-VL-8B regenerated rows from ``shared_run/regen/target_data.jsonl``
and excludes every image whose SHA-256 appears in any panel. The manifest
records the 0-overlap receipt and the SHA-256 of every frozen control file.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import random
import sys
from pathlib import Path

CHUNK = 8 * 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def image_suffix(data: bytes, hint: str | None = None) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if hint:
        lowered = str(hint).lower()
        for suffix in (".png", ".jpg", ".jpeg"):
            if lowered.endswith(suffix):
                return ".jpg" if suffix == ".jpeg" else suffix
    raise ValueError("Unrecognised embedded image bytes: expected PNG or JPEG magic.")


def parquet_rows(path: Path) -> list[dict]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(4)
    pa.set_io_thread_count(4)
    return pq.read_table(path).to_pylist()


def build_panel(name: str, source_files: list[Path], rows: list[dict], *, key, make_sample,
                out: Path, size: int, seed: int, used: set[str]) -> dict:
    """Select ``size`` rows with globally unique image SHA-256 values."""
    ordered = sorted(rows, key=key)
    rng = random.Random(seed)
    images_dir = out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    prompt_rows, manifest_rows = [], []
    for index in rng.sample(range(len(ordered)), len(ordered)):
        row = ordered[index]
        blob = row.get("image", {}).get("bytes")
        if not isinstance(blob, (bytes, bytearray)) or not blob:
            continue
        digest = sha256_bytes(bytes(blob))
        if digest in used:
            continue
        sample = make_sample(row, index)
        if sample is None:
            continue
        sample_id, question = sample
        image_name = f"{sample_id}{image_suffix(bytes(blob), row.get('image', {}).get('path'))}"
        image_path = images_dir / image_name
        if not image_path.exists() or image_path.read_bytes() != bytes(blob):
            image_path.write_bytes(bytes(blob))
        used.add(digest)
        prompt_rows.append({"id": sample_id,
                            "conversations": [{"from": "human", "value": question},
                                              {"from": "gpt", "value": ""}],
                            "images": [image_name]})
        manifest_rows.append({"id": sample_id, "image": image_name, "image_sha256": digest,
                              "question_sha256": sha256_bytes(question.encode()),
                              "source_row": index})
        if len(prompt_rows) == size:
            break
    if len(prompt_rows) < size:
        raise ValueError(f"{name}: only {len(prompt_rows)} distinct-image rows, need {size}.")
    write_jsonl(out / f"{name}_v1.jsonl", prompt_rows)
    write_jsonl(out / "data" / "val.jsonl", prompt_rows)
    (out / "data" / "data.jsonl").write_text("")
    write_json(out / "data" / "meta.json", {"media_dir": "../images", "source": name})
    manifest = {
        "panel": name, "num_images": len(prompt_rows), "selection": f"seeded sample (seed={seed}) "
        "over rows sorted by the panel key, skipping repeated image bytes",
        "source_files": [{"name": path.name, "sha256": sha256_file(path)} for path in source_files],
        "rows": manifest_rows,
    }
    write_json(out / "manifest.json", manifest)
    return {"images": len(prompt_rows), "prompt_path": str(out / "data" / "val.jsonl"),
            "media_dir": str(images_dir), "manifest_sha256": sha256_file(out / "manifest.json"),
            "rows_sha256": sha256_bytes(json.dumps(manifest_rows, sort_keys=True).encode())}


def build_panels(args, out: Path) -> tuple[dict, set[str]]:
    used: set[str] = set()
    panels = {}
    root = out / "panels"
    chart_files = sorted((args.assets_root / "raw/chartqa/data").glob("test-*.parquet"))
    if not chart_files:
        raise FileNotFoundError("no ChartQA test shards under assets/raw/chartqa/data")
    panels["chartqa"] = build_panel(
        "chartqa", chart_files, parquet_rows(chart_files[0]), out=root / "chartqa",
        size=args.panel_size, seed=args.seed, used=used,
        key=lambda row: (str(row.get("query", "")), str(row.get("label")), int(row.get("human_or_machine", 0))),
        make_sample=lambda row, index: (f"chartqa-test-{index:06d}", str(row["query"]).strip()),
    )
    doc_files = sorted((args.assets_root / "raw/docvqa/DocVQA").glob("train-*.parquet"))
    if not doc_files:
        raise FileNotFoundError("no DocVQA shards under assets/raw/docvqa/DocVQA")
    panels["docvqa"] = build_panel(
        "docvqa", doc_files[:1], parquet_rows(doc_files[0]), out=root / "docvqa",
        size=args.panel_size, seed=args.seed + 1, used=used,
        key=lambda row: (int(row["questionId"]), int(row["docId"])),
        make_sample=lambda row, index: (f"docvqa-trainpage-{index:06d}", str(row["question"]).strip()),
    )
    text_files = sorted((args.assets_root / "raw/textvqa/data").glob("train-*.parquet"))
    if not text_files:
        raise FileNotFoundError("no TextVQA shards under assets/raw/textvqa/data")
    panels["textvqa"] = build_panel(
        "textvqa", text_files[:1], parquet_rows(text_files[0]), out=root / "textvqa",
        size=args.panel_size, seed=args.seed + 2, used=used,
        key=lambda row: (int(row["question_id"]), str(row["image_id"])),
        make_sample=lambda row, index: (f"textvqa-train-{index:06d}", str(row["question"]).strip()),
    )
    return panels, used


def eligible(row: dict, seq_length: int) -> bool:
    if row.get("image_turns") is not None:
        return False
    if len(row.get("conversations") or []) != 2 or len(row.get("images") or []) != 1:
        return False
    regen = row.get("regen") or {}
    prompt, answer = regen.get("prompt_ids"), regen.get("answer_ids")
    return bool(prompt) and isinstance(answer, list) and bool(answer) and len(prompt) + 8 <= seq_length


def sample_training_pool(args, panels: dict, used: set[str], out: Path) -> dict:
    regen_path = args.shared_run / "regen" / "target_data.jsonl"
    media_dir = args.shared_run / "data" / "images"
    if not regen_path.is_file():
        raise FileNotFoundError(regen_path)
    want = args.train_rows + args.spare_rows
    heap: list[tuple[str, int, dict]] = []
    eligible_count = 0
    with regen_path.open() as handle:
        for line_number, line in enumerate(handle):
            row = json.loads(line)
            if not eligible(row, args.record_seq_length):
                continue
            eligible_count += 1
            key = sha256_bytes(f"{args.seed}:{row.get('id')}".encode())
            entry = (-int(key[:16], 16), line_number, row)
            if len(heap) < want:
                heapq.heappush(heap, entry)
            elif entry[0] > heap[0][0]:
                heapq.heapreplace(heap, entry)
    if eligible_count < args.train_rows:
        raise ValueError(f"only {eligible_count} eligible regenerated rows; need {args.train_rows}.")
    ordered = [entry[2] for entry in sorted(heap, key=lambda item: -item[0])]
    selected, selected_digests, seen_images = [], [], set()
    skipped_panel, skipped_missing = 0, 0
    for row in ordered:
        image = media_dir / str(row["images"][0])
        if not image.is_file():
            skipped_missing += 1
            continue
        digest = sha256_file(image)
        if digest in used:
            skipped_panel += 1
            continue
        if digest in seen_images:
            continue
        seen_images.add(digest)
        selected.append(row)
        selected_digests.append(digest)
        if len(selected) == args.train_rows:
            break
    if len(selected) < args.train_rows:
        raise ValueError(f"only {len(selected)} leak-free rows after panel exclusion.")
    pool = out / "train_pool"
    write_jsonl(pool / "regen" / "target_data.jsonl", selected)
    write_jsonl(pool / "data" / "data.jsonl",
                ({"id": row["id"], "images": row["images"], "conversations": row["conversations"]}
                 for row in selected))
    write_json(pool / "data" / "meta.json", {"media_dir": str(media_dir), "source": "shared_data/regenerated"})
    prefixes: dict[str, int] = {}
    for row in selected:
        prefix = str(row["id"]).split("-", 1)[0]
        prefixes[prefix] = prefixes.get(prefix, 0) + 1
    smoke = [row["id"] for row in selected[:args.smoke_rows]]
    overlap = set(selected_digests) & used
    manifest = {
        "train_rows": len(selected), "eligible_rows_in_source": eligible_count,
        "source_regen": str(regen_path), "source_regen_sha256": sha256_file(regen_path),
        "media_dir": str(media_dir), "source_prefix_counts": prefixes,
        "selection": "smallest sha256(seed:id) priority among eligible rows, excluding panel image hashes",
        "skipped_panel_overlap": skipped_panel, "skipped_missing_image": skipped_missing,
        "panel_image_overlap": len(overlap), "train_image_sha256": selected_digests,
        "smoke_rows": args.smoke_rows, "smoke_ids_sha256": sha256_bytes(
            json.dumps(smoke).encode()), "pool_rows_sha256": sha256_file(pool / "regen" / "target_data.jsonl"),
    }
    write_json(pool / "train_pool_manifest.json", manifest)
    return manifest


def model_manifest(args, out: Path) -> dict:
    model = args.assets_root / "models/Qwen3-VL-8B-Instruct"
    if not model.is_dir():
        raise FileNotFoundError(model)
    files = {}
    for path in sorted(model.iterdir()):
        if path.is_file() and (path.suffix == ".safetensors" or path.name in (
                "config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json",
                "tokenizer_config.json", "video_preprocessor_config.json", "model.safetensors.index.json")):
            files[path.name] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
    revision = None
    metadata = model / ".cache/huggingface/download/model-00001-of-00004.safetensors.metadata"
    if metadata.is_file():
        revision = metadata.read_text().splitlines()[0].strip() or None
    manifest = {"repo": "Qwen/Qwen3-VL-8B-Instruct",
                "model_path": str(model), "revision_from_cache_metadata": revision,
                "weights_total_bytes": sum(item["size"] for name, item in files.items()
                                           if name.endswith(".safetensors")),
                "hashing": "single-pass SHA-256 over local files", "files": files}
    write_json(out / "model_manifest.json", manifest)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, default=Path("/data/veladraft/assets"))
    parser.add_argument("--shared-run", type=Path, default=Path("/data/veladraft/results/shared_data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel-size", type=int, default=160)
    parser.add_argument("--train-rows", type=int, default=12288)
    parser.add_argument("--spare-rows", type=int, default=4096)
    parser.add_argument("--smoke-rows", type=int, default=2048)
    parser.add_argument("--record-seq-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-model-manifest", action="store_true")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; use a fresh frozen-assets directory.")
    out.mkdir(parents=True, exist_ok=True)
    panels, used = build_panels(args, out)
    pool = sample_training_pool(args, panels, used, out)
    model = None if args.skip_model_manifest else model_manifest(args, out)
    total = sum(panel["images"] for panel in panels.values())
    panel_hashes = {name: {row["image_sha256"] for row in json.loads(
        (out / "panels" / name / "manifest.json").read_text())["rows"]} for name in sorted(panels)}
    names = sorted(panel_hashes)
    pairwise = {f"{first}~{second}": len(panel_hashes[first] & panel_hashes[second])
                for index, first in enumerate(names) for second in names[index + 1:]}
    pairwise_total = sum(pairwise.values())
    if pairwise_total or pool["panel_image_overlap"]:
        raise ValueError(f"Nonzero image overlap: pairwise={pairwise}, "
                         f"panel_train={pool['panel_image_overlap']}.")
    manifest = {
        "asset_version": 1, "sprint": "2a",
        "panel_size": args.panel_size, "total_panel_images": total,
        "panels": panels,
        "train_pool": pool,
        "zero_overlap": {
            "pairwise_panel_image_overlap": pairwise,
            "pairwise_panel_image_overlap_total": pairwise_total,
            "panel_train_image_overlap": pool["panel_image_overlap"],
            "method": "SHA-256 of raw image bytes; training rows dropped when any hash matches a panel",
            "verified": pairwise_total == 0 and pool["panel_image_overlap"] == 0,
        },
        "record_seq_length": args.record_seq_length,
        "model_manifest": "model_manifest.json" if model is not None else None,
        "control_files_sha256": {},
    }
    artifacts = ["model_manifest.json", "train_pool/train_pool_manifest.json",
                 "train_pool/regen/target_data.jsonl", "train_pool/data/data.jsonl"]
    for name in panels:
        artifacts += [f"panels/{name}/manifest.json", f"panels/{name}/{name}_v1.jsonl",
                      f"panels/{name}/data/val.jsonl", f"panels/{name}/data/meta.json"]
    manifest["control_files_sha256"] = {
        rel: sha256_file(out / rel) for rel in artifacts if (out / rel).is_file()}
    control = out / "manifest.json"
    write_json(control, manifest)
    print(json.dumps({"panels": {name: panel["images"] for name, panel in panels.items()},
                      "train_rows": pool["train_rows"], "panel_image_overlap": pool["panel_image_overlap"],
                      "manifest": str(control)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
