import errno
import hashlib

from PIL import Image, PngImagePlugin
import pytest
import torch

from vlm_dflash.utils import read_json, read_jsonl, sha256_file, sha256_json, write_json, write_jsonl


TARGET = {"model_fingerprint": "1" * 64, "processor_fingerprint": "2" * 64}


def image(path, value, comment=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("comment", comment)
    Image.new("RGB", (5, 4), (value, 1, 2)).save(path, pnginfo=metadata)


def row(name, filename):
    return {"id": name, "images": [filename], "conversations": [
        {"from": "human", "value": "<image>\nWhat is visible?"},
        {"from": "gpt", "value": "Original reference"},
    ]}


def panel(root, name, colors):
    data = root / "data"
    rows = []
    for index, color in enumerate(colors):
        filename = f"{index}.png"
        image(data / "images" / filename, color)
        rows.append(row(f"{name}-{index}", filename))
    write_json(data / "meta.json", {"media_dir": "images", "source": name, "split": "test"})
    write_jsonl(data / "val.jsonl", rows)
    return root


def training(root):
    data = root / "data"
    examples = [("overlap", 1), ("chart", 4), ("ocr", 5), ("repeated-pixels", 5)]
    originals, regenerated = [], []
    for index, (dataset, color) in enumerate(examples):
        name = f"sample-{index}"
        filename = f"{index}.png"
        image(data / "images" / filename, color, name)
        original = {**row(name, filename), "dataset": dataset}
        originals.append(original)
        regen = row(name, filename)
        regen["conversations"][1]["value"] = "Teacher answer"
        regen["regen"] = {"prompt_ids": [21, 22], "answer_ids": [23]}
        regenerated.append(regen)
    write_jsonl(data / "data.jsonl", originals)
    write_json(data / "meta.json", {"media_dir": "images"})
    write_jsonl(root / "regen/target_data.jsonl", regenerated)
    stats = {"greedy": True, "num_input": len(originals), "num_kept": len(regenerated), "num_skipped": 0}
    write_json(root / "regen/regen_stats.json", stats)
    write_json(root / "provenance.json", {"stages": {"regen": {
        "identity": TARGET, "code": "vlm_dflash.target.regen.run_regen", "stats": stats,
    }}})
    return root


def capture(root, tier):
    feature = root / "features"
    feature.mkdir(parents=True)
    source = {"sample_id": "clip", "video_sha256": "3" * 64, "frames_sha256": "4" * 64,
              "selected_frames": 2, "source_frame_indices": [0, 10], "timestamps_seconds": [0.0, 1.0]}
    inputs = torch.full((tier + 4,), 22, dtype=torch.int32)
    inputs[1:tier + 1] = 151656
    hidden = torch.ones((len(inputs), 2), dtype=torch.bfloat16)
    position = torch.arange(len(inputs), dtype=torch.int32).repeat(3, 1)
    spans = [[1, tier]]
    loss_mask = torch.arange(len(inputs)) >= len(inputs) - 2
    metadata = {"sample_id": "clip", "prompt_len": len(inputs) - 2, "answer_len": 2,
                "image_span": spans[0], "n_image_tokens": 0, "n_video_tokens": tier, "video_spans": spans}
    shard = feature / "shard_000.pt"
    torch.save({"samples": [{**metadata, "input_ids": inputs, "hidden": hidden,
                             "position3": position, "loss_mask": loss_mask, "truncated": False}]}, shard)
    write_jsonl(feature / "index.jsonl", [{**metadata, "shard": shard.name, "shard_index": 0, "seq_len": len(inputs)}])
    head = feature / "target_head.pt"
    torch.save({"model_fingerprint": TARGET["model_fingerprint"], "tie_word_embeddings": True,
                "embed_tokens": torch.ones((151_700, 2), dtype=torch.bfloat16)}, head)
    write_json(feature / "manifest.json", {
        "format": "vlm-dflash-features-v1", "schema_version": 2, "modality": "video", "source": source,
        "identity": {**TARGET, "capture_layer_ids": [24]}, "num_samples": 1, "num_truncated": 0,
        "capture_layer_ids": [24], "storage_dtype": "bfloat16", "hidden_layout": "concat_capture_layers",
        "seq_length": len(inputs), "hidden_size": 2, "tie_word_embeddings": True, "lm_head_saved": False,
        "visual_token_ids": [151656],
    })
    write_json(root / "capture_summary.json", {
        "model_fingerprint": TARGET["model_fingerprint"], "source": source,
        "video_token_id": 151656, "video_tokens": tier, "sequence_tokens": len(inputs),
        "prompt_tokens": metadata["prompt_len"], "answer_ids": [22, 22], "capture_layers": [24],
        "question": "What is shown?", "video_span_count": 1, "video_grid_thw": [[1, 2, tier * 2]],
        "hidden_shape": list(hidden.shape), "hidden_dtype": str(hidden.dtype), "hidden_capture": "selected",
        "position3_sha256": hashlib.sha256(position.numpy().tobytes()).hexdigest(),
        "hidden_sha256": hashlib.sha256(hidden.view(torch.uint8).numpy().tobytes()).hexdigest(),
        "prompt_ids_sha256": sha256_json(inputs[:-2].tolist()), "shard_size_bytes": shard.stat().st_size,
        "target_head_sha256": sha256_file(head),
    })
    return root


def test_stages_original_lineage_and_filters_byte_and_pixel_overlap(tmp_path):
    from scripts.prepare_p0_assets import prepare, verify

    source = training(tmp_path / "source")
    panels = {name: panel(tmp_path / name, name, [index + 1])
              for index, name in enumerate(("ocrbench", "chartqa", "allava"))}
    video = {name: capture(tmp_path / name, tier)
             for name, tier in (("32k", 32_768), ("64k", 65_536), ("128k", 131_072))}
    out = tmp_path / "out"
    manifest = prepare(out, [source], panels, video, train_min=2, panel_min=1)
    assert manifest["image_cohorts"]["train"]["counts"]["selected"] == 2
    assert manifest["image_cohorts"]["train"]["counts"]["evaluation_overlap"] == 1
    assert manifest["image_cohorts"]["train"]["counts"]["duplicate_image"] == 1
    rows = read_jsonl(out / "train/regen/target_data.jsonl")
    assert [r["dataset"] for r in rows] == ["chart", "ocr"]
    assert [r["regen"]["answer_ids"] for r in rows] == [[23], [23]]
    assert verify(out, train_min=2, panel_min=1) == manifest
    assert verify(out, train_min=2, panel_min=1)["video"]["128k"]["records"][0]["video_tokens"] == 131_072
    selected = out / "train/data/media" / rows[0]["images"][0]
    assert selected.stat().st_ino == (source / "data/images/1.png").stat().st_ino
    image(selected, 33)
    with pytest.raises(ValueError, match="changed"):
        verify(out, train_min=2, panel_min=1)


def test_rejects_regen_without_native_provenance(tmp_path):
    from scripts.prepare_p0_assets import prepare

    source = training(tmp_path / "source")
    (source / "provenance.json").unlink()
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="regen provenance"):
        prepare(out, [source], {}, {}, train_min=2, panel_min=1)
    assert not out.exists()


def test_video_rejects_size_mismatch_and_summary_only(tmp_path):
    from scripts.prepare_p0_assets import inspect_video

    root = capture(tmp_path / "capture", 32_768)
    with pytest.raises(ValueError, match="64k"):
        inspect_video(root, "64k")
    (root / "features/shard_000.pt").unlink()
    with pytest.raises(ValueError, match="shard_000.pt"):
        inspect_video(root, "32k")


def test_capture_rejects_hidden_bytes_changed_with_consistent_file_size(tmp_path):
    from scripts.prepare_p0_assets import inspect_video

    root = capture(tmp_path / "capture", 32_768)
    shard = root / "features/shard_000.pt"
    records = torch.load(shard, weights_only=True)
    records["samples"][0]["hidden"][0, 0] = 15
    torch.save(records, shard)
    with pytest.raises(ValueError, match="tensor digests"):
        inspect_video(root, "32k")


def test_staged_relative_media_link_survives_atomic_publication(tmp_path, monkeypatch):
    from scripts.prepare_p0_assets import link, stage_output

    source = tmp_path / "input" / "photo.png"
    image(source, 42)
    dest = tmp_path / "out"

    def different_device(src, dst):
        raise OSError(errno.EXDEV, "source and destination on separate filesystems")

    monkeypatch.setattr("os.link", different_device)
    with stage_output(dest) as stage:
        link(stage / "data/media/photo.png", source)
    assert (dest / "data/media/photo.png").resolve(strict=True) == source


def test_pinned_panel_rejects_changed_image_bytes(tmp_path):
    from scripts.prepare_p0_assets import fresh_digest, image_reader, load_panel, select_rows

    example_root = tmp_path / "ocrbench"
    media = example_root / "media/image.png"
    image(media, 17)
    rows = [row("ocrbench-1", media.name)]
    write_jsonl(example_root / "panel.jsonl", rows)
    write_jsonl(example_root / "references.jsonl", [{"id": "ocrbench-1", "answers": ["42"]}])
    write_json(example_root / "meta.json", {"media_dir": "media", "source": "OCRBench",
               "samples": [{"id": "ocrbench-1", "image_sha256": sha256_file(media)}]})
    image(media, 26)
    digest = fresh_digest()
    candidates, _ = load_panel(example_root, "ocrbench", digest)
    with pytest.raises(ValueError, match="image digest differs"):
        select_rows(candidates, image_reader(digest), set())


def test_accepts_a_frozen_subset_only_when_it_matches_archived_regeneration(tmp_path):
    from scripts.prepare_p0_assets import fresh_digest, load_training

    root = training(tmp_path / "source")
    current = root / "regen/target_data.jsonl"
    full = current.with_name("target_data_all.jsonl")
    current.rename(full)
    rows = read_jsonl(full)
    write_jsonl(current, rows[1:3])
    receipt = {"num_kept_total": len(rows), "num_frozen": 2, "num_dropped_excess": 2,
               "target_data_all_sha256": sha256_file(full), "frozen_file_sha256": sha256_file(current)}
    write_json(current.with_name("freeze_record.json"), receipt)
    assert len(load_training([root], fresh_digest())[0]) == 2

    rows[2]["regen"]["answer_ids"] = [99]
    write_jsonl(current, rows[1:3])
    receipt["frozen_file_sha256"] = sha256_file(current)
    write_json(current.with_name("freeze_record.json"), receipt)
    with pytest.raises(ValueError, match="frozen rows differ"):
        load_training([root], fresh_digest())


def test_native_regen_accepts_user_role_normalized_by_teacher(tmp_path):
    from scripts.prepare_p0_assets import fresh_digest, load_training

    root = training(tmp_path / "source")
    path = root / "data/data.jsonl"
    originals = read_jsonl(path)
    originals[0]["conversations"][0]["from"] = "user"
    write_jsonl(path, originals)
    assert len(load_training([root], fresh_digest())[0]) == len(originals)


def test_different_runtime_pixel_bounds_cannot_share_a_regenerated_cohort(tmp_path):
    from scripts.prepare_p0_assets import fresh_digest, load_training

    left, right = (training(tmp_path / name) for name in ("left", "right"))
    path = right / "provenance.json"
    provenance = read_json(path)
    provenance["stages"]["regen"]["identity"]["image_max_pixels"] = 1024
    write_json(path, provenance)
    with pytest.raises(ValueError, match="regeneration target identity differs"):
        load_training([left, right], fresh_digest())


def test_native_model_rgb_duplicate_is_detected_even_if_exif_orientation_differs(tmp_path):
    from scripts.prepare_p0_assets import Candidate, fresh_digest, image_reader, select_rows

    original, rotated = (tmp_path / name for name in ("original.png", "rotated.png"))
    rgb = Image.new("RGB", (5, 4), (44, 1, 2))
    rgb.save(original)
    exif = rgb.getexif()
    exif[274] = 6
    rgb.save(rotated, exif=exif)
    candidates = [Candidate(row(path.stem, path.name), tmp_path, 0, index)
                  for index, path in enumerate((original, rotated))]
    selected, _, counts = select_rows(candidates, image_reader(fresh_digest()), set())
    assert len(selected) == 1 and counts["duplicate_image"] == 1


def test_reusing_a_staged_panel_checks_lineage_media_digests(tmp_path, monkeypatch):
    from scripts import prepare_p0_assets as assets

    source = panel(tmp_path / "source", "ocrbench", [42])
    staged = tmp_path / "staged"
    monkeypatch.setattr(assets, "MIN_PANEL", 1)
    assets.stage_panel(staged, "ocrbench", source)
    image(next((staged / "data/media").iterdir()), 43)
    digest = assets.fresh_digest()
    candidates, _ = assets.load_panel(staged, "ocrbench", digest)
    with pytest.raises(ValueError, match="Panel lineage image digest differs"):
        assets.select_rows(candidates, assets.image_reader(digest), set())


def test_preparation_rejects_a_campaign_config_with_different_prompt_settings(tmp_path):
    from scripts.prepare_p0_assets import prepare

    source = training(tmp_path / "source")
    out = tmp_path / "out"
    config = {"target": {"chat_template_kwargs": {"enable_thinking": False}}}
    with pytest.raises(ValueError, match="campaign config preprocessing differs"):
        prepare(out, [source], {}, {}, config=config)
    assert not out.exists()


def test_regen_panel_checks_original_native_dataset_media_digests(tmp_path):
    from scripts.prepare_p0_assets import fresh_digest, image_reader, load_training, select_rows

    root = training(tmp_path / "source")
    rows = read_jsonl(root / "data/data.jsonl")
    records = [{"id": item["id"], "split": "train", "image": item["images"][0],
                "image_sha256": sha256_file(root / "data/images" / item["images"][0])} for item in rows]
    write_json(root / "data/manifest.json", {"num_train": len(records), "rows_sha256": sha256_json(records),
                                             "rows": records})
    image(root / "data/images/0.png", 37)
    digest = fresh_digest()
    candidates, _, _ = load_training([root], digest)
    with pytest.raises(ValueError, match="image digest differs"):
        select_rows(candidates, image_reader(digest), set(), 2048)


@pytest.mark.parametrize(
    ("count", "expected_max_bytes", "expected_prefix", "expected_pool"),
    [
        (100, 200 * 1024**2, 4 * 1024**2, 1_500),
        (160, 320 * 1024**2, 7 * 1024**2, 2_400),
        (20_000, 40_000 * 1024**2, 536_502_661, 300_000),
    ],
)
def test_fetch_panel_scales_allava_budget_and_prefix_with_count(
    tmp_path, monkeypatch, count, expected_max_bytes, expected_prefix, expected_pool
):
    from scripts import prepare_p0_assets as assets
    from scripts import prepare_slot_oracle_panels as slot

    seen = {}

    class FakeDownloader:
        def __init__(self, max_bytes=None):
            seen["max_bytes"] = max_bytes

        def fetch(self, url, file_size, *, byte_range=None, sha256=None, etag=None):
            seen["byte_range"] = byte_range
            return b"prefix-bytes"

    class FakeArchive:
        def __init__(self, downloader, **media):
            self.archive = self
            self.NameToInfo = {}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_first_json_rows(data, limit):
        seen["pool_size"] = limit
        return []

    monkeypatch.setattr(slot, "Downloader", FakeDownloader)
    monkeypatch.setattr(slot, "RemoteZip", FakeArchive)
    monkeypatch.setattr(slot, "ALLAVA_ANNOTATION_PREFIX", 12)
    monkeypatch.setattr(slot, "ALLAVA_ANNOTATION_PREFIX_SHA256", slot.digest(b"prefix-bytes"))
    monkeypatch.setattr(slot, "first_json_rows", fake_first_json_rows)
    monkeypatch.setattr(slot, "write_panel", lambda out, pairs, meta: list(pairs))

    with pytest.raises(ValueError, match="Found only 0 image-disjoint allava members"):
        assets.fetch_panel(tmp_path / "out", "allava", count)

    assert seen == {
        "max_bytes": expected_max_bytes,
        "byte_range": (0, expected_prefix),
        "pool_size": expected_pool,
    }
