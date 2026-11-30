from io import BytesIO
import hashlib
import subprocess

from PIL import Image

from vlm_dflash.utils import read_json, read_jsonl, write_json, write_jsonl


def png(color, *, compress_level=6):
    stream = BytesIO()
    Image.new("RGB", (8, 8), color).save(stream, format="PNG", compress_level=compress_level)
    return stream.getvalue()


def prepared_images(root, split, color):
    data = root / "data"
    media = data / "media"
    media.mkdir(parents=True)
    (media / "image.png").write_bytes(png(color))
    write_json(data / "meta.json", {"media_dir": "media"})
    write_jsonl(data / split, [{
        "id": root.name,
        "images": ["image.png"],
        "conversations": [{"from": "human", "value": "<image>\nWhat color?"},
                          {"from": "gpt", "value": color}],
    }])


def test_source_freeze_retains_unique_images_outside_all_reserved_cohorts(tmp_path, monkeypatch):
    from scripts import prepare_g0_training_pool as pool
    from scripts.prepare_p0_assets import fresh_digest, load_training

    heldout = tmp_path / "heldout"
    for name, color in zip(("ocrbench", "chartqa", "allava"), ("red", "green", "blue"), strict=True):
        prepared_images(heldout / name, "val.jsonl", color)
    prior = tmp_path / "prior"
    prepared_images(prior, "data.jsonl", "yellow")

    def rows(source, scratch):
        shard = {"file": "data/train-00000.parquet", "sha256": "a" * 64, "bytes": 1}
        for index, color in enumerate(("yellow", "green", "white", "white", "black")):
            yield shard, index, {
                "image": {"bytes": png(color, compress_level=0)},
                "query": "What color?",
                "label": [color],
            }

    monkeypatch.setattr(pool, "train_rows", rows)
    out = tmp_path / "raw"
    pool.prepare_source(out, heldout, pool.SOURCES["chartqa"], 2, exclude_train=[prior])

    published = read_jsonl(out / "data/data.jsonl")
    assert [row["conversations"][1]["value"] for row in published] == ["white", "black"]
    manifest = read_json(out / "source_manifest.json")
    assert manifest["source"]["revision"] == pool.SOURCES["chartqa"].revision
    assert manifest["split"] == "train"
    assert manifest["selected"] == 2 and manifest["overlap_skipped"] == 3
    rows, receipts, _ = load_training([out], fresh_digest(), regenerated=False)
    assert len(rows) == 2 and all(row.lineage_images for row in rows)
    assert "source_manifest.json" in receipts[0]["files"]


def test_download_retries_tls_handshake_without_new_curl_flags(tmp_path, monkeypatch):
    from scripts import prepare_g0_training_pool as pool

    output = tmp_path / "data.parquet"
    content = b"verified Parquet object"
    shard = {"file": "data/train-00000.parquet", "bytes": len(content),
             "sha256": hashlib.sha256(content).hexdigest()}
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(35, command)
        assert "--retry-all-errors" not in command
        output.write_bytes(content)
        return subprocess.CompletedProcess(command, 0, stdout=b"")

    monkeypatch.setattr(pool.subprocess, "run", run)
    monkeypatch.setattr("time.sleep", lambda _: None)
    pool.download_shard(pool.SOURCES["chartqa"], shard, output)
    assert calls[0] == calls[1]
    assert output.read_bytes() == content
