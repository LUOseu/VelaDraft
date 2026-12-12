import io
import zipfile

import pytest
from PIL import Image

from vlm_dflash.data.sharegpt import load_sharegpt, row_image_path
from vlm_dflash.utils import read_json, read_jsonl, sha256_file


def test_range_reader_opens_only_requested_zip_ranges(monkeypatch):
    from scripts import prepare_slot_oracle_panels as prepare

    with io.BytesIO() as stream:
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("images/other.jpg", bytes(200_000))
            archive.writestr("images/selected.jpg", b"selected")
        contents = stream.getvalue()
    tail_start = contents.index(b"PK\x01\x02")

    def serve(request, *, timeout):
        start, stop = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        assert start > 0
        response = io.BytesIO(contents[start:stop + 1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {start}-{stop}/{len(contents)}"}
        return response

    monkeypatch.setattr(prepare, "urlopen", serve)
    downloader = prepare.Downloader()
    with prepare.RemoteZip(downloader, "https://example.test/archive.zip", len(contents),
                           tail_start, prepare.digest(contents[tail_start:])) as remote:
        assert remote.image("images/selected.jpg") == b"selected"
    assert downloader.received < 1024


def test_range_reader_rejects_server_returning_full_archive(monkeypatch):
    from scripts import prepare_slot_oracle_panels as prepare

    class UnboundedResponse(io.BytesIO):
        status = 200

        def read(self, size=-1):
            pytest.fail("An ignored Range header must be rejected before reading the body.")

    monkeypatch.setattr(prepare, "urlopen", lambda request, timeout: UnboundedResponse())
    with pytest.raises(ValueError, match="HTTP 206"):
        prepare.Downloader().fetch("https://example.test/archive.zip", 10, byte_range=(1, 3))


def test_downloader_respects_custom_max_bytes_budget(monkeypatch):
    from scripts import prepare_slot_oracle_panels as prepare

    with pytest.raises(ValueError, match="positive"):
        prepare.Downloader(max_bytes=0)

    assert prepare.Downloader().max_bytes == prepare.MAX_TRANSFER_BYTES

    def serve(request, *, timeout):
        start, stop = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
        size = stop - start + 1
        response = io.BytesIO(b"x" * size)
        response.status = 206
        response.headers = {"Content-Range": f"bytes {start}-{stop}/{total}"}
        return response

    monkeypatch.setattr(prepare, "urlopen", serve)
    total = 2 * prepare.MAX_TRANSFER_BYTES
    tight = prepare.Downloader(max_bytes=16)
    assert len(tight.fetch("https://example.test/data", total, byte_range=(0, 16))) == 16
    with pytest.raises(ValueError, match="16 B download budget"):
        tight.fetch("https://example.test/data", total, byte_range=(16, 17))

    wide = prepare.Downloader(max_bytes=2 * prepare.MAX_TRANSFER_BYTES)
    wide.received = prepare.MAX_TRANSFER_BYTES
    assert len(wide.fetch("https://example.test/data", total, byte_range=(0, 32))) == 32
    with pytest.raises(ValueError, match=f"{2 * prepare.MAX_TRANSFER_BYTES // prepare.MIB} MiB download budget"):
        wide.fetch("https://example.test/data", total, byte_range=(0, prepare.MAX_TRANSFER_BYTES))


def test_panel_keeps_source_identity_and_separate_exact_answers(tmp_path):
    from scripts import prepare_slot_oracle_panels as prepare

    with io.BytesIO() as stream:
        Image.new("RGB", (3, 4), (30, 60, 90)).save(stream, "PNG")
        image = stream.getvalue()
    source = {"dataset_name": "docVQA", "id": 51, "image_path": "docVQA/example.png",
              "question": "Read its name.", "type": "Doc-oriented VQA", "answers": ["A\n", "Ｂ"]}
    sample = prepare.ocrbench_sample(601, source, "Doc-oriented VQA")
    destination = tmp_path / "ocrbench"
    prepare.write_panel(destination, [(sample, image)], {"split": "test"})

    meta_path = destination / "meta.json"
    rows, media_dir = load_sharegpt(destination / "panel.jsonl", meta_path=meta_path)
    assert rows[0]["id"] == "docVQA:51"
    assert rows[0]["conversations"] == [{"from": "human", "value": "<image>\nRead its name."}]
    assert read_jsonl(destination / "references.jsonl") == [
        {"id": "docVQA:51", "task": "Doc-oriented VQA", "dataset_name": "docVQA", "answers": ["A\n", "Ｂ"]},
    ]
    image_path = row_image_path(rows[0], media_dir)
    assert image_path.read_bytes() == image
    meta = read_json(meta_path)
    assert meta["media_dir"] == "media"
    assert meta["samples"][0]["source_id"] == 51
    assert meta["samples"][0]["source_row"] == 601
    assert meta["samples"][0]["source_image_path"] == source["image_path"]
    assert meta["samples"][0]["image_sha256"] == sha256_file(image_path)
