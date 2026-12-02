import io
import json
import re
import zipfile

import pytest


def test_streamed_longvale_member_is_atomic_and_uses_a_byte_range(tmp_path, monkeypatch):
    from scripts import fetch_longvale_media as media
    from scripts import prepare_slot_oracle_panels as shared
    from vlm_dflash.utils import sha256_file

    member = "video_train_7240/MA9W0NwiL_Y.mp4"
    contents = bytes(range(256)) * 180
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", compression=zipfile.ZIP_DEFLATED) as header:
        header.writestr(member, contents)
        header.writestr("video_train_7240/unrelated.mp4", bytes(range(256)) * 700)
    body = packed.getvalue()
    calls = []

    def respond(request, timeout):
        header = request.get_header("Range")
        start, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", header).groups())
        calls.append((start, end))
        response = io.BytesIO(body[start:end + 1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {start}-{end}/{len(body)}"}
        return response

    monkeypatch.setattr(shared, "urlopen", respond)
    monkeypatch.setattr(media, "urlopen", respond)
    with shared.RemoteZip(shared.Downloader(), "https://example.test/pinned.zip", len(body), len(body) - 256, None) as archive:
        info = archive.archive.getinfo(member)
        result = tmp_path / "selected.mp4"
        checksum, fetched = media.copy_member(archive, info, result)
        assert result.read_bytes() == contents and checksum == sha256_file(result)
        assert fetched == calls[-1][1] - calls[-1][0] + 1
        assert calls[-1][0] == info.header_offset

        def invalid_range(request, timeout):
            response = respond(request, timeout)
            response.status = 200
            return response

        monkeypatch.setattr(media, "urlopen", invalid_range)
        failed = tmp_path / "failed.mp4"
        with pytest.raises(ValueError, match="Expected HTTP 206"):
            media.copy_member(archive, info, failed)
        assert not failed.exists()


@pytest.mark.parametrize("endpoint,host", [(None, "https://huggingface.co"), ("https://hf-mirror.com/", "https://hf-mirror.com")])
def test_fetch_respects_hf_endpoint(tmp_path, monkeypatch, endpoint, host):
    from types import SimpleNamespace
    from scripts import fetch_longvale_media as fetch

    if endpoint is None:
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
    else:
        monkeypatch.setenv("HF_ENDPOINT", endpoint)
    video_id = "abcdefghijk"
    archive = "raw_videos_train/LongVALE_train_7240_part_1.zip"
    revision = "a" * 40
    index = tmp_path / "index.jsonl"
    inventory = tmp_path / "inventory.json"
    fetch.write_json(inventory, {
        "source": "ttgeng233/LongVALE", "source_revision": revision, "candidates": 1,
        "indexed_train_archives": [{"file": archive, "bytes": 100, "lfs_sha256": "b" * 64}],
    })
    index.write_text(json.dumps({"video_id": video_id, "member": f"{video_id}.mp4", "archive": archive}) + "\n")
    receipt = fetch.read_json(inventory)
    receipt["candidate_index_sha256"] = fetch.sha256_file(index)
    fetch.write_json(inventory, receipt)

    class ReachedArchive(Exception):
        pass

    def inspect_url(downloader, url, size, offset, cache):
        assert url == f"{host}/datasets/ttgeng233/LongVALE/resolve/{revision}/{archive}"
        raise ReachedArchive

    monkeypatch.setattr(fetch, "RemoteZip", inspect_url)
    with pytest.raises(ReachedArchive):
        fetch.run(SimpleNamespace(inventory=inventory, index=index, out=tmp_path / "out", limit=1, video_id=None))
