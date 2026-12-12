import json
import signal
import sys
from types import SimpleNamespace

import pytest

from scripts.velaserve_suite.a800 import _exit_on_signal, board_spec, build_plan, idle_a800, record_case_hashes
from scripts.velaserve_suite.a800_assets import verify_media
from scripts.velaserve_suite.a800_preflight import _test_partitions, _test_receipt
from vlm_dflash.utils import sha256_file


def inventory():
    return {name: {"frames": 4096} for name in ("316", "555", "403", "516")}


def test_full_plan_extends_core_with_matching_memory_and_reference(tmp_path):
    core = build_plan(tmp_path, inventory(), suite="core", mem_fraction=.80)
    full = build_plan(tmp_path, inventory(), suite="full", mem_fraction=.80)
    assert [job["stage"] for job in full["jobs"]].count(0) == 3
    assert full["jobs"][:len(core["jobs"])] == core["jobs"]
    assert len(full["jobs"]) == 29
    for job in full["jobs"]:
        if "table" not in job:
            continue
        command = job["command"]
        assert command[command.index("--mem-fraction") + 1] == "0.8"
        if job["table"] == 5 and job["arm"] != "triton-ar":
            assert command[command.index("--analytical-reference") + 1].endswith("/table5-triton-ar.json")
    assert build_plan(tmp_path, inventory(), suite="core", mem_fraction=.72)["jobs"] != core["jobs"]


def test_board_peak_and_gpu_guard():
    assert board_spec("NVIDIA A800-SXM4-80GB")["peak_hbm_gb_s"] == 2039
    assert board_spec("NVIDIA A800 80GB PCIe")["peak_hbm_gb_s"] == 1935
    valid = {"index": 0, "name": "NVIDIA A800-SXM4-80GB", "total_mib": 81920, "used_mib": 15, "pids": []}
    assert idle_a800([valid]) == valid
    with pytest.raises(RuntimeError, match="idle"):
        idle_a800([{**valid, "pids": [123]}])
    with pytest.raises(RuntimeError, match="A800"):
        idle_a800([{**valid, "name": "NVIDIA H100"}])


def test_incremental_receipt_hashes_preserve_previous_observations(tmp_path):
    path = tmp_path / "table2-triton-ar.json"
    case = {"workload": {"id": "video-16384-c1"}, "status": "complete", "requests": []}
    path.write_text(json.dumps({"cases": [case]}))
    record_case_hashes(tmp_path)
    first = json.loads((tmp_path / "case-checksums.json").read_text())
    record_case_hashes(tmp_path)
    assert json.loads((tmp_path / "case-checksums.json").read_text()) == first
    case["requests"] = [{"id": "a"}]
    path.write_text(json.dumps({"cases": [case]}))
    record_case_hashes(tmp_path)
    observed = json.loads((tmp_path / "case-checksums.json").read_text())
    assert observed[0] == first[0]
    assert len(observed) == 2
    assert observed[0]["sha256"] != observed[1]["sha256"]


def test_video_inventory_reads_official_ids_and_cpu_geometry(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    youtube = ("source-316", "source-555", "source-403", "source-516", "long-clip")
    ids = ("316", "555", "403", "516", "625")
    base = tmp_path / "videomme"
    videos = base / "videos"
    videos.mkdir(parents=True)
    pq.write_table(pa.table({"video_id": ids, "videoID": youtube}), base / "annotations.parquet")
    paths = [videos / f"{name}.mp4" for name in (*ids[:-1], youtube[-1])]
    for path in paths:
        path.write_bytes(path.name.encode())

    class Reader:
        def __init__(self, path, *, ctx, width, height, num_threads):
            assert ctx == "cpu" and (width, height, num_threads) == (512, 256, 2)

        def __len__(self):
            return 2112

        def get_batch(self, indices):
            assert indices == [0, 1056, 2111]
            return SimpleNamespace(shape=(3, 256, 512, 3))

        def get_avg_fps(self):
            return 24.

    monkeypatch.setitem(sys.modules, "decord", SimpleNamespace(VideoReader=Reader, cpu=lambda _: "cpu"))
    observed = verify_media(tmp_path, {"videos": {path.stem: sha256_file(path) for path in paths[:-1]}})
    assert set(observed) == set(ids)
    assert observed["625"]["name"] == "long-clip.mp4"
    assert 131072 in observed["316"]["eligible_visual_tokens"]


def test_preflight_test_receipt_distinguishes_compatibility_dependencies(tmp_path):
    log = tmp_path / "pytest.log"
    result = _test_receipt('CPU test packages {"transformers":"5.12.1"}\n'
                           "12 passed, 2 skipped, 1 warning in 3s\ntrailing warning\n", log)
    assert result["packages"]["transformers"] == "5.12.1"
    assert (result["passed"], result["skipped"], result["failures"]) == (12, 2, 0)


def test_supervisor_term_can_unwind_and_preserve_shell_exit_status():
    with pytest.raises(SystemExit) as halted:
        _exit_on_signal(signal.SIGTERM, None)
    assert halted.value.code == 143


def test_low_memory_partitions_include_all_test_files_once(tmp_path):
    directory = tmp_path / "tests"
    directory.mkdir()
    names = ["test_benchmark_visual_sharding.py", "test_visual_sharded_resume.py", "example_test.py"]
    for name in names:
        (directory / name).touch()
    groups = _test_partitions(tmp_path, 2**31)
    assert groups == [["tests/example_test.py"], ["tests/test_benchmark_visual_sharding.py"],
                      ["tests/test_visual_sharded_resume.py"]]
    assert _test_partitions(tmp_path, 10**10) == [["tests"]]
