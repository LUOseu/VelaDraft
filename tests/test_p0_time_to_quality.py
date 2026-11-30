import sys

import pytest

from scripts import p0_time_to_quality as ttq
from scripts import run_p0_borrowed_pair as campaign
from vlm_dflash.utils import read_json, sha256_file, write_json


def test_gpu_time_includes_prior_failed_attempt_and_shared_preparation(tmp_path):
    checkpoint = tmp_path / "ckpt_step0000001.pt"
    checkpoint.write_bytes(b"checkpoint")
    receipt = {
        "attempts": [
            {"gpu_count": 2, "wall_seconds": 120.0, "returncode": 1, "artifacts": {}},
            {"gpu_count": 2, "wall_seconds": 1000.0, "returncode": 0, "artifacts": {
                checkpoint.name: {**ttq.artifact_stamp(checkpoint), "wall_seconds": 60.0},
            }},
        ],
    }
    assert ttq.gpu_seconds(receipt) == 2240.0
    assert ttq.gpu_seconds(receipt, artifact=checkpoint) == 360.0
    assert ttq.training_clock([0.5, 1], shared_gpu_seconds=360, train_gpu_count=2) == [720.0, 1620.0]
    with pytest.raises(ValueError, match="first milestone"):
        ttq.training_clock([0.1, 1], shared_gpu_seconds=360, train_gpu_count=2)


def test_measured_command_records_real_completion_and_artifact(tmp_path):
    artifact = tmp_path / "artifact.json"
    path = tmp_path / "receipt.json"
    command = [sys.executable, "-c", "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text('{}')", str(artifact)]
    ttq.measure(command, cwd=tmp_path, receipt_path=path, gpu_count=1, artifact_dir=tmp_path,
                artifact_pattern=artifact.name)
    receipt = read_json(path)
    assert receipt["attempts"][0]["returncode"] == 0
    assert 0 < ttq.gpu_seconds(receipt, artifact=artifact) <= ttq.gpu_seconds(receipt)
    write_json(artifact, {"changed": True})
    with pytest.raises(ValueError, match="observed artifact"):
        ttq.gpu_seconds(receipt, artifact=artifact)


def test_common_regeneration_is_charged_even_without_a_stage_one_cache(tmp_path):
    rows = tmp_path / "target_data.jsonl"
    rows.write_text("{}\n")
    receipt = tmp_path / "regeneration.json"
    write_json(receipt, {"attempts": [{"wall_seconds": 50.0, "gpu_count": 2, "returncode": 0,
        "artifacts": {rows.name: {**ttq.artifact_stamp(rows), "wall_seconds": 49.0}}}]})
    plan = {"train_rows_path": str(rows), "reference_prefill_cache": None,
            "common_preparation_receipt": {"path": str(receipt), "sha256": sha256_file(receipt)}}
    assert campaign._shared_preparation(tmp_path, plan)["gpu_seconds"] == 100
