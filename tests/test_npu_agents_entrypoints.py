"""Ascend NPU adaptation tests for the AGENTS.md entrypoints.

These tests exercise device-independent parsing and dispatch only; they never
require a real NPU. Cases that would initialise torch_npu are skipped when the
wheel is installed so the suite stays hermetic on CUDA/CPU hosts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from vlm_dflash import runtime
from vlm_dflash.runtime import DeviceResolutionError

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run_vela_v2_cluster_eval.sh"


def _run(*args, env=None):
    return subprocess.run(["bash", str(RUNNER), *map(str, args)], capture_output=True, text=True, env=env)


def _npu_plan():
    return {"tables": {
        "1": [{"id": "ar", "tool": "audit_native_verifier",
               "args": ["collect", "--mode", "sglang-deterministic", "--input", "{out}/in.json",
                        "--output", "{out}/raw/t1-ar.json", "--target", "/data/models/8b"],
               "artifact": "{out}/raw/t1-ar.json"}],
        "2": [{"id": "fit", "tool": "run_p0_borrowed_pair",
               "args": ["run-all", "--work", "{out}/pair8b", "--arms", "projected_topk", "borrowed_topk"],
               "artifact": "{out}/pair8b/train/train_summary.json"}],
        "3": [{"id": "cp8", "tool": "train_visual_sharded", "distributed": ["--standalone", "--nproc-per-node=8"],
               "args": ["--backend", "hccl", "--context-parallel-size", "8", "--out", "{out}/raw/t3-cp8"],
               "artifact": "{out}/raw/t3-cp8/train_summary.json"}],
        "4": [{"id": "regeneration", "tool": "p0_time_to_quality",
               "args": ["--receipt", "{out}/regen.json", "--artifact", "{out}/prepared/target_data.jsonl",
                        "--gpu-count", "1", "--", "python", "scripts/prepare_p0_assets.py"],
               "artifact": "{out}/regen.json"}],
    }}


def test_cluster_dry_run_accepts_npu_plan_without_writing(tmp_path):
    out = tmp_path / "npu run"
    out.mkdir()
    (out / "plan.json").write_text(json.dumps(_npu_plan()))
    result = _run("--table", "all", "--out", out, "--dry-run", env={**os.environ, "VELA_CLUSTER_DEVICE": "npu:0"})
    assert result.returncode == 0, result.stderr
    tables = json.loads(result.stdout)
    assert list(tables) == ["1", "2", "3", "4"]
    assert str(out / "pair8b") in tables["2"][0]["command"]
    assert tables["4"][0]["command"][-1] == "scripts/prepare_p0_assets.py"
    assert tables["4"][0]["artifact"] == str(out / "regen.json")
    assert sorted(path.name for path in out.iterdir()) == ["plan.json"]


def _fake_tool(tmp_path, name, body):
    path = tmp_path / name
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(0o755)
    return path


def test_preflight_routes_npu_doctor_and_records_npu_smi_topology(tmp_path):
    out = tmp_path / "run"
    calls = tmp_path / "calls"
    doctor = _fake_tool(tmp_path, "python", f'printf "%s\\n" "$*" >> "{calls}"\nprintf "{{}}\\n"\n')
    npu_smi_calls = tmp_path / "npu-smi-calls"
    npu_smi = _fake_tool(tmp_path, "npu-smi", f'printf "%s\\n" "$*" >> "{npu_smi_calls}"\nprintf "NPU topology\\n"\n')
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "VELA_CLUSTER_DOCTOR_PYTHON": str(doctor),
           "VELA_CLUSTER_DEVICE": "npu:0", "VELA_CLUSTER_TARGET": "ascend910b3-node-a"}
    assert _run("--preflight", "--out", out, env=env).returncode == 0
    assert calls.read_text().strip() == "-m vlm_dflash doctor --json --target ascend910b3-node-a --device npu:0"
    assert npu_smi_calls.read_text().strip() == "info -t topo"
    assert "NPU topology" in (out / "topo.txt").read_text()
    assert npu_smi.is_file()


def test_preflight_records_nvidia_smi_topology_for_cuda(tmp_path):
    out = tmp_path / "run"
    doctor = _fake_tool(tmp_path, "python", 'printf "{}\\n"\n')
    smi_calls = tmp_path / "smi-calls"
    _fake_tool(tmp_path, "nvidia-smi", f'printf "%s\\n" "$*" >> "{smi_calls}"\nprintf "GPU topology\\n"\n')
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "VELA_CLUSTER_DOCTOR_PYTHON": str(doctor),
           "VELA_CLUSTER_DEVICE": "cuda:0"}
    assert _run("--preflight", "--out", out, env=env).returncode == 0
    assert smi_calls.read_text().strip() == "topo -m"
    assert "GPU topology" in (out / "topo.txt").read_text()


def test_p0_parallel_devices_read_npu_allocation(monkeypatch):
    from scripts import run_p0_borrowed_pair as campaign

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5")
    assert campaign._parallel_devices(["5"], visible_count=1) == ["5"]
    with pytest.raises(ValueError, match="allocation"):
        campaign._parallel_devices(["0"], visible_count=1)
    with pytest.raises(ValueError, match="unique"):
        campaign._parallel_devices(["4", "4"], visible_count=2)
    with pytest.raises(ValueError, match="indices"):
        campaign._parallel_devices(["GPU-0123abcd-0000-0000-0000-000000000000"], visible_count=1)


def test_p0_parallel_plan_accepts_one_npu_lane(monkeypatch):
    from scripts import run_p0_borrowed_pair as campaign

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    plan = {"config_path": "unused.yaml"}
    monkeypatch.setattr(campaign, "load_config", lambda _: {"train": {"device": "npu:0"}, "target": {"device": "npu"}})
    assert campaign._parallel_devices([], plan=plan, visible_count=1) == ["0"]
    monkeypatch.setattr(campaign, "load_config", lambda _: {"train": {"device": "npu:1"}, "target": {"device": "npu:0"}})
    with pytest.raises(ValueError, match="one npu device"):
        campaign._parallel_devices([], plan=plan, visible_count=1)


@pytest.mark.skipif(runtime.npu_available(), reason="torch_npu is installed; boundary is device-dependent")
def test_train_opd_reports_actionable_npu_boundary(monkeypatch):
    from vlm_dflash.dflash import train_opd

    monkeypatch.setattr(train_opd, "require_single_device_target", lambda *_: None)
    monkeypatch.setattr(train_opd, "validate_runtime_config", lambda *_: None)
    with pytest.raises(ValueError, match="one device"):
        train_opd._shared_training_device({"train": {"device": "npu:1"}, "target": {"device": "npu:0"}})
    with pytest.raises(DeviceResolutionError, match="torch_npu"):
        train_opd._shared_training_device({"train": {"device": "npu:0"}, "target": {"device": "npu:0"}})


def test_train_opd_placement_does_not_require_torch_npu(monkeypatch):
    """Parsing npu strings must not construct torch.device before torch_npu loads."""
    from vlm_dflash.dflash import train_opd

    monkeypatch.setattr(train_opd, "require_single_device_target", lambda *_: None)
    monkeypatch.setattr(train_opd, "validate_runtime_config", lambda *_: None)
    assert train_opd.runtime.device_type("npu:3") == "npu"
    # Mismatched indices fail in the shared-head check before any device import.
    with pytest.raises(ValueError, match="one device"):
        train_opd._shared_training_device({"train": {"device": "npu:0"}, "target": {"device": "npu:3"}})


def test_time_to_quality_receipts_record_npu_visible_devices(tmp_path):
    from scripts import p0_time_to_quality as ttq
    from vlm_dflash.utils import read_json

    receipt = tmp_path / "receipt.json"
    env = {**os.environ, "ASCEND_RT_VISIBLE_DEVICES": "3", "CUDA_VISIBLE_DEVICES": "1"}
    ttq.measure(["true"], cwd=tmp_path, receipt_path=receipt, gpu_count=1, env=env)
    attempt = read_json(receipt)["attempts"][0]
    assert attempt["ascend_rt_visible_devices"] == "3"
    assert attempt["cuda_visible_devices"] == "1"


@pytest.mark.skipif(runtime.npu_available(), reason="torch_npu is installed; boundary is device-dependent")
def test_capture_video_features_npu_device_error_is_actionable(tmp_path, monkeypatch):
    from scripts import capture_video_features as capture

    monkeypatch.setattr(capture, "load_config", lambda _: {})
    monkeypatch.setattr(capture, "read_json", lambda _: {})
    args = SimpleNamespace(config=tmp_path / "c.yaml", contract=tmp_path / "contract.json", device="npu:0",
                           out=tmp_path / "unused")
    with pytest.raises(DeviceResolutionError, match="torch_npu"):
        capture.capture(args)


def test_missing_engine_audit_lane_is_reported_as_blocked():
    from vlm_dflash.eval import native_forensic_runtime as audit

    with pytest.raises(RuntimeError, match="BLOCKED/PENDING"):
        audit._import_engine("vllm_ascend_not_installed_xyz")
    with pytest.raises(RuntimeError, match="BLOCKED"):
        audit._engine_sources("vllm_ascend_not_installed_xyz")
