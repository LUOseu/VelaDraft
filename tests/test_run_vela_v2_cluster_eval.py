import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run_vela_v2_cluster_eval.sh"


def run(*args, env=None):
    return subprocess.run(["bash", str(RUNNER), *map(str, args)], capture_output=True, text=True, env=env)


def write_plan(out, tables):
    out.mkdir()
    (out / "plan.json").write_text(json.dumps({"tables": tables}))


def test_help_and_bash_syntax():
    subprocess.run(["bash", "-n", str(RUNNER)], check=True)
    result = run("--help")
    assert result.returncode == 0
    for flag in ("--preflight", "--table", "--out", "--resume"):
        assert flag in result.stdout


def test_dry_run_formats_torchrun_without_touching_outputs(tmp_path):
    out = tmp_path / "run with spaces"
    write_plan(out, {"3": [{"id": "cp", "tool": "train_visual_sharded", "distributed": ["--nproc-per-node=8"],
                           "args": ["--out", "{out}/cp"], "artifact": "{out}/cp/train_summary.json"}]})
    result = run("--table", "3", "--out", out, "--dry-run")
    assert result.returncode == 0, result.stderr
    argv = json.loads(result.stdout)["3"][0]["command"]
    assert argv[1:5] == ["-m", "torch.distributed.run", "--nproc-per-node=8", "scripts/train_visual_sharded.py"]
    assert argv[-1] == str(out / "cp")
    assert list(out.iterdir()) == [out / "plan.json"]


@pytest.mark.parametrize("table", ["1", "all"])
def test_missing_or_unknown_stage_fails_before_running(tmp_path, table):
    out = tmp_path / "run"
    write_plan(out, {"1": [{"id": "ar", "tool": "unsupported", "args": []}]})
    result = run("--table", table, "--out", out, "--dry-run")
    assert result.returncode != 0
    assert "unsupported" in result.stderr


def test_preflight_calls_doctor_and_resume_checks_the_saved_command(tmp_path):
    out = tmp_path / "run"
    fake = tmp_path / "python"
    fake.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> \"$FAKE_CALLS\"\nprintf '{}\\n'\n")
    fake.chmod(0o755)
    calls = tmp_path / "calls"
    env = {**os.environ, "FAKE_CALLS": str(calls), "VELA_CLUSTER_DOCTOR_PYTHON": str(fake)}
    write_plan(out, {"2": [{"id": "summary", "tool": "run_p0_borrowed_pair", "python": str(fake),
                           "args": ["summarize", "--work", "{out}/pair"], "stdout": "{out}/summary.json"}]})
    assert run("--preflight", "--out", out, env=env).returncode == 0
    assert calls.read_text().strip() == "-m vlm_dflash doctor --json"
    assert run("--table", "2", "--out", out, env=env).returncode == 0
    assert run("--table", "2", "--out", out, "--resume", env=env).returncode == 0
    assert len(calls.read_text().splitlines()) == 2
    assert json.loads((out / "summary.json").read_text()) == {}
    plan = out / "plan.json"
    plan.write_text(plan.read_text().replace("/pair", "/different"))
    result = run("--table", "2", "--out", out, "--resume", env=env)
    assert result.returncode != 0
    assert "changed" in result.stderr
