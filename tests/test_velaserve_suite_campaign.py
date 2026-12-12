import json
from pathlib import Path

import pytest

from scripts.velaserve_suite.campaign import campaign_jobs, command_for, gpu_is_idle, run_campaign


MANIFEST = {"format": "velaserve-suite-manifest-v1", "image_count": 80, "runs": [
    {"table": 1, "arm": "vela-triton"},
    {"table": 1, "arm": "triton-ar"},
    {"table": 2, "arm": "vllm-ar"},
    {"table": 2, "arm": "vela-flashinfer"},
    {"table": 3, "arm": "vela-static"},
    {"table": 3, "arm": "vela-triton"},
    {"table": 4, "arm": "projected"},
]}
for run in MANIFEST["runs"]:
    run["workloads"] = [{"id": f"case{run['table']}"}]


def test_campaign_order_and_upgraded_arms():
    jobs = campaign_jobs(MANIFEST, "baseline")
    assert [job.table for job in jobs] == [2, 2, 3, 3, 1, 1, 4]
    assert {(job.table, job.arm) for job in campaign_jobs(MANIFEST, "unified")} == {
        (1, "vela-triton"), (2, "vela-flashinfer"), (3, "vela-triton"),
    }


def test_commands_use_pinned_runtime_and_positive_resume_scope(tmp_path):
    job = campaign_jobs(MANIFEST, "baseline")[0]
    assert job.arm == "vllm-ar"
    command = command_for(job, source=Path("/source"), output=tmp_path, checkpoint=None)
    assert "/envs/c1vllm/bin/python" in command[0]
    assert command[command.index("--data-root") + 1] == "/tmp/vela-g0-ssd-20261130.q9cdF7"
    assert "--stage-timing" not in command
    assert "--checkpoint" not in command
    upgraded = campaign_jobs(MANIFEST, "unified")[0]
    export = Path("/exports/pavb")
    command = command_for(upgraded, source=Path("/source"), output=tmp_path, checkpoint=export)
    assert "--stage-timing" in command
    assert command[-2:] == ["--checkpoint", str(export)]


@pytest.mark.parametrize("used,pids,expected", [("15", "", True), ("15", "123", False), ("500", "", False),
                                               ("N/A", "", False), ("40", "N/A", False)])
def test_device_gate_fails_closed_on_invalid_telemetry(used, pids, expected):
    assert gpu_is_idle(used, pids) is expected


def test_resume_skips_complete_existing_output_and_records_failure(tmp_path):
    out = tmp_path / "results"
    out.mkdir()
    calls = []

    def execute(command):
        calls.append(command)
        table = int(command[command.index("--table") + 1])
        arm = command[command.index("--arm") + 1]
        assert command[command.index("--image-count") + 1] == "80"
        failed = arm == "vela-flashinfer"
        (out / f"table{table}-{arm}.json").write_text(json.dumps({
            "format": "velaserve-suite-v1", "table": table, "arm": arm, "status": "failed" if failed else "complete",
            "cases": [{"workload": {"id": f"case{table}"}}],
        }))
        return {"returncode": 9 if failed else 0}

    options = dict(mode="baseline", source=tmp_path, output=out, checkpoint=None, execute=execute)
    first = run_campaign(MANIFEST, revision="one", **options)
    assert {(row["table"], row["arm"]): row["status"] for row in first}[2, "vela-flashinfer"] == "failed"
    result = run_campaign(MANIFEST, revision="one", **options)
    outcomes = {(row["table"], row["arm"]): row["status"] for row in result}
    assert outcomes[2, "vllm-ar"] == "reused"
    assert outcomes[2, "vela-flashinfer"] == "retained_partial"
    assert len(calls) == 7
    assert all(row["status"] == "retained_partial" for row in run_campaign(MANIFEST, revision="two", **options))
    assert (out / "campaign-status.json").is_file()


def test_gate_preparation_inherits_fixed_gpu_and_instruments_queue_samples(tmp_path):
    import subprocess

    prior = tmp_path / "prior"
    root = tmp_path / "new"
    prior.mkdir()
    (root / "source").mkdir(parents=True)
    for name in ("panel.py", "activate_stage_hooks.py", "kernel_benchmark.py", "phase1-target.csv",
                 "prefill_envelopes.py", "summarize_video_gate.py"):
        (prior / name).write_text("")
    (prior / "phase2_stages.py").write_text(
        'def install():\n'
        '    nested = False\n\n'
        '    def wrap(cls, method, phase, *, detail=False):\n'
        '        def measured():\n'
        '            if current is None or (nested and not detail) or torch.cuda.is_current_stream_capturing():\n'
        '                return\n'
        '            if not detail:\n'
        '                nested = True\n'
        '            try:\n'
        '                pass\n'
        '            finally:\n'
        '                if not detail:\n'
        '                    nested = False\n'
        '    if True:\n'
        '            current["step"] = batch.forward_iter\n'
    )
    (prior / "queue.sh").write_text('#!/usr/bin/env bash\nroot=/tmp/vela_serve_v3/phase34\ncd "$root"\nexec 9>lock\n')
    script = Path(__file__).resolve().parents[1] / "scripts/velaserve_suite/prepare_phase34_gates.sh"
    subprocess.run(["bash", str(script), str(root), str(prior)], check=True)
    assert (root / "gates/source").resolve() == root / "source"
    assert 'devices=("${VELA_GATE_GPU:?}")' in (root / "gates/queue.sh").read_text()
    assert 'current["waiting_requests"] = len(self.waiting_queue)' in (root / "gates/phase2_stages.py").read_text()
    generated = (root / "gates/phase2_stages.py").read_text()
    assert "phase in detail_active if detail else nested" in generated
    assert "detail_active.add(phase)" in generated and "detail_active.remove(phase)" in generated
    compile(generated, "phase2_stages.py", "exec")
