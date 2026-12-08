from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace


def test_nccl_summary_uses_synchronized_cpu_range_when_kineto_mirrors_it_on_the_gpu():
    from scripts.summarize_visual_sharding_nccl import UPDATE, rank_communication

    events = [
        {"name": UPDATE, "cat": "user_annotation", "ph": "X", "ts": 10, "dur": 100},
        {"name": UPDATE, "cat": "gpu_user_annotation", "ph": "X", "ts": 20, "dur": 80},
        {"name": "ncclKernel", "cat": "kernel", "ph": "X", "ts": 12, "dur": 10, "args": {"External id": 41}},
        {"name": "ncclKernel", "cat": "kernel", "ph": "X", "ts": 35, "dur": 35, "args": {"External id": 42}},
        {"name": "vela.parameter_gradient_all_reduce", "cat": "user_annotation", "ph": "X", "ts": 19, "dur": 8,
         "pid": 1, "tid": 2},
        {"name": "record_param_comms", "cat": "cpu_op", "ph": "X", "ts": 20, "dur": 4, "pid": 1, "tid": 2,
         "args": {"External id": 42}},
        {"name": "record_param_comms", "cat": "cpu_op", "ph": "X", "ts": 20, "dur": 4, "pid": 1, "tid": 3,
         "args": {"External id": 41}},
        {"name": "matmul", "cat": "kernel", "ph": "X", "ts": 15, "dur": 30},
        {"name": "_shard_forward", "cat": "kernel", "ph": "X", "ts": 20, "dur": 3},
        {"name": "_shard_backward", "cat": "kernel", "ph": "X", "ts": 30, "dur": 10},
        {"name": "_shard_backward", "cat": "kernel", "ph": "X", "ts": 35, "dur": 10},
    ]
    result = rank_communication({"traceEvents": events})
    assert result["training_region_us"] == 100
    assert result["nccl_kernel_launches"] == 2
    assert result["nccl_active_fraction"] == 0.45
    assert result["nccl_exposed_fraction"] == 0.28
    assert result["first_nccl_only_exposed_gpu_us"] == 3
    assert result["nccl_exposed_without_first_gpu_us"] == 25
    assert result["visual_shard_forward_gpu_us"] == 3
    assert result["visual_shard_backward_gpu_us"] == 15
    assert result["visual_shard_backward_kernel_launches"] == 2
    assert result["parameter_gradient_nccl_kernel_launches"] == 1
    assert result["parameter_gradient_nccl_active_us"] == 35
    assert result["parameter_gradient_nccl_exposed_us"] == 25


def test_explicit_matrix_arms_preserve_mesh_and_report_actual_capture_rows(tmp_path, monkeypatch):
    from scripts import run_visual_sharded_matrix as matrix
    from vlm_dflash.utils import read_json, sha256_file, write_json

    features = tmp_path / "capture"
    features.mkdir()
    contract, checkpoint = tmp_path / "contract.json", tmp_path / "checkpoint"
    contract.write_text("{}")
    checkpoint.write_text("initial weights")
    record = {
        "features": str(features), "contract": str(contract), "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint), "feature_digest": "frozen-records",
    }
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"32768": record})
    monkeypatch.setattr(matrix, "CONTEXTS", (32768,))
    monkeypatch.setattr(matrix, "preflight", lambda ranks, backend: None)
    launched = []

    def launch(command, *, cwd, env, stdout, stderr, check):
        launched.append(command)
        context = int(command[command.index("--context-parallel-size") + 1])
        out = Path(command[command.index("--out") + 1])
        out.mkdir()
        summary = {
            "input": "offline", "feature_digest": record["feature_digest"],
            "initial_checkpoint_sha256": record["checkpoint_sha256"], "backend": "nccl",
            "context_parallel_size": context, "data_parallel_size": 2 // context,
            "visual_exchange": "kv" if "--visual-exchange" in command else "query",
        }
        if "--frozen-visual-kv" in command:
            summary["frozen_visual_kv"] = True
        update = {
            "step": 1, "visual_rows": 33792, "supervised_slots": 36, "update_seconds": 0.5,
            "peak_allocated_bytes_per_rank": [1024, 900],
        }
        if context == 1:
            update.update(visual_rows=67584, samples=[{"visual_rows": 33792}] * 2, supervised_slots=72)
        summary["profile"] = {"updates": [update, {**update, "step": 2}]}
        write_json(out / "train_summary.json", summary)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(matrix.subprocess, "run", launch)
    args = SimpleNamespace(out=tmp_path / "out", ranks=2, steps=2, anchors=64, save_state_every=2, fused_visual=True,
                           backend="nccl", capture_manifest=manifest, method=list(matrix.METHODS))
    assert matrix.run(args) == 0
    assert len(launched) == 3

    assert "--fused-visual" in launched[0] and all("--fused-visual" not in cmd for cmd in launched[1:])
    assert "--visual-exchange" not in launched[0]
    assert all(cmd[cmd.index("--visual-exchange") + 1] == "kv" for cmd in launched[1:])
    result = read_json(args.out / "matrix_summary.json")
    for name, runs in result["methods"].items():
        case = runs["32768"]
        assert case["observed_visual_rows_per_reference"] == [33792]
        assert case["references_per_update"] == (2 if name == "pure-dp" else 1)
        assert case["supervised_slots_per_second"] == (144 if name == "pure-dp" else 72)
        assert case["measured_updates"] == [2]
    assert matrix.run(args) == 0
    assert len(launched) == 3

    args.method = ["query-exchange-frozen-kv"]
    args.visual_bucket = [131072]
    args.out = tmp_path / "frozen"
    write_json(manifest, {"131072": record})
    assert matrix.run(args) == 0
    assert "--frozen-visual-kv" in launched[-1] and "--fused-visual" in launched[-1]
    result = read_json(args.out / "matrix_summary.json")
    assert result["methods"][args.method[0]]["131072"]["frozen_visual_kv"] is True


def test_matrix_timeout_terminates_only_its_worker_group_and_preserves_resume(tmp_path, monkeypatch):
    from scripts import run_visual_sharded_matrix as matrix

    signals, waits = [], []
    checkpoint = None

    class HangingTraining:
        pid = 12345

        def __init__(self, command, *, start_new_session, **kwargs):
            nonlocal checkpoint
            assert start_new_session
            assert Path(command[command.index("--run-path") + 1]).is_absolute()
            out = Path(command[command.index("--out") + 1])
            out.mkdir()
            checkpoint = out / "train_state.pt"
            checkpoint.write_bytes(b"committed update")
            (out / "train_summary.json").write_text("{}")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self, timeout=None):
            waits.append(timeout)
            if timeout is not None:
                raise subprocess.TimeoutExpired("test-training", timeout)
            return -signal.SIGKILL

    monkeypatch.setattr(matrix.subprocess, "Popen", HangingTraining)
    monkeypatch.setattr(matrix.os, "killpg", lambda group, sig: signals.append((group, sig)))
    args = SimpleNamespace(ranks=2, steps=8, anchors=32, save_state_every=2, fused_visual=False,
                           backend="nccl", case_timeout_seconds=1)
    out = tmp_path / "result"
    result = matrix.run_case(args, out, 32768, None, "pure-dp")
    assert result["returncode"] == 124 and result["timed_out"] is True
    assert "exceeded 1 seconds" in Path(result["log"]).read_text()
    assert waits == [1, 10, None]
    assert signals == [(12345, signal.SIGTERM), (12345, signal.SIGKILL)]
    assert checkpoint.read_bytes() == b"committed update"

    def resume(command, **kwargs):
        assert command[command.index("--resume-state") + 1] == str(checkpoint)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(matrix.subprocess, "run", resume)
    args.case_timeout_seconds = None
    assert matrix.run_case(args, out, 32768, None, "pure-dp")["returncode"] == 1
