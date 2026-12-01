import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import pytest
import torch
from torch import distributed as dist


def _assert_exact(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_exact(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        for a, b in zip(actual, expected, strict=True):
            _assert_exact(a, b)
    else:
        assert actual == expected


def test_failed_atomic_save_preserves_previous_state(tmp_path, monkeypatch):
    from vlm_dflash.dflash.visual_sharded_state import _atomic_save

    path = tmp_path / "train_state.pt"
    _atomic_save({"step": 1}, path)

    def fail(_state, stream):
        stream.write(b"incomplete checkpoint")
        raise OSError("injected storage failure")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="injected"):
        _atomic_save({"step": 2}, path)
    assert torch.load(path, weights_only=True) == {"step": 1}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
def test_native_borrowed_capture_runs_the_two_rank_cli_with_compact_disk_dtypes(tmp_path):
    from tests.test_multifidelity_control import _fixture, disk_control
    from vlm_dflash.dflash.borrowed_features import BorrowedFeatureDataset, write_borrowed_feature_sample

    paths, _ = disk_control.__wrapped__(tmp_path)
    parent = torch.load(paths.checkpoint, weights_only=False)
    cfg = _fixture()[0].draft_model.config.to_dict()
    cfg["dflash_config"].update(spatial_rope_enabled=True, spatial_rope_mode="replace",
                               spatial_rope_sections=[3, 3, 2], spatial_rope_interleaved=True)
    parent.update(format="vlm-dflash-ckpt-v1", attention_backend="sdpa", draft_config=cfg)
    torch.save(parent, paths.checkpoint)
    manifest = json.loads((paths.features / "manifest.json").read_text())
    sample = torch.load(paths.features / "shard_000.pt", weights_only=False)["samples"][0]
    index = json.loads((paths.features / "index.jsonl").read_text().splitlines()[0])
    visual = torch.arange(2, 6)
    text = torch.arange(sample["input_ids"].numel())
    text = text[~torch.isin(text, visual)]
    native = tmp_path / "native"
    native.mkdir()
    shutil.copyfile(paths.features / "target_head.pt", native / "target_head.pt")
    donors = list(range(cfg["num_hidden_layers"]))
    write_borrowed_feature_sample(native, {
        "sample_id": index["sample_id"], "input_ids": sample["input_ids"].int(), "loss_mask": sample["loss_mask"].bool(),
        "position3": sample["position3"].int(), "prompt_len": index["prompt_len"], "answer_len": index["answer_len"],
        "text_positions": text, "text_hidden": sample["hidden"][text].contiguous(), "visual_positions": visual,
        "visual_kv": {layer: tuple(torch.randn(len(visual), cfg["num_key_value_heads"], cfg["head_dim"])
                                   for _ in range(2)) for layer in donors},
    }, {**manifest, "borrowed_layer_ids": donors, "hidden_size": json.loads(paths.contract.read_text())["text"]["hidden_size"],
        "capture_layer_ids": manifest.get("capture_layer_ids", manifest["draft_layer_ids"])}, visual_shards=4)
    with socket.socket() as gate:
        gate.bind(("127.0.0.1", 0))
        port = gate.getsockname()[1]
    out = tmp_path / "native-output"
    completed = subprocess.run([
        sys.executable, "-m", "torch.distributed.run", "--master-addr", "127.0.0.1", "--master-port", str(port),
        "--nproc-per-node", "2", "scripts/train_visual_sharded.py", "--backend", "gloo",
        "--features", str(native), "--contract", str(paths.contract), "--checkpoint", str(paths.checkpoint),
        "--native-borrowed-kv", "--steps", "1", "--anchors", "4", "--profile-phases", "--no-save-weights", "--out", str(out),
    ], cwd=Path(__file__).resolve().parents[1], env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True, text=True, timeout=90)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    summary = json.loads((out / "train_summary.json").read_text())
    assert summary["feature_digest"] == BorrowedFeatureDataset(native).digest
    assert summary["native_borrowed_kv"] and summary["updated_draft"]
    assert summary["visual_rows_per_rank"] == [2, 2]


def test_length_schedule_keeps_ties_and_the_partial_window():
    from scripts.train_visual_sharded import _eligible_schedule

    data = [
        {"input_ids": torch.zeros(length), "loss_mask": torch.full((length,), supervised)}
        for length, supervised in ((8, True), (5, False), (6, True), (6, True), (7, True), (10, True), (4, True))
    ]
    assert _eligible_schedule(data, 4, 0) == ([0, 2, 3, 4, 5, 6], None)
    assert _eligible_schedule(data, 4, 4) == ([0, 2, 3, 4, 5, 6], [1, 2, 3, 0, 5, 4])


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Requires Gloo")
@pytest.mark.parametrize(("context_size", "bucket_steps"), [(1, 0), (2, 0), (1, 2)])
def test_bf16_captured_mesh_continuation_matches_uninterrupted_adamw(tmp_path, context_size, bucket_steps):
    from tests.test_multifidelity_control import _fixture, disk_control

    paths, _ = disk_control.__wrapped__(tmp_path)
    initial = torch.load(paths.checkpoint, weights_only=False)
    initial.update(format="vlm-dflash-ckpt-v1", attention_backend="sdpa",
                   draft_config=_fixture()[0].draft_model.config.to_dict())
    torch.save(initial, paths.checkpoint)
    if context_size == 2:
        # Skipping an unsupervised record makes the true cursor differ from the update number.
        shard_path = paths.features / "shard_000.pt"
        shard = torch.load(shard_path, weights_only=False)
        shard["samples"][1]["loss_mask"] = torch.zeros_like(shard["samples"][1]["loss_mask"])
        torch.save(shard, shard_path)
    elif bucket_steps:
        shard_path = paths.features / "shard_000.pt"
        shard = torch.load(shard_path, weights_only=False)
        index_path = paths.features / "index.jsonl"
        rows = [json.loads(line) for line in index_path.read_text().splitlines()]
        for sample, row, length in zip(shard["samples"], rows, (16, 24, 18, 22), strict=True):
            for name in ("input_ids", "loss_mask", "hidden"):
                sample[name] = sample[name][:length]
            sample["position3"] = sample["position3"][:, :length]
            row["seq_len"] = length
            row["answer_len"] = length - row["prompt_len"]
        torch.save(shard, shard_path)
        index_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    prefix = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1",
        "--nproc-per-node", "2", "scripts/train_visual_sharded.py", "--backend", "gloo",
        "--context-parallel-size", str(context_size),
        "--draft-dtype", "bfloat16", "--anchors", "3", "--features", str(paths.features),
        "--contract", str(paths.contract), "--checkpoint", str(paths.checkpoint),
        "--save-state-every", "2", "--no-save-weights", "--profile-phases",
    ]
    if bucket_steps:
        prefix += ["--length-bucket-steps", str(bucket_steps)]

    def launch(out, steps, *flags):
        process = subprocess.run(
            [*prefix, "--steps", str(steps), "--out", str(out), *flags],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1"},
            capture_output=True, text=True, timeout=150,
        )
        assert process.returncode == 0, process.stdout + process.stderr
        return torch.load(out / "train_state.pt", map_location="cpu", weights_only=True)

    uninterrupted = launch(tmp_path / "full", 4)
    split = tmp_path / "split"
    first = launch(split, 2)
    resumed_out = tmp_path / "resumed"
    resumed = launch(resumed_out, 4, "--resume-state", str(split / "train_state.pt"))
    assert first["step"] == 2 and resumed["step"] == uninterrupted["step"] == 4
    if context_size == 2:
        assert [r["cursor"] for r in first["ranks"]] == [3, 3]
        assert [r["cursor"] for r in resumed["ranks"]] == [5, 5]
    _assert_exact(resumed, uninterrupted)
    report = json.loads((resumed_out / "train_summary.json").read_text())
    assert report["resumed_from_step"] == 2
    if bucket_steps:
        assert report["sample_ids_per_data_group"] == [["0", "3", "0", "3"], ["2", "1", "2", "1"]]
        assert resumed["plan"]["length_bucket_steps"] == bucket_steps
    elif context_size == 1:
        assert report["sample_ids_per_data_group"] == [["0", "2", "0", "2"], ["1", "3", "1", "3"]]
    else:
        assert report["sample_ids"] == ["0", "2", "3", "0"]
    assert report["losses"] == uninterrupted["losses"]
    per_rank = report["profile"]["rank_updates"]
    assert len(per_rank) == 2
    assert [[row["step"] for row in updates] for updates in per_rank] == [[3, 4], [3, 4]]
    expected = [["0", "3"], ["2", "1"]] if bucket_steps else (
        [["0", "2"], ["1", "3"]] if context_size == 1 else [["3", "0"], ["3", "0"]]
    )
    assert [[row["sample_id"] for row in updates] for updates in per_rank] == expected

    if context_size == 1 and not bucket_steps:
        same_target = launch(tmp_path / "same", 4, "--resume-state", str(resumed_out / "train_state.pt"))
        _assert_exact(same_target, resumed)

    from vlm_dflash.dflash.visual_sharded_state import load_sharded_state

    mismatch = {"length_bucket_steps": 1} if bucket_steps else {"grad_bucket_bytes": 100}
    with pytest.raises(ValueError, match=next(iter(mismatch))):
        load_sharded_state(resumed_out / "train_state.pt", plan={**resumed["plan"], **mismatch},
                           total_steps=5, draft=None, named_masters={}, optimizer=None, device=torch.device("cpu"))
