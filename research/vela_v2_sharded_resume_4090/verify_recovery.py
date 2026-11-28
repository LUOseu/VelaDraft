"""Interrupt a CUDA checkpoint write and compare the recovered run with an uninterrupted one."""

import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import train_visual_sharded
from vlm_dflash.dflash.visual_sharded_state import FORMAT


def assert_exact(actual, expected):
    if isinstance(expected, torch.Tensor):
        if (actual.dtype != expected.dtype or actual.shape != expected.shape
                or not torch.equal(actual.contiguous().reshape(-1).view(torch.uint8),
                                   expected.contiguous().reshape(-1).view(torch.uint8))):
            raise ValueError("Recovery changed checkpoint tensor bytes.")
    elif isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("The recovered checkpoint fields changed.")
        for key in expected:
            assert_exact(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        for left, right in zip(actual, expected, strict=True):
            assert_exact(left, right)
    elif actual != expected:
        raise ValueError("The recovered checkpoint metadata changed.")


def interrupted(argv):
    save = torch.save

    def stop_during_write(state, stream, *args, **kwargs):
        if isinstance(state, dict) and state.get("format") == FORMAT and state["step"] == 4:
            stream.write(b"incomplete optimizer checkpoint")
            stream.flush()
            print("INTERRUPTED_DURING_STEP_4_CHECKPOINT", flush=True)
            os._exit(71)
        return save(state, stream, *args, **kwargs)

    with patch.object(torch, "save", stop_during_write):
        train_visual_sharded.main(argv)


def verify(directory):
    def state(label):
        path = directory / label / "train_state.pt"
        return torch.load(path, map_location="cpu", weights_only=True)

    prior, uninterrupted, resumed = (state(label) for label in ("interrupted", "uninterrupted", "resumed"))
    partials = list((directory / "interrupted").glob(".train_state.pt.*.partial"))
    if (prior["step"] != 2 or resumed["step"] != 6 or uninterrupted["step"] != 6
            or len(partials) != 1 or partials[0].read_bytes() != b"incomplete optimizer checkpoint"):
        raise ValueError("The interruption did not leave the step-2 checkpoint intact.")
    assert_exact(resumed, uninterrupted)
    report = json.loads((directory / "resumed" / "train_summary.json").read_text())
    profile = report["profile"]["updates"]
    if (report["resumed_from_step"] != 2 or [item["step"] for item in profile] != [3, 4, 5, 6]
            or report["losses"] != uninterrupted["losses"] or report["steps_completed"] != 6):
        raise ValueError("The launcher did not replay the four updates after the last committed checkpoint.")
    return {
        "committed_step_after_interruption": prior["step"],
        "partial_file_count": len(partials),
        "resumed_updates": [item["step"] for item in profile],
        "completed_steps": report["steps_completed"],
        "losses": report["losses"],
        "state_payload_equal": True,
        "tensor_precision": str(next(iter(resumed["model"].values())).dtype),
        "state_file_bytes": (directory / "resumed" / "train_state.pt").stat().st_size,
        "checkpoint_writes": report["checkpoint_writes"],
    }


if __name__ == "__main__":
    if sys.argv[1] == "interrupt":
        interrupted(sys.argv[2:])
    else:
        print(json.dumps(verify(Path(sys.argv[1])), indent=2, allow_nan=False))
