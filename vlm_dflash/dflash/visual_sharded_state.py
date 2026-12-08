"""Training-state persistence at optimizer boundaries for the visual mesh."""

from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile

import torch
from torch import distributed as dist

from ..runtime import get_rng_state, set_rng_state


FORMAT = "vlm-dflash-visual-sharded-state-v1"


def run_on_rank_zero(operation):
    """Share rank-zero success or failure without stranding the other ranks."""
    result = [None]
    error = None
    if dist.get_rank() == 0:
        try:
            result[0] = (None, operation())
        except Exception as exc:
            error = exc
            result[0] = (f"{type(exc).__name__}: {exc}", None)
    dist.broadcast_object_list(result, src=0)
    if error is not None:
        raise error
    failed, value = result[0]
    if failed is not None:
        raise RuntimeError(f"Rank zero could not finish the checkpoint operation: {failed}")
    return value


def _atomic_save(state, path):
    partial = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".partial", delete=False) as out:
            partial = Path(out.name)
            torch.save(state, out)
            out.flush()
            os.fsync(out.fileno())
        partial.replace(path)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def model_weights(draft, named_masters):
    weights = draft.state_dict()
    weights.update((name, master.detach()) for name, master in named_masters.items())
    return weights


def save_sharded_state(path, *, plan, step, losses, cursor, records, owned, draft, named_masters, optimizer, device):
    local = {"cursor": cursor, "sample_ids": records, "owned": owned,
             "torch_rng": torch.get_rng_state(),
             "cuda_rng": get_rng_state(device) if device.type == "cuda" else None,
             "npu_rng": get_rng_state(device) if device.type == "npu" else None}
    ranks = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
    dist.gather_object(local, ranks, dst=0)

    def save():
        _atomic_save({
            "format": FORMAT, "plan": plan, "step": step, "losses": losses, "ranks": ranks,
            "model": model_weights(draft, named_masters), "optimizer": optimizer.state_dict(),
        }, path)

    run_on_rank_zero(save)


def load_sharded_state(path, *, plan, total_steps, draft, named_masters, optimizer, device):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        raise ValueError("Expected a visual-sharded training-state checkpoint.")
    saved_plan = state["plan"]
    differing = sorted(key for key in set(plan) | set(saved_plan) if plan.get(key) != saved_plan.get(key))
    if differing:
        raise ValueError("Visual-sharded resume configuration differs at: " + ", ".join(differing))
    step = state["step"]
    losses = state["losses"]
    ranks = state["ranks"]
    if (type(step) is not int or not 0 < step <= total_steps or len(losses) != step
            or any(not math.isfinite(loss) for loss in losses) or len(ranks) != dist.get_world_size()):
        raise ValueError("Inconsistent checkpoint history or a target step below the committed update.")
    local = ranks[dist.get_rank()]
    if (type(local["cursor"]) is not int or local["cursor"] < 0 or len(local["owned"]) != 2
            or any(type(value) is not int or value < 0 for value in local["owned"])
            or len(local["sample_ids"]) != (step if plan["input"] == "offline" else 0)
            or (local.get("cuda_rng") is not None) != (device.type == "cuda")
            or (local.get("npu_rng") is not None) and device.type != "npu"):
        raise ValueError("The checkpoint has invalid rank-local training state.")
    weights = state["model"]
    draft.load_state_dict(weights)
    with torch.no_grad():
        for name, master in named_masters.items():
            master.copy_(weights[name])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(local["torch_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(local["cuda_rng"], device)
    elif device.type == "npu":
        # Checkpoints written before the NPU RNG key have no entry here.
        set_rng_state(local.get("npu_rng"), device)
    return step, list(losses), local
