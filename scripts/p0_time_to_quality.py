"""Allocation-clock receipts for P0 training, preparation, and evaluation."""

import fcntl
import math
from pathlib import Path
import subprocess
import time

from vlm_dflash.utils import read_json, write_json


POLL_SECONDS = 0.2
HEARTBEAT_SECONDS = 5


def artifact_stamp(path):
    stamp = path.stat()
    return {"mtime_ns": stamp.st_mtime_ns, "size": stamp.st_size}


def _observed_artifacts(directory, pattern):
    observed = {}
    for path in directory.glob(pattern):
        try:
            observed[path.name] = artifact_stamp(path)
        except FileNotFoundError:
            # A concurrent trainer can roll back a numbered checkpoint on resume.
            continue
    return observed


def measure(command, *, cwd, receipt_path, gpu_count, artifact_dir=None, artifact_pattern="*", env=None):
    """Measure the stage's GPU allocation until subprocess exit and artifact publication."""
    if type(gpu_count) is not int or gpu_count < 1:
        raise ValueError("A measured stage needs a positive allocated GPU count.")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = read_json(receipt_path) if receipt_path.exists() else {"version": 1, "attempts": []}
        if any(attempt["returncode"] is None for attempt in receipt["attempts"]):
            raise ValueError(f"An interrupted allocation needs its scheduler timing recovered in {receipt_path}.")
        baseline = _observed_artifacts(artifact_dir, artifact_pattern) if artifact_dir is not None else {}
        start = time.monotonic()
        attempt = {"command": command, "gpu_count": gpu_count, "wall_seconds": 0.0, "returncode": None, "artifacts": {}}
        if env is not None:
            for name in ("CUDA_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
                if name in env:
                    attempt[name.lower()] = env[name]
        receipt["attempts"].append(attempt)
        write_json(receipt_path, receipt)
        last_write = start

        def observe(elapsed):
            if artifact_dir is None:
                return False
            changed = False
            for name, stamp in _observed_artifacts(artifact_dir, artifact_pattern).items():
                if stamp == baseline.get(name) or stamp == {
                    key: value for key, value in attempt["artifacts"].get(name, {}).items() if key != "wall_seconds"
                }:
                    continue
                attempt["artifacts"][name] = {**stamp, "wall_seconds": elapsed}
                changed = True
            return changed

        try:
            child = subprocess.Popen(command, cwd=cwd, env=env)
        except OSError:
            attempt.update(wall_seconds=time.monotonic() - start, returncode=127)
            write_json(receipt_path, receipt)
            raise
        try:
            while child.poll() is None:
                try:
                    child.wait(timeout=POLL_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
                now = time.monotonic()
                attempt["wall_seconds"] = now - start
                if observe(now - start) or now - last_write >= HEARTBEAT_SECONDS:
                    write_json(receipt_path, receipt)
                    last_write = now
        except BaseException:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise
        finally:
            elapsed = time.monotonic() - start
            observe(elapsed)
            attempt.update(wall_seconds=elapsed, returncode=child.returncode)
            write_json(receipt_path, receipt)
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)


def gpu_seconds(receipt, *, artifact=None):
    """Charge every preceding attempt and the matching artifact's measured publication time."""
    attempts = receipt["attempts"]
    if not attempts:
        raise ValueError("The stage has no measured allocation.")
    spent, observed_at = 0.0, None
    stamp = artifact_stamp(artifact) if artifact is not None else None
    for attempt in attempts:
        count, seconds = attempt["gpu_count"], attempt["wall_seconds"]
        if (type(count) is not int or count < 1 or not math.isfinite(seconds) or seconds <= 0
                or attempt["returncode"] is None):
            raise ValueError("The stage has an incomplete or invalid allocation receipt.")
        if artifact is not None:
            published = attempt["artifacts"].get(artifact.name, {})
            if all(published.get(key) == value for key, value in stamp.items()):
                elapsed = published["wall_seconds"]
                if not 0 < elapsed <= seconds:
                    raise ValueError("The observed artifact time falls outside the allocation receipt.")
                observed_at = spent + count * elapsed
        spent += count * seconds
    if artifact is not None:
        if observed_at is None:
            raise ValueError(f"No matching observed artifact in the stage allocation receipt for {artifact.name}.")
        return observed_at
    if attempts[-1]["returncode"] != 0:
        raise ValueError("The measured stage has not completed successfully.")
    return spent


def training_clock(milestone_gpu_hours, *, shared_gpu_seconds, train_gpu_count):
    """Translate cumulative GPU budgets into synchronized optimizer-update thresholds."""
    thresholds = [(hours * 3600 - shared_gpu_seconds) / train_gpu_count for hours in milestone_gpu_hours]
    if thresholds and thresholds[0] <= 0:
        raise ValueError("Shared preparation already consumed the first milestone. Increase the GPU-hour budget.")
    return thresholds


if __name__ == "__main__":
    from argparse import ArgumentParser, REMAINDER

    parser = ArgumentParser(description="Record the allocation of a shared regeneration command.")
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--gpu-count", default=1, type=int)
    parser.add_argument("command", nargs=REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Supply the regeneration command after --.")
    artifact = args.artifact.resolve()
    measure(command, cwd=Path.cwd(), receipt_path=args.receipt, gpu_count=args.gpu_count,
            artifact_dir=artifact.parent, artifact_pattern=artifact.name)
