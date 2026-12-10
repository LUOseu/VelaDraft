"""Claim one suite arm at a time on a guarded idle physical GPU."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.velaserve_suite.campaign import (
    DISK_FLOOR as PRIMARY_DISK_FLOOR, _device_query, _file_digest, _read_receipt, _space, campaign_jobs,
    command_for, execute_guarded, gpu_is_idle,
)

DISK_FLOOR = 10_000_000_000
LEASE_ROOT = Path("/tmp/vela_serve_v3")


@contextmanager
def try_lease(path):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def eligible_jobs(plan, *, model_ready):
    return [job for job in campaign_jobs(plan, "baseline")
            if model_ready or not job.arm.startswith("vela-")]


def separate_result_root(root, job, *, primary=False):
    return root / ("unified" if job.arm.startswith("vela-") and not primary else "controls")


def released_model(path):
    if not path.exists():
        return None
    evidence = json.loads(path.read_text())
    model = Path(evidence["export_dir"])
    bridge = json.loads((model / "bridge.json").read_text())
    if (evidence["status"] != "complete"
            or bridge["weights_sha256"] != evidence["weights_sha256"]
            or not (model / "model.safetensors").is_file()):
        raise RuntimeError("Release receipt does not match the native export.")
    return model


def write_status(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def ready_gpu(gpu, *, disk_floor=DISK_FLOOR):
    try:
        return min(_space().values()) > disk_floor and gpu_is_idle(
            _device_query(gpu, "memory.used", gpu=True), _device_query(gpu, "pid", gpu=False),
        )
    except (OSError, subprocess.SubprocessError):
        return False


def worker(root, source, gpu, release, *, require_model=False, primary=False, poll=10):
    plan = json.loads((root / "manifest.json").read_text())
    revision = (root / ("primary-revision" if primary else "revision")).read_text().strip()
    disk_floor = PRIMARY_DISK_FLOOR if primary else DISK_FLOOR
    for name in ("jobs", "controls", "unified"):
        (root / name).mkdir(parents=True, exist_ok=True)
    jobs = root / "jobs"
    model = None
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "VELA_SUITE_PHYSICAL_GPU": str(gpu)}
    gpu_lease = LEASE_ROOT / f".sprint5a-gpu-{gpu}.lock"
    all_jobs = eligible_jobs(plan, model_ready=True)
    while not all((jobs / f"{j.stem}.json").exists() for j in all_jobs):
        model = model or released_model(release)
        if ((primary or require_model) and model is None) or not ready_gpu(gpu, disk_floor=disk_floor):
            time.sleep(poll)
            continue
        claimed = False
        with try_lease(gpu_lease) as leased:
            if leased and ready_gpu(gpu, disk_floor=disk_floor):
                for job in eligible_jobs(plan, model_ready=model is not None):
                    status = jobs / f"{job.stem}.json"
                    with try_lease(jobs / f"{job.stem}.lock") as job_lease:
                        if not job_lease or status.exists():
                            continue
                        output = separate_result_root(root, job, primary=primary)
                        receipt = output / f"{job.stem}.json"
                        log = jobs / f"{job.stem}.log"
                        checkpoint = model if job.arm.startswith("vela-") else None
                        record = {"table": job.table, "arm": job.arm, "revision": revision, "gpu": gpu,
                                  "checkpoint": str(checkpoint) if checkpoint is not None else None}
                        if receipt.exists() or log.exists():
                            record.update(status="retained_partial", reason="existing evidence without a job receipt")
                        else:
                            command = command_for(job, source=source, output=output, checkpoint=checkpoint,
                                                  image_count=plan["image_count"])
                            print(f"GPU {gpu} starting {job.stem}", flush=True)
                            try:
                                record.update(execute_guarded(command, gpu=gpu, log=log, environment=environment,
                                                              disk_floor=disk_floor))
                                data = _read_receipt(receipt, job)
                                complete = not record["returncode"] and data and data.get("status") == "complete"
                                record.update(status="complete" if complete else "failed")
                                if receipt.is_file():
                                    record["receipt_sha256"] = _file_digest(receipt)
                            except (OSError, subprocess.SubprocessError) as error:
                                record.update(status="failed", reason=f"{type(error).__name__}: {error}")
                        write_status(status, record)
                        print(f"GPU {gpu} {job.stem}: {record['status']}", flush=True)
                        claimed = True
                        break
        if not claimed:
            time.sleep(poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int, choices=range(4))
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--require-model", action="store_true")
    parser.add_argument("--primary", action="store_true", help="Use one selected checkpoint for all primary arms.")
    args = parser.parse_args()
    worker(args.root, args.source, args.gpu, args.release, require_model=args.require_model, primary=args.primary)


if __name__ == "__main__":
    main()
