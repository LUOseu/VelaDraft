"""Run the Sprint 8 video arms serially on the shared A6000 host."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from scripts.velaserve_suite.campaign import DISK_FLOOR, Job, _file_digest, _read_receipt, _space, command_for
from scripts.velaserve_suite.phase6_pool import try_lease, write_status
from scripts.velaserve_suite.workloads import ANALYTICAL_TABLE, TABLE_ARMS, table_cases


VIDEO_RUNS = (
    *((2, arm) for arm in TABLE_ARMS[2]),
    (3, "vela-triton"), (3, "vela-static"),
    *((ANALYTICAL_TABLE, arm) for arm in TABLE_ARMS[ANALYTICAL_TABLE]),
)


def replay_cases(table, arm, image_count=96):
    cases = table_cases(table, arm, image_count=image_count)
    return [case for case in cases if table != 2 or case.visual_tokens <= 32768]


def replay_manifest(image_count):
    return {
        "format": "velaserve-suite-manifest-v1",
        "image_count": image_count,
        "runs": [
            {"table": table, "arm": arm, "workloads": [case.to_dict() for case in replay_cases(table, arm, image_count)]}
            for table, arm in ((1, "vela-triton"), *VIDEO_RUNS)
        ],
    }


def _query(field):
    return subprocess.check_output(["nvidia-smi", f"--query-{field}", "--format=csv,noheader,nounits"],
                                   text=True, timeout=10, stderr=subprocess.STDOUT)


def gpu_snapshot():
    devices = {}
    for line in _query("gpu=index,uuid,memory.used").splitlines():
        index, uuid, occupancy = (item.strip() for item in line.split(","))
        devices[uuid] = {"index": int(index), "used_mib": int(occupancy), "pids": []}
    for line in _query("compute-apps=gpu_uuid,pid").splitlines():
        uuid, pid = (item.strip() for item in line.split(","))
        devices[uuid]["pids"].append(int(pid))
    return sorted(devices.values(), key=lambda row: row["index"])


def all_idle(devices):
    return len(devices) == 4 and all(row["used_mib"] < 500 and not row["pids"] for row in devices)


def competing_processes(devices, gpu, leader, process_group=os.getpgid):
    competitors = []
    for row in devices:
        for pid in row["pids"]:
            try:
                group = process_group(pid)
            except ProcessLookupError:
                continue
            if row["index"] != gpu or group != leader:
                competitors.append({"gpu": row["index"], "pid": pid, "process_group": group})
    return competitors


def _stop(child):
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
    except ProcessLookupError:
        child.wait()


def _sample(devices):
    return {"time_epoch_s": time.time(), "devices": devices, "host_load": os.getloadavg(), "free_bytes": _space()}


def execute_isolated(command, *, gpu, env, directory, before):
    """Audit GPU residency across all devices while one video job is active."""
    started = time.monotonic()
    reason = None
    with (directory / "run.log").open("x") as log, (directory / "isolation.jsonl").open("x") as journal:
        journal.write(json.dumps(_sample(before)) + "\n")
        journal.flush()
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            while child.poll() is None:
                try:
                    child.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    sample = _sample([])
                if min(sample["free_bytes"].values()) <= DISK_FLOOR:
                    reason = "disk_floor"
                else:
                    try:
                        sample["devices"] = gpu_snapshot()
                        sample["competing_processes"] = competing_processes(sample["devices"], gpu, child.pid)
                        if sample["competing_processes"]:
                            reason = "shared_gpu_activity"
                    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
                        sample["probe_error"] = type(error).__name__
                journal.write(json.dumps(sample) + "\n")
                journal.flush()
                if reason is not None:
                    _stop(child)
                    break
        except BaseException:
            if child.poll() is None:
                _stop(child)
            raise
    return {"returncode": child.returncode, "elapsed_s": time.monotonic() - started, "reason": reason, "gpu": gpu}


def complete_native_timings(receipt):
    for case in receipt["cases"]:
        if case["status"] != "complete" or len(case["requests"]) != case["workload"]["requests"]:
            return False
        for row in case["requests"]:
            stamp = row.get("native_engine_timing") or {}
            schedule, first, last = (stamp.get(key) for key in ("scheduled_s", "first_token_s", "last_token_s"))
            if (row["status"] != "completed"
                    or stamp.get("clock") not in ("sglang_scheduler_monotonic", "vllm_engine_core_monotonic")
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in (schedule, first, last))
                    or not 0 < schedule <= first <= last):
                return False
    return True


@contextmanager
def isolated_slot(root):
    """Wait for an idle host and hold the selected campaign GPU lease."""
    while True:
        try:
            devices = gpu_snapshot()
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            devices = []
        if min(_space().values()) > DISK_FLOOR and all_idle(devices):
            for gpu in (3, 0, 1, 2):
                with try_lease(root.parent / f".sprint5a-gpu-{gpu}.lock") as leased:
                    if leased:
                        try:
                            confirmed = gpu_snapshot()
                        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
                            break
                        if min(_space().values()) > DISK_FLOOR and all_idle(confirmed):
                            yield gpu, confirmed
                            return
                        break
        time.sleep(10)


def run_video_queue(root, source, image_count):
    controls = root / "controls"
    selection = json.loads((root / "primary-checkpoint.json").read_text())
    checkpoint = Path(selection["export_dir"])
    if _file_digest(checkpoint / "model.safetensors") != selection["weights_sha256"]:
        raise ValueError("The formal-g0 weights changed since their release receipt.")
    image = json.loads((root / "jobs/table1-vela-triton.json").read_text())
    if image["status"] != "complete":
        raise RuntimeError("Complete the guarded image sweep before the isolated video sequence.")
    for table, arm in VIDEO_RUNS:
        job = Job(table, arm, tuple(case.id for case in replay_cases(table, arm, image_count)))
        status_path = root / "jobs" / f"{job.stem}.json"
        destination = controls / f"{job.stem}.json"
        if status_path.is_file():
            previous = json.loads(status_path.read_text())
            if previous["status"] != "complete" or _file_digest(destination) != previous["receipt_sha256"]:
                raise RuntimeError(f"Inspect the previous video attempt for {job.stem} before resuming.")
            continue
        while True:
            attempt = root / "attempts" / job.stem / str(time.time_ns())
            attempt.mkdir(parents=True)
            draft = checkpoint if arm.startswith("vela-") else None
            command = command_for(job, source=source, output=attempt, checkpoint=draft, image_count=image_count)
            if table == 2:
                command.extend(("--max-visual-tokens", "32768"))
            if table == ANALYTICAL_TABLE and arm != "triton-ar":
                command.extend(("--analytical-reference", str(controls / "table5-triton-ar.json")))
            with isolated_slot(root) as (gpu, devices):
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "VELA_SUITE_PHYSICAL_GPU": str(gpu)}
                print(f"Starting {job.stem} on physical GPU {gpu}", flush=True)
                result = execute_isolated(command, gpu=gpu, env=env, directory=attempt, before=devices)
            result.update(table=table, arm=arm, command=command, attempt=str(attempt),
                          source_revision=(root / "video-revision").read_text().strip(),
                          checkpoint=str(draft) if draft is not None else None)
            raw = attempt / f"{job.stem}.json"
            receipt = _read_receipt(raw, job)
            complete = (result["returncode"] == 0 and result["reason"] is None and receipt
                        and receipt["status"] == "complete" and complete_native_timings(receipt))
            result["status"] = "complete" if complete else "failed"
            if raw.is_file():
                result["receipt_sha256"] = _file_digest(raw)
            write_status(attempt / "job.json", result)
            if complete:
                shutil.copy2(raw, destination)
                write_status(status_path, result)
                print(f"Completed {job.stem}", flush=True)
                break
            observed = json.loads(raw.read_text()) if raw.is_file() else {}
            blocked = [observed, *observed.get("profile_failures", [])]
            if (result["reason"] == "shared_gpu_activity" or observed.get("status") == "contaminated"
                    or any((item.get("error") or {}).get("type") == "PhysicalGPUOccupied" for item in blocked)
                    or any(item.get("external_gpu_processes") for item in observed.get("profiles", []))):
                print(f"External GPU activity interrupted {job.stem}. Preserved {attempt}", flush=True)
                continue
            write_status(status_path, result)
            raise RuntimeError(f"Inspect the failed native benchmark {job.stem} at {attempt}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--image-count", type=int, default=96)
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    if args.manifest_only:
        print(json.dumps(replay_manifest(args.image_count), indent=2))
        return
    if args.source is None:
        parser.error("--source is required to execute the queue.")
    run_video_queue(args.root.resolve(), args.source.resolve(), args.image_count)


if __name__ == "__main__":
    main()
