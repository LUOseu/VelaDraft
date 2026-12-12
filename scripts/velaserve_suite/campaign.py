"""Run manifest-defined Stage 6 jobs against the pinned serving runtimes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


SGLANG = "/home/lyh/vela-g0-scale-20261130/g1-sglang-0523/venv/bin/python"
VLLM = "/home/lyh/miniforge3/envs/c1vllm/bin/python"
DISK_FLOOR = 12_000_000_000
SSD_ASSETS = Path("/tmp/vela-g0-ssd-20261130.q9cdF7")
TABLE_ORDER = (2, 3, 1, 4, 5)
ARM_ORDER = (
    "triton-ar", "flashinfer-ar", "vllm-ar", "projected", "vela-triton", "vela-flashinfer",
    "vela-static", "vela-no-verify", "vela-no-route", "vela-no-schedule", "vela-no-text-prefill",
)


@dataclass(frozen=True)
class Job:
    table: int
    arm: str
    workloads: tuple = ()

    @property
    def stem(self):
        return f"table{self.table}-{self.arm}"


def campaign_jobs(manifest, mode):
    if mode not in ("baseline", "unified"):
        raise ValueError("Expected baseline or unified campaign mode.")
    if manifest.get("format") != "velaserve-suite-manifest-v1":
        raise ValueError("Unrecognized suite manifest format.")
    jobs = {}
    for run in manifest["runs"]:
        workloads = tuple(work["id"] for work in run["workloads"])
        if not workloads or any(not isinstance(key, str) or not key for key in workloads) or len(set(workloads)) != len(workloads):
            raise ValueError("Every arm needs uniquely named workloads.")
        job = Job(run["table"], run["arm"], workloads)
        if job.table not in TABLE_ORDER or job.arm not in ARM_ORDER:
            raise ValueError(f"Unsupported manifest workload {job}")
        if mode == "unified" and (job.table == 4 or job.arm not in ("vela-triton", "vela-flashinfer")):
            continue
        key = job.table, job.arm
        if key in jobs:
            raise ValueError(f"Duplicate manifest entry {job}")
        jobs[key] = job
    return sorted(jobs.values(), key=lambda job: (TABLE_ORDER.index(job.table), ARM_ORDER.index(job.arm)))


def command_for(job, *, source, output, checkpoint, data_root=SSD_ASSETS, image_count=96):
    executable = VLLM if job.arm == "vllm-ar" else SGLANG
    cmd = [executable, str(source / "scripts/velaserve_suite/run_suite.py"),
           "--table", str(job.table), "--arm", job.arm, "--output-dir", str(output),
           "--data-root", str(data_root), "--image-count", str(image_count)]
    if job.arm != "vllm-ar":
        cmd.append("--stage-timing")
    if checkpoint is not None:
        cmd.extend(("--checkpoint", str(checkpoint)))
    return cmd


def gpu_is_idle(memory_used, compute_pids):
    memory_used = memory_used.strip()
    return memory_used.isdecimal() and int(memory_used) < 500 and not compute_pids.strip()


def _device_query(device, field, *, gpu):
    selector = "--query-gpu" if gpu else "--query-compute-apps"
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(device), f"{selector}={field}", "--format=csv,noheader,nounits"],
        text=True, timeout=10, stderr=subprocess.STDOUT,
    )


def _space():
    free = {}
    for name in ("/", "/home"):
        stat = os.statvfs(name)
        free[name] = stat.f_bavail * stat.f_frsize
    return free


def _read_receipt(path, job):
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("format") != "velaserve-suite-v1":
        return {}
    if data.get("table") != job.table or data.get("arm") != job.arm:
        return {}
    cases = data.get("cases")
    if not isinstance(cases, list) or any(not isinstance(case, dict) for case in cases):
        return {}
    actual = [(case.get("workload") or {}).get("id") for case in cases]
    if (len(actual) != len(job.workloads) or any(not isinstance(key, str) for key in actual)
            or set(actual) != set(job.workloads)):
        return {}
    return data


def _write_status(output, rows):
    path = output / "campaign-status.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_campaign(manifest, *, mode, source, output, checkpoint, execute, data_root=SSD_ASSETS, revision=None,
                 tables=None):
    if (mode == "unified") != (checkpoint is not None):
        raise ValueError("An exported checkpoint is required exactly for the unified campaign.")
    output.mkdir(parents=True, exist_ok=True)
    image_count = manifest["image_count"]
    if type(image_count) is not int or not 64 <= image_count <= 128:
        raise ValueError("Manifest image_count must be 64–128.")
    checkpoint_identity = None
    if checkpoint is not None:
        advertised = json.loads((checkpoint / "bridge.json").read_text())["weights_sha256"]
        if _file_digest(checkpoint / "model.safetensors") != advertised:
            raise ValueError("Unified native weights do not match their bridge receipt.")
        checkpoint_identity = _file_digest(checkpoint / "bridge.json")
    identity = {
        "revision": revision, "manifest_sha256": _digest_json(manifest),
        "data_root": str(data_root), "checkpoint": None if checkpoint is None else str(checkpoint),
        "checkpoint_bridge_sha256": checkpoint_identity,
    }
    statuses = []
    for job in campaign_jobs(manifest, mode):
        if tables is not None and job.table not in tables:
            continue
        path = output / f"{job.stem}.json"
        provenance = output / f"{job.stem}.identity.json"
        prior = _read_receipt(path, job)
        row = {"table": job.table, "arm": job.arm, "receipt": path.name}
        if prior is not None or path.exists():
            try:
                same = prior and provenance.is_file() and json.loads(provenance.read_text()) == {
                    **identity, "receipt_sha256": _file_digest(path),
                }
            except (OSError, ValueError):
                same = False
            row["status"] = "reused" if same and prior.get("status") == "complete" else "retained_partial"
        else:
            cmd = command_for(job, source=source, output=output, checkpoint=checkpoint,
                              data_root=data_root, image_count=image_count)
            result = execute(cmd)
            observed = _read_receipt(path, job)
            complete = observed and observed.get("status") == "complete"
            status = "failed" if result["returncode"] else "complete" if complete else "missing_or_partial_result"
            row.update(result, status=status)
            if status == "complete":
                temporary = provenance.with_suffix(".tmp")
                temporary.write_text(json.dumps({**identity, "receipt_sha256": _file_digest(path)}, sort_keys=True) + "\n")
                temporary.replace(provenance)
        statuses.append(row)
        _write_status(output, statuses)
    return statuses


def execute_guarded(command, *, gpu, log, environment, disk_floor=DISK_FLOOR):
    started = time.monotonic()
    while True:
        free = _space()
        if min(free.values()) > disk_floor and gpu_is_idle(
            _device_query(gpu, "memory.used", gpu=True), _device_query(gpu, "pid", gpu=False),
        ):
            break
        time.sleep(10)
    with log.open("x") as output:
        child = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=environment,
                                 start_new_session=True)
        reason = None
        while child.poll() is None:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if min(_space().values()) <= disk_floor:
                    reason = "disk_floor"
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                    break
    return {"returncode": child.returncode, "reason": reason, "log": log.name,
            "elapsed_s": time.monotonic() - started, "gpu": gpu, "free_bytes_before": free,
            "free_bytes_after": _space()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mode", choices=("baseline", "unified"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path, default=SSD_ASSETS)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--tables", type=int, nargs="+", choices=TABLE_ORDER)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    revision = (args.source.parent / "revision").read_text().strip()
    if args.plan_only:
        print(json.dumps([command_for(job, source=args.source, output=args.output_dir, checkpoint=args.checkpoint,
                                      data_root=args.data_root, image_count=manifest["image_count"])
                          for job in campaign_jobs(manifest, args.mode)
                          if args.tables is None or job.table in args.tables], indent=2))
        return
    if args.checkpoint is not None and any(not (args.checkpoint / name).is_file()
                                            for name in ("config.json", "bridge.json", "model.safetensors")):
        parser.error("Unified checkpoint is missing native export files.")
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu), "VELA_SUITE_PHYSICAL_GPU": str(args.gpu)}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def execute(command):
        table = command[command.index("--table") + 1]
        arm = command[command.index("--arm") + 1]
        log = args.output_dir / f"table{table}-{arm}.log"
        if log.exists():
            return {"returncode": 3, "reason": "retained_log_without_receipt", "log": log.name}
        return execute_guarded(command, gpu=args.gpu, log=log, environment=environment)

    rows = run_campaign(manifest, mode=args.mode, source=args.source, output=args.output_dir,
                        checkpoint=args.checkpoint, execute=execute, data_root=args.data_root, revision=revision,
                        tables=args.tables)
    print(json.dumps(rows, indent=2))
    if not all(row["status"] in ("complete", "reused") for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
