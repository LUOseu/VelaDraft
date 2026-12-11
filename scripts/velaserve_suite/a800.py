"""Serial A800 campaign with device-free planning and signed, resumable steps."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time

from scripts.velaserve_suite.campaign import Job, _file_digest, _read_receipt
from scripts.velaserve_suite.phase6_pool import try_lease, write_status
from scripts.velaserve_suite.sprint8 import _query, _stop, competing_processes, complete_native_timings
from scripts.velaserve_suite.workloads import TABLE_ARMS


DEFAULT_ROOT = Path("/root/autodl-tmp/velaserve-a800")
SGLANG = Path("/root/autodl-tmp/envs/vela/bin/python")
VLLM = Path("/root/autodl-tmp/envs/vllm/bin/python")
GB = 1_000_000_000
FLOORS = {"/": 4 * GB, "campaign": 6 * GB}
ASSET_HASHES = {
    "target8b/config.json": "5cd452860dc1e9c29dd71cc3cef7f39b338b7a40793f7a260655c2d3568f3661",
    "formal-g0/model.safetensors": "556353da5bbdbf87a5af3efdfb35b2ed14af72c3658c0cd9bb99a2ac0d1b1a91",
    "g1-native/sglang-draft/model.safetensors": "b29c367ba6b09c0ba0786bbd5cd670d05d04cbb298e00c62667d420a846d10fa",
    "videomme/annotations.parquet": "7fffab8ed38ecc2f9f0eca4c44d8a11636f0ee96116ede83580c8b9ae0faf986",
}
HARDWARE_SPEC_URL = "https://lenovopress.lenovo.com/lp1813-thinksystem-nvidia-a800-pcie-gpu"


def digest_json(payload):
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def read(path):
    return json.loads(path.read_text())


def board_spec(name):
    variant = "sxm" if "sxm" in name.lower() else "pcie"
    peak = 2039 if variant == "sxm" else 1935
    return {
        "variant": variant, "peak_hbm_gb_s": peak, "dense_bf16_peak_tflops": 312.,
        "spec_source": HARDWARE_SPEC_URL,
        "roofline": {"hbm_bandwidth_gbps": round(peak * .85, 2), "effective_tflops": 78.},
        "roofline_basis": "85% of rated HBM2e and 25% of rated dense BF16 as uncalibrated effective priors",
    }


def results_root(root, mem_fraction, spec, image_stages=True):
    timing = "" if image_stages else "-no-image-stages"
    return root / "results" / f"mem-{mem_fraction:.2f}-{spec['variant']}{timing}"


def build_plan(root, inventory, *, suite, mem_fraction, name="NVIDIA A800 80GB PCIe", image_stages=True):
    from scripts.velaserve_suite.workloads import a800_cases

    spec = board_spec(name)
    out = results_root(root, mem_fraction, spec, image_stages)
    data = root / "data"
    jobs = []
    for kind, interpreter in (("sglang", SGLANG), ("vllm", VLLM), ("envelope", SGLANG)):
        key = f"kernel-{kind}"
        directory = out / key
        command = [str(interpreter), "-m", "scripts.velaserve_suite.a800_kernels", "--kind", kind,
                   "--bandwidth", str(spec["peak_hbm_gb_s"]), "--output-dir", str(directory)]
        jobs.append({"stage": 0, "id": key, "file": str(directory / f"{kind}.json"), "command": command})
    tables = [(1, 2), (1, 5)]
    if suite == "full":
        tables.extend(((2, 1), (2, 3), (2, 4)))
    for stage, table in tables:
        for arm in TABLE_ARMS[table]:
            key = f"table{table}-{arm}"
            directory = out / key
            interpreter = VLLM if arm == "vllm-ar" else SGLANG
            command = [
                str(interpreter), "-m", "scripts.velaserve_suite.run_suite", "--hardware", "a800",
                "--table", str(table), "--arm", arm, "--data-root", str(data),
                "--output-dir", str(directory), "--video-inventory", str(root / "video-inventory.json"),
                "--mem-fraction", str(mem_fraction), "--checkpoint", str(data / "formal-g0"),
                "--videos", str(data / "videomme/videos"),
                "--video-annotations", str(data / "videomme/annotations.parquet"),
            ]
            if arm != "vllm-ar" and (table != 1 or image_stages):
                command.append("--stage-timing")
            if table == 1 and arm == "vela-triton":
                command.extend(("--roofline-config", str(out / "roofline.json")))
            if table == 5 and arm != "triton-ar":
                command.extend(("--analytical-reference", str(out / "table5-triton-ar/table5-triton-ar.json")))
            cases = [case.to_dict() for case in a800_cases(table, arm, inventory)]
            jobs.append({"stage": stage, "id": key, "table": table, "arm": arm, "workloads": cases,
                         "file": str(directory / f"{key}.json"), "command": command})
    return {"format": "velaserve-a800-plan-v1", "suite": suite, "memory_fraction": mem_fraction,
            "board": spec, "image_stage_timing": image_stages, "jobs": jobs}


def disk_free(root):
    return {name: (stat := os.statvfs(path)).f_bavail * stat.f_frsize
            for name, path in (("/", Path("/")), ("campaign", root))}


def verify_disk(root):
    free = disk_free(root)
    if any(free[name] < limit for name, limit in FLOORS.items()):
        raise RuntimeError(f"Disk guard halted the A800 campaign. Free bytes {free}. Required {FLOORS}.")
    return free


def gpu_inventory():
    devices = {}
    for line in _query("gpu=index,uuid,name,memory.total,memory.used").splitlines():
        index, uuid, name, total, used = (value.strip() for value in line.split(","))
        devices[uuid] = {"index": int(index), "uuid": uuid, "name": name,
                         "total_mib": int(total), "used_mib": int(used), "pids": []}
    for line in _query("compute-apps=gpu_uuid,pid").splitlines():
        uuid, pid = (value.strip() for value in line.split(","))
        devices[uuid]["pids"].append(int(pid))
    return list(devices.values())


def idle_a800(devices):
    if len(devices) != 1 or not re.search(r"\bA800\b", devices[0]["name"], re.I):
        raise RuntimeError("The campaign requires exactly one physical NVIDIA A800.")
    device = devices[0]
    if not 78000 <= device["total_mib"] <= 84000:
        raise RuntimeError(f"Expected the A800 80 GB SKU, received {device['total_mib']} MiB.")
    if device["used_mib"] >= 500 or device["pids"]:
        raise RuntimeError("The A800 must be idle before each measured step.")
    return device


def record_case_hashes(directory):
    ledger = directory / "case-checksums.json"
    stamps = read(ledger) if ledger.is_file() else []
    seen = {(row["file"], row["id"], row["sha256"]) for row in stamps}
    for path in sorted(directory.rglob("*.json")):
        if not (path.name.startswith(("table", "sglang", "vllm", "envelope")) and path.is_file()):
            continue
        payload = read(path)
        relative = str(path.relative_to(directory))
        items = payload.get("cases", payload.get("rows", ()))
        for i, item in enumerate(items):
            name = item.get("workload", {}).get("id")
            if name is None:
                name = ":".join(str(item.get(key, "")) for key in ("length_prefix", "batch", "width")) + f":{i}"
            sha = digest_json(item)
            if (relative, name, sha) not in seen:
                stamps.append({"file": relative, "id": name, "sha256": sha, "status": item.get("status")})
                seen.add((relative, name, sha))
    if stamps:
        write_status(ledger, stamps)


def inventory_signature(root):
    return _file_digest(root / "video-inventory.json")


def launch_command(root, *, suite="full", mem_fraction=.72):
    screen = "velaserve-a800" if suite == "full" else "velaserve-a800-core"
    parts = ["screen", "-dmS", screen, "bash", str(root / "repo/scripts/velaserve_suite/run_a800.sh"),
             "--root", str(root), "--suite", suite, "--mem-fraction", f"{mem_fraction:.2f}"]
    return shlex.join(parts)


def _check_preflight(root):
    proof = read(root / "preflight_receipt.json")
    if proof.get("status") != "passed" or proof.get("failures"):
        raise RuntimeError("Complete a successful Sprint 9A CPU preflight before benchmarking.")
    for name, path in (("inventory_sha256", root / "video-inventory.json"), ("revision", root / "revision")):
        actual = _file_digest(path) if name.endswith("sha256") else path.read_text().strip()
        if proof.get(name) != actual:
            raise RuntimeError(f"The prepared {name} changed since CPU preflight.")
    for relative, expected in ASSET_HASHES.items():
        if _file_digest(root / "data" / relative) != expected:
            raise RuntimeError(f"Asset SHA-256 changed at {relative}.")
    return proof


def _run_guarded(job, *, root, directory, device, env):
    stamp = time.time_ns()
    log = directory / f"run-{stamp}.log"
    isolation = directory / f"isolation-{stamp}.jsonl"
    started = time.monotonic()
    with log.open("x") as output, isolation.open("x") as journal:
        journal.write(json.dumps({"before": [device], "free_bytes": verify_disk(root), "time": time.time()}) + "\n")
        journal.flush()
        child = subprocess.Popen(job["command"], env=env, stdout=output, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            while child.poll() is None:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    free, devices = verify_disk(root), gpu_inventory()
                    competitors = competing_processes(devices, device["index"], child.pid)
                    if competitors:
                        marker = directory / f"{job['id']}.occupancy.jsonl"
                        with marker.open("a") as stream:
                            stream.write(json.dumps({"processes": competitors, "time": time.time()}) + "\n")
                        raise RuntimeError("Another process entered the A800 during the isolated benchmark.")
                    journal.write(json.dumps({"devices": devices, "free_bytes": free,
                                              "host_load": os.getloadavg(), "time": time.time()}) + "\n")
                    journal.flush()
                    record_case_hashes(directory)
        except BaseException:
            if child.poll() is None:
                _stop(child)
            raise
        finally:
            record_case_hashes(directory)
    return {"returncode": child.returncode, "elapsed_s": time.monotonic() - started,
            "log": log.name, "isolation": isolation.name, "gpu": device}


def _serving_complete(job, path):
    expected = Job(job["table"], job["arm"], tuple(case["id"] for case in job["workloads"]))
    receipt = _read_receipt(path, expected)
    return bool(receipt and receipt["status"] == "complete" and
                (job["table"] == 1 or complete_native_timings(receipt)))


def _kernel_complete(job, path):
    if not path.is_file():
        return False
    receipt = read(path)
    kind = job["id"].removeprefix("kernel-")
    rows = receipt.get("rows", ())
    return (receipt.get("kind") == kind and len(rows) == (16 if kind == "envelope" else 9)
            and all(row.get("status") == "ok" for row in rows))


def _oom_evidence(job, directory, result):
    # An OOM in the frozen-history control cannot safely seed the other dialogue arms.
    if job.get("table") not in (2, 4):
        return None
    log = directory / result["log"]
    with log.open() as stream:
        lines = [line.strip() for line in stream
                 if re.search(r"torch\.OutOfMemoryError|CUDA out of memory|CUDA error: out of memory", line, re.I)]
    return lines[-8:] or None


def _exit_on_signal(signum, _frame):
    # Unwind the owned child guard before releasing the serial campaign lease.
    raise SystemExit(128 + signum)


def _execute(plan, *, root, preflight, env):
    out = results_root(root, plan["memory_fraction"], plan["board"], plan["image_stage_timing"])
    out.mkdir(parents=True, exist_ok=True)
    write_status(out / "roofline.json", plan["board"]["roofline"])
    write_status(out / f"plan-{plan['suite']}.json", plan)
    for job in plan["jobs"]:
        path = Path(job["file"])
        directory = path.parent
        directory.mkdir(exist_ok=True)
        terminal = directory / "job.json"
        identity = digest_json({"job": job, "revision": preflight["revision"], "board": plan["board"],
                                "inventory": preflight["inventory_sha256"], "assets": preflight.get("asset_checksums"),
                                "environments": preflight.get("environments")})
        if terminal.is_file():
            status = read(terminal)
            known = status["status"] in ("complete", "oom")
            if known and status["identity"] == identity and (
                status.get("sha256") == (_file_digest(path) if path.is_file() else None)
            ):
                print(f"Verified existing {job['id']} ({status['status']})", flush=True)
                continue
            if status["identity"] != identity or known:
                raise RuntimeError(f"Signed job changed at {terminal}. Start a separate reproducible campaign.")
        device = idle_a800(gpu_inventory())
        if board_spec(device["name"]) != plan["board"]:
            raise RuntimeError("A800 board specifications changed inside this campaign.")
        print(f"Starting {job['id']} on {device['name']}", flush=True)
        result = _run_guarded(job, root=root, directory=directory, device=device,
                              env={**env, "CUDA_VISIBLE_DEVICES": str(device["index"]),
                                   "VELA_SUITE_PHYSICAL_GPU": str(device["index"])})
        valid = _serving_complete(job, path) if "table" in job else _kernel_complete(job, path)
        status = "complete" if result["returncode"] == 0 and valid else "failed"
        if status != "complete" and (oom := _oom_evidence(job, directory, result)) is not None:
            status = "oom"
            result["oom_evidence"] = oom
        write_status(terminal, {**result, "status": status, "identity": identity, "command": job["command"],
                                "sha256": _file_digest(path) if path.is_file() else None})
        if status == "failed":
            raise RuntimeError(f"Inspect {directory / result['log']} and resume the same command.")
        print(f"Recorded {job['id']} ({status})", flush=True)
    write_status(out / f"campaign-{plan['suite']}.json", {
        "status": "resolved", "revision": preflight["revision"],
        "jobs": {job["id"]: read(Path(job["file"]).parent / "job.json")["status"] for job in plan["jobs"]},
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--suite", choices=("core", "full"), default="full")
    parser.add_argument("--mem-fraction", type=float, choices=(.72, .80), default=.72)
    parser.add_argument("--board", choices=("pcie", "sxm"), default="pcie", help="Board assumption for CPU planning.")
    parser.add_argument("--no-image-stage-timing", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    inventory = read(root / "video-inventory.json")
    options = {"suite": args.suite, "mem_fraction": args.mem_fraction,
               "image_stages": not args.no_image_stage_timing}
    if args.plan_only:
        print(json.dumps(build_plan(root, inventory, name=f"A800 {args.board}", **options), indent=2))
        return
    preflight = _check_preflight(root)
    for signum in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(signum, _exit_on_signal)
    with try_lease(root / "campaign.lock") as leased:
        if not leased:
            raise SystemExit("A serial benchmark campaign already holds this workspace.")
        verify_disk(root)
        device = idle_a800(gpu_inventory())
        plan = build_plan(root, inventory, name=device["name"], **options)
        _execute(plan, root=root, preflight=preflight, env=os.environ)


if __name__ == "__main__":
    main()
