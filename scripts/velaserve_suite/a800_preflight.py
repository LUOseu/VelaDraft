"""Run CPU-only asset, test, and native plan verification before renting an A800."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from scripts.velaserve_suite.a800 import (
    DEFAULT_ROOT, SGLANG, VLLM, build_plan, disk_free, inventory_signature, launch_command, read, verify_disk,
)
from scripts.velaserve_suite.phase6_pool import write_status


def guard_cpu():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "0"
    import torch

    def deny(*args, **kwargs):
        raise RuntimeError("A CPU preflight path attempted to initialize CUDA.")

    torch.cuda.is_available = lambda: False
    torch.cuda.device_count = lambda: 0
    torch.cuda.init = torch.cuda._lazy_init = deny
    if hasattr(torch._C, "_cuda_init"):
        torch._C._cuda_init = deny
        torch._C._cuda_getDeviceCount = lambda: 0
    if hasattr(torch, "accelerator"):
        torch.accelerator.is_available = lambda: False
        torch.accelerator.device_count = lambda: 0


def _planned_native_jobs(path, interpreter):
    from scripts.velaserve_suite import a800_kernels, run_suite

    plan = read(path)
    output = path.parent / path.stem
    output.mkdir(parents=True, exist_ok=True)
    write_status(output / "roofline.json", plan["board"]["roofline"])
    checked = []
    for job in plan["jobs"]:
        if Path(job["command"][0]) != interpreter:
            continue
        args = job["command"][3:] + ["--plan-only"]
        directory = output / job["id"]
        args[args.index("--output-dir") + 1] = str(directory)
        if "--roofline-config" in args:
            args[args.index("--roofline-config") + 1] = str(output / "roofline.json")
        if "table" not in job:
            a800_kernels.main(args)
        else:
            run_suite.main(args)
            native = read(directory / f"{job['id']}-plan.json")
            if native["workloads"] != job["workloads"]:
                raise ValueError(f"Native plans disagree with the launched workloads for {job['id']}.")
            for config in native["configurations"]:
                engine = config["engine"]
                if engine.get("mem_fraction_static", engine.get("gpu_memory_utilization")) != plan["memory_fraction"]:
                    raise ValueError(f"Native memory fraction drifted for {job['id']}.")
        checked.append(job["id"])
    print(json.dumps({"verified": checked}))


def _worker(kind, plan, interpreter):
    guard_cpu()
    if kind == "pytest":
        import pytest
        return pytest.main(["-q", "-o", "addopts=", "tests"])
    if kind == "plans":
        _planned_native_jobs(plan, interpreter)
        return 0
    raise ValueError(kind)


def _execute_worker(root, interpreter, args, log):
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                   "VLLM_PLUGINS": "", "TMPDIR": str(root / "tmp"), "XDG_CACHE_HOME": str(root / "cache"),
                   "HF_HOME": str(root / "cache/hf"), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                   "PYTHONPATH": str(root / "repo")}
    command = [str(interpreter), "-m", "scripts.velaserve_suite.a800_preflight", *args]
    with log.open("w") as sink:
        subprocess.run(command, env=environment, cwd=root / "repo", stdout=sink, stderr=subprocess.STDOUT, check=True)
    return log.read_text()


def cpu_preflight(root):
    from scripts.velaserve_suite.a800_assets import verify_assets

    verify_disk(root)
    guard_cpu()
    evidence = root / "preflight" / f"run-{time.time_ns()}"
    evidence.mkdir(parents=True)
    record = {"format": "velaserve-a800-cpu-preflight-v1", "status": "running",
              "revision": (root / "revision").read_text().strip(), "failures": [], "evidence_directory": str(evidence)}
    receipt = root / "preflight_receipt.json"
    write_status(receipt, record)
    try:
        record.update(verify_assets(root))
        record["inventory_sha256"] = inventory_signature(root)
        environment = read(root / "env-preflight.json")
        if environment.get("ok") is not True or environment.get("failures"):
            raise RuntimeError("Resolve the runtime ABI and installation issues before signing preflight.")
        record["environments"] = environment
        plans = []
        for fraction in (.80, .72):
            plan = build_plan(root, record["videos"], suite="full", mem_fraction=fraction)
            output = evidence / f"plan-{fraction:.2f}.json"
            write_status(output, plan)
            checked = []
            for label, interpreter in (("sglang", SGLANG), ("vllm", VLLM)):
                log = evidence / f"plan-{fraction:.2f}-{label}.log"
                result = _execute_worker(root, interpreter, ["--worker", "plans", "--plan", str(output),
                                                             "--interpreter", str(interpreter)], log)
                checked.extend(json.loads(result.strip().splitlines()[-1])["verified"])
            if sorted(checked) != sorted(job["id"] for job in plan["jobs"]):
                raise RuntimeError("Some configured A800 steps did not have a CPU plan.")
            plans.append({"memory_fraction": fraction, "jobs": checked, "file": str(output)})
        record["plans"] = plans
        result = _execute_worker(root, SGLANG, ["--worker", "pytest"], evidence / "pytest.log")
        match = re.search(r"(\d+) passed(?:, (\d+) skipped)?", result.splitlines()[-1])
        if match is None:
            raise RuntimeError("Missing final pytest counts.")
        record["tests"] = {"passed": int(match[1]), "skipped": int(match[2] or "0"), "failures": 0,
                           "log": str(evidence / "pytest.log")}
        record["free_bytes"] = verify_disk(root)
        record["cuda_device_probes"] = 0
        record["launch_full"] = launch_command(root)
        record["launch_core"] = launch_command(root, suite="core")
        record["status"] = "passed"
    except BaseException as error:
        record.update(status="failed", failures=[{"type": type(error).__name__, "message": str(error)}],
                      free_bytes=disk_free(root))
        raise
    finally:
        write_status(receipt, record)
    print(json.dumps({"status": record["status"], "path": str(receipt), "tests": record["tests"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--worker", choices=("pytest", "plans"), help=argparse.SUPPRESS)
    parser.add_argument("--plan", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--interpreter", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return _worker(args.worker, args.plan, args.interpreter)
    cpu_preflight(args.root.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
