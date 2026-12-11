"""Run CPU-only asset, test, and native plan verification before renting an A800."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import signal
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
    os.environ["PATH"] = os.pathsep.join((str(Path(sys.executable).parent), os.environ.get("PATH", "")))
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


def _worker(kind, plan, interpreter, root, test_files):
    guard_cpu()
    if kind == "assets":
        from scripts.velaserve_suite.a800_assets import verify_assets

        verify_assets(root)
        return 0
    if kind in ("pytest", "runtime-tests"):
        import pytest

        if kind == "runtime-tests":
            patterns = ("test_sglang_*.py", "test_velaserve*.py", "test_benchmark_native_visual*.py")
            paths = sorted({str(path) for pattern in patterns for path in Path("tests").glob(pattern)})
        else:
            paths = test_files or ["tests"]
        packages = ("torch", "transformers", "tokenizers", "accelerate", "datasets", "safetensors")
        print("CPU test packages " + json.dumps({name: version(name) for name in packages}), flush=True)
        return pytest.main(["-q", "-o", "addopts=", *paths])
    if kind == "plans":
        _planned_native_jobs(plan, interpreter)
        return 0
    raise ValueError(kind)


def _execute_worker(root, interpreter, args, log, *, test_dependencies=None):
    pythonpath = [str(root / "repo")]
    if test_dependencies is not None:
        pythonpath.insert(0, str(test_dependencies))
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1",
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                   "VLLM_PLUGINS": "", "TMPDIR": str(root / "tmp"), "XDG_CACHE_HOME": str(root / "cache"),
                   "HF_HOME": str(root / "cache/hf"), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                   "PYTHONPATH": os.pathsep.join(pythonpath)}
    command = [str(interpreter), "-m", "scripts.velaserve_suite.a800_preflight", *args]
    with log.open("w") as sink:
        worker = subprocess.Popen(command, env=environment, cwd=root / "repo", stdout=sink,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = worker.wait()
        finally:
            if worker.returncode != 0:
                try:
                    os.killpg(worker.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        if returncode:
            raise RuntimeError(f"CPU worker returned {returncode}. See {log}.")
    return log.read_text()


def _test_receipt(result, log):
    lines = result.splitlines()
    versions = next(line.removeprefix("CPU test packages ") for line in lines if line.startswith("CPU test packages "))
    summary = next((line for line in reversed(lines) if re.search(r"\d+ passed", line)), "")
    match = re.search(r"(\d+) passed(?:, (\d+) skipped)?", summary)
    if match is None:
        raise RuntimeError(f"Missing final pytest counts in {log}.")
    return {"passed": int(match[1]), "skipped": int(match[2] or "0"), "failures": 0,
            "packages": json.loads(versions), "log": str(log)}


def _memory_limit():
    for name in ("memory.max", "memory/memory.limit_in_bytes"):
        path = Path("/sys/fs/cgroup") / name
        if path.is_file():
            value = path.read_text().strip()
            return int(value) if value.isdecimal() and int(value) < 2**60 else None
    return None


def _test_partitions(source, memory_limit):
    directory = source / "tests"
    paths = sorted({*directory.rglob("test_*.py"), *directory.rglob("*_test.py")})
    if memory_limit is None or memory_limit >= 4_000_000_000:
        return [["tests"]]
    # These suites spawn multiple Torch interpreters. A separate pytest
    # process keeps memory retained by older tests out of the same cgroup.
    multiprocess = {"test_benchmark_visual_sharding.py", "test_visual_sharded_resume.py"}
    single = [path for path in paths if path.name in multiprocess]
    others = [path for path in paths if path.name not in multiprocess]
    shards = [others[i:i + 48] for i in range(0, len(others), 48)] + [[path] for path in single]
    return [[str(path.relative_to(source)) for path in shard] for shard in shards]


def cpu_preflight(root, *, test_dependencies=None):
    verify_disk(root)
    evidence = root / "preflight" / f"run-{time.time_ns()}"
    evidence.mkdir(parents=True)
    record = {"format": "velaserve-a800-cpu-preflight-v1", "status": "running",
              "revision": (root / "revision").read_text().strip(), "failures": [], "evidence_directory": str(evidence)}
    receipt = root / "preflight_receipt.json"
    write_status(receipt, record)
    try:
        record["cpu_cgroup_memory_limit_bytes"] = _memory_limit()
        _execute_worker(root, SGLANG, ["--worker", "assets", "--root", str(root)], evidence / "assets.log")
        record.update(read(root / "asset-preflight.json"))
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
        log = evidence / "runtime-pytest.log"
        record["runtime_tests"] = _test_receipt(_execute_worker(root, SGLANG, ["--worker", "runtime-tests"], log), log)
        shards = _test_partitions(root / "repo", record["cpu_cgroup_memory_limit_bytes"])
        measured = []
        for index, paths in enumerate(shards, 1):
            log = evidence / f"pytest-{index:02d}.log"
            selected = [item for path in paths for item in ("--test-file", path)]
            result = _execute_worker(root, SGLANG, ["--worker", "pytest", *selected], log,
                                     test_dependencies=test_dependencies)
            measured.append({**_test_receipt(result, log), "files": paths})
        record["tests"] = {key: sum(shard[key] for shard in measured) for key in ("passed", "skipped", "failures")}
        record["tests"].update(dependency_path=None if test_dependencies is None else str(test_dependencies),
                               packages=measured[0]["packages"], shards=measured)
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
    parser.add_argument("--test-dependencies", type=Path, help="Use the repository-tested dependencies for the broad CPU suite.")
    parser.add_argument("--worker", choices=("assets", "pytest", "runtime-tests", "plans"), help=argparse.SUPPRESS)
    parser.add_argument("--plan", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--interpreter", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--test-file", action="append", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return _worker(args.worker, args.plan, args.interpreter, args.root.resolve(), args.test_file)
    test_dependencies = args.test_dependencies.resolve(strict=True) if args.test_dependencies is not None else None
    cpu_preflight(args.root.resolve(), test_dependencies=test_dependencies)
    return 0


if __name__ == "__main__":
    sys.exit(main())
