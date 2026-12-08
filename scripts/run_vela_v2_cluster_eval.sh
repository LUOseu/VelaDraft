#!/usr/bin/env bash
# Dispatch frozen paper-table cases to the repository's experiment runners.
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${VELA_CLUSTER_PYTHON:-python3}" - "$@" <<'PY'
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


TOOLS = {
    name: [f"scripts/{name}.py"] for name in (
        "audit_native_verifier", "benchmark_native_visual_sglang", "benchmark_native_visual_vllm",
        "benchmark_shared_visual_generate", "benchmark_v2_training", "capture_video_features",
        "export_sglang_draft", "p0_time_to_quality",
        "prepare_p0_assets", "run_p0_borrowed_pair", "run_p0_competitors", "train_visual_sharded",
    )
}
TOOLS["doctor"] = ["-m", "vlm_dflash", "doctor"]
TABLES = ("1", "2", "3", "4")


def resolve_cases(out, tables):
    plan = json.loads((out / "plan.json").read_text())["tables"]
    result = {}
    for table in tables:
        cases = plan.get(table)
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"Table {table} needs a nonempty case list in {out / 'plan.json'}.")
        result[table] = []
        seen = set()
        for case in cases:
            name, tool = case["id"], case["tool"]
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) or name in seen:
                raise ValueError(f"Invalid or duplicate case ID {name!r} in Table {table}.")
            if tool not in TOOLS:
                raise ValueError(f"Unsupported tool {tool!r} in Table {table}/{name}.")
            seen.add(name)
            args, distributed = case.get("args", []), case.get("distributed", [])
            for values in (args, distributed):
                if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
                    raise ValueError(f"Expected an array of argument strings for {name}.")
            if distributed and tool != "train_visual_sharded":
                raise ValueError(f"Only train_visual_sharded accepts torchrun options ({name}).")
            if tool == "train_visual_sharded" and not distributed:
                raise ValueError(f"Specify torchrun options in the distributed field for {name}.")
            command = [case.get("python", sys.executable)]
            if distributed:
                command.extend(["-m", "torch.distributed.run", *distributed])
            command.extend([*TOOLS[tool], *args])
            fields = {key: case[key].replace("{out}", str(out))
                      for key in ("artifact", "stdout") if key in case}
            result[table].append({"id": name, "command": [arg.replace("{out}", str(out)) for arg in command], **fields})
    return result


def run_case(directory, case, sha, resume):
    directory.mkdir(parents=True, exist_ok=True)
    name = case["id"]
    receipt = directory / f"{name}.done.json"
    log = directory / f"{name}.log"
    stdout = Path(case["stdout"]) if "stdout" in case else None
    artifacts = [Path(case[key]) for key in ("artifact", "stdout") if key in case]
    expected = {"git_sha": sha, **case}
    with (directory / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if receipt.is_file():
            if not resume or json.loads(receipt.read_text()) != expected:
                raise ValueError(f"Completed case {name} requires --resume and an unchanged command and commit.")
            if any(not path.is_file() or not path.stat().st_size for path in artifacts):
                raise ValueError(f"Completed case {name} is missing a declared output.")
            print(f"Reusing {name}", flush=True)
            return
        if any(path.exists() for path in artifacts):
            raise ValueError(f"Case {name} has an output without a success receipt. Preserve it and use a fresh output.")
        print(f"Running {name}, log {log}", flush=True)
        with log.open("a") as handle:
            if stdout is None:
                subprocess.run(case["command"], stdout=handle, stderr=subprocess.STDOUT, check=True)
            else:
                stdout.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=stdout.parent, prefix=f".{name}-", delete=False) as staged:
                    subprocess.run(case["command"], stdout=staged, stderr=handle, check=True)
                Path(staged.name).replace(stdout)
        if any(not path.is_file() or not path.stat().st_size for path in artifacts):
            raise ValueError(f"Case {name} finished without producing its declared output.")
        pending = receipt.with_suffix(".tmp")
        pending.write_text(json.dumps(expected, indent=2) + "\n")
        pending.replace(receipt)


def main():
    parser = argparse.ArgumentParser(description="Run VelaDraft V2 paper-table cases from DIR/plan.json.")
    parser.add_argument("--preflight", action="store_true", help="Run vlm_dflash doctor; validate the plan when --table is supplied.")
    parser.add_argument("--table", choices=(*TABLES, "all"), help="Select a table or all four in order.")
    parser.add_argument("--out", type=Path, required=True, help="Run directory containing plan.json.")
    parser.add_argument("--resume", action="store_true", help="Reuse successful cases with the same command and checkout.")
    parser.add_argument("--dry-run", action="store_true", help="Validate the plan and print commands without running them.")
    opts = parser.parse_args()
    if not opts.table and (not opts.preflight or opts.dry_run or opts.resume):
        parser.error("Select --table or run --preflight alone.")
    out = opts.out.resolve()
    tables = TABLES if opts.table == "all" else (opts.table,) if opts.table else ()
    cases = resolve_cases(out, tables) if tables else {}
    if opts.dry_run:
        print(json.dumps(cases, indent=2))
        return
    if opts.preflight:
        target = os.environ.get("VELA_CLUSTER_TARGET")
        device = os.environ.get("VELA_CLUSTER_DEVICE")
        command = [os.environ.get("VELA_CLUSTER_DOCTOR_PYTHON", sys.executable), *TOOLS["doctor"], "--json"]
        if target:
            command.extend(["--target", target])
        if device:
            command.extend(["--device", device])
        out.mkdir(parents=True, exist_ok=True)
        with (out / "doctor.json").open("w") as report:
            subprocess.run(command, stdout=report, check=True)
        if device:
            kind = device.split(":", 1)[0].strip().lower()
            topo_command = {"npu": ["npu-smi", "info", "-t", "topo"],
                            "cuda": ["nvidia-smi", "topo", "-m"]}.get(kind)
            if topo_command is not None:
                with (out / "topo.txt").open("w") as topo:
                    try:
                        subprocess.run(topo_command, stdout=topo, stderr=subprocess.STDOUT, check=True)
                    except FileNotFoundError:
                        topo.write(f"unavailable: {topo_command[0]} not found\n")
                    except subprocess.CalledProcessError as error:
                        topo.write(f"unavailable: {topo_command[0]} exited {error.returncode}\n")
        return
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for table, stages in cases.items():
        for case in stages:
            run_case(out / "logs" / f"table{table}", case, sha, opts.resume)


try:
    main()
except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
    print(f"Cluster evaluation: {error}", file=sys.stderr)
    sys.exit(1)
PY
