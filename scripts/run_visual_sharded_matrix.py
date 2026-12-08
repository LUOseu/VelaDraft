#!/usr/bin/env python3
"""Run resumable 32K, 64K and 128K visual-shard smoke or captured cases."""

from argparse import ArgumentParser
from contextlib import suppress
import os
from pathlib import Path
from shutil import disk_usage
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash.utils import read_json, sha256_file, write_json


ROOT = Path(__file__).resolve().parents[1]
CONTEXTS = (32768, 65536, 131072)
METHODS = ("query-exchange", "kv-exchange", "pure-dp")
FROZEN_METHOD = "query-exchange-frozen-kv"
NATIVE_METHOD = "query-exchange-native-borrowed-kv"


CUDA_PREFLIGHT = """import torch
devices = torch.cuda.device_count()
if devices < RANKS or not torch.distributed.is_nccl_available():
    raise SystemExit(f'Require RANKS visible CUDA devices with NCCL, found {devices}')
for gpu in range(RANKS):
    print(gpu, torch.cuda.get_device_name(gpu), torch.cuda.mem_get_info(gpu))
"""

NPU_PREFLIGHT = """import torch
from vlm_dflash import runtime
if not runtime.npu_available():
    raise SystemExit('Require a working torch_npu/CANN install for the HCCL matrix preflight')
devices = torch.npu.device_count()
if devices < RANKS or not runtime.distributed_backend_available('hccl'):
    raise SystemExit(f'Require RANKS visible Ascend NPUs with HCCL, found {devices}')
for npu in range(RANKS):
    free, total = torch.npu.mem_get_info(npu)
    print(npu, torch.npu.get_device_name(npu), free, total)
"""


def preflight(ranks, backend):
    command = (NPU_PREFLIGHT if backend == "hccl" else CUDA_PREFLIGHT).replace("RANKS", str(ranks))
    subprocess.run([sys.executable, "-c", command], cwd=ROOT, timeout=60, check=True)


def sources(record):
    paths = {name: Path(record[name]).resolve() for name in ("features", "contract", "checkpoint")}
    if not paths["features"].is_dir() or not paths["contract"].is_file() or not paths["checkpoint"].is_file():
        raise FileNotFoundError("Each captured case needs a feature store, contract and draft checkpoint.")
    if sha256_file(paths["checkpoint"]) != record["checkpoint_sha256"]:
        raise ValueError(f"The draft checkpoint selected for {paths['features']} differs from the manifest.")
    return [part for name, path in paths.items() for part in (f"--{name}", str(path))]


def run_timed_training(command, env, log, seconds):
    # The run-path entrypoint uses multiprocessing workers in the launcher's
    # process group. Torchrun's default executable entrypoint starts one
    # separate session per rank and would leave them outside this cleanup.
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                          start_new_session=True) as process:
        try:
            return process.wait(timeout=seconds), False
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=10)
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            print(f"Training attempt exceeded {seconds} seconds. Terminated its worker group.", file=log, flush=True)
            return 124, True


def run_case(args, directory, length, record, method):
    context_ranks = 1 if method == "pure-dp" else args.ranks
    commands = ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={args.ranks}",
                "scripts/train_visual_sharded.py", "--backend", args.backend, "--context-parallel-size", str(context_ranks),
                "--draft-dtype", "bfloat16", "--steps", str(args.steps), "--anchors", str(args.anchors),
                "--profile-phases", "--no-save-weights", "--save-state-every", str(args.save_state_every)]
    frozen_visual_kv = method == FROZEN_METHOD
    native_borrowed_kv = method == NATIVE_METHOD
    exchange = "kv" if method in ("kv-exchange", "pure-dp") else "query"
    if exchange == "kv":
        commands.extend(("--visual-exchange", "kv"))
    elif args.fused_visual:
        commands.append("--fused-visual")
    if frozen_visual_kv:
        commands.append("--frozen-visual-kv")
    if native_borrowed_kv:
        if record is None:
            raise ValueError("The native borrowed arm needs captured native features.")
        commands.append("--native-borrowed-kv")
        if getattr(args, "prefetch_native_kv", False):
            commands.append("--prefetch-native-kv")
    if (grad_bucket_mib := getattr(args, "grad_bucket_mib", 0)):
        commands.extend(("--grad-bucket-mib", str(grad_bucket_mib)))
    if getattr(args, "overlap_gradients", False):
        if context_ranks != args.ranks:
            raise ValueError("Gradient overlap in this matrix requires full-world context parallelism.")
        commands.append("--overlap-gradients")
    case = {"visual_rows": length, "scope": "captured" if record is not None else "synthetic"}
    if method is not None:
        case["method"] = method
    if record is not None:
        case["capture"] = record
        commands.extend(sources(record))
    else:
        commands.extend(("--visual-rows", str(length)))
    case["command"] = commands
    directory.mkdir(parents=True, exist_ok=True)
    plan = directory / "case.json"
    if plan.exists() and read_json(plan) != case:
        raise ValueError(f"Run settings changed in {directory}. Use a fresh output root.")
    if not plan.exists():
        write_json(plan, case)
    attempts = sorted(directory.glob("attempt-*"))
    report_path = next((attempt / "train_summary.json" for attempt in reversed(attempts)
                        if (attempt / "train_summary.json").is_file()
                        and not attempt.with_suffix(".timeout.json").is_file()), None)
    if report_path is None:
        checkpoint = next((attempt / "train_state.pt" for attempt in reversed(attempts)
                           if (attempt / "train_state.pt").is_file()), None)
        if checkpoint is not None:
            commands = [*commands, "--resume-state", str(checkpoint)]
        output = directory / f"attempt-{time.time_ns()}"
        env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1")}
        log_path = output.with_suffix(".log")
        launch = [sys.executable, *commands, "--out", str(output)]
        timeout = getattr(args, "case_timeout_seconds", None)
        timed_out = False
        with log_path.open("x") as log:
            if timeout is None:
                returncode = subprocess.run(launch, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                            check=method is None).returncode
            else:
                worker = launch.index("scripts/train_visual_sharded.py")
                launch[worker:worker + 1] = ["--run-path", str(ROOT / launch[worker])]
                returncode, timed_out = run_timed_training(launch, env, log, timeout)
        failure = {"returncode": returncode, "log": str(log_path)}
        if timed_out:
            failure.update(timed_out=True, timeout_seconds=timeout)
            write_json(output.with_suffix(".timeout.json"), failure)
        if returncode:
            if method is None:
                raise subprocess.CalledProcessError(returncode, launch)
            print(f"{method} failed in {log_path}", flush=True)
            return failure
        report_path = output / "train_summary.json"
    report = read_json(report_path)
    data_ranks = args.ranks // context_ranks
    if (report["backend"] != args.backend or report["context_parallel_size"] != context_ranks
            or report["data_parallel_size"] != data_ranks or report.get("visual_exchange", "query") != exchange
            or report.get("frozen_visual_kv", False) != frozen_visual_kv
            or report.get("native_borrowed_kv", False) != native_borrowed_kv
            or report.get("prefetch_native_kv", False) != ("--prefetch-native-kv" in commands)):
        raise ValueError(f"Unexpected collective, exchange or mesh in {report_path}.")
    if record is not None and (
        report["input"] != "offline" or report["initial_checkpoint_sha256"] != record["checkpoint_sha256"]
        or ("feature_digest" in record and report["feature_digest"] != record["feature_digest"])
    ):
        raise ValueError(f"Captured features or checkpoint differ from the matrix manifest in {report_path}.")
    print(report_path, flush=True)
    if method is None:
        return None
    # The first update of an attempt may include warm-up or cost of resuming.
    # Keep actual per-reference geometry even when a bucket label is rounded.
    updates = report["profile"]["updates"]
    measured = updates[1:] if len(updates) > 1 else updates
    result = {
        "returncode": 0, "report": str(report_path), "planned_visual_bucket": length,
        "context_parallel_ranks": context_ranks, "references_per_update": data_ranks,
        "frozen_visual_kv": frozen_visual_kv,
        "native_borrowed_kv": native_borrowed_kv,
        "observed_visual_rows_per_reference": sorted({
            reference["visual_rows"] for update in updates for reference in update.get("samples", [update])
        }),
        "measured_updates": [update["step"] for update in measured],
        "supervised_slots_per_second": (
            sum(update["supervised_slots"] for update in measured)
            / sum(update["update_seconds"] for update in measured) if measured else None
        ),
        "maximum_rank_peak_allocated_bytes": max(
            (peak for update in updates for peak in update["peak_allocated_bytes_per_rank"]), default=None,
        ),
    }
    if record is not None:
        result.update(feature_digest=report["feature_digest"],
                      initial_checkpoint_sha256=report["initial_checkpoint_sha256"])
    return result


def run(args):
    preflight(args.ranks, args.backend)
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    print(f"{root}: {disk_usage(root).free / 2**30:.2f} GiB available for reports and rolling checkpoints", flush=True)
    manifest = read_json(args.capture_manifest) if args.capture_manifest else None
    results = {}
    methods = getattr(args, "method", None)
    if methods and NATIVE_METHOD in methods and len(methods) > 1:
        raise ValueError("Run the native arm with its own feature manifest. Projected stores have a different layout.")
    buckets = getattr(args, "visual_bucket", None)
    for method in methods or (None,):
        runs = {}
        for length in buckets or ((131072,) if method in (FROZEN_METHOD, NATIVE_METHOD) else CONTEXTS):
            directory = (root if method is None else root / method) / f"visual-{length}"
            record = manifest[str(length)] if manifest is not None else None
            runs[str(length)] = run_case(args, directory, length, record, method)
        results[method] = runs
    if methods:
        if manifest is not None:
            for length in buckets or CONTEXTS:
                receipts = (method[str(length)] for method in results.values() if str(length) in method)
                if len({receipt["feature_digest"] for receipt in receipts if receipt["returncode"] == 0}) > 1:
                    raise ValueError(f"The completed arms use different capture stores for visual bucket {length}.")
        write_json(root / "matrix_summary.json", {
            "scope": "captured" if manifest is not None else "synthetic",
            "timing_scope": "Supervised slots over synchronized full training updates, including input loading and "
                            "optimizer work. Pure DP consumes one reference per rank per update.",
            "world_size": args.ranks,
            "backend": args.backend,
            "methods": results,
        })
        return int(any(receipt["returncode"] for method in results.values() for receipt in method.values()))
    return 0


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ranks", required=True, type=int)
    parser.add_argument("--backend", choices=("nccl", "hccl"), default="nccl",
                        help="NCCL on CUDA or HCCL on Ascend NPU")
    parser.add_argument("--anchors", type=int, default=64)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--save-state-every", type=int, default=2)
    parser.add_argument("--case-timeout-seconds", type=int,
                        help="Optional wall-clock limit per attempt. Terminate its torchrun group on timeout.")
    parser.add_argument("--fused-visual", action="store_true")
    parser.add_argument("--grad-bucket-mib", type=int, default=0)
    parser.add_argument("--overlap-gradients", action="store_true")
    parser.add_argument("--prefetch-native-kv", action="store_true")
    parser.add_argument("--method", choices=(*METHODS, FROZEN_METHOD, NATIVE_METHOD), action="append",
                        help="Repeat to compare methods. Without this flag, run the original Query-Exchange matrix.")
    parser.add_argument("--visual-bucket", type=int, choices=CONTEXTS, action="append",
                        help="Repeat to select lengths. The frozen Query-Exchange arm defaults to the 128K bucket.")
    parser.add_argument("--capture-manifest", type=Path,
                        help="JSON keyed by 32768/65536/131072 with features, contract, checkpoint, "
                             "checkpoint_sha256 and optional feature_digest")
    args = parser.parse_args()
    if min(args.ranks, args.steps, args.anchors, args.save_state_every) < 1:
        parser.error("Provide positive ranks, steps, anchors and checkpoint interval.")
    if args.case_timeout_seconds is not None and args.case_timeout_seconds < 1:
        parser.error("The optional case timeout must be positive.")
    if args.grad_bucket_mib < 0 or (args.overlap_gradients and args.grad_bucket_mib == 0):
        parser.error("Gradient buckets must be nonnegative and positive when overlap is enabled.")
    if args.method is not None and len(args.method) != len(set(args.method)):
        parser.error("Select each matrix method once.")
    if args.visual_bucket is not None and len(args.visual_bucket) != len(set(args.visual_bucket)):
        parser.error("Select each visual bucket once.")
    raise SystemExit(run(args))
