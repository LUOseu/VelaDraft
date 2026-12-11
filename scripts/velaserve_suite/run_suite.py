#!/usr/bin/env python3
"""Execute one arm of the four-table flagship campaign on one exclusive GPU."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.velaserve_suite.campaign import _device_query, gpu_is_idle
from scripts.velaserve_suite.workloads import (
    ANALYTICAL_TABLE, CAMPAIGN_DEFAULT, RADIX_TABLES, SSD_DEFAULT, TABLE_ARMS, image_assets, manifest,
    table_cases, video_assets,
)


class PhysicalGPUOccupied(RuntimeError):
    """A physical GPU gained a resident process between native profiles."""


def require_idle_profile_gpu():
    device = os.environ.get("VELA_SUITE_PHYSICAL_GPU")
    if device is None:
        return
    gpu = int(device)
    used = _device_query(gpu, "memory.used", gpu=True)
    pids = _device_query(gpu, "pid", gpu=False)
    if not gpu_is_idle(used, pids):
        raise PhysicalGPUOccupied(f"Benchmark profile cannot start on physical GPU {gpu} with "
                                  f"{used.strip()} MiB used and resident PIDs {pids.split()}.")


def request_timeout(table, override=None):
    if override is not None:
        return override
    # Several queued MP4 decodes can precede the last request in a burst.
    return 3600 if table in (*RADIX_TABLES, 4) else 900


@contextmanager
def observe_profile_gpu(report, output):
    device = os.environ.get("VELA_SUITE_PHYSICAL_GPU")
    if device is None:
        yield
        return
    gpu, owner = int(device), os.getuid()
    stop = threading.Event()
    evidence = report.setdefault("external_gpu_processes", [])
    occupancy = output.with_suffix(".occupancy.jsonl")
    if occupancy.exists():
        occupancy.rename(output.with_suffix(f".previous-occupancy-{time.time_ns()}.jsonl"))

    def poll():
        seen = set()
        while not stop.is_set():
            try:
                pids = _device_query(gpu, "pid", gpu=False).split()
            except (OSError, subprocess.SubprocessError):
                pids = []
            for pid in pids:
                if not pid.isdecimal() or pid in seen:
                    continue
                try:
                    uid = Path(f"/proc/{pid}").stat().st_uid
                except OSError:
                    continue
                if uid != owner:
                    row = {"gpu": gpu, "pid": int(pid), "uid": uid, "observed_epoch_s": time.time()}
                    with occupancy.open("a") as stream:
                        stream.write(json.dumps(row) + "\n")
                    evidence.append(row)
                    seen.add(pid)
            stop.wait(5)

    monitor = threading.Thread(target=poll, daemon=True)
    monitor.start()
    try:
        yield
    finally:
        stop.set()
        monitor.join()
        if not evidence:
            report.pop("external_gpu_processes", None)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", action="store_true", help="Print the complete comparison matrix and exit without CUDA.")
    p.add_argument("--include-analytical", action="store_true", help="Include Table 3B in the manifest.")
    p.add_argument("--plan-only", action="store_true", help="Emit the audited workload and native settings without CUDA.")
    p.add_argument("--table", type=int, choices=tuple(TABLE_ARMS), help="Table 5 is the analytical video panel (3B).")
    p.add_argument("--arm")
    p.add_argument("--output-dir", type=Path, default=Path("velaserve-suite-raw"))
    p.add_argument("--image-count", type=int, default=96)
    p.add_argument("--data-root", type=Path, default=SSD_DEFAULT, help="Existing SSD assets, including heldout and target8b.")
    p.add_argument("--campaign-root", type=Path, default=CAMPAIGN_DEFAULT)
    p.add_argument("--target", type=Path)
    p.add_argument("--checkpoint", type=Path, help="Prepared SGLang native VelaServe export directory.")
    p.add_argument("--roofline-config", type=Path, help="Explicit 2D Roofline calibration for the VelaServe image sweep.")
    p.add_argument("--projected", type=Path, help="Prepared SGLang native Projected DFlash export directory.")
    p.add_argument("--videos", type=Path)
    p.add_argument("--video-annotations", type=Path)
    p.add_argument("--max-visual-tokens", type=int, help="Limit the Table 2 replay to the specified visual context.")
    p.add_argument("--analytical-reference", type=Path, help="Complete Triton AR analytical-dialogue receipt.")
    p.add_argument("--timeout", type=float, help="Per-request deadline in seconds, including native media processing.")
    p.add_argument("--stage-timing", action="store_true",
                   help="Enable the optional SGLang scheduler stage overlay shipped by the campaign launcher.")
    p.add_argument("--profile-frames", type=int, help=argparse.SUPPRESS)
    return p


def make_report(args, cases, assets):
    from vlm_dflash.eval.native import digest, target_stop_token_ids

    timings = {
        "image": "RGB materialization excluded for both engines. Native multimodal processing included.",
        "video": "Raw video decoding and native multimodal processing included. SGLang uses Decord and "
                 "torchvision resize; vLLM uses OpenCV with the same source-frame selection and requested size. "
                 "Cross-engine timing and accuracy may include differences from the decoder and resize path.",
        "radix": "The first three turns use fixed official assistant labels for identical history across arms. "
                 "The fourth is an ungraded follow-up; the four-request burst follows a warm dialogue.",
        "stage_ms": "Means of observed scheduler CUDA-event spans per decode step, when the SGLang overlay is installed.",
    }
    if args.table == ANALYTICAL_TABLE:
        timings["radix"] = "Every arm receives the natural analytical replies generated by Triton AR as its prior history."
    return {
        "format": "velaserve-suite-v1", "table": args.table, "arm": args.arm, "status": "planned",
        "workloads": [case.to_dict() for case in cases], "assets": assets, "request_timeout_s": args.timeout,
        "sampling": {"ignore_eos": False, "temperature": 0.0, "stop_token_ids": target_stop_token_ids(args.target)},
        "timing_definitions": timings,
        "harness_sha256": {name: digest(Path(__file__).with_name(name)) for name in (
            "run_suite.py", "workloads.py", "runtime.py",
        )},
        "target_config_sha256": digest(args.target / "config.json"),
        "roofline_cost_sha256": digest(args.roofline_config) if args.roofline_config is not None else None,
        "cases": [], "configurations": [],
    }


def load_analytical_reference(path, report):
    blob = path.read_bytes()
    reference = json.loads(blob)
    if (reference.get("format"), reference.get("table"), reference.get("arm"), reference.get("status")) != (
        "velaserve-suite-v1", ANALYTICAL_TABLE, "triton-ar", "complete",
    ) or any(reference.get(key) != report[key] for key in ("assets", "sampling", "target_config_sha256")):
        raise ValueError("Analytical history requires a complete Triton AR run with identical media and target settings.")
    reference_cases = {case["workload"]["id"]: case for case in reference["cases"]}
    if any(case["id"] not in reference_cases or reference_cases[case["id"]]["workload"] != case
           or reference_cases[case["id"]]["status"] != "complete" for case in report["workloads"]):
        raise ValueError("Analytical history reference differs from the requested workloads.")
    report["analytical_baseline_sha256"] = hashlib.sha256(blob).hexdigest()
    return tuple(reference["cases"])


def run_isolated_profiles(argv, profiles, report, output, save, *, expected_configs=None):
    """Keep each native engine's metrics registry and process tree isolated."""
    report["profiles"] = []
    for profile in profiles:
        frames = profile[0].frames
        directory = output.parent / ".profiles" / output.stem / str(frames)
        receipt = directory / output.name
        reused = receipt.is_file()
        if reused:
            returncode = 0
        else:
            command = [sys.executable, str(Path(__file__).resolve()), *argv,
                       "--output-dir", str(directory), "--profile-frames", str(frames)]
            returncode = subprocess.run(command, check=False).returncode
        result = json.loads(receipt.read_text()) if receipt.is_file() else {}
        occupancy = receipt.with_suffix(".occupancy.jsonl")
        if occupancy.is_file():
            result.update(status="contaminated", external_gpu_processes=[
                json.loads(row) for row in occupancy.read_text().splitlines()
            ])
        expected = [case.to_dict() for case in profile]
        if receipt.is_file() and (result.get("table") != report["table"] or result.get("arm") != report["arm"]
                                  or result.get("workloads") != expected):
            raise ValueError(f"Profile receipt does not match its workload: {receipt}")
        if reused:
            if (result.get("status") != "complete" or
                    any(report.get(key) != result.get(key) for key in (
                        "assets", "target_config_sha256", "sampling", "roofline_cost_sha256", "analytical_baseline_sha256",
                    ))):
                raise ValueError(f"Reuse requires a complete profile with identical inputs: {receipt}")
            if expected_configs is not None:
                engine, environment = expected_configs[frames]
                configs = result.get("configurations", [])
                if (len(configs) != 1 or configs[0].get("engine") != engine
                        or any(configs[0].get("environment", {}).get(name) != value for name, value in environment.items())):
                    raise ValueError(f"Reuse requires matching native settings: {receipt}")
        device = result.get("device")
        if device is not None and report.setdefault("device", device).get("name") != device.get("name"):
            raise ValueError("Isolated profiles must run on the same GPU model.")
        report["profiles"].append({"frames": frames, "receipt": str(receipt), "returncode": returncode,
                                   "status": result.get("status"), "reused": reused, "device": device,
                                   "external_gpu_processes": result.get("external_gpu_processes", [])})
        if result.get("status") != "contaminated":
            for key in ("cases", "configurations"):
                report[key].extend(result.get(key, ()))
        if returncode or result.get("status") != "complete":
            report.setdefault("profile_failures", []).append({"frames": frames,
                "workload_ids": [case.id for case in profile], "returncode": returncode,
                "error": result.get("error"), "details": result.get("profile_failures"),
            })
        save(output, report)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.manifest:
        print(json.dumps(manifest(args.image_count, analytical=args.include_analytical), indent=2))
        return
    if args.table is None or args.arm is None:
        parser.error("--table and --arm are required unless --manifest is used.")
    if args.roofline_config is not None and (args.table, args.arm) != (1, "vela-triton"):
        parser.error("--roofline-config requires the Table 1 VelaServe Triton arm.")
    expects_reference = args.table == ANALYTICAL_TABLE and args.arm != "triton-ar"
    if (args.analytical_reference is not None) != expects_reference:
        parser.error("Table 3B controls and VelaServe arms require the completed Triton AR analytical reference.")
    if args.max_visual_tokens is not None and args.table != 2:
        parser.error("--max-visual-tokens requires Table 2.")
    args.timeout = request_timeout(args.table, args.timeout)
    if args.timeout <= 0:
        parser.error("--timeout must be positive.")
    cases = table_cases(args.table, args.arm, image_count=args.image_count)
    if args.max_visual_tokens is not None:
        cases = [case for case in cases if case.visual_tokens <= args.max_visual_tokens]
        if not cases:
            parser.error("The visual-context limit excludes all cases.")
    if args.profile_frames is not None:
        cases = [case for case in cases if case.frames == args.profile_frames]
        if not cases:
            parser.error("The selected video geometry is outside this arm's workload.")
    from scripts.velaserve_suite import runtime
    from vlm_dflash.eval.native import save

    args.target = args.target or args.data_root / "target8b"
    args.projected = args.projected or args.data_root / "g1-native" / "sglang-draft"
    args.checkpoint = args.checkpoint or args.campaign_root / "g1-adapted-followup" / "pavb-draft"
    args.videos = args.videos or args.campaign_root / "g1-cooldown-video-1201" / "videos"
    args.video_annotations = args.video_annotations or args.campaign_root / "g1-videomme" / "annotations.parquet"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"table{args.table}-{args.arm}{'-plan' if args.plan_only else ''}.json"
    if output.exists():
        raise FileExistsError(output)
    assets = (image_assets(args.data_root / "heldout", count=args.image_count) if args.table == 1
              else video_assets(args.video_annotations, args.videos, args.table))
    serial = assets if args.table == 1 else {
        clip: [{**row, "video_path": str(row["video_path"])} for row in rows] for clip, rows in assets.items()
    }
    report = make_report(args, cases, serial)
    if expects_reference:
        args.analytical_cases = load_analytical_reference(args.analytical_reference, report)
    # A profile shares an engine only when the native video processor settings match.
    grouped = {}
    for case in cases:
        grouped.setdefault(case.frames, []).append(case)
    profiles = list(grouped.values())
    if args.plan_only:
        for profile in profiles:
            opts, env = runtime.backend_settings(profile[0], args.arm, args.target, args.checkpoint, args.projected,
                                                 max(case.concurrency for case in profile),
                                                 roofline_config=args.roofline_config)
            report["configurations"].append({"frames": profile[0].frames, "engine": opts, "environment": env})
        save(output, report)
        return
    report["status"] = "running"
    save(output, report)
    try:
        if len(profiles) > 1:
            configs = {
                profile[0].frames: runtime.backend_settings(profile[0], args.arm, args.target, args.checkpoint,
                                                           args.projected, max(case.concurrency for case in profile),
                                                           roofline_config=args.roofline_config)
                for profile in profiles
            }
            run_isolated_profiles(argv, profiles, report, output, save, expected_configs=configs)
        else:
            from torch import cuda
            from transformers import AutoProcessor

            require_idle_profile_gpu()
            if not cuda.is_available() or cuda.device_count() != 1:
                raise RuntimeError("Expose exactly one guarded CUDA device before launching a campaign arm.")
            report["device"] = {"name": cuda.get_device_name(0), "uuid": str(cuda.get_device_properties(0).uuid),
                                "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
            processor = AutoProcessor.from_pretrained(args.target, local_files_only=True)
            profile, = profiles
            maximum = max(case.concurrency for case in profile)
            try:
                with observe_profile_gpu(report, output):
                    if args.arm == "vllm-ar":
                        asyncio.run(runtime.run_vllm(args, profile, assets, processor, report, output, maximum))
                    else:
                        runtime.run_sglang(args, profile, assets, processor, report, output, maximum)
            except Exception as error:
                report.setdefault("profile_failures", []).append({
                    "frames": profile[0].frames, "workload_ids": [case.id for case in profile],
                    "error": {"type": type(error).__name__, "message": str(error)},
                })
                save(output, report)
        failed_cases = [case["workload"]["id"] for case in report["cases"] if case["status"] != "complete"]
        if report.get("external_gpu_processes"):
            report["status"] = "contaminated"
        elif len(report["cases"]) != len(cases) or failed_cases or report.get("profile_failures"):
            report.update(status="partial" if report["cases"] else "failed", failed_cases=failed_cases)
        else:
            report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        raise
    finally:
        save(output, report)


if __name__ == "__main__":
    main()
