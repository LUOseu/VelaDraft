#!/usr/bin/env python3
"""Execute one arm of the four-table flagship campaign on one exclusive GPU."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.velaserve_suite.workloads import CAMPAIGN_DEFAULT, SSD_DEFAULT, image_assets, manifest, table_cases, video_assets


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", action="store_true", help="Print the complete comparison matrix and exit without CUDA.")
    p.add_argument("--plan-only", action="store_true", help="Emit the audited workload and native settings without CUDA.")
    p.add_argument("--table", type=int, choices=(1, 2, 3, 4))
    p.add_argument("--arm")
    p.add_argument("--output-dir", type=Path, default=Path("velaserve-suite-raw"))
    p.add_argument("--image-count", type=int, default=96)
    p.add_argument("--data-root", type=Path, default=SSD_DEFAULT, help="Existing SSD assets, including heldout and target8b.")
    p.add_argument("--campaign-root", type=Path, default=CAMPAIGN_DEFAULT)
    p.add_argument("--target", type=Path)
    p.add_argument("--checkpoint", type=Path, help="Prepared SGLang native VelaServe export directory.")
    p.add_argument("--projected", type=Path, help="Prepared SGLang native Projected DFlash export directory.")
    p.add_argument("--videos", type=Path)
    p.add_argument("--video-annotations", type=Path)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--stage-timing", action="store_true",
                   help="Enable the optional SGLang scheduler stage overlay shipped by the campaign launcher.")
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
    return {
        "format": "velaserve-suite-v1", "table": args.table, "arm": args.arm, "status": "planned",
        "workloads": [case.to_dict() for case in cases], "assets": assets,
        "sampling": {"ignore_eos": False, "temperature": 0.0, "stop_token_ids": target_stop_token_ids(args.target)},
        "timing_definitions": timings,
        "harness_sha256": {name: digest(Path(__file__).with_name(name)) for name in (
            "run_suite.py", "workloads.py", "runtime.py",
        )},
        "target_config_sha256": digest(args.target / "config.json"),
        "cases": [], "configurations": [],
    }


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.manifest:
        print(json.dumps(manifest(args.image_count), indent=2))
        return
    if args.table is None or args.arm is None:
        parser.error("--table and --arm are required unless --manifest is used.")
    if args.timeout <= 0:
        parser.error("--timeout must be positive.")
    cases = table_cases(args.table, args.arm, image_count=args.image_count)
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
    # A profile shares an engine only when the native video processor settings match.
    grouped = {}
    for case in cases:
        grouped.setdefault(case.frames, []).append(case)
    profiles = list(grouped.values())
    if args.plan_only:
        for profile in profiles:
            opts, env = runtime.backend_settings(profile[0], args.arm, args.target, args.checkpoint, args.projected,
                                                 max(case.concurrency for case in profile))
            report["configurations"].append({"frames": profile[0].frames, "engine": opts, "environment": env})
        save(output, report)
        return
    from transformers import AutoProcessor

    from torch import cuda
    if not cuda.is_available() or cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one guarded CUDA device before launching a campaign arm.")
    report["device"] = {"name": cuda.get_device_name(0), "uuid": str(cuda.get_device_properties(0).uuid),
                        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    report["status"] = "running"
    save(output, report)
    try:
        processor = AutoProcessor.from_pretrained(args.target, local_files_only=True)
        for profile in profiles:
            maximum = max(case.concurrency for case in profile)
            try:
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
        if len(report["cases"]) != len(cases) or failed_cases or report.get("profile_failures"):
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
