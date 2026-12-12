"""Preserve and requeue campaign attempts interrupted by GPU occupancy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from scripts.velaserve_suite.campaign import campaign_jobs
from scripts.velaserve_suite.phase6_pool import try_lease


def interrupted_profiles(report):
    error = report.get("error") or {}
    if error.get("type") == "PhysicalGPUOccupied" or report.get("status") == "contaminated":
        return {None}
    failures = {p["frames"]: p for p in report.get("profile_failures", ())}
    interrupted = {
        frames for frames, profile in failures.items()
        if (profile.get("error") or {}).get("type") == "PhysicalGPUOccupied"
    }
    interrupted.update(p["frames"] for p in report.get("profiles", ()) if p.get("status") == "contaminated")
    # Another failure needs its own diagnosis before a profile can be reused.
    return interrupted if set(failures) == interrupted else set()


def requeue(root, stem):
    jobs, controls = root / "jobs", root / "controls"
    status, result = jobs / f"{stem}.json", controls / f"{stem}.json"
    with try_lease(jobs / f"{stem}.lock") as leased:
        if not leased or not status.is_file() or not result.is_file():
            return None
        if json.loads(status.read_text()).get("status") == "complete":
            return None
        occupancy = result.with_suffix(".occupancy.jsonl")
        interrupted = {None} if occupancy.is_file() else interrupted_profiles(json.loads(result.read_text()))
        if not interrupted:
            return None
        archive = root / "attempts" / "external-auto" / stem / str(time.time_ns())
        archive.mkdir(parents=True)
        for frame in sorted(interrupted, key=lambda key: key or 0):
            if frame is None:
                if occupancy.is_file():
                    occupancy.rename(archive / occupancy.name)
                for side_receipt in controls.glob(f"{stem}-stages-*.jsonl"):
                    side_receipt.rename(archive / side_receipt.name)
            else:
                directory = controls / ".profiles" / stem / str(frame)
                if directory.is_dir():
                    directory.rename(archive / f"profile-{frame}")
        result.rename(archive / result.name)
        log = jobs / f"{stem}.log"
        if log.is_file():
            log.rename(archive / "job.log")
        status.rename(archive / "job.json")
        return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    jobs = campaign_jobs(json.loads((root / "manifest.json").read_text()), "baseline")
    while True:
        for job in jobs:
            archived = requeue(root, job.stem)
            if archived is not None:
                print(json.dumps({"time_epoch_s": time.time(), "job": job.stem, "archive": str(archived)}), flush=True)
        if args.once or all((root / "jobs" / f"{job.stem}.json").exists() for job in jobs):
            return
        time.sleep(10)


if __name__ == "__main__":
    main()
