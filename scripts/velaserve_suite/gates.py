"""Validate GPU prerequisite receipts independently of the parent shell exit."""

import argparse
import json
from pathlib import Path

if __package__:
    from .hotfix_checks import radix_dialogue, triton_video
else:
    from hotfix_checks import radix_dialogue, triton_video


ARMS = ("triton-ar", "flashinfer-ar", "triton-vela", "flashinfer-vela")
VISUAL = (16384, 32768)


def expected_cases(*, hotfix=False):
    return (
        "kernel-grid", "kernel-paired", "envelope", "cuda-kernel-tests",
        *(f"{arm}-{visual}" for arm in ARMS for visual in VISUAL),
        *(f"{arm}-radix-{visual}" for arm in ("triton-ar", "triton-vela")
          for visual in (VISUAL if hotfix else (32768,))),
    )


def _read(root, name, failures):
    try:
        return json.loads((root / f"{name}.json").read_text())
    except (OSError, ValueError) as error:
        failures[name] = str(error)
        return None


def _video_valid(data, visual, turns):
    if not isinstance(data, dict) or data.get("status") != "complete":
        return False
    cases = data.get("cases", [])
    if len(cases) != turns:
        return False
    for index, case in enumerate(cases):
        rows = case.get("requests", [])
        if (case.get("summary", {}).get("completed") != 1 or len(rows) != 1
                or rows[0].get("video_geometry_matches") is not True
                or rows[0].get("native_video", {}).get("video_tokens") != visual
                or (turns > 1 and index and not (rows[0].get("num_cached_tokens") or 0) > 0)):
            return False
    return True


def verify_gate(root, *, hotfix=False):
    absent, exits, failures = [], {}, {}
    for name in expected_cases(hotfix=hotfix):
        receipt = root / f"{name}.exit"
        if not receipt.is_file():
            absent.append(name)
            continue
        returncode = receipt.read_text().strip()
        if returncode != "0":
            exits[name] = returncode

    for name, minimum in (("kernel-grid", 55), ("kernel-paired", 9)):
        grid = _read(root, name, failures)
        if grid is not None:
            rows = grid.get("rows", []) if isinstance(grid, dict) else []
            if (len(rows) != minimum
                    or any(row.get("status") != "ok" or row.get("precision_pass") is not True for row in rows)):
                failures[name] = f"Expected {minimum} passing BF16 kernel cases."
    envelopes = _read(root, "envelope", failures)
    if envelopes is not None and (not isinstance(envelopes, list) or len(envelopes) != 16
                                  or any(row.get("max_abs_error") != 0 for row in envelopes)):
        failures["envelope"] = "Expected 16 exact resident-key envelope comparisons."
    details, ar_cases = {}, {}
    for arm in ARMS:
        for visual in VISUAL:
            name = f"{arm}-{visual}"
            data = _read(root, name, failures)
            if data is not None and not _video_valid(data, visual, 1):
                failures[name] = "Expected one completed request with exact visual-token geometry."
            elif hotfix and arm == "triton-ar" and data is not None:
                ar_cases[visual] = data["cases"][0]
            elif hotfix and arm == "triton-vela" and data is not None:
                details[name] = triton_video(data["cases"][0], visual=visual, ar_case=ar_cases.get(visual))
    for arm in ("triton-ar", "triton-vela"):
        for visual in (VISUAL if hotfix else (32768,)):
            name = f"{arm}-radix-{visual}"
            data = _read(root, name, failures)
            if data is not None and not _video_valid(data, visual, 4):
                failures[name] = "Expected four valid video turns and a reported cache hit on each warm turn."
            elif hotfix and data is not None:
                details[name] = radix_dialogue(data["cases"], borrowed=arm == "triton-vela")
    for name, detail in details.items():
        failed_checks = [key for key, passed in detail["checks"].items() if not passed]
        if failed_checks:
            failures[name] = ", ".join(failed_checks)

    report = _read(root, "video_gate", failures)
    return {
        "status": "failed" if absent or exits or failures else "complete",
        "missing_exit_files": absent, "exit_failures": exits, "receipt_errors": failures,
        "hotfix_results": details,
        "performance_targets": report.get("gates", []) if isinstance(report, dict) else [],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gate_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sprint5b", action="store_true")
    args = parser.parse_args()
    result = verify_gate(args.gate_root, hotfix=args.sprint5b)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if result["status"] != "complete":
        raise SystemExit(1)
