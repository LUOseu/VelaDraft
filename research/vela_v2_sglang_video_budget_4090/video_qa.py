"""Run native Video-MME questions with an answer-first explanation prompt."""

import json
import os
import re
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import benchmark_native_visual_sglang as bench
from vlm_dflash.eval import native_video

if os.environ.get("VELA_VIDEO_RUN_CALIBRATION") == "1":
    # SGLang spawns the scheduler. Import the collector in that process as
    # well, without relying on the frontend's entry point.
    from research.vela_v2_sglang_calibrated_budget_4090 import calibrate  # noqa: F401


PROTOCOL = "video-mme-option-first-short-explanation-v1"


def render_question(session):
    return "\n".join((
        session["question"], *session["options"],
        "Begin with the correct option letter (A, B, C or D), followed by a period. "
        "Then briefly explain the visible evidence in the video.",
    ))


def extract_leading_choice(text):
    answer = re.match(r"\s*(?:Answer\s*:\s*)?\**(?:\(([A-D])\)|([A-D])(?=\s*(?:[.)*,:]|$)))", text)
    return (answer.group(1) or answer.group(2)) if answer else ""


def main():
    sweep = bench.run_sweep

    def run_sweep(args, report, sessions):
        if args.video_mme is None:
            raise ValueError("Answer-first evaluation requires native Video-MME inputs.")
        if args.verify_calibrated_policy is not None:
            policy = json.loads(args.verify_calibrated_policy.read_text())
            heldout = {session["video_sha256"] for session in sessions}
            if heldout.intersection(policy["calibration_videos_sha256"].values()):
                raise ValueError("Held-out video evaluation contains a calibration clip.")
        report["prompt_protocol"] = PROTOCOL
        return sweep(args, report, sessions)

    with patch.object(native_video, "render_question", render_question), \
            patch.object(native_video, "extract_choice", extract_leading_choice), \
            patch.object(bench, "run_sweep", run_sweep):
        bench.main()


if __name__ == "__main__":
    main()
