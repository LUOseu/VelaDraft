"""Replay the learned policy with its invariant-width shortcut disabled."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_video_budget_4090 import video_qa
from vlm_dflash.serving._sglang_verify_budget import NativeCalibratedWidths


def keep_live_features(self, profile):
    return None


NativeCalibratedWidths.feature_invariant_widths = keep_live_features


if __name__ == "__main__":
    video_qa.main()
