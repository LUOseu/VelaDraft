"""Audit compact target graphs with the answer-first Video-MME prompts."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_sglang_compact_graph_4090 import audit  # noqa: F401
from research.vela_v2_sglang_video_budget_4090 import video_qa


if __name__ == "__main__":
    video_qa.main()
