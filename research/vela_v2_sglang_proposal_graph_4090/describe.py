"""Replay the archived 32-token native video description with optional draft graphs."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.vela_v2_native_video_4090 import describe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "draft", "video", "engine-options", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    args.arm = "borrowed"
    native_configuration = describe.bench.engine_configuration

    def configure(controls):
        if args.graph:
            controls.proposal_graph_batches = (1, 2)
            controls.proposal_graph_text = 2048
            controls.proposal_graph_visual = 40960
        return native_configuration(controls)

    with patch.object(describe.bench, "engine_configuration", configure):
        describe.run(args)


if __name__ == "__main__":
    main()
