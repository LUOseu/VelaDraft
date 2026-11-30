"""Compare eager and native verifier graphs with live attention routing."""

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
    parser.add_argument("--mode", choices=("eager", "target", "dual"), required=True)
    args = parser.parse_args()
    args.arm = "borrowed"
    native_configuration = describe.bench.engine_configuration

    def configure(controls):
        controls.visual_route = "attention:32:33"
        controls.target_graph = args.mode != "eager"
        if args.mode == "dual":
            controls.proposal_graph_batches = (1, 2)
            controls.proposal_graph_text = 2048
            controls.proposal_graph_visual = 2048
        return native_configuration(controls)

    with patch.object(describe.bench, "engine_configuration", configure):
        describe.run(args)


if __name__ == "__main__":
    main()
