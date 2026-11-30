"""Run matched native video descriptions with selectable borrowed visual routes."""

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
    parser.add_argument("--route", choices=("full", "stride", "attention"), required=True)
    args = parser.parse_args()
    args.arm = "borrowed"
    native_configuration = describe.bench.engine_configuration

    def configure(controls):
        controls.visual_route = {"full": None, "stride": "stride:32", "attention": "attention:32:33"}[args.route]
        return native_configuration(controls)

    with patch.object(describe.bench, "engine_configuration", configure):
        describe.run(args)


if __name__ == "__main__":
    main()
