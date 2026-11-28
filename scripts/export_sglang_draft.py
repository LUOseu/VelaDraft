#!/usr/bin/env python
"""Convert a local VelaDraft DFlash export into an SGLang VelaServe draft."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_dflash.export.sglang_bridge import export_sglang_draft
from vlm_dflash.serving.sglang_worker import _layer_mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", required=True, help="local VelaDraft export directory"
    )
    parser.add_argument("--out", required=True, help="new SGLang draft model directory")
    parser.add_argument(
        "--target", help="local Qwen3-VL directory (defaults to the recorded path)"
    )
    parser.add_argument(
        "--visual-layer-ids",
        required=True,
        type=_layer_mapping,
        help="comma-separated target attention layer IDs in draft layer order",
    )
    args = parser.parse_args()
    summary = export_sglang_draft(
        args.export,
        args.out,
        target_path=args.target,
        visual_layer_ids=args.visual_layer_ids,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
