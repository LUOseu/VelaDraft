"""Record the sampled anchors alongside the Gloo gradient arrival trace."""

import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.vela_v2_mixed_video_4090 import trace_mesh
from scripts import train_visual_sharded


def main():
    work = []
    capture = train_visual_sharded._capture_record_shard

    def observe_capture(record, **kwargs):
        batch = capture(record, **kwargs)
        if batch is not None:
            work.append({
                "sample_id": record["sample_id"],
                "sequence_tokens": batch.input_ids.numel(),
                "visual_rows": batch.visual_positions.numel(),
                "seed": kwargs["seed"],
                "anchors": batch.anchors.tolist(),
            })
        return batch

    with patch.object(train_visual_sharded, "_capture_record_shard", observe_capture):
        trace_mesh.main()
    print("SCHEDULE_TRACE " + json.dumps({"rank": int(os.environ["RANK"]), "work": work}), flush=True)


if __name__ == "__main__":
    main()
