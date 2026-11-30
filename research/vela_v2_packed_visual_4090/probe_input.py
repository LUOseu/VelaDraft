"""Measure the allocator high water during the offline materialization phase."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import train_visual_sharded


def main():
    materialize = train_visual_sharded._capture_record_shard
    ordinal = 0

    def measured(record, **kwargs):
        nonlocal ordinal
        device = kwargs["device"]
        live = torch.cuda.memory_allocated(device)
        batch = materialize(record, **kwargs)
        if batch is not None:
            ordinal += 1
            print("INPUT_BUFFER " + json.dumps({
                "step": ordinal, "sample_id": record["sample_id"], "entry_allocated_bytes": live,
                "materialization_peak_bytes": torch.cuda.max_memory_allocated(device),
                "before_return_allocated_bytes": torch.cuda.memory_allocated(device),
            }), flush=True)
        return batch

    with patch.object(train_visual_sharded, "_capture_record_shard", measured):
        train_visual_sharded.main()


if __name__ == "__main__":
    main()
