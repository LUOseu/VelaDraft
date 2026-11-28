"""Observe offline input access and gradient-collective arrival on Linux Gloo."""

import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import train_visual_sharded
from vlm_dflash.dflash import visual_sharded_training as training
from vlm_dflash.dflash.features import FeatureStore


def main():
    trace = {"rank": int(os.environ["RANK"]), "records": [], "shards_loaded": [],
             "gradient_sync": []}
    get = FeatureStore.get
    load = FeatureStore._load_shard
    reduce = training._sum_replicated_gradients

    def observe_record(store, index):
        trace["records"].append(index)
        return get(store, index)

    def observe_shard(store, name):
        if name != store._shard_name:
            trace["shards_loaded"].append(name)
        return load(store, name)

    def observe_reduction(*args, **kwargs):
        start = time.monotonic_ns()
        result = reduce(*args, **kwargs)
        trace["gradient_sync"].append({"arrival_ns": start, "finish_ns": time.monotonic_ns(),
                                        "calls": result.calls, "input_bytes": result.input_bytes})
        return result

    with (
        patch.object(FeatureStore, "get", observe_record),
        patch.object(FeatureStore, "_load_shard", observe_shard),
        patch.object(training, "_sum_replicated_gradients", observe_reduction),
    ):
        train_visual_sharded.main()
    print("TRACE_MESH " + json.dumps(trace), flush=True)


if __name__ == "__main__":
    main()
