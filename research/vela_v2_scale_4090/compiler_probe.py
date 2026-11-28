"""Run the fixed-weight training benchmark with per-layer Dynamo compilation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from torch._dynamo.utils import counters

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts import benchmark_v2_training as benchmark
from vlm_dflash.dflash.chunked_attention import AttentionRuntimeStats


def main():
    mode, *arguments = sys.argv[1:]
    if mode not in {"eager", "compile", "compile_stats_eager"}:
        raise ValueError("Mode must be eager, compile, or compile_stats_eager.")
    compiled = mode != "eager"
    stats_eager = mode == "compile_stats_eager"
    if stats_eager:
        AttentionRuntimeStats.record = torch.compiler.disable(AttentionRuntimeStats.record)
    if compiled:
        run_training_loop = benchmark.train.run_training_loop

        def compile_draft_layers(module, *args, **kwargs):
            for layer in module.draft_model.layers:
                layer.compile(dynamic=True)
            return run_training_loop(module, *args, **kwargs)

        benchmark.train.run_training_loop = compile_draft_layers

    started = time.perf_counter()
    benchmark.main(arguments)
    elapsed = time.perf_counter() - started
    path = Path(arguments[arguments.index("--out") + 1]) / "result.json"
    result = json.loads(path.read_text())
    result["draft_layer_compile"] = {
        "enabled": compiled, "dynamic": True if compiled else None, "stats_eager": stats_eager,
        "benchmark_wall_seconds": elapsed, "counters": {key: dict(value) for key, value in counters.items()},
    }
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
