#!/usr/bin/env python3
"""Run one vLLM V1 arm with exact prompt provenance and native cache telemetry."""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from math import isfinite
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash.eval.native import digest, load_sessions, target_stop_token_ids
from vlm_dflash.eval.native_runtime import (
    configure_visual_vllm, metric_delta, metrics, prepare_visual_requests, visual_vllm_options,
)


def _logprob_trace(output):
    completion, = output.outputs
    tokens = list(completion.token_ids)
    if completion.logprobs is None or len(completion.logprobs) != len(tokens):
        raise RuntimeError("The native engine did not return one logprob row per generated token.")
    rows = []
    for token, alternatives in zip(tokens, completion.logprobs, strict=True):
        if token not in alternatives:
            raise RuntimeError("The native logprob row omitted the generated token.")
        ranked = sorted(alternatives.items(), key=lambda item: (-item[1].logprob, item[0]))
        rows.append([
            {"token_id": int(candidate), "rank": int(value.rank) if value.rank is not None else None,
             "logprob": float(value.logprob) if isfinite(value.logprob) else None}
            for candidate, value in ranked
        ])
    return {
        "prompt_token_ids": list(output.prompt_token_ids), "tokens": tokens,
        "finish_reason": completion.finish_reason, "logprobs": rows,
    }


def run(args):
    from vllm import LLM, SamplingParams
    import vllm
    import torch

    if vllm.__version__ != "0.22.1":
        raise ValueError("This native benchmark pins vLLM 0.22.1.")
    if args.output.exists():
        raise FileExistsError(args.output)
    sessions = load_sessions(args.source, args.images_dir, args.limit)

    options = visual_vllm_options(args, args.batch)
    # The engine inserts resolved ModelConfig objects into nested options.
    engine = LLM(**deepcopy(options))
    stop_ids = target_stop_token_ids(args.target)
    sampling = dict(temperature=0.0, max_tokens=args.new_tokens, stop_token_ids=stop_ids)
    params = SamplingParams(**sampling)
    inputs = prepare_visual_requests(args.target, sessions)

    if args.warmup:
        for _ in range(args.warmup):
            engine.generate(inputs[:args.batch], params, use_tqdm=False)
    measured = []
    for _ in range(args.repeats):
        first = metrics(engine)
        started = time.perf_counter()
        outputs = engine.generate(inputs, params, use_tqdm=False)
        elapsed = time.perf_counter() - started
        last = metrics(engine)
        measured.append({
            "seconds": elapsed,
            "tokens": {session["id"]: list(output.outputs[0].token_ids)
                       for session, output in zip(sessions, outputs, strict=True)},
            "speculative": metric_delta(first, last),
        })
    telemetry = engine.collective_rpc("vela_visual_stats", timeout=60)
    if args.draft is not None and not all(worker["active"] for worker in telemetry):
        raise RuntimeError("vLLM did not install the requested native visual worker.")
    representation = telemetry[0]["draft"]["representation"] if args.draft is not None else None
    result = {
        "arm": f"vela_native_{representation}" if representation is not None else "native_ar",
        "vllm": vllm.__version__, "torch": torch.__version__, "device": torch.cuda.get_device_name(),
        "configuration": options, "requests": len(sessions),
        "source_sha256": digest(args.source),
        "target_config_sha256": digest(args.target / "config.json"),
        "draft_config_sha256": digest(args.draft / "config.json") if args.draft is not None else None,
        "session_images": {session["id"]: session["image_sha256"] for session in sessions},
        "measurements": measured, "worker": telemetry,
    }
    if (width := getattr(args, "trace_logprobs", None)) is not None:
        trace_params = SamplingParams(**sampling, logprobs=width)
        replay = engine.generate(inputs, trace_params, use_tqdm=False)
        result["logprob_replay"] = {
            "requested_top_k": width,
            "batched": {session["id"]: _logprob_trace(output)
                        for session, output in zip(sessions, replay, strict=True)},
            "single_request": {session["id"]: _logprob_trace(engine.generate([prompt], trace_params, use_tqdm=False)[0])
                               for session, prompt in zip(sessions, inputs, strict=True)},
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("target", "source", "images-dir", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--draft", type=Path, help="dispatch directory produced by vllm_visual_worker")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--speculative-tokens", type=int, default=7)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--min-pixels", type=int, default=3136)
    parser.add_argument("--max-pixels", type=int, default=501760)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--trace-logprobs", type=int,
                        help="Trace top token logprobs in batched and single-request replays after timing.")
    parser.add_argument("--target-graph", action="store_true")
    args = parser.parse_args()
    if min(args.limit, args.batch, args.repeats, args.new_tokens) < 1 or args.warmup < 0:
        parser.error("request, batch, continuation and repeat sizes must be positive")
    if args.trace_logprobs is not None and args.trace_logprobs < 2:
        parser.error("--trace-logprobs must be at least two")
    configure_visual_vllm(args.draft)
    run(args)


if __name__ == "__main__":
    main()
