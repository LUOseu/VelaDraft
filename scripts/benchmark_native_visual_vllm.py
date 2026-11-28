#!/usr/bin/env python3
"""Run one vLLM V1 arm with exact prompt provenance and native cache telemetry."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash.eval.native import digest, load_sessions, target_stop_token_ids
from vlm_dflash.eval.native_runtime import messages_for, metric_delta, metrics


def run(args):
    from vllm import LLM, SamplingParams
    import vllm
    import torch

    if vllm.__version__ != "0.22.1":
        raise ValueError("This native benchmark pins vLLM 0.22.1.")
    if args.output.exists():
        raise FileExistsError(args.output)
    sessions = load_sessions(args.source, args.images_dir, args.limit)

    options = dict(
        model=str(args.target.resolve()), dtype="bfloat16", tensor_parallel_size=1,
        max_num_seqs=args.batch, max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=False, enforce_eager=not args.target_graph,
        async_scheduling=False,
        attention_config={"backend": "FLASH_ATTN"}, block_size=16,
        limit_mm_per_prompt={"image": 1, "video": 0}, mm_processor_cache_gb=0,
        mm_processor_kwargs={"min_pixels": args.min_pixels, "max_pixels": args.max_pixels},
        generation_config="vllm", disable_log_stats=False,
        worker_extension_cls="vlm_dflash.serving.vllm_visual_worker.NativeVisualWorkerStats",
    )
    if args.draft is not None:
        options["speculative_config"] = dict(
            method="dflash", model=str(args.draft.resolve()),
            num_speculative_tokens=args.speculative_tokens, draft_tensor_parallel_size=1,
            attention_backend="FLASH_ATTN",
        )
    engine = LLM(**options)
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.target)
    stop_ids = target_stop_token_ids(args.target)
    params = SamplingParams(temperature=0.0, max_tokens=args.new_tokens, stop_token_ids=stop_ids)
    inputs = []
    for session in sessions:
        contents = Path(session["image"]).read_bytes()
        with Image.open(BytesIO(contents)) as image:
            image_input = image.convert("RGB")
        prompt = processor.apply_chat_template(messages_for(session, 0, {}), tokenize=False, add_generation_prompt=True)
        inputs.append({"prompt": prompt, "multi_modal_data": {"image": image_input}})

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
    parser.add_argument("--target-graph", action="store_true")
    args = parser.parse_args()
    if min(args.limit, args.batch, args.repeats, args.new_tokens) < 1 or args.warmup < 0:
        parser.error("request, batch, continuation and repeat sizes must be positive")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ["VELADRAFT_VLLM_VISUAL"] = "1" if args.draft is not None else "0"
    os.environ["VLLM_PLUGINS"] = "vela_visual_kv" if args.draft is not None else ""
    run(args)


if __name__ == "__main__":
    main()
