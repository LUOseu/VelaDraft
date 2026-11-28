"""Run one native SGLang image-generation probe and retain real output."""

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

from vlm_dflash.eval.native import load_sessions, target_stop_token_ids
from vlm_dflash.eval.native_runtime import prepare_visual_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--new-tokens", type=int, default=24)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()

    import torch
    import sglang

    config = dict(
        model_path=str(args.target), dtype="bfloat16", context_length=2048,
        mem_fraction_static=0.65, max_running_requests=8, page_size=16,
        disable_radix_cache=True, disable_overlap_schedule=True,
        disable_cuda_graph=not args.graph, attention_backend="triton",
        sampling_backend="pytorch", sampling_defaults="openai", random_seed=42, log_level="info",
    )
    if args.draft:
        config.update(speculative_algorithm="DFLASH", speculative_draft_model_path=str(args.draft),
                      speculative_num_draft_tokens=8)
    params = dict(temperature=0.0, top_k=1, top_p=1.0, min_p=0.0, max_new_tokens=args.new_tokens,
                  stop_token_ids=target_stop_token_ids(args.target))
    basis = {
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "engine": version("sglang"),
        "device": torch.cuda.get_device_name(0), "configuration": config, "sampling": params,
    }
    print(json.dumps(basis), flush=True)
    sessions = load_sessions(args.source, args.images, args.limit)
    prepared = prepare_visual_requests(args.target, sessions)
    prompts = [entry["prompt"] for entry in prepared]
    images = [[entry["multi_modal_data"]["image"]] for entry in prepared]
    engine = sglang.Engine(**config)
    try:
        info = engine.get_server_info()
        started = time.perf_counter()
        values = engine.generate(prompt=prompts, image_data=images, sampling_params=params)
        elapsed = time.perf_counter() - started
        print("native engine returned", len(values), "outputs", flush=True)
        after = engine.get_server_info()
        rows = []
        for session, value in zip(sessions, values, strict=True):
            rows.append({
                "id": session["id"], "image_sha256": session["image_sha256"],
                "tokens": value["output_ids"], "meta_info": value["meta_info"],
                **({"prompt_token_ids": value["prompt_token_ids"]} if "prompt_token_ids" in value else {}),
            })
        args.output.write_text(json.dumps({
            **basis, "rows": rows, "wall_seconds": elapsed,
            "native_before": info, "native_after": after,
        }, indent=2) + "\n")
    finally:
        engine.shutdown()
        for group in images:
            for image in group:
                image.close()


if __name__ == "__main__":
    main()
