"""One matched native SGLang video-description window with multi-round decode."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import benchmark_native_visual_sglang as bench
from vlm_dflash.eval.native import digest, save, target_stop_token_ids
from vlm_dflash.eval.native_video import audit_video_tokenization, expected_video_geometry


def run(args):
    import sglang
    import torch
    from transformers import AutoProcessor

    from vlm_dflash.target.prompts import render_conversation

    if args.output.exists():
        raise FileExistsError(args.output)
    if sglang.__version__.split("+", 1)[0] != bench.SGLANG_VERSION:
        raise ValueError(f"Use pinned SGLang {bench.SGLANG_VERSION}.")
    controls = SimpleNamespace(
        target=args.target, draft=args.draft, arm=args.arm, engine_options=args.engine_options,
        max_model_len=40960, max_num_seqs=2, gpu_memory_utilization=0.65, seed=42, target_graph=False,
        min_pixels=3136, max_pixels=501760, video_mme=args.video, video_frames=256,
        video_height=448, video_width=672, video_decoder="decord", visual_target_layers=None,
        speculative_tokens=None,
    )
    config, environment = bench.engine_configuration(controls)
    processor = AutoProcessor.from_pretrained(args.target, local_files_only=True)
    prompt = render_conversation(processor, [{
        "role": "user",
        "content": [{"type": "video"}, {
            "type": "text", "text": "Describe the events shown in this video in a detailed paragraph. "
                                    "Start directly with the description.",
        }],
    }], add_generation_prompt=True)
    media = {"prompt": prompt, "multi_modal_data": {"video": str(args.video.resolve())}}
    sampling = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "max_new_tokens": 32,
                "stop_token_ids": target_stop_token_ids(args.target), "ignore_eos": False, "sampling_seed": 42}
    geometry = expected_video_geometry(args.target, 256, 448, 672)
    report = {
        "format": "veladraft-native-video-description-v1", "arm": bench.ARM_NAMES[args.arm],
        "target_config_sha256": digest(args.target / "config.json"),
        "draft_checkpoint_sha256": digest(args.draft / "model.safetensors") if args.draft else None,
        "video_sha256": digest(args.video), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "configuration": config, "environment": environment, "sampling": sampling,
        "expected_native_video": geometry, "status": "running", "torch": torch.__version__,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {key: value for key, value in environment.items() if value is not None}))
            for key, value in environment.items():
                if value is None:
                    os.environ.pop(key, None)
            stack.enter_context(bench.video_decoder_context(controls, report))
            engine = sglang.Engine(**deepcopy(config))
            stack.callback(engine.shutdown)
            observed = stack.enter_context(audit_video_tokenization(engine.tokenizer_manager))
            report["server_info_before"], _ = bench.server_snapshot(engine)
            case = engine.loop.run_until_complete(bench.measure_case(
                engine, sampling, [("625-description", media)] * 2, "concurrency-2", 240.0, concurrency=2,
            ))
            for row in case["requests"]:
                native = observed.pop(row["id"], None)
                row["native_video"] = native
                row["video_geometry_matches"] = bool(native) and all(native.get(k) == v for k, v in geometry.items()) \
                    and row["native_meta"].get("video_tokens") == geometry["video_tokens"]
                row["visible_text"] = "".join(row.pop("native_text_parts", []))
            report["case"] = case
            report["server_info_after"], _ = bench.server_snapshot(engine)
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error=bench.common.describe_error(error))
        save(args.output, report)
        raise
    report["status"] = "complete"
    save(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "video", "output", "engine-options"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=tuple(bench.ARM_NAMES), required=True)
    parser.add_argument("--draft", type=Path)
    args = parser.parse_args()
    if (args.arm == "ar") != (args.draft is None):
        parser.error("AR uses no draft, and both speculative arms require --draft.")
    run(args)


if __name__ == "__main__":
    main()
