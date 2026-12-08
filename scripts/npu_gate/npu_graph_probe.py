#!/usr/bin/env python3
"""Sprint-3 B2 probe: can ``torch.npu.NPUGraph`` (ACLGraph) cut host dispatch?

Runs on one otherwise idle Ascend 910B3 and captures three fixed-shape regions:

1. an MLP block (the dispatch-tax ceiling for pure elementwise/matmul work),
2. the real 200K DSpark drafter forward (3 layers, hidden 4096, block 9),
3. a Qwen3-VL-8B decode step over a preallocated ``StaticCache``.

Every section records capture success/failure, the failing operator when
capture is refused, the eager and replay latency, and the bf16 parity between
the eager call and the first replay. Nothing here modifies the read-only
checkpoints; the report is a single JSON document on stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch_npu


def max_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    left = left.detach().float().cpu()
    right = right.detach().float().cpu()
    return float((left - right).abs().max()) if left.numel() else 0.0


def synchronize() -> None:
    torch.npu.synchronize()


def captured_call(function, *args, warmup: int = 3):
    """Warm up on a side stream, capture, and return ``(graph, first_output)``."""
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.inference_mode(), torch.npu.stream(stream):
        for _ in range(warmup):
            function(*args)
    torch.npu.current_stream().wait_stream(stream)
    synchronize()
    graph = torch.npu.NPUGraph()
    with torch.inference_mode(), torch.npu.graph(graph):
        output = function(*args)
    synchronize()
    return graph, output


def time_eager(function, *args, iters: int) -> float:
    with torch.inference_mode():
        for _ in range(3):
            function(*args)
    synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iters):
            function(*args)
    synchronize()
    return (time.perf_counter() - started) * 1000.0 / iters


def time_graph(graph, iters: int) -> float:
    for _ in range(3):
        graph.replay()
    synchronize()
    started = time.perf_counter()
    for _ in range(iters):
        graph.replay()
    synchronize()
    return (time.perf_counter() - started) * 1000.0 / iters


def record(section, function, iters):
    try:
        section.update(function(iters))
        section.setdefault("ok", True)
    except Exception as error:  # keep the remaining sections running
        section.update(
            ok=False,
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(limit=12),
        )
    return section


def graph_roundtrip(function, args, iters):
    """Shared capture/parity/timing body for one fixed-shape region."""
    with torch.inference_mode():
        eager_output = function(*args).detach().clone()
    graph, captured_output = captured_call(function, *args)
    capture_parity = max_abs(eager_output, captured_output)
    graph.replay()
    synchronize()
    # The captured output buffer is rewritten by replay; compare it again.
    replay_parity = max_abs(eager_output, captured_output)
    eager_ms = time_eager(function, *args, iters=iters)
    graph_ms = time_graph(graph, iters=iters)
    return {
        "captured": True,
        "capture_max_abs_vs_eager": capture_parity,
        "replay_max_abs_vs_eager": replay_parity,
        "eager_ms": eager_ms,
        "graph_ms": graph_ms,
        "speedup": (eager_ms / graph_ms) if graph_ms > 0 else None,
    }


def mlp_section(iters):
    torch.manual_seed(0)
    layer = torch.nn.Sequential(
        torch.nn.Linear(4096, 12288),
        torch.nn.SiLU(),
        torch.nn.Linear(12288, 4096),
    ).eval().to(device=DEVICE, dtype=torch.bfloat16)
    x = torch.randn(9, 4096, device=DEVICE, dtype=torch.bfloat16)

    def forward(tensor):
        return layer(tensor)

    return graph_roundtrip(forward, (x,), iters)


def drafter_section(iters, drafter_ckpt: str, ctx: int, block: int, target_hidden_size: int):
    from vlm_dflash.algorithms import get_algorithm

    algorithm = get_algorithm("dspark")
    draft, _ = algorithm.load_decoder(drafter_ckpt)
    config = draft.config
    if str(getattr(config, "_attn_implementation", "")) == "flex_attention":
        config._attn_implementation = "sdpa"
    draft.to(device=DEVICE, dtype=torch.bfloat16)
    draft.eval()

    # The loaded module already resolved target_layer_ids (config override or
    # build_target_layer_ids default); trust it so the synthetic target_hidden
    # matches the fc-in width the checkpoint was trained with.
    target_layer_ids = list(getattr(draft, "target_layer_ids", None) or [0])
    hidden = int(config.hidden_size)
    torch.manual_seed(1)
    position_ids = torch.arange(ctx + block, device=DEVICE).unsqueeze(0)
    noise = torch.randn(1, block, hidden, device=DEVICE, dtype=torch.bfloat16)
    target_hidden = torch.randn(
        1, ctx, len(target_layer_ids) * target_hidden_size, device=DEVICE, dtype=torch.bfloat16
    )
    spatial = bool(getattr(draft, "spatial_rope_enabled", False))
    multimodal = (
        torch.randint(0, ctx + block, (3, 1, ctx + block), device=DEVICE) if spatial else None
    )
    image_mask = torch.zeros(1, ctx, dtype=torch.bool, device=DEVICE)

    def forward(position_ids, noise, target_hidden, multimodal, image_mask):
        return draft(
            position_ids=position_ids,
            attention_mask=None,
            noise_embedding=noise,
            target_hidden=target_hidden,
            past_key_values=None,
            use_cache=False,
            image_mask=image_mask,
            multimodal_position_ids=multimodal,
        )

    result = graph_roundtrip(forward, (position_ids, noise, target_hidden, multimodal, image_mask), iters)
    result.update(
        layers=int(config.num_hidden_layers),
        hidden=hidden,
        block=block,
        ctx=ctx,
        spatial_rope=spatial,
        cache_mode="use_cache=False (fixed-shape compute only)",
    )
    return result


def target_section(iters, target_model: str, prompt: int, max_cache_len: int):
    import transformers

    model_class = getattr(transformers, "Qwen3VLForConditionalGeneration", None)
    if model_class is None:
        raise RuntimeError("transformers has no Qwen3VLForConditionalGeneration")
    model = model_class.from_pretrained(
        target_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    model.to(DEVICE).eval()
    config = model.config
    vocab = int(config.get_text_config(decoder=True).vocab_size)
    cache = transformers.StaticCache(config=config, max_cache_len=max_cache_len)

    torch.manual_seed(2)
    prompt_ids = torch.randint(0, vocab, (1, prompt), device=DEVICE)
    prompt_mask = torch.ones(1, prompt, dtype=torch.long, device=DEVICE)
    with torch.inference_mode():
        model(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.arange(prompt, device=DEVICE),
        )
    step_ids = torch.randint(0, vocab, (1, 1), device=DEVICE)
    step_mask = torch.ones(1, prompt + 1, dtype=torch.long, device=DEVICE)
    cache_position = torch.tensor([prompt], device=DEVICE)

    def forward(step_ids, step_mask, cache_position):
        return model(
            input_ids=step_ids,
            attention_mask=step_mask,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_position,
            logits_to_keep=1,
        ).logits

    result = graph_roundtrip(forward, (step_ids, step_mask, cache_position), iters)
    result.update(prompt_tokens=prompt, max_cache_len=max_cache_len, cache="StaticCache")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="npu:2")
    parser.add_argument("--iters", type=int, default=20)
    # Paths stay explicit so this repo carries no absolute shared-volume layout.
    parser.add_argument("--drafter-ckpt", default=None, help="200K DSpark drafter checkpoint (ckpt_final.pt)")
    parser.add_argument("--target-model", default=None, help="Qwen3-VL-8B-Instruct target directory")
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--block", type=int, default=9)
    parser.add_argument("--target-hidden-size", type=int, default=4096)
    parser.add_argument("--prompt", type=int, default=64)
    parser.add_argument("--max-cache-len", type=int, default=96)
    parser.add_argument("--skip-target", action="store_true")
    parser.add_argument("--out", default=None, help="write the JSON report here instead of stdout")
    args = parser.parse_args()

    if args.drafter_ckpt is None:
        parser.error("--drafter-ckpt is required (200K DSpark ckpt_final.pt)")
    if not args.skip_target and args.target_model is None:
        parser.error("--target-model is required unless --skip-target is set")

    global DEVICE
    DEVICE = torch.device(args.device)
    torch.npu.set_device(DEVICE)
    free, total = torch.npu.mem_get_info(DEVICE)
    report = {
        "torch": str(torch.__version__),
        "torch_npu": getattr(torch_npu, "__version__", None),
        "device": str(DEVICE),
        "device_name": torch.npu.get_device_name(DEVICE),
        "hbm_gib": round(total / 2 ** 30, 1),
        "sections": {},
    }
    report["sections"]["mlp"] = record({}, mlp_section, args.iters)
    report["sections"]["drafter"] = record(
        {},
        lambda iters: drafter_section(
            iters, args.drafter_ckpt, args.ctx, args.block, args.target_hidden_size
        ),
        args.iters,
    )
    if args.skip_target:
        report["sections"]["target_decode"] = {"skipped": True}
    else:
        report["sections"]["target_decode"] = record(
            {},
            lambda iters: target_section(iters, args.target_model, args.prompt, args.max_cache_len),
            args.iters,
        )
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
