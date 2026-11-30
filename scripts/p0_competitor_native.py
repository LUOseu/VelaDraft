#!/usr/bin/env python3
"""Matched, single-request greedy evaluation through a stock serving engine."""

import argparse
from importlib.metadata import version
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlm_dflash.utils import read_json, sha256_file, sha256_json, write_json


def matched_sample(sample_id, images, expected_prompt, ar, sd, *, require_token_exact=False):
    if ar["prompt_ids"] != expected_prompt or sd["prompt_ids"] != expected_prompt:
        raise ValueError(f"Native prompt token IDs differ for {sample_id!r}.")
    if not ar["tokens"] or not sd["tokens"]:
        raise ValueError(f"Empty native output tokens for {sample_id!r}.")
    exact_match = ar["tokens"] == sd["tokens"]
    first_diff = None if exact_match else next(
        (i for i, (left, right) in enumerate(zip(ar["tokens"], sd["tokens"])) if left != right),
        min(len(ar["tokens"]), len(sd["tokens"])),
    )
    if require_token_exact and not exact_match:
        raise ValueError(f"Native greedy token IDs differ for {sample_id!r} at output offset {first_diff}.")
    rounds = sd["rounds"]
    if type(rounds) is not int or not 1 <= rounds <= len(sd["tokens"]):
        raise ValueError(f"Missing or invalid native verification rounds for {sample_id!r}.")
    result = {
        "id": sample_id, "images": images, "prompt_tokens": len(expected_prompt),
        "prompt_token_ids_sha256": sha256_json(expected_prompt), "target_tokens": ar["tokens"],
        "output_tokens": sd["tokens"], "verify_steps": rounds, "token_exact": exact_match,
    }
    if first_diff is not None:
        result["first_diff_offset"] = first_diff
    if "seconds" in ar and "seconds" in sd:
        result.update(target_wall_seconds=ar["seconds"], speculative_wall_seconds=sd["seconds"])
    return result


def audit_native_outputs(items, ar_rows, sd_rows, *, require_token_exact=False):
    samples, failures, token_mismatches = [], [], []
    prompt_exact_count = 0
    token_exact_count = 0
    for item, ar, sd in zip(items, ar_rows, sd_rows, strict=True):
        prompt_ok = ar["prompt_ids"] == sd["prompt_ids"] == item["expected_prompt_ids"]
        output_ok = bool(ar["tokens"]) and ar["tokens"] == sd["tokens"]
        prompt_exact_count += int(prompt_ok)
        token_exact_count += int(output_ok)
        if not output_ok:
            offset = next((i for i, (left, right) in enumerate(zip(ar["tokens"], sd["tokens"])) if left != right),
                          min(len(ar["tokens"]), len(sd["tokens"])))
            token_mismatches.append({"id": item["id"], "first_token_index": offset})
        try:
            samples.append(matched_sample(item["id"], item["reported_images"], item["expected_prompt_ids"],
                                          ar, sd, require_token_exact=require_token_exact))
        except ValueError as error:
            failures.append({"id": item["id"], "prompt_exact": prompt_ok,
                             "output_exact": output_ok, "reason": str(error)})
    return samples, {
        "measured": len(items), "passed": len(samples), "failed": len(failures),
        "require_token_exact": require_token_exact,
        "prompt_exact_count": prompt_exact_count, "token_exact_count": token_exact_count,
        "token_mismatches": token_mismatches, "failures": failures,
    }


def sanitize_vllm_draft_config(config):
    """Strip unused 3D M-RoPE keys left by 1D Qwen3 DFlash trainers (e.g. Speculators).

    Upstream Speculators instantiates 1D ``Qwen3RotaryEmbedding`` for DFlash but
    inherits ``mrope_section`` from the multimodal verifier config. vLLM 0.22.1
    raises ``NotImplementedError`` in ``_raise_if_mrope`` whenever that dead key
    remains in ``transformer_layer_config``.
    """
    if config.get("speculators_model_type") != "dflash":
        return config, False
    layer_cfg = config.get("transformer_layer_config")
    if not isinstance(layer_cfg, dict) or layer_cfg.get("model_type") != "qwen3":
        return config, False
    cleaned_layer = dict(layer_cfg)
    changed = False
    for section in ("rope_parameters", "rope_scaling"):
        raw = cleaned_layer.get(section)
        if not isinstance(raw, dict):
            continue
        updated = dict(raw)
        removed_mrope = False
        for key in ("mrope_section", "mrope_interleaved"):
            if key in updated:
                updated.pop(key)
                removed_mrope = True
                changed = True
        if removed_mrope and "partial_rotary_factor" in updated:
            updated.pop("partial_rotary_factor")
        cleaned_layer[section] = updated
    if not changed:
        return config, False
    return {**config, "transformer_layer_config": cleaned_layer}, True



def engine_draft_config(config, source, destination, *, target, block):
    """Translate indexing and metadata for stock fixed-anchor DFlash loaders."""
    if source == "vllm":
        config, _ = sanitize_vllm_draft_config(config)
        if (config["speculators_model_type"] != "dflash" or config.get("sample_from_anchor")
                or config.get("block_size", block) != block
                or config["speculators_config"]["proposal_methods"][0]["speculative_tokens"] != block - 1):
            raise ValueError("The native bridge requires a fixed-anchor DFlash checkpoint at the planned width.")
        geometry = config["transformer_layer_config"]
        if config["draft_vocab_size"] != geometry["vocab_size"]:
            raise ValueError("Stock SGLang DFlash shares the target's full-vocabulary output head.")
        layer_ids = [layer - 1 for layer in config["aux_hidden_state_layer_ids"]]
        mask = config["mask_token_id"]
    else:
        geometry = config
        dflash = config["dflash_config"]
        if config.get("block_size") != block or dflash.get("sample_from_anchor"):
            raise ValueError("The native bridge requires a fixed-anchor DFlash checkpoint at the planned width.")
        layer_ids, mask = dflash["target_layer_ids"], dflash["mask_token_id"]
    if destination == "sglang":
        return {
            **geometry, "model_type": "qwen3", "architectures": ["DFlashDraftModel"], "block_size": block,
            "dflash_config": {"mask_token_id": mask, "target_layer_ids": layer_ids},
        }

    from vlm_dflash.export.vllm_bridge import build_speculators_config

    return build_speculators_config({
        "format": "vlm-dflash-export-v1", "method": "dflash", "drafter": {
            "draft_config": geometry, "block_size": block, "target_layer_ids": layer_ids, "mask_token_id": mask,
        },
    }, target_path=target)

def image_inputs(item):
    from PIL import Image

    images = []
    for image in item["images"]:
        if sha256_file(image["path"]) != image["sha256"]:
            raise ValueError(f"Panel image changed: {image['path']}")
        with Image.open(image["path"]) as original:
            images.append(original.convert("RGB"))
    return images


def vllm_run(value, draft):
    from vllm import LLM, SamplingParams
    from vlm_dflash.eval.native_runtime import metric_delta, metrics

    data_limits = {"image": value["max_images"], "video": 0}
    common = dict(
        model=value["target"], dtype=value["dtype"], tensor_parallel_size=1,
        max_model_len=value["max_model_len"], max_num_seqs=1, enforce_eager=True,
        enable_prefix_caching=False, generation_config="vllm", disable_log_stats=False,
        gpu_memory_utilization=value["gpu_memory_utilization"],
        limit_mm_per_prompt=data_limits, mm_processor_cache_gb=0,
        mm_processor_kwargs=value["pixels"], async_scheduling=False,
        attention_config={"backend": "FLASH_ATTN"}, block_size=16,
    )
    if draft is not None:
        common["speculative_config"] = dict(
            model=draft, method="dflash", num_speculative_tokens=value["block_size"] - 1,
            draft_tensor_parallel_size=1, attention_backend="FLASH_ATTN",
        )
    engine = LLM(**common)
    params = SamplingParams(temperature=0, max_tokens=value["max_new_tokens"],
                            stop_token_ids=value["stop_token_ids"], detokenize=False)
    rows = []
    for item in value["items"]:
        prompt = {"prompt": item["prompt"], "multi_modal_data": {"image": image_inputs(item)}}
        before = metrics(engine) if draft is not None else None
        started = time.perf_counter()
        (output,) = engine.generate([prompt], params, use_tqdm=False)
        seconds = time.perf_counter() - started
        native = metric_delta(before, metrics(engine)) if draft is not None else {}
        rows.append({
            "prompt_ids": list(output.prompt_token_ids), "tokens": list(output.outputs[0].token_ids),
            "rounds": int(native["rounds"]) if native.get("status") == "complete" else None,
            "seconds": seconds, "native_metrics": native,
        })
    return rows


def sglang_run(value, draft):
    import sglang
    from sglang.srt.managers.io_struct import GenerateReqInput

    common = dict(
        model_path=value["target"], dtype=value["dtype"], tp_size=1,
        context_length=value["max_model_len"], max_running_requests=1,
        mem_fraction_static=value["gpu_memory_utilization"], disable_radix_cache=True,
        disable_overlap_schedule=True, disable_decode_cuda_graph=True, disable_prefill_cuda_graph=True,
        sampling_defaults="openai", allow_auto_truncate=False, mm_preprocess_cache_size_mb=0,
        limit_mm_data_per_request={"image": value["max_images"], "video": 0},
        mm_process_config={"image": value["pixels"]},
    )
    if draft is not None:
        common.update(speculative_algorithm="DFLASH", speculative_draft_model_path=draft,
                      speculative_dflash_block_size=value["block_size"])
    engine = sglang.Engine(**common)
    params = dict(temperature=0, max_new_tokens=value["max_new_tokens"],
                  stop_token_ids=value["stop_token_ids"], no_stop_trim=True, skip_special_tokens=False)
    async def generate(item, images):
        # The tokenizer's request type exposes the expanded vocabulary IDs
        # before the scheduler replaces visual placeholders with cache hashes.
        request = GenerateReqInput(text=item["prompt"], image_data=images[0] if len(images) == 1 else images,
                                   sampling_params=params, return_prompt_token_ids=True)
        output = engine.tokenizer_manager.generate_request(request, None)
        try:
            return await anext(output)
        finally:
            await output.aclose()

    rows = []
    try:
        for item in value["items"]:
            images = image_inputs(item)
            started = time.perf_counter()
            output = engine.loop.run_until_complete(generate(item, images))
            seconds = time.perf_counter() - started
            meta = output["meta_info"]
            ids = output["prompt_token_ids"]
            if len(ids) != meta["prompt_tokens"]:
                raise ValueError("SGLang did not return every expanded prompt ID.")
            rows.append({
                "prompt_ids": ids, "tokens": output["output_ids"], "rounds": meta.get("spec_verify_ct"),
                "seconds": seconds, "native_metrics": {key: meta[key] for key in
                    ("spec_verify_ct", "spec_num_proposed_drafts", "spec_num_correct_drafts") if key in meta},
            })
    finally:
        engine.shutdown()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("vllm", "sglang"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speculative", action="store_true")
    args = parser.parse_args()
    value = read_json(args.input)
    draft = value["draft"] if args.speculative else None
    if args.engine == "vllm":
        os.environ["VLLM_PLUGINS"] = ""
        os.environ["VELADRAFT_VLLM_VISUAL"] = "0"
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        # Greedy parity uses the stock PyTorch sampler on both lanes. This
        # avoids a first-use FlashInfer sampling JIT during engine warmup.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        rows = vllm_run(value, draft)
    else:
        os.environ["SGLANG_PLUGINS"] = ""
        os.environ["SGLANG_SIMULATE_ACC_LEN"] = "-1"
        rows = sglang_run(value, draft)
    write_json(args.output, {"engine": args.engine, "engine_version": version(args.engine), "samples": rows})


if __name__ == "__main__":
    main()
