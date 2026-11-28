#!/usr/bin/env python3
"""Measure single-pass probe overhead and correlation with a paired no-image teacher.

Input JSONL rows contain image (or image_path), question, and answer_ids (or
answer text). Staged single-turn ShareGPT rows with images, conversations and
regen.answer_ids are also supported. Relative image paths resolve under
--media-dir, which defaults to the input file's directory. stratum or dataset
labels are optional. All forwards use the supplied local Qwen3-VL checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections import Counter
from dataclasses import replace
from itertools import islice, permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from vlm_dflash import runtime
from vlm_dflash.config import load_config
from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
from vlm_dflash.eval.visual_probe_audit import spearman, split_probe_images, summarize_head_audit
from vlm_dflash.target.load import load_target
from vlm_dflash.target.prompts import encode_prompt, render_conversation, strip_image_placeholder
from vlm_dflash.target.sample_capture import extend_mm_token_type_ids
from vlm_dflash.target.visual_probe import SinglePassVisualProbe, visual_probe_from_config
from vlm_dflash.utils import sha256_file, sha256_json, write_json


def _teacher_inputs(prompt, answer, device):
    """Append the identical answer IDs; query at prompt_length+j-1 predicts answer[j]."""
    prompt_ids = prompt["input_ids"]
    if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1 or not prompt_ids.shape[1]:
        raise ValueError("The paired benchmark requires one nonempty prompt per row.")
    ids = torch.cat((prompt_ids, answer[None].to(prompt_ids)), dim=1)
    kwargs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    for key in ("pixel_values", "image_grid_thw"):
        if prompt.get(key) is not None:
            kwargs[key] = prompt[key]
    if prompt.get("mm_token_type_ids") is not None:
        kwargs["mm_token_type_ids"] = extend_mm_token_type_ids(prompt["mm_token_type_ids"], ids.shape[1])
    args = {key: value.to(device) for key, value in kwargs.items()}
    args.update(use_cache=False, output_hidden_states=True, logits_to_keep=1)
    return args, torch.arange(len(answer)) + prompt_ids.shape[1] - 1


def _answer_ids(row, processor):
    regen = row.get("regen") or {}
    if row.get("answer_ids") is not None:
        return row["answer_ids"], "answer_ids"
    if regen.get("answer_ids") is not None:
        return regen["answer_ids"], "regen.answer_ids"
    text = row.get("answer") or regen.get("answer_text")
    if text is None and len(row.get("conversations", [])) == 2:
        text = row["conversations"][1]["value"]
    if not isinstance(text, str) or not text:
        raise ValueError("Expected answer_ids, regen.answer_ids, or a nonempty answer string.")
    return processor.tokenizer.encode(text, add_special_tokens=False), "answer_text_encoded_once"


@torch.inference_mode()
def _paired_kl(head, image_hidden, text_hidden, chunk):
    """FP32 KL(p_image || p_text) using bounded rows of native output-head logits."""
    values = []
    for i in range(0, len(image_hidden), chunk):
        image = head(image_hidden[i:i + chunk]).float().log_softmax(-1)
        text = head(text_hidden[i:i + chunk]).float().log_softmax(-1)
        values.append((image.exp() * (image - text)).sum(-1).cpu())
    return torch.cat(values).tolist()


@torch.inference_mode()
def benchmark_sample(model, processor, row, media_dir, config, *, device, sample_index, warmup, repeats,
                     max_answer_tokens, head_audit_config=None):
    sid = row.get("id", row.get("sample_id", sample_index))
    conversations = row.get("conversations") or []
    if len(conversations) > 2 or len(row.get("images") or []) > 1 and not isinstance(row["images"], str):
        raise ValueError(f"Sample {sid} requires a single-image, single-question comparison.")
    question = row.get("question") or (conversations[0]["value"] if conversations else None)
    images = row.get("images") or []
    image_path = row.get("image_path") or row.get("image") or (images if isinstance(images, str) else next(iter(images), None))
    if not isinstance(image_path, str) or not isinstance(question, str) or not question.strip():
        raise ValueError(f"Sample {sid} must specify an image path and question.")
    path = Path(media_dir) / image_path
    audit_fields = {}
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        prompt = encode_prompt(processor, question, rgb)
        if head_audit_config is not None:
            digest = hashlib.sha256(f"{rgb.width}x{rgb.height}\0".encode())
            digest.update(rgb.tobytes())
            audit_fields["image_rgb_sha256"] = digest.hexdigest()
    expected_prompt = (row.get("regen") or {}).get("prompt_ids")
    if expected_prompt is not None and prompt["input_ids"][0].tolist() != expected_prompt:
        raise ValueError(f"Sample {sid} regenerated image prompt differs from the local processor/config.")
    messages = [{"role": "user", "content": [{"type": "text", "text": strip_image_placeholder(question)}]}]
    rendered = render_conversation(processor, messages, add_generation_prompt=True)
    text_prompt = processor(text=[rendered], return_tensors="pt")
    image_token_id = model.config.image_token_id
    if (text_prompt["input_ids"] == image_token_id).any() or text_prompt.get("pixel_values") is not None:
        raise ValueError(f"Sample {sid} still contains image inputs after text-only chat rendering.")
    source_ids, source = _answer_ids(row, processor)
    if not isinstance(source_ids, list) or not source_ids or any(type(t) is not int for t in source_ids):
        raise ValueError(f"Sample {sid} requires a nonempty list of integer answer IDs.")
    answer = torch.tensor(source_ids[:max_answer_tokens], dtype=torch.long)
    vocab = int(model.lm_head.weight.shape[0])
    if (answer < 0).any() or (answer >= vocab).any() or (answer == image_token_id).any():
        raise ValueError(f"Sample {sid} contains invalid answer IDs for this verifier.")
    image_args, positions = _teacher_inputs(prompt, answer, device)
    text_args, text_positions = _teacher_inputs(text_prompt, answer, device)
    image_positions = (prompt["input_ids"][0] == image_token_id).nonzero().flatten()
    if not len(image_positions):
        raise ValueError(f"Sample {sid} contains no image tokens in the image-conditioned prompt.")
    mask = image_args["attention_mask"][0].bool()
    counts = Counter()
    arms = ("off", "on") if head_audit_config is None else ("off", "on", "head_audit")
    orders = tuple(permutations(arms))

    def image_forward(arm, phase):
        runtime.synchronize(device)
        start = time.perf_counter()
        record = None
        if arm != "off":
            probe = SinglePassVisualProbe(
                head_audit_config if arm == "head_audit" else config, [positions], [image_positions], [mask],
            )
            with probe.observe(model):
                output = model(**image_args)
            record = probe.records(model, output.hidden_states[-1], collect_head_mass=arm == "head_audit")[0]
        else:
            output = model(**image_args)
        runtime.synchronize(device)
        elapsed = time.perf_counter() - start
        counts[phase + arm] += 1
        return elapsed, record, output.hidden_states[-1][0]

    timings = []
    for i in range(warmup):
        order = orders[(i + sample_index) % len(orders)]
        for arm in order:
            image_forward(arm, "warmup_")
    record, audit_record = None, None
    for i in range(repeats):
        order = list(orders[(i + sample_index) % len(orders)])
        pair = {"repeat": i, "order": order}
        for arm in order:
            seconds, observed, final = image_forward(arm, "")
            pair[arm + "_seconds"] = seconds
            if arm == "head_audit":
                audit_record = observed
            else:
                image_final = final
            if arm == "on":
                record = observed
        timings.append(pair)
    image_hidden = image_final.index_select(0, positions.to(image_final.device))
    text_final = model(**text_args).hidden_states[-1][0]
    counts["text_reference"] += 1
    text_hidden = text_final.index_select(0, text_positions.to(text_final.device))
    kl = _paired_kl(model.lm_head, image_hidden, text_hidden, config.query_chunk_size)
    answer_ids = answer.tolist()
    tokens = []
    for j, token in enumerate(answer_ids):
        mass, entropy = float(record["visual_mass"][j]), float(record["target_entropy"][j])
        if not all(map(math.isfinite, (mass, entropy, kl[j]))):
            raise ValueError(f"Nonfinite verifier measurement for sample {sid} at answer offset {j}.")
        tokens.append({
            "answer_offset": j, "answer_id": token, "image_query_position": int(positions[j]),
            "text_query_position": int(text_positions[j]), "visual_mass": mass, "target_entropy": entropy,
            "proxy": mass * entropy / math.log(vocab), "kl_image_to_text": kl[j],
            "visual_topk_indices": record["visual_topk_indices"][j].tolist(),
            "visual_topk_scores": record["visual_topk_scores"][j].tolist(),
        })
    if audit_record is not None:
        audit_fields.update(visual_head_mass=audit_record["visual_head_mass"].tolist(),
                            answer_ids_sha256=sha256_json(answer_ids))
    return {
        "sample_id": sid, "stratum": str(row.get("stratum") or row.get("dataset") or row.get("source") or "unspecified"),
        "image_path": str(image_path), "image_sha256": sha256_file(path), "question": question,
        "image_prompt_sha256": sha256_json(prompt["input_ids"][0].tolist()),
        "text_prompt_sha256": sha256_json(text_prompt["input_ids"][0].tolist()),
        "image_prompt_length": prompt["input_ids"].shape[1], "text_prompt_length": text_prompt["input_ids"].shape[1],
        "image_token_count": len(image_positions), "original_answer_length": len(source_ids), "answer_source": source,
        "tokens": tokens, "timings": timings, "target_forwards": dict(counts), **audit_fields,
    }


def _correlation(rows):
    tokens = [t for row in rows for t in row["tokens"]]
    kl = [t["kl_image_to_text"] for t in tokens]
    return {"sample_count": len(rows), "token_count": len(tokens),
            "spearman_proxy_kl": spearman([t["proxy"] for t in tokens], kl),
            "spearman_visual_mass_kl": spearman([t["visual_mass"] for t in tokens], kl),
            "mean_kl_nats": statistics.mean(kl)}


def summarize_benchmark(rows):
    pairs = [p for row in rows for p in row["timings"]]
    off = sum(pair["off_seconds"] for pair in pairs)
    on = sum(pair["on_seconds"] for pair in pairs)
    tokens = [t for row in rows for t in row["tokens"]]
    bounds = np.quantile([t["proxy"] for t in tokens], [1/3, 2/3]).tolist()
    bands = [[], [], []]
    for t in tokens:
        bands[int(t["proxy"] > bounds[0]) + int(t["proxy"] > bounds[1])].append(t["kl_image_to_text"])
    counts = Counter()
    for row in rows:
        counts.update(row["target_forwards"])
    return {
        **_correlation(rows), "paired_repeats": len(pairs), "target_forwards": dict(counts),
        "off_seconds": off, "on_seconds": on, "probe_overhead_percent": 100 * (on / off - 1),
        "median_paired_overhead_percent": statistics.median(100 * (p["on_seconds"] / p["off_seconds"] - 1) for p in pairs),
        "by_stratum": {s: _correlation([r for r in rows if r["stratum"] == s]) for s in sorted({r["stratum"] for r in rows})},
        "proxy_tertile_bounds": bounds,
        "proxy_tertiles": {label: {"token_count": len(values), "mean_kl_nats": statistics.mean(values) if values else None}
                           for label, values in zip(("low", "middle", "high"), bands)},
    }


def _head_audit_timing(rows):
    pairs = [pair for row in rows for pair in row["timings"]]
    off = sum(pair["off_seconds"] for pair in pairs)
    reference = sum(pair["on_seconds"] for pair in pairs)
    head_audit = sum(pair["head_audit_seconds"] for pair in pairs)
    return {
        "timed_repeats": len(pairs), "off_seconds": off, "reference_seconds": reference,
        "head_audit_seconds": head_audit, "reference_overhead_percent": 100 * (reference / off - 1),
        "head_audit_overhead_percent": 100 * (head_audit / off - 1),
        "median_head_audit_overhead_percent": statistics.median(
            100 * (pair["head_audit_seconds"] / pair["off_seconds"] - 1) for pair in pairs
        ),
    }


def _parse_layer_ids(parser, text, option):
    try:
        return tuple(int(layer) for layer in text.split(","))
    except ValueError:
        parser.error(f"{option} requires comma-separated layer indices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, help="Single-turn paired input JSONL")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--media-dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/qwen3_vl_8b.yaml",
                        help="VelaDraft YAML with the original processor/chat-template settings")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--layers", help="Zero-based decoder layers or 'all' for Qwen3-VL (default 20,28; all for head audit)")
    parser.add_argument("--head-audit", action="store_true",
                        help="Collect per-head mass and select one candidate on image-disjoint calibration data")
    parser.add_argument("--reference-layers", default="24,32", help="Two-layer reference for --head-audit")
    parser.add_argument("--calibration-fraction", type=float, default=0.5, help="Calibration share of images per stratum")
    parser.add_argument("--split-seed", type=int, default=42, help="Seed for splitting images by content digest")
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--query-chunk-size", type=int, default=8)
    parser.add_argument("--entropy-chunk-size", type=int,
                        help="Rows per full-vocabulary entropy projection (defaults to --query-chunk-size)")
    parser.add_argument("--max-answer-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1, help="Untimed pairs per sample")
    parser.add_argument("--repeats", type=int, default=3, help="Timed pairs per sample")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0 or args.max_answer_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("repeats, max-answer-tokens and limit must be positive; warmup must be nonnegative")
    if args.entropy_chunk_size is not None and args.entropy_chunk_size < 1:
        parser.error("--entropy-chunk-size must be a positive integer")
    if args.head_audit and not 0 < args.calibration_fraction < 1:
        parser.error("--calibration-fraction must be strictly between zero and one")
    with args.input.open(encoding="utf-8") as fh:
        rows = list(islice((json.loads(line) for line in fh if line.strip()), args.limit))
    if not rows:
        parser.error("input JSONL is empty")
    cfg = load_config(args.config)
    cfg.setdefault("target", {}).update(dtype=args.dtype, attn_implementation=args.attn_implementation,
                                         device=args.device, local_files_only=True)
    device = runtime.resolve_device(args.device, context="single-pass visual probe")
    defaults = {key: value for key, value in contract_defaults_from_config(cfg).items() if value is not None}
    contract = resolve_contract(args.model_dir, defaults=defaults)
    layers = args.layers or ("all" if args.head_audit else "20,28")
    if layers == "all":
        if contract["target"]["model_type"] != "qwen3_vl":
            parser.error("--layers all requires Qwen3-VL")
        layer_ids = tuple(range(contract["text"]["num_target_layers"]))
    else:
        layer_ids = _parse_layer_ids(parser, layers, "--layers")
    cfg.setdefault("capture", {})["visual_probe"] = {
        "layer_ids": layer_ids, "top_k": args.top_k, "query_chunk_size": args.query_chunk_size,
        "entropy_chunk_size": args.entropy_chunk_size,
    }
    probe = visual_probe_from_config(cfg, contract)
    head_audit_probe = None
    if args.head_audit:
        reference = _parse_layer_ids(parser, args.reference_layers, "--reference-layers")
        if len(set(reference)) != 2 or len(reference) != 2 or not set(reference).issubset(layer_ids):
            parser.error("--reference-layers must name two distinct layers also present in --layers")
        head_audit_probe = probe
        probe = replace(probe, layer_ids=reference)
    model, processor = load_target(cfg, contract)
    samples = []
    for i, row in enumerate(rows):
        result = benchmark_sample(
            model, processor, row, args.media_dir or args.input.parent, probe, device=device, sample_index=i,
            warmup=args.warmup, repeats=args.repeats, max_answer_tokens=args.max_answer_tokens,
            head_audit_config=head_audit_probe,
        )
        samples.append(result)
        print(f"{i+1}/{len(rows)} {result['sample_id']} {len(result['tokens'])} answer tokens", flush=True)
    import transformers

    summary = summarize_benchmark(samples)
    report = {
        "format": "vlm-dflash-single-pass-visual-benchmark-v1", "model_dir": str(args.model_dir.resolve()),
        "input_sha256": sha256_file(args.input), "config_sha256": sha256_file(args.config),
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "torch_version": str(torch.__version__), "transformers_version": transformers.__version__,
        "warmup_pairs_per_sample": args.warmup, "timed_pairs_per_sample": args.repeats,
        "max_answer_tokens": args.max_answer_tokens, "visual_probe": probe.manifest(),
        "proxy": "visual_mass * target_entropy_nats / log(lm_head_vocab_size)",
        "calibration": "KL(p_image || p_text) in nats, same question and forced answer prefix at each offset",
        "timing": "Synchronized host wall time per image-conditioned target forward; on includes probe setup, attention, entropy, and CPU transfer. Text calibration, rendering, and KL run outside timing.",
        "summary": summary, "samples": samples,
    }
    if head_audit_probe is not None:
        split = split_probe_images(samples, calibration_fraction=args.calibration_fraction, seed=args.split_seed)
        audit = summarize_head_audit(samples, split, layer_ids=head_audit_probe.layer_ids,
                                     reference_layer_ids=probe.layer_ids, vocab_size=int(model.lm_head.weight.shape[0]))
        report["head_audit"] = {
            "format": "vlm-dflash-visual-head-audit-v1", "visual_probe": head_audit_probe.manifest(),
            "split_seed": args.split_seed, "calibration_fraction": args.calibration_fraction,
            "split_image_identity": "SHA256 of decoded RGB dimensions and pixels; identical contents stay together",
            "timing": _head_audit_timing(samples), **audit,
        }
        print(json.dumps({"selected_candidate": audit["selected_candidate"], "heldout": audit["heldout"],
                          "timing": report["head_audit"]["timing"]}, indent=2), flush=True)
    write_json(args.output, report)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
