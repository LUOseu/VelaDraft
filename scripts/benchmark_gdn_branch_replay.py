#!/usr/bin/env python3
"""Validate indexed recurrent-state replay against full multimodal prefixes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_branch_teacher import _parity, _synchronized
from vlm_dflash.data.sharegpt import load_sharegpt, row_answer, row_image_path, row_is_multi_turn, row_question
from vlm_dflash.target.branch_scoring_gdn import prefill_gdn_branch_teacher, score_gdn_teacher_branches
from vlm_dflash.target.prompts import CHAT_TEMPLATE_KWARGS_ATTR, encode_prompt
from vlm_dflash.utils import sha256_file, write_json


def _reference_inputs(model, processor, row, media, device):
    with Image.open(row_image_path(row, media)) as image:
        prompt = encode_prompt(processor, row_question(row), image.convert("RGB"))
    ids = prompt["input_ids"]
    answer = processor.tokenizer(row_answer(row), add_special_tokens=False, return_tensors="pt")["input_ids"]
    result = {key: value for key, value in prompt.items() if key in {"pixel_values", "image_grid_thw"}}
    result["input_ids"] = torch.cat((ids, answer), dim=1)
    types = prompt.get("mm_token_type_ids", ids.eq(model.config.image_token_id).long())
    result["mm_token_type_ids"] = torch.nn.functional.pad(types, (0, answer.size(1)))
    return {key: value.to(device) for key, value in result.items()}, ids.size(1), answer.size(1)


def _literal(model, inputs, anchors, proposals):
    outputs = []
    width = proposals.size(1)
    for anchor, tokens in zip(anchors.tolist(), proposals, strict=True):
        end = anchor + 1
        call = dict(inputs)
        call["input_ids"] = torch.cat((inputs["input_ids"][:, :end], tokens[None, :-1]), dim=1)
        call["mm_token_type_ids"] = torch.nn.functional.pad(inputs["mm_token_type_ids"][:, :end], (0, width - 1))
        out = model.model(**call, use_cache=False, return_dict=True)
        outputs.append(out.last_hidden_state[0, -width:])
    return torch.stack(outputs)


@torch.no_grad()
def run(args):
    if min(args.limit, args.branches, args.width, args.repeats) < 1:
        raise ValueError("Set positive limit, branches, width and repeats.")
    if args.output.exists():
        raise FileExistsError(args.output)
    dev = torch.device(args.device)
    dtype = getattr(torch, args.dtype) if args.dtype else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    setattr(processor, CHAT_TEMPLATE_KWARGS_ATTR, {"enable_thinking": False})
    model = (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model_dir, dtype=dtype, attn_implementation="sdpa", local_files_only=True
        )
        .to(dev)
        .eval()
        .requires_grad_(False)
    )
    rows, media = load_sharegpt(
        args.dataset_run / "regen" / "target_data.jsonl", meta_path=args.dataset_run / "data" / "meta.json"
    )
    records = []
    for row in rows:
        if row_is_multi_turn(row):
            continue
        inputs, prompt_len, answer_len = _reference_inputs(model, processor, row, media, dev)
        if answer_len < args.width + 2:
            continue
        anchors = torch.tensor([prompt_len, prompt_len + min(answer_len - args.width - 1, 8)], device=dev)
        state, capture_s = _synchronized(lambda: prefill_gdn_branch_teacher(model, inputs, anchors), dev)
        repeated = anchors.repeat_interleave(args.branches)
        steps = torch.arange(args.width, device=dev)
        p = model.lm_head(state.hidden_states[-1][0, anchors[:, None] + steps]).float()
        # Reuse the fixed target-reference distributions to choose proposals.
        # Generated control symbols are excluded from this literal-image test.
        p[..., model.config.image_token_id] = -torch.inf
        p[..., model.config.video_token_id] = -torch.inf
        generator = torch.Generator(device=dev).manual_seed(args.seed + len(records))
        proposed = (
            torch.multinomial(p.flatten(0, 1).softmax(-1), args.branches, replacement=True, generator=generator)
            .reshape(anchors.numel(), args.width, args.branches)
            .transpose(1, 2)
            .reshape(-1, args.width)
        )
        literal, literal_s = _synchronized(lambda: _literal(model, inputs, repeated, proposed), dev)
        timings = []
        comparisons = {}
        for repeat in range(-1, args.repeats):
            order = ("serial", "indexed") if (repeat + len(records)) % 2 else ("indexed", "serial")
            value = {"order": order}
            for mode in order:
                got, seconds = _synchronized(
                    lambda mode=mode, state=state: score_gdn_teacher_branches(
                        model, state, repeated, proposed, mode=mode
                    ),
                    dev,
                )
                value[mode] = seconds
                if repeat == 0:
                    comparisons[mode] = _parity(model.lm_head, literal, got)
            if repeat >= 0:
                timings.append(value)
        records.append(
            {
                "id": row["id"],
                "capture_s": capture_s,
                "literal_s": literal_s,
                "input_tokens": inputs["input_ids"].numel(),
                "anchors": repeated.tolist(),
                "tokens": proposed.tolist(),
                "parity": comparisons,
                "timings": timings,
                "implementation": state.provenance,
            }
        )
        if len(records) >= args.limit:
            break
    if not records:
        raise ValueError("No reference supports this proposal width.")
    summary = {}
    for mode in ("serial", "indexed"):
        summary[mode] = {
            "seconds": sum(t[mode] for r in records for t in r["timings"]),
            "max_relative_l2": max(r["parity"][mode]["relative_l2_hidden"] for r in records),
            "argmax_equal": sum(r["parity"][mode]["head_argmax_equal"] for r in records),
            "head_slots": sum(r["parity"][mode]["head_slots"] for r in records),
        }
    passed = all(v["max_relative_l2"] <= (0.06 if dtype == torch.bfloat16 else 1e-4) for v in summary.values())
    write_json(
        args.output,
        {
            "scope": "Actual Qwen3.5-0.8B, indexed batched vs serial cached suffix, one capture per image.",
            "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "dtype": str(dtype),
            "model_config_sha256": sha256_file(args.model_dir / "config.json"),
            "source_sha256": {
                str(f.relative_to(ROOT)): sha256_file(f)
                for f in [Path(__file__).resolve(), ROOT / "vlm_dflash/target/branch_scoring_gdn.py"]
            },
            "summary": summary,
            "passed": passed,
            "samples": records,
        },
    )
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--dataset-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"))
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--branches", type=int, default=4)
    parser.add_argument("--width", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    raise SystemExit(run(parser.parse_args()))
