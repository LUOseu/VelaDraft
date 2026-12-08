#!/usr/bin/env python3
"""Diagnose a sequential-verify token mismatch against ``generate()``.

For every prompt whose speculative sequence differed from the target-only
anchor, this reloads the target, checks whether ``generate()`` is deterministic
on this device, and records the target's top-1/top-2 logit gap at the first
divergent step. This distinguishes a genuine logic/position bug (wide gap) from
bf16 near-tie argmax flips (tiny gap), which no verification scheme can remove.

The JSON on stdout is meant for the Sprint-3 boundary section; it does not
touch the read-only checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from PIL import Image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--samples", required=True, help="eval_samples_<tag>.jsonl from the run")
    parser.add_argument("--num-prompts", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--margin-thresholds", default="0.5,1.0,2.0")
    parser.add_argument("--out", default=None, help="write JSON here instead of stdout")
    args = parser.parse_args()

    from vlm_dflash.adapters import adapter_for_model
    from vlm_dflash.algorithms import get_algorithm
    from vlm_dflash.contract import ensure_contract
    from vlm_dflash.data.sharegpt import row_image_path, row_question
    from vlm_dflash.eval.run import _stops, load_eval_rows
    from vlm_dflash.target.load import load_target
    from vlm_dflash.target.prompts import encode_prompt

    run_dir = Path(args.run_dir).resolve()
    cfg = json.load(open(run_dir / "config.json", encoding="utf-8"))
    cfg.setdefault("run", {})
    cfg["run"]["dir"] = str(run_dir)
    contract = ensure_contract(cfg, run_dir)
    get_algorithm(cfg.get("algorithm"))
    rows, media_dir = load_eval_rows(None, run_dir)
    rows = rows[: args.num_prompts]
    model, processor = load_target(cfg, contract)
    # A device_map-dispatched hybrid model can report ``model.device`` as the
    # last shard's card; the eval path and the layer-0 hooks both key off the
    # first parameter, so every input must follow that same device.
    input_device = next(model.parameters()).device
    adapter_for_model(model)
    _stops(model)

    mismatched = {}
    for line in open(args.samples, encoding="utf-8"):
        row = json.loads(line)
        if not row.get("equivalent", True):
            mismatched[row["id"]] = row

    thresholds = [float(item) for item in args.margin_thresholds.split(",")]
    results = []
    for row in rows:
        if row.get("id") not in mismatched:
            continue
        entry = mismatched[row["id"]]
        image = Image.open(row_image_path(row, media_dir)).convert("RGB")
        inputs = encode_prompt(processor, row_question(row), image)
        inputs = {key: value.to(input_device) for key, value in inputs.items()}
        with torch.inference_mode():
            first = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, repetition_penalty=1.0)
            second = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, repetition_penalty=1.0)
            scored = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                output_scores=True,
                return_dict_in_generate=True,
            )
        prompt_len = int(inputs["input_ids"].shape[1])
        gen_a = first[0, prompt_len:].tolist()
        gen_b = second[0, prompt_len:].tolist()
        gen_s = scored.sequences[0, prompt_len:].tolist()
        spec = list(entry.get("spec_tokens") or [])
        first_divergence = next(
            (index for index, (left, right) in enumerate(zip(spec, gen_s)) if left != right),
            min(len(spec), len(gen_s)) - 1,
        )
        margin = None
        if 0 <= first_divergence < len(scored.scores):
            top2 = torch.topk(scored.scores[first_divergence][0].float(), 2).values
            margin = float(top2[0] - top2[1])
        all_margins = [float(torch.topk(score[0].float(), 2).values.diff().abs()) for score in scored.scores]
        results.append(
            {
                "id": row["id"],
                "generate_deterministic": gen_a == gen_b,
                "generate_matches_stored_anchor": gen_s == list(entry.get("target_tokens") or []),
                "first_divergence": first_divergence,
                "first_divergence_margin": margin,
                "spec_token": spec[first_divergence] if first_divergence < len(spec) else None,
                "generate_token": gen_s[first_divergence] if first_divergence < len(gen_s) else None,
                "n_steps_below": {str(t): sum(1 for value in all_margins if value < t) for t in thresholds},
                "n_steps": len(all_margins),
            }
        )

    payload = {"num_divergent_prompts": len(results), "device_type": model.device.type, "results": results}
    text = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
