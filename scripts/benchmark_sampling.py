#!/usr/bin/env python3
"""Compare HF target-only and sequential speculative decoding at T=0 and T=1."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_shared_visual_generate import heldout_panel
from vlm_dflash import runtime
from vlm_dflash.adapters import adapter_for_contract, require_cache_crop_rollback
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import apply_overrides, load_config
from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
from vlm_dflash.eval.run import (
    _stops,
    _target_head_is_tied,
    check_checkpoint_algorithm,
    check_checkpoint_head,
)
from vlm_dflash.eval.sampling import (
    Reference,
    input_fingerprints,
    prepare_request,
    request_seed,
    run_pair,
    score_pair,
    summarize_pairs,
    summarize_references,
)
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.target.load import load_target, require_single_device_target
from vlm_dflash.utils import ensure_dir, log, read_jsonl, sha256_file, write_json


def load_references(path: Path, request_ids: set[str]) -> dict[str, Reference]:
    references = {}
    for index, row in enumerate(read_jsonl(path), 1):
        request_id = row.get("id")
        task = row.get("task")
        answers = row.get("answers")
        if (type(request_id) not in (int, str) or not str(request_id).strip()
                or not isinstance(task, str) or not task.strip()
                or not isinstance(answers, list) or not answers
                or any(not isinstance(answer, str) or not answer.strip() for answer in answers)):
            raise ValueError(f"Reference record {index} requires id, task and nonempty answer strings.")
        key = str(request_id)
        if key in references:
            raise ValueError(f"Duplicate reference ID {key!r}.")
        references[key] = Reference(task.strip(), tuple(answers))
    missing = request_ids - references.keys()
    if missing:
        raise ValueError(f"References are required for every selected request. Missing IDs: {sorted(missing)}.")
    return references


def summarize_run(requests, args, block_size):
    summary = {}
    for temperature in args.temperatures:
        pairs = [
            {"id": request["id"], **pair}
            for request in requests for pair in request["pairs"] if pair["temperature"] == temperature
        ]
        row = summarize_pairs(pairs, block_size)
        row["distinct_target_completions_per_request"] = {
            request["id"]: len({tuple(pair["target_only"]["tokens"]) for pair in request["pairs"]
                                if pair["temperature"] == temperature})
            for request in requests
        }
        summary[str(temperature)] = {
            "all_seeds": row,
            "by_seed": {str(seed): summarize_pairs([pair for pair in pairs if pair["seed"] == seed], block_size)
                        for seed in args.seeds},
            "scores_by_task": summarize_references(
                pairs, bootstrap_resamples=args.bootstrap_resamples, bootstrap_seed=args.bootstrap_seed,
            ) if args.references else None,
        }
    return summary


def run(args) -> int:
    if args.output.exists():
        raise FileExistsError(args.output)
    panel, media_dir, data_provenance = heldout_panel(args.dataset_run, args.limit)
    request_ids = [str(row["id"]) for row, _ in panel]
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("The selected validation requests must have distinct IDs.")
    references = load_references(args.references, set(request_ids)) if args.references else {}

    cfg = apply_overrides(load_config(args.config), args.set)
    require_single_device_target(cfg, "sampling validation")
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    require_cache_crop_rollback(adapter_for_contract(contract), "sampling validation")
    algorithm = get_algorithm(cfg.get("algorithm"))
    draft, checkpoint = algorithm.load_decoder(args.checkpoint)
    if not isinstance(draft, Qwen3DFlashDraftModel):
        raise TypeError("Use a drafter that implements DFlash sequential target verification.")
    check_checkpoint_algorithm(args.checkpoint.name, checkpoint, algorithm)
    identity = identity_from_contract(contract)
    recorded_identity = checkpoint.get("identity")
    if recorded_identity is not None:
        assert_identity(identity, recorded_identity, "sampling validation checkpoint")
    model, processor = load_target(cfg, contract, device=args.device)
    check_checkpoint_head(args.checkpoint.name, checkpoint, _target_head_is_tied(model))
    device = model.device
    draft.to(device=device, dtype=model.get_input_embeddings().weight.dtype).eval()
    stop_ids = _stops(model)
    summary_block_size = draft.block_size + int(draft.sample_from_anchor)
    report = {
        "schema": "vlm-dflash-sampling-validation-v1",
        "protocol": {
            "target_only": "Transformers generate() with one sequence, dynamic cache and unprocessed logits.",
            "drafter": "Linear spec_generate() with sequential target verification and the same target attention backend.",
            "temperature_0": "Greedy proposals and argmax target decisions.",
            "temperature_1": "Greedy proposals and full-vocabulary categorical target decisions from FP32 softmax. "
                             "A proposal is accepted when it equals the target draw. The first mismatch or the "
                             "bonus after a fully accepted block uses the target draw.",
            "greedy_paths": "The native VelaServe and vLLM visual workers, proposal tree and calibrated "
                            "verification budget use their greedy protocols.",
            "rng": "Both arms start from the same per-request RNG state. The seed is the first 64 bits of the "
                   "SHA-256 of the JSON array [request_id, seed] with ensure_ascii=False.",
            "interpretation": "Token equality checks the observed coupling for this configuration. Statistical "
                              "equivalence or noninferiority requires a separate prespecified analysis.",
            "timing": "Diagnostic synchronized generation time with statistics and forward counting enabled.",
        },
        "target": contract["target"], "target_identity": identity, "target_dtype": str(model.dtype),
        "target_attention_backend": model.config._attn_implementation,
        "config_sha256": sha256_file(args.config), "config_overrides": args.set,
        "data": data_provenance,
        "checkpoint": {
            "path": str(args.checkpoint.resolve()), "sha256": sha256_file(args.checkpoint),
            "target_identity_verified": recorded_identity is not None,
            "algorithm": algorithm.name, "step": checkpoint.get("step"), "block_size": draft.block_size,
            "proposal_slots": summary_block_size - 1, "attention_backend": draft.config._attn_implementation,
        },
        "runtime": {
            "device": str(device), "device_name": runtime.device_name(device), "platform": platform.platform(),
            "python": platform.python_version(), "torch": str(torch.__version__),
            "transformers": transformers.__version__, "cuda": torch.version.cuda,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "source_sha256": {name: sha256_file(ROOT / name) for name in (
            "scripts/benchmark_sampling.py", "vlm_dflash/eval/sampling.py", "vlm_dflash/dflash/draft_model.py",
        )},
        "seeds": args.seeds, "temperatures": args.temperatures,
        "max_new_tokens": args.new_tokens, "stop_token_ids": stop_ids,
        "references": {
            "path": str(args.references.resolve()), "sha256": sha256_file(args.references),
            "metric": "Whole decoded answer exact match after Unicode NFKC, casefold and whitespace normalization.",
            "interval": "Percentile 95% paired bootstrap over image-disjoint requests, with the seed average kept "
                        "within each request. Intervals describe mean score differences for the registered seeds.",
            "bootstrap_resamples": args.bootstrap_resamples, "bootstrap_seed": args.bootstrap_seed,
        } if args.references else None,
        "requests": [], "complete": False,
    }
    del checkpoint
    ensure_dir(args.output.parent)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)

    for request_index, ((row, images), request_id) in enumerate(zip(panel, request_ids, strict=True)):
        cpu_inputs = prepare_request(processor, row, media_dir)
        request = {
            "id": request_id, "images": images, "input_ids": cpu_inputs["input_ids"][0].tolist(),
            "prepared_inputs": input_fingerprints(cpu_inputs), "pairs": [],
        }
        reference = references.get(request_id)
        if reference is not None:
            request["reference"] = {"task": reference.task, "answers": list(reference.answers)}
        inputs = {key: value.to(device) for key, value in cpu_inputs.items()}
        for temp_index, temperature in enumerate(args.temperatures):
            for seed_index, seed in enumerate(args.seeds):
                rng_seed = request_seed(request_id, seed)
                pair = run_pair(
                    model, draft, inputs, temperature=temperature, seed=rng_seed, max_new_tokens=args.new_tokens,
                    stop_ids=stop_ids, target_first=(request_index + temp_index + seed_index) % 2 == 0,
                    tokenizer=processor.tokenizer,
                )
                pair.update(temperature=temperature, seed=seed, rng_seed=rng_seed)
                if reference is not None:
                    score_pair(pair, reference)
                request["pairs"].append(pair)
        report["requests"].append(request)
        write_json(args.output, report)
        log(f"Sampling validation {request_index + 1}/{len(panel)} {request_id}")

    summary = summarize_run(report["requests"], args, summary_block_size)
    exact = all(entry["all_seeds"]["token_mismatch_pairs"] == 0 for entry in summary.values())
    report.update(summary=summary, complete=True, all_observed_pairs_token_exact=exact)
    write_json(args.output, report)
    for temperature, entry in summary.items():
        counts = entry["all_seeds"]
        log(f"T={temperature}: {counts['token_exact_pairs']}/{counts['pairs']} token-exact pairs")
    return 0 if exact else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Matching target and drafter YAML config.")
    parser.add_argument("--dataset-run", type=Path, required=True, help="Prepared image-disjoint train/validation run.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local drafter training checkpoint.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON output path.")
    parser.add_argument("--device", default="cuda:0", help="One CPU or CUDA device hosting both models.")
    parser.add_argument("--limit", type=int, default=16, help="Number of image-disjoint validation requests.")
    parser.add_argument("--new-tokens", type=int, default=32, help="Output cap per request and seed.")
    parser.add_argument("--temperatures", type=int, choices=(0, 1), nargs="+", default=[0, 1])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 43, 67, 89], help="Distinct generation seeds.")
    parser.add_argument("--references", type=Path, help="Optional JSONL with id, task and answers (list of strings).")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--set", action="append", default=[], help="Override a resolved config value with key=value.")
    args = parser.parse_args(argv)
    if min(args.limit, args.new_tokens, args.bootstrap_resamples) < 1 or args.bootstrap_seed < 0:
        parser.error("limit, new-tokens and bootstrap-resamples must be positive; bootstrap-seed must be nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.temperatures)) != len(args.temperatures):
        parser.error("seeds and temperatures must each be distinct")
    if torch.device(args.device).type not in {"cpu", "cuda"}:
        parser.error("device must be CPU or CUDA")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
