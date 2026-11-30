#!/usr/bin/env python3
"""Compare HF target-only and sequential speculative decoding at T=0 and T=1."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from functools import cache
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
from vlm_dflash.data.sharegpt import load_sharegpt, row_image_paths
from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
from vlm_dflash.eval.run import (
    _stops,
    _target_head_is_tied,
    check_checkpoint_algorithm,
    check_checkpoint_head,
)
from vlm_dflash.eval.sampling import (
    EXACT_MATCH,
    OCRBENCH_V1,
    OCRBENCH_V1_SCORER,
    Reference,
    input_fingerprints,
    prepare_request,
    request_image_groups,
    request_seed,
    run_pair,
    score_pair,
    summarize_pairs,
    summarize_references,
)
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.target.load import load_target, require_single_device_target
from vlm_dflash.utils import ensure_dir, log, read_json, read_jsonl, sha256_file, sha256_json, write_json


def load_external_panel(rows_path: Path, meta_path: Path | None, limit: int):
    rows_path = rows_path.expanduser().resolve()
    meta_path = (meta_path or rows_path.parent / "meta.json").expanduser().resolve()
    rows, media_dir = load_sharegpt(rows_path, meta_path=meta_path)
    if not rows:
        raise ValueError(f"The external panel {rows_path} contains no rows.")

    media_dir = media_dir.resolve()
    digest = cache(sha256_file)
    panel = []
    media = set()
    for index, row in enumerate(rows[:limit], 1):
        request_id = row.get("id")
        if type(request_id) not in (int, str) or not str(request_id).strip():
            raise ValueError(f"External panel record {index} requires a nonempty ID.")
        paths = [path.resolve() for path in row_image_paths(row, media_dir)]
        panel.append((row, [{"path": str(path), "sha256": digest(path)} for path in paths]))
        media.update(paths)

    metadata = read_json(meta_path)
    upstream_fields = ("source", "source_card", "source_revision", "source_split", "evaluation_status", "selection")
    provenance = {
        "source": "external_panel",
        "rows_path": str(rows_path),
        "meta_path": str(meta_path),
        "rows_sha256": digest(rows_path),
        "meta_sha256": digest(meta_path),
        "row_count": len(rows),
        "selected_row_ids": [row["id"] for row, _ in panel],
        "media": [
            {"path": str(path.relative_to(media_dir)) if path.is_relative_to(media_dir) else str(path),
             "sha256": digest(path)}
            for path in sorted(media)
        ],
        "selection": "external panel file order up to the requested limit",
        "train_validation_image_overlap": None,
        "upstream": {key: metadata[key] for key in upstream_fields if key in metadata},
    }
    provenance["panel_sha256"] = sha256_json({key: provenance[key] for key in (
        "rows_sha256", "meta_sha256", "selected_row_ids", "media",
    )})
    return panel, media_dir, provenance


def load_references(path: Path, request_ids: set[str], *, metric: str = EXACT_MATCH) -> dict[str, Reference]:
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
        dataset_name = row.get("dataset_name")
        if not isinstance(dataset_name, str) or not dataset_name.strip():
            dataset_name = None
        if metric == OCRBENCH_V1 and key in request_ids and not dataset_name:
            raise ValueError(f"OCRBench v1 reference {key!r} requires the upstream dataset_name.")
        references[key] = Reference(task.strip(), tuple(answers), dataset_name)
    missing = request_ids - references.keys()
    if missing:
        raise ValueError(f"References are required for every selected request. Missing IDs: {sorted(missing)}.")
    return references


def summarize_run(requests, args, block_size, *, request_groups=None):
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
                request_groups=request_groups,
            ) if args.references else None,
        }
    return summary


def run(args) -> int:
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.panel_jsonl:
        panel, media_dir, data_provenance = load_external_panel(args.panel_jsonl, args.meta, args.limit)
    else:
        panel, media_dir, data_provenance = heldout_panel(args.dataset_run, args.limit)
    request_ids = [str(row["id"]) for row, _ in panel]
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("The selected requests must have distinct IDs.")
    references = (
        load_references(args.references, set(request_ids), metric=args.reference_metric) if args.references else {}
    )
    request_groups = request_image_groups(panel) if args.panel_jsonl and references else None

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
            "metric_id": args.reference_metric,
            "metric": (
                "OCRBench v1 substring match with the authors' normalization by dataset."
                if args.reference_metric == OCRBENCH_V1 else
                "Whole decoded answer exact match after Unicode NFKC, casefold and whitespace normalization."
            ),
            "metric_source": OCRBENCH_V1_SCORER if args.reference_metric == OCRBENCH_V1 else None,
            "interval": (
                "Percentile 95% paired bootstrap over groups of requests connected by shared image bytes. "
                "Each request is weighted equally after averaging its registered seeds."
                if request_groups is not None else
                "Percentile 95% paired bootstrap over image-disjoint requests, with the seed average kept "
                "within each request. Intervals describe mean score differences for the registered seeds."
            ),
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
            if reference.dataset_name is not None:
                request["reference"]["dataset_name"] = reference.dataset_name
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
                    score_pair(pair, reference, metric=args.reference_metric)
                request["pairs"].append(pair)
        report["requests"].append(request)
        write_json(args.output, report)
        log(f"Sampling validation {request_index + 1}/{len(panel)} {request_id}")

    summary = summarize_run(report["requests"], args, summary_block_size, request_groups=request_groups)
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
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset-run", type=Path, help="Prepared image-disjoint train/validation run.")
    source.add_argument("--panel-jsonl", type=Path, help="External ShareGPT benchmark panel.")
    parser.add_argument("--meta", type=Path, help="External panel media metadata (default meta.json next to the JSONL).")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local drafter training checkpoint.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON output path.")
    parser.add_argument("--device", default="cuda:0", help="One CPU or CUDA device hosting both models.")
    parser.add_argument("--limit", type=int, default=16, help="Request count for a prepared run or cap for an external panel.")
    parser.add_argument("--new-tokens", type=int, default=32, help="Output cap per request and seed.")
    parser.add_argument("--temperatures", type=int, choices=(0, 1), nargs="+", default=[0, 1])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 43, 67, 89], help="Distinct generation seeds.")
    parser.add_argument("--references", type=Path, help="Optional JSONL with id, task and answers (list of strings).")
    parser.add_argument(
        "--reference-metric", choices=(EXACT_MATCH, OCRBENCH_V1), default=EXACT_MATCH,
        help="Reference scorer (default exact-match). OCRBench v1 also requires dataset_name in each selected reference.",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--set", action="append", default=[], help="Override a resolved config value with key=value.")
    args = parser.parse_args(argv)
    if args.meta and not args.panel_jsonl:
        parser.error("--meta requires --panel-jsonl")
    if args.reference_metric != EXACT_MATCH and not args.references:
        parser.error("--reference-metric ocrbench-v1 requires --references")
    if min(args.limit, args.new_tokens, args.bootstrap_resamples) < 1 or args.bootstrap_seed < 0:
        parser.error("limit, new-tokens and bootstrap-resamples must be positive; bootstrap-seed must be nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.temperatures)) != len(args.temperatures):
        parser.error("seeds and temperatures must each be distinct")
    if torch.device(args.device).type not in {"cpu", "cuda"}:
        parser.error("device must be CPU or CUDA")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
