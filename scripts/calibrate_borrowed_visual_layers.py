#!/usr/bin/env python3
"""Select native visual KV source layers on regenerated training references."""

from __future__ import annotations

import argparse
from functools import cache
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.benchmark_shared_visual_generate import heldout_panel
from vlm_dflash import runtime
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import load_config
from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
from vlm_dflash.data.sharegpt import load_sharegpt, row_image_paths
from vlm_dflash.dflash.train_opd import build_target_inputs, eligible_anchors, next_training_row
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.serving.shared_visual_proposer import draft_with_borrowed_visual_kv
from vlm_dflash.target.branch_scoring import prefill_branch_teacher
from vlm_dflash.target.load import load_target, require_single_device_target
from vlm_dflash.target.sample_capture import prepare_sample_record
from vlm_dflash.utils import sha256_file, write_json


def candidate_mappings(baseline, layer_count):
    """Vary each source over all positions that preserve the draft-layer order."""
    baseline = tuple(baseline)
    if (not baseline or tuple(sorted(set(baseline))) != baseline
            or baseline[0] < 0 or baseline[-1] >= layer_count):
        raise ValueError("Use distinct, ascending default target layer indices in range.")
    mappings = [baseline]
    boundaries = (-1, *baseline, layer_count)
    for i, value in enumerate(baseline):
        for alternative in range(boundaries[i] + 1, boundaries[i + 2]):
            if alternative != value:
                mappings.append((*baseline[:i], alternative, *baseline[i + 1:]))
    return mappings


def bias_candidates(layer_count):
    zero = (0.,) * layer_count
    candidates = dict.fromkeys([zero])
    for delta in (-4., -2., -1., 1., 2., 4.):
        candidates[(delta,) * layer_count] = None
        for layer in range(layer_count):
            candidates[(*zero[:layer], delta, *zero[layer + 1:])] = None
    return list(candidates)


def survival_counts(proposals, target):
    return proposals.eq(target.unsqueeze(0)).cumprod(dim=-1).sum(dim=1)


def rank_mappings(mappings, counts, baseline):
    def order(item):
        mapping, survival = item
        return (-sum(survival), -survival[min(2, len(survival) - 1)], mapping != baseline, mapping)

    return [mapping for mapping, _ in sorted(zip(mappings, counts, strict=True), key=order)]


def stage_inputs(rows, media, processor, cfg, image_token_id, horizon, *, seed, per_stage, anchors_per_image,
                 excluded_images):
    examples = []
    visited = set(excluded_images)
    digest = cache(sha256_file)
    for i in range(len(rows)):
        row = rows[next_training_row(i, len(rows), seed)]
        images = sorted({digest(path.resolve()) for path in row_image_paths(row, media)})
        if not images or visited.intersection(images):
            continue
        prepared = prepare_sample_record(processor, row, media, seq_length=cfg["capture"]["seq_length"])
        eligible = eligible_anchors(prepared["meta"]["loss_mask"], horizon)
        visual = prepared["full_ids"].eq(image_token_id)
        eligible = eligible[(visual.cumsum(0)[eligible] > 0) & ~visual[eligible]]
        if len(eligible) < anchors_per_image:
            continue
        at = torch.linspace(0, len(eligible) - 1, steps=anchors_per_image).round().long()
        examples.append((row["id"], images, prepared, eligible[at].tolist()))
        visited.update(images)
        if len(examples) == 2 * per_stage:
            return examples[:per_stage], examples[per_stage:]
    raise ValueError("Not enough image-disjoint regenerated references with a full proposal horizon.")


def score_stage(examples, settings, draft, target, device, visual_limit, *, fixed_mapping=None):
    start = time.perf_counter()
    counts = torch.zeros((len(settings), draft.block_size - 1), dtype=torch.long, device=device)
    configurations = ([(mapping, None) for mapping in settings] if fixed_mapping is None
                      else [(fixed_mapping, biases) for biases in settings])
    samples = []
    for name, images, prepared, anchors in examples:
        inputs = build_target_inputs(target, prepared, device)
        state = prefill_branch_teacher(target, inputs)
        visual_positions = (~state.text_mask).nonzero().flatten()[:visual_limit]
        offset = torch.arange(draft.block_size - 1, device=device)
        teacher_rows = state.hidden_states[-1][0, torch.tensor(anchors, device=device)[:, None] + offset]
        teacher_ids = target.lm_head(teacher_rows).argmax(-1)
        predictions, budgets = [], []
        for anchor in anchors:
            slots = visual_positions[visual_positions < anchor]
            budgets.append(slots.numel())
            blocks = []
            for start_index in range(0, len(configurations), 8):
                hidden = [draft_with_borrowed_visual_kv(draft, target, state, inputs["input_ids"], anchor, mapping,
                                                        visual_slots=slots, visual_logit_biases=biases)[:, 1:]
                          for mapping, biases in configurations[start_index:start_index + 8]]
                blocks.append(target.lm_head(torch.cat(hidden)).argmax(-1))
            predictions.append(torch.cat(blocks))
        predictions = torch.stack(predictions, dim=1)
        counts += survival_counts(predictions, teacher_ids)
        samples.append({"id": name, "image_sha256": images, "anchors": anchors, "visual_rows": budgets,
                        "teacher_ids": teacher_ids.tolist(), "draft_ids_by_mapping": predictions.tolist()})
        del state
    runtime.synchronize(device)
    return {("mappings" if fixed_mapping is None else "visual_logit_biases"): settings,
            "samples": samples, "survival_counts": counts.tolist(),
            "synchronized_seconds": time.perf_counter() - start}


@torch.inference_mode()
def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    holdout, _, data_provenance = heldout_panel(args.dataset_run, args.holdout_limit)
    holdout_hashes = {image["sha256"] for _, images in holdout for image in images}
    cfg = load_config(args.config)
    require_single_device_target(cfg, "visual KV layer calibration")
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    draft, checkpoint = get_algorithm("dflash").load_decoder(args.checkpoint)
    assert_identity(identity_from_contract(contract), checkpoint["identity"], "visual KV layer calibration")
    del checkpoint
    target, processor = load_target(cfg, contract, device=args.device)
    target.eval().requires_grad_(False)
    device = next(target.parameters()).device
    draft.to(device, dtype=target.get_input_embeddings().weight.dtype).eval()
    source_layers = tuple(args.target_layer_ids or draft.target_layer_ids)
    if len(source_layers) != len(draft.layers):
        raise ValueError("Supply one default target K/V layer per draft layer.")
    if args.calibrate_bias:
        fixed_mapping = source_layers
        settings = bias_candidates(len(draft.layers))
        baseline = settings[0]
    else:
        fixed_mapping = None
        baseline = source_layers
        settings = candidate_mappings(baseline, len(target.model.language_model.layers))
    data = args.dataset_run / "regen" / "target_data.jsonl"
    rows, media = load_sharegpt(data, meta_path=args.dataset_run / "data" / "meta.json")
    screen, select = stage_inputs(rows, media, processor, cfg, target.config.image_token_id, draft.block_size - 1,
                                  seed=args.seed, per_stage=args.images_per_stage, anchors_per_image=args.anchors_per_image,
                                  excluded_images=holdout_hashes)
    search = score_stage(screen, settings, draft, target, device, args.visual_limit, fixed_mapping=fixed_mapping)
    ranked = rank_mappings(settings, search["survival_counts"], baseline)
    shortlist = [baseline, *(mapping for mapping in ranked if mapping != baseline)][:1 + args.shortlist]
    selection = score_stage(select, shortlist, draft, target, device, args.visual_limit, fixed_mapping=fixed_mapping)
    ranked_selection = rank_mappings(shortlist, selection["survival_counts"], baseline)
    write_json(args.output, {
        "checkpoint_sha256": sha256_file(args.checkpoint), "config_file_sha256": sha256_file(args.config),
        "regenerated_data_sha256": sha256_file(data), "heldout_data": data_provenance,
        "heldout_image_sha256": sorted(holdout_hashes), "seed": args.seed, "visual_limit": args.visual_limit,
        "images_per_stage": args.images_per_stage, "anchors_per_image": args.anchors_per_image,
        "baseline": baseline, "selected": ranked_selection[0], "shortlist_size": args.shortlist,
        "search": search, "selection": selection, "torch": str(torch.__version__),
        "device": runtime.device_name(device),
        **({"native_kv_target_layer_ids": fixed_mapping} if fixed_mapping is not None else {}),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "dataset-run", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--visual-limit", type=int, default=128)
    parser.add_argument("--images-per-stage", type=int, default=12)
    parser.add_argument("--anchors-per-image", type=int, default=3)
    parser.add_argument("--shortlist", type=int, default=4)
    parser.add_argument("--holdout-limit", type=int, default=16)
    parser.add_argument("--target-layer-ids", type=int, nargs="+")
    parser.add_argument("--calibrate-bias", action="store_true", help="Calibrate visual logit biases with a fixed mapping.")
    args = parser.parse_args()
    if min(args.images_per_stage, args.anchors_per_image, args.shortlist, args.visual_limit, args.holdout_limit) < 1:
        parser.error("sample counts, shortlist size and visual budget must be positive")
    run(args)


if __name__ == "__main__":
    main()
