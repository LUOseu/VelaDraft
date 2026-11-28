#!/usr/bin/env python3
"""Paired reference-conditioned DFlash readout for full, uniform and causal proxy visual attention."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlm_dflash import runtime
from vlm_dflash.dflash.visual_routing import select_anchor_visual_indices

PUBLIC_SHA = "86b40b550dae022d8f8669302022c50aaf36441c6f36c1f0adde6628f5c6135c"


def _seed(seed, sample_id, anchor):
    key = json.dumps([seed, str(sample_id), anchor], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2 ** 63)


def _digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def plan_budget(anchors, keep, image, probe, *, k, sinks, seed, sample_id):
    """Use native causal ranking; draw the control from all eligible nonsink rows at each anchor."""
    if anchors.size(0) != 1 or k < 1 or not 0 <= sinks <= k:
        raise ValueError("expected one sample, positive K and a sink budget between zero and K")
    native = select_anchor_visual_indices(anchors, keep, image, probe["probe_positions"], probe["visual_topk_indices"],
                                          top_k=k, sink_tokens=sinks)
    a, kept = anchors[0].tolist(), keep[0].tolist()
    image_rows = image[0].nonzero().flatten().cpu()
    native_cpu = native[0].cpu()
    counts = (native_cpu >= 0).sum(-1).tolist()
    entries = {}
    expected = torch.full_like(native.cpu(), -1)
    for j, (anchor, valid, count) in enumerate(zip(a, kept, counts, strict=True)):
        if not valid or anchor == 0:
            continue
        eligible = image_rows[image_rows < anchor]
        n_sink = min(sinks, len(eligible))
        if not n_sink <= count <= len(eligible) or not torch.equal(native_cpu[j, :n_sink], eligible[:n_sink]):
            raise ValueError("native route differs from its visible sink set or image budget")
        if anchor not in entries:
            g = torch.Generator().manual_seed(_seed(seed, sample_id, anchor))
            permutation = torch.randperm(len(eligible) - n_sink, generator=g)
            selected = torch.cat((eligible[:n_sink], eligible[n_sink:][permutation[:count - n_sink]])).sort().values
            entries[anchor] = selected
        expected[0, j, :count] = entries[anchor]
    # Replay the control through the ordinary trainer/selector, using a synthetic
    # ranking at each distinct anchor's immediate predecessor. It contains only
    # that anchor's matched control rows, and never uses target logits or scores.
    width = probe["visual_topk_indices"].size(-1)
    sorted_anchors = sorted(entries)
    p = torch.tensor(sorted_anchors, dtype=torch.long, device=anchors.device).view(1, -1) - 1
    ranks = torch.full((1, len(sorted_anchors), width), -1, dtype=torch.long)
    for i, anchor in enumerate(sorted_anchors):
        selected = entries[anchor]
        ranks[0, i, :len(selected)] = selected
    control_probe = {"probe_positions": p, "visual_topk_indices": ranks.to(anchors.device)}
    replay = select_anchor_visual_indices(anchors, keep, image, p, control_probe["visual_topk_indices"], top_k=k,
                                          sink_tokens=sinks)
    if not torch.equal(replay.cpu(), expected) or not torch.equal((native >= 0).sum(-1), (replay >= 0).sum(-1)):
        raise RuntimeError("uniform control did not replay the exact per-anchor matched budget")
    return dict(proxy_routes=native, uniform_routes=replay, uniform_probe=control_probe)


def _validate_probe(image, probe):
    pos, ranks = probe["probe_positions"], probe["visual_topk_indices"]
    if (pos.ndim != 2 or pos.size(0) != 1 or ranks.ndim != 3 or ranks.shape[:2] != pos.shape or
            image.ndim != 2 or image.size(0) != 1 or ranks.dtype not in (torch.int32, torch.int64)
            or pos.dtype not in (torch.int32, torch.int64)):
        raise ValueError("expected one captured sample with integer [1,P] probe positions and [1,P,W] ranked indices")
    seq = image.size(1)
    if not seq or (pos < -1).any() or (pos >= seq).any() or (ranks < -1).any() or (ranks >= seq).any():
        raise ValueError("captured visual probe indices or query positions fall outside the feature row")
    ordered = torch.where(pos < 0, seq, pos)
    if (ordered[:, 1:] < ordered[:, :-1]).any():
        raise ValueError("captured probe query positions must be chronological with trailing padding")
    valid = ranks >= 0
    is_image = image.gather(1, ranks.clamp_min(0).long().flatten(1)).reshape_as(ranks)
    if (valid & (~is_image | (ranks > pos[..., None]))).any():
        raise ValueError("a captured causal rank points to text or to an image after its probe query")


def _counts(out):
    pc, pn = out.pos_correct.long().tolist(), out.pos_count.long().tolist()
    blocks, plus = int(out.valid_blocks), int(out.accept_len_sum)
    return dict(valid_tokens=int(out.valid_tokens), correct_tokens=int(out.correct_tokens), valid_blocks=blocks,
                slot0_correct=pc[0], slot0_count=pn[0], slot_correct=pc, slot_count=pn,
                prefix_with_bonus_sum=plus, prefix_draft_sum=plus - blocks,
                prefix_draft_per_valid_block=(plus - blocks) / blocks if blocks else None,
                slot0_accuracy=pc[0] / pn[0] if pn[0] else None)


@torch.inference_mode()
def read_sample(module, batch, table, *, ks, sinks, seed, sample_id, warmup, repeats):
    a, keep = table
    image, device = batch["image_mask"], a.device
    probe = {name: batch[name] for name in ("probe_positions", "visual_topk_indices")}
    _validate_probe(image, probe)
    rank_width = probe["visual_topk_indices"].size(-1)
    prefix = torch.nn.functional.pad(image.cumsum(1), (1, 0))
    full_counts = torch.where(keep, prefix.gather(1, a.clamp(0, image.size(1))), 0)
    arms = {"full": (0, 0, None)}
    def geometry(counts, routes=None):
        rows = int(counts.sum())
        return dict(visual_rows=rows, visual_pairs_per_query_head_per_layer=rows * module.block_size,
                    unique_visual_context_rows=(int(full_counts.max()) if routes is None else routes[routes >= 0].unique().numel()),
                    kept_anchors_retaining_all_visible_rows=int(((counts == full_counts) & keep).sum()),
                    visual_rows_per_anchor=counts[0].tolist(), route_sha256=_digest(routes) if routes is not None else None,
                    raw=[])
    records = {"full": geometry(full_counts)}
    unavailable = {}
    for k in ks:
        if k > rank_width:
            unavailable[str(k)] = f"capture width {rank_width}"
            continue
        n_sink = min(k, sinks)
        plan = plan_budget(a, keep, image, probe, k=k, sinks=n_sink, seed=seed, sample_id=sample_id)
        for method, metadata in (("uniform", plan["uniform_probe"]), ("proxy", probe)):
            name = f"{method}_k{k}"
            routes = plan[method + "_routes"]
            arms[name] = (k, n_sink, metadata)
            records[name] = geometry((routes >= 0).sum(-1), routes)
            records[name]["sink_tokens"] = n_sink
            records[name]["selector_query_rows"] = metadata["probe_positions"].size(1)
            records[name]["selector_rank_width"] = metadata["visual_topk_indices"].size(-1)
    previous = module.visual_top_k, module.visual_sink_tokens
    names = list(arms)
    start_order = _seed(seed, sample_id, -1) % len(names)
    orders = []
    try:
        for repeat in range(-warmup, repeats):
            shift = (start_order + repeat) % len(names)
            order = names[shift:] + names[:shift]
            if repeat >= 0:
                orders.append(order)
            for name in order:
                module.visual_top_k, module.visual_sink_tokens, metadata = arms[name]
                runtime.synchronize(device)
                runtime.reset_peak_memory_stats(device)
                baseline = runtime.memory_allocated(device)
                start = time.perf_counter()
                out = module(input_ids=batch["input_ids"], hidden_states=batch["hidden"], image_mask=image,
                             loss_mask=batch["loss_mask"], multimodal_position_ids=batch["position3"],
                             anchor_table=table, visual_probe=metadata)
                runtime.synchronize(device)
                wall = (time.perf_counter() - start) * 1000
                if repeat >= 0:
                    records[name]["raw"].append(dict(wall_ms=wall, baseline_allocated_bytes=baseline,
                                                     peak_allocated_bytes=runtime.max_memory_allocated(device)))
                if repeat == 0:
                    records[name]["metrics"] = _counts(out)
                    records[name]["backbone_rows"] = module.last_workload.get("backbone_rows")
                    if metadata is not None and module.last_workload["routed_visual_rows"] != records[name]["visual_rows"]:
                        raise RuntimeError("trainer's executed visual count differs from the replayed route")
                del out
    finally:
        module.visual_top_k, module.visual_sink_tokens = previous
    for name, record in records.items():
        m = record["metrics"]
        for field in ("valid_blocks", "valid_tokens", "slot_count"):
            if m[field] != records["full"]["metrics"][field]:
                raise RuntimeError(f"{name} changed the fixed anchor or supervision denominator {field}")
        record["median_forward_ms"] = statistics.median(x["wall_ms"] for x in record["raw"])
    return dict(sample_id=sample_id, sequence_length=image.size(1), feature_visual_rows=int(image.sum()),
                anchors=a[0].tolist(), keep=keep[0].tolist(), capture_width=rank_width,
                probe_queries=int((probe["probe_positions"] >= 0).sum()), unavailable_k=unavailable, arms=records,
                measured_orders=orders)


def summarize(samples):
    names = list(dict.fromkeys(name for sample in samples for name in sample["arms"]))
    arms = {}
    for name in names:
        rows = [sample["arms"][name] for sample in samples if name in sample["arms"]]
        counts = {k: sum(row["metrics"][k] for row in rows) for k in
                  ("valid_tokens", "correct_tokens", "valid_blocks", "slot0_correct", "slot0_count", "prefix_draft_sum")}
        timings = [r for row in rows for r in row["raw"]]
        peaks = [r["peak_allocated_bytes"] for r in timings if r["peak_allocated_bytes"] is not None]
        arms[name] = dict(samples=len(rows), **counts, prefix_draft_per_valid_block=(counts["prefix_draft_sum"] /
                          counts["valid_blocks"] if counts["valid_blocks"] else None),
                          slot0_accuracy=counts["slot0_correct"] / counts["slot0_count"] if counts["slot0_count"] else None,
                          visual_rows=sum(x["visual_rows"] for x in rows),
                          visual_pairs_per_query_head_per_layer=sum(x["visual_pairs_per_query_head_per_layer"] for x in rows),
                          median_forward_ms=statistics.median(r["wall_ms"] for r in timings),
                          peak_allocated_bytes=max(peaks, default=None))
    paired = {}
    for name in names:
        if not name.startswith("proxy_k"):
            continue
        k = name.split("_k", 1)[1]
        uniform = f"uniform_k{k}"
        rows = [s for s in samples if name in s["arms"] and uniform in s["arms"]]
        blocks = sum(s["arms"][name]["metrics"]["valid_blocks"] for s in rows)
        pair = dict(samples=len(rows), valid_blocks=blocks)
        for comp, other in (("uniform", uniform), ("full", "full")):
            diff = sum(s["arms"][name]["metrics"]["prefix_draft_sum"] - s["arms"][other]["metrics"]["prefix_draft_sum"] for s in rows)
            pair[f"proxy_minus_{comp}_prefix_per_valid_block"] = diff / blocks if blocks else None
        paired[k] = pair
    return dict(arms=arms, paired=paired)


def _load_inputs(args, cfg):
    from vlm_dflash.algorithms import get_algorithm
    from vlm_dflash.algorithms.registry import algorithm_name
    from vlm_dflash.dflash.features import FeatureDataset, capture_layer_layout
    from vlm_dflash.objectives import resolve_recipe
    from vlm_dflash.provenance import assert_identity, assert_source_identity, identity_from_contract
    from vlm_dflash.utils import sha256_file, sha256_json

    contract = json.loads(args.contract.read_text())
    dataset = FeatureDataset(args.features)
    identity = identity_from_contract(contract)
    manifest = dataset.store.manifest
    assert_source_identity(identity, manifest["identity"], "routing readout features")
    probe_meta = manifest.get("visual_probe")
    if (not probe_meta or probe_meta.get("format") != "vlm-dflash-qwen3vl-visual-probe-v1"
            or probe_meta["fingerprint"] != sha256_json({k: v for k, v in probe_meta.items() if k != "fingerprint"})):
        raise ValueError("feature store lacks a valid Qwen3-VL single-pass probe manifest")
    for field in ("model_fingerprint", "processor_fingerprint"):
        if probe_meta.get(field) and probe_meta[field] != identity[field]:
            raise ValueError(f"probe manifest {field} differs from the contract")
    digest = sha256_file(args.checkpoint)
    if digest != PUBLIC_SHA:
        raise ValueError(f"expected the published Qwen3-VL-8B DFlash step-75000 checkpoint, got {digest}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    name = algorithm_name(cfg.get("algorithm"))
    recipe = resolve_recipe(cfg, name)
    if ckpt.get("algorithm") != "dflash" or name != "dflash" or (recipe and recipe.name != "controlled_ce"):
        raise ValueError("the routing readout requires fixed-anchor DFlash controlled CE")
    assert_identity(identity, ckpt["identity"], "routing readout checkpoint")
    head = torch.load(args.features / "target_head.pt", map_location="cpu", mmap=True, weights_only=False)
    if head["model_fingerprint"] != identity["model_fingerprint"]:
        raise ValueError("feature head and target model fingerprints differ")
    if contract.get("head", {}).get("tie_word_embeddings") is False and head.get("lm_head") is None:
        raise ValueError("untied target requires its captured vocabulary head")
    if int(cfg["drafter"]["mask_token_id"]) != identity["mask_token_id"]:
        raise ValueError("configured mask token differs from the checkpoint contract")
    alg = get_algorithm(name)
    config = alg.build_draft_config(contract, cfg)
    module = alg.build_trainer_module(config, contract, cfg, head["embed_tokens"], head.get("lm_head"))
    module.configure_feature_layout(*capture_layer_layout(manifest, contract["text"]["hidden_size"]))
    module.draft_model.load_state_dict(ckpt["model"], strict=True)
    return contract, dataset, module, digest


def _place_module(module, device, dtype):
    if any(m.weight.dtype != dtype for m in (module.embed_tokens, module.lm_head)):
        raise ValueError("frozen embedding/head dtype differs from train.draft_dtype")
    module.to(device).eval()
    module.draft_model.to(dtype)
    # The trainer keeps frozen target weights out of its registered modules for DDP.
    tied = module.lm_head.weight is module.embed_tokens.weight
    module.embed_tokens.to(device)
    if tied:
        module.lm_head.weight = module.embed_tokens.weight
    else:
        module.lm_head.to(device)


def _sample_batch(item, image_token, block, device):
    from vlm_dflash.dflash.features import collate_features
    collated = collate_features([item], image_token)
    # Replaying one sample at a time should not discard a short answer simply
    # because it was unbatched. All extra physical rows have zero supervision
    # and sit to the right of every anchor; no visual/context row is exposed.
    pad = block - 1
    batch = {}
    for name in ("input_ids", "loss_mask", "image_mask", "hidden", "position3"):
        widths = (0, 0, 0, pad) if name == "hidden" else (0, pad)
        batch[name] = torch.nn.functional.pad(collated[name], widths).to(device)
    for name in ("probe_positions", "visual_topk_indices"):
        batch[name] = collated[name].to(device)
    return batch


def main(argv=None):
    from vlm_dflash.config import apply_overrides, load_config, validate_runtime_config
    from vlm_dflash.dflash.features import offline_feature_digest
    from vlm_dflash.dflash.trainer_core import NoValidAnchorsError
    from vlm_dflash.utils import sha256_file

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "contract", "features", "checkpoint", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", help="use this device instead of train.device")
    p.add_argument("--limit", "--samples", type=int, default=16, help="feature rows to inspect, zero for all")
    p.add_argument("--k", type=int, nargs="+", default=[16, 32, 64, 128])
    p.add_argument("--sink-tokens", type=int, default=4)
    p.add_argument("--max-anchors", "--anchors", type=int, help="override drafter.num_anchors")
    p.add_argument("--warmup", type=int, default=1, help="warmup forwards for each sample and arm")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-label", default="supplied feature store")
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args(argv)
    if (args.limit < 0 or args.sink_tokens < 0 or args.warmup < 0 or args.repeats < 1 or min(args.k) < 1
            or len(set(args.k)) != len(args.k) or (args.max_anchors is not None and args.max_anchors < 1)):
        p.error("invalid sample, anchor, K, sink, warmup or repetition count")
    cfg = apply_overrides(load_config(args.config), args.set)
    train = cfg["train"]
    train["feature_mode"] = "offline"
    if args.device:
        train["device"] = args.device
    cfg["drafter"].update(attention_backend="vela_attn", vela_backward="atomic", visual_top_k=0,
                          visual_sink_tokens=0, visual_loss_lambda=0.)
    if args.max_anchors:
        cfg["drafter"]["num_anchors"] = args.max_anchors
    validate_runtime_config(cfg, require_devices=True)
    device = torch.device(train.get("device", "cuda:0"))
    runtime.seed_all(args.seed, device)
    contract, dataset, module, checkpoint_digest = _load_inputs(args, cfg)
    gc.collect()
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[train.get("draft_dtype", "bfloat16")]
    _place_module(module, device, dtype)
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed)).tolist()
    if args.limit:
        order = order[:args.limit]
    data = dataset.store.manifest
    report = dict(scope="reference-conditioned fixed-checkpoint DFlash validation forwards on captured feature rows",
                  definitions=dict(prefix_draft_sum="consecutive matching supervised draft tokens, excludes the guaranteed bonus",
                                   slot0="first proposed token after the known anchor", visual_rows="sum of visible image rows over kept anchors",
                                   visual_pairs_per_query_head_per_layer="visual rows times the draft block size",
                                   timing="synchronized trainer forward including native route selection and head/loss metrics; feature I/O, anchor draw, uniform ranking preparation and route audit are outside timing",
                                   uniform="seeded uniform sampling without replacement over strict pre-anchor visual rows after fixed sinks; matched to the actual proxy count at each anchor",
                                   anchors="one draw per sample among supervised known anchors with a supervised next slot; masked right padding preserves partial tail blocks"),
                  split_label=args.split_label, config=cfg, ks=args.k, seed=args.seed, requested_sinks=args.sink_tokens,
                  warmup=args.warmup, repeats=args.repeats, inspected_dataset_indices=order,
                  public_checkpoint="khazic/veladraft-qwen3vl8b-200k-dflash, step 75000", checkpoint_sha256=checkpoint_digest,
                  contract_sha256=sha256_file(args.contract), feature_digest=offline_feature_digest(args.features),
                  probe_manifest=data["visual_probe"], execution=module.execution_switches(), torch=str(torch.__version__),
                  device=str(device), device_name=runtime.device_name(device), dtype=str(dtype),
                  source_sha256={s: sha256_file(ROOT / s) for s in ("scripts/benchmark_visual_routing_readout.py",
                       "vlm_dflash/dflash/trainer_core.py", "vlm_dflash/dflash/anchor_execution.py", "vlm_dflash/dflash/visual_routing.py",
                       "vlm_dflash/dflash/tri_attention.py", "vlm_dflash/dflash/_tri_attention_triton.py")},
                  samples=[], skipped=[], complete=False)
    path = args.out if args.out.suffix == ".json" else args.out / "result.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    def save():
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
    save()
    for idx in order:
        item = dataset[idx]
        sample_id = item["sample_id"]
        batch = _sample_batch(item, int(contract["tokens"]["image_token_id"]), module.block_size, device)
        eligible = torch.zeros_like(batch["loss_mask"])
        eligible[:, :-1] = (batch["loss_mask"][:, :-1] > .5) & (batch["loss_mask"][:, 1:] > .5)
        runtime.seed_all(_seed(args.seed, sample_id, -2) % (2 ** 31), device)
        try:
            table = module._sample_anchor_positions(batch["input_ids"].size(1), eligible, device)
        except NoValidAnchorsError:
            report["skipped"].append(dict(dataset_index=idx, sample_id=sample_id, reason="no supervised known anchor with a supervised next slot"))
            save()
            continue
        row = read_sample(module, batch, table, ks=args.k, sinks=args.sink_tokens, seed=args.seed, sample_id=sample_id,
                          warmup=args.warmup, repeats=args.repeats)
        row.update(dataset_index=idx, original_sequence_length=int(item["input_ids"].numel()))
        report["samples"].append(row)
        report["summary"] = summarize(report["samples"])
        save()
        print(f"routing readout {len(report['samples'])}/{len(order)}: {sample_id}, {int(table[1].sum())} anchors", flush=True)
    report["complete"] = True
    report["readout_status"] = "measured" if report["samples"] else "no usable supervised anchors"
    report["summary"] = summarize(report["samples"])
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
