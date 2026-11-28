#!/usr/bin/env python3
"""Paired, fixed-checkpoint DFlash diagnostic for a two-stage visual gradient estimator."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vlm_dflash import runtime
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.config import apply_overrides, load_config, validate_runtime_config
from vlm_dflash.dflash.decay_loss import DFlashDecayLoss
from vlm_dflash.dflash.features import FeatureDataset, capture_layer_layout, collate_features, offline_feature_digest
from vlm_dflash.dflash.train import _make_optimizer_and_scheduler
from vlm_dflash.dflash.trainer_core import NoValidAnchorsError
from vlm_dflash.provenance import assert_identity, assert_source_identity, identity_from_contract
from vlm_dflash.utils import sha256_file

BETA2 = .95
EPS = 1e-8


def quarter_context(image, position3, lengths):
    """Return original indices for every text token and each image's stride-2 H/W subgrid."""
    device = image.device
    image, position3 = image.cpu(), position3.cpu()
    rows = []
    for row, length in enumerate(lengths.tolist()):
        visual = image[row, :length]
        selected = ~visual
        boundaries = torch.nn.functional.pad(visual.to(torch.int8), (1, 1)).diff()
        starts = (boundaries == 1).nonzero().flatten().tolist()
        ends = (boundaries == -1).nonzero().flatten().tolist()
        for start, end in zip(starts, ends):
            hw = position3[1:, row, start:end]
            selected[start:end] = ((hw - hw.amin(1, keepdim=True)) % 2 == 0).all(0)
        rows.append(selected.nonzero().flatten())
    return pad_sequence(rows, batch_first=True, padding_value=-1).to(device)


def draw_corrections(anchors, keep, has_image, image_fraction, anchor_fraction, rng):
    """Uniform without replacement in each stage. Record the actual finite-population marginals."""
    if anchors.ndim != 2 or keep.shape != anchors.shape or has_image.shape != (anchors.size(0),):
        raise ValueError("anchor/keep/image shapes do not describe the same logical batch")
    if not 0 < image_fraction <= 1 or not 0 < anchor_fraction <= 1:
        raise ValueError("image and anchor fractions must be in (0, 1]")
    anchors, keep, has_image = anchors.cpu(), keep.cpu(), has_image.cpu()
    eligible = (keep.any(1) & has_image).nonzero().flatten().tolist()
    n_image = math.ceil(len(eligible) * image_fraction)
    p_image = n_image / len(eligible) if eligible else 0.
    sample = set(rng.sample(eligible, n_image))
    selected, conditionals = [], {}
    for row in eligible:
        slots = keep[row].nonzero().flatten().tolist()
        k = math.ceil(len(slots) * anchor_fraction)
        probability = k / len(slots)
        conditionals[row] = probability
        if row in sample:
            chosen = sorted(rng.sample(slots, k))
            selected.append(dict(row=row, n_anchors=len(slots), k=k, slots=chosen,
                                 anchors=anchors[row, chosen].tolist(), p_anchor=probability,
                                 p_joint=p_image * probability))
    return dict(eligible_rows=eligible, selected=selected, p_image=p_image,
                p_anchor_by_eligible_row=conditionals)


class FixedMean(DFlashDecayLoss):
    """Run the standard native-dtype reducer with the original logical-batch denominator."""
    def __init__(self, standard, denominator, anchor_weights=None):
        super().__init__(loss_gamma=standard.loss_gamma, normalize="tokens",
                         first_slot=standard.first_slot, weight_dtype=standard.weight_dtype)
        self.denominator = denominator
        self.anchor_weights = anchor_weights

    def _reduce(self, token_nll, block_mask, num_tokens, block_size, *args, **kwargs):
        if self.anchor_weights is not None:
            signed = self.anchor_weights.repeat_interleave(block_size - self.first_slot, dim=1)
            block_mask = block_mask * signed
        result = super()._reduce(token_nll, block_mask, num_tokens, block_size, *args, **kwargs)
        loss = result.total_loss / self.denominator
        return result._replace(total_loss=loss, dllm_loss=loss.detach())


def logical_denominator(module, batch, table):
    """Use the dtype, weight order, padding mask, and epsilon of the shipped scalar CE."""
    anchors, keep = table
    _, _, mask = module._build_block_targets(batch["input_ids"], batch["loss_mask"], anchors,
                                              keep, batch["input_ids"].size(1))
    mask = mask[:, :, module.first_supervised_slot:].reshape(anchors.size(0), -1)
    dtype = torch.float32 if module.loss_fn.weight_dtype == "fp32" else module.lm_head.weight.dtype
    weights = module.loss_fn._decay_weights(mask.size(1), module.block_size, mask.device, dtype)
    return (mask.to(dtype) * weights).sum() + 1e-6


def correction_batch(batch, table, cheap, group, block_size):
    device = table[0].device
    indices = torch.tensor([row["row"] for row in group], device=device)
    anchors = [table[0][row["row"], row["slots"]] for row in group]
    table = (pad_sequence(anchors, batch_first=True),
             pad_sequence([torch.ones_like(a, dtype=torch.bool) for a in anchors], batch_first=True))
    lengths = batch["lengths"][indices.cpu()]
    seq = max(int(lengths.max()), int(table[0].max()) + block_size)
    subset = {k: batch[k][indices, :seq] for k in ("input_ids", "image_mask", "loss_mask", "hidden")}
    subset["position3"] = batch["position3"][:, indices, :seq]
    subset["lengths"] = lengths
    if cheap is None:
        return subset, table, None
    cheap = cheap.index_select(0, indices)
    width = int((cheap >= 0).sum(1).max())
    return subset, table, cheap[:, :width]


class ControlAdamW:
    """Apply each accumulated FP32 gradient to one set of FP32 master weights."""

    def __init__(self, module, train, device):
        self.device = device
        self.draft = [p for p in module.draft_model.parameters() if p.requires_grad]
        self.masters = [p.detach().float().clone().requires_grad_(True) for p in self.draft]
        self.sizes = [p.numel() for p in self.masters]
        self.optimizer, _ = _make_optimizer_and_scheduler(self.masters, {**train, "warmup_ratio": 0.}, 1, device)

    @torch.no_grad()
    def step(self, gradient, active, clip):
        for p, g, connected in zip(self.masters, gradient.split(self.sizes), active):
            p.grad = g.view_as(p) if connected else None
        norm = torch.nn.utils.clip_grad_norm_(self.masters, clip)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        for draft, master in zip(self.draft, self.masters):
            draft.copy_(master)
        return norm


class AdamReplay(ControlAdamW):
    """Keep exactly one arm's moments on the accelerator during a fixed-weight update."""

    def __init__(self, module, train, device):
        super().__init__(module, {**train, "lr": 0.}, device)
        self.host = {}

    def load(self, arm):
        saved = self.host.get(arm)
        if saved is None:
            self.m, self.v = (torch.zeros(sum(self.sizes), device=self.device) for _ in range(2))
            steps = [0.] * len(self.masters)
        else:
            self.m, self.v = (value.to(self.device) for value in saved[:2])
            steps = saved[2]
        step_device = self.device if self.optimizer.defaults.get("fused") else "cpu"
        for p, m, v, step in zip(self.masters, self.m.split(self.sizes), self.v.split(self.sizes), steps):
            self.optimizer.state[p] = dict(step=torch.tensor(step, device=step_device),
                                           exp_avg=m.view_as(p), exp_avg_sq=v.view_as(p))

    def save(self, arm):
        steps = [float(self.optimizer.state[p]["step"]) for p in self.masters]
        self.optimizer.state.clear()
        if arm in self.host:
            m, v, _ = self.host[arm]
            m.copy_(self.m)
            v.copy_(self.v)
        else:
            m, v = self.m.cpu(), self.v.cpu()
        self.host[arm] = (m, v, steps)
        del self.m, self.v
        return v


def run_arm(module, batch, table, arm, clip, draw=None, *, rng=None, fractions=(.5, .5), adam=None,
            return_gradient=True, merge_cheap_passes=False):
    """Run fresh forwards/backwards for one arm, including the cheap base inside every HT timing."""
    device = batch["input_ids"].device
    params = [p for p in module.draft_model.parameters() if p.requires_grad]
    sizes = [p.numel() for p in params]
    standard = module.loss_fn
    if arm not in {"full", "cheap", "ht"}:
        raise ValueError(f"unknown control arm {arm}")
    if merge_cheap_passes and arm != "ht":
        raise ValueError("Merging cheap passes is supported only in the HT arm.")
    if arm != "ht":
        denom = logical_denominator(module, batch, table)  # reporting only; native CE computes its own
    runtime.synchronize(device)
    runtime.reset_peak_memory_stats(device)
    baseline = runtime.memory_allocated(device)
    start = time.perf_counter()
    gradient = None
    active = [False] * len(params)
    stages = []

    def backward(label, data, frozen, context, coefficient=1.):
        nonlocal gradient
        stage_start = time.perf_counter()
        out = module(input_ids=data["input_ids"], hidden_states=data["hidden"], loss_mask=data["loss_mask"],
                     image_mask=data["image_mask"], multimodal_position_ids=data["position3"],
                     anchor_table=frozen, context_indices=context)
        out.loss.backward()
        if gradient is None:
            gradient = torch.empty(sum(sizes), dtype=torch.float32, device=device)
        for i, (p, dest) in enumerate(zip(params, gradient.split(sizes))):
            if not stages:
                if p.grad is None:
                    dest.zero_()
                else:
                    dest.copy_(p.grad.reshape(-1))
            elif p.grad is not None:
                dest.add_(p.grad.reshape(-1), alpha=coefficient)
            active[i] |= p.grad is not None
            p.grad = None
        runtime.synchronize(device)
        stages.append(dict(name=label, coefficient=coefficient, loss=float(out.loss.detach()),
                           seconds=time.perf_counter() - stage_start, anchors=int(frozen[1].sum()),
                           physical_context_width=(data["input_ids"] if context is None else context).size(1),
                           **module.last_workload))

    try:
        cheap, quarter_seconds = None, 0.
        if arm != "full":
            quarter_start = time.perf_counter()
            cheap = quarter_context(batch["image_mask"], batch["position3"], batch["lengths"])
            runtime.synchronize(device)
            quarter_seconds = time.perf_counter() - quarter_start
        if arm == "ht":
            denom = logical_denominator(module, batch, table)
            if draw is None:
                draw = draw_corrections(*table, batch["image_mask"].any(1), *fractions, rng)
        merged = merge_cheap_passes and bool(draw["selected"])
        base = "full_all" if arm == "full" else "cheap_all"
        if merged:
            # Linearity moves the negative cheap residual into the base loss.
            # Keep the supervision mask for scoring and weight only its reduction.
            weights = torch.ones_like(table[0], dtype=torch.float32)
            for row in draw["selected"]:
                weights[row["row"], row["slots"]] = 1. - 1. / row["p_joint"]
            module.loss_fn = FixedMean(standard, denom, anchor_weights=weights)
            base = "cheap_all_with_correction"
        backward(base, batch, table, cheap)
        if arm == "ht":
            # Weight after each native backward in FP32. Equal inclusion probabilities
            # can share one physical call without rounding 1/pi into a BF16 slot mask.
            groups = defaultdict(list)
            for row in draw["selected"]:
                groups[row["p_joint"]].append(row)
            module.loss_fn = FixedMean(standard, denom)
            for probability, group in groups.items():
                sub, selected, ctx = correction_batch(batch, table, None if merged else cheap, group, module.block_size)
                backward("full_correction", sub, selected, None, 1. / probability)
                if not merged:
                    backward("cheap_correction", sub, selected, ctx, -1. / probability)
                del sub, selected, ctx
    finally:
        module.loss_fn = standard
        module.draft_model.zero_grad(set_to_none=True)
    runtime.synchronize(device)
    grad_end = time.perf_counter()
    if adam is None:
        norm = torch.linalg.vector_norm(gradient)
        gradient.mul_((clip / (norm + 1e-6)).clamp(max=1.))
    else:
        norm = adam.step(gradient, active, clip)
    runtime.synchronize(device)
    end = time.perf_counter()
    peak = runtime.max_memory_allocated(device)
    norm = float(norm)
    if not math.isfinite(norm) or not all(math.isfinite(x["loss"]) for x in stages):
        raise FloatingPointError("nonfinite DFlash gradient or loss")
    record = dict(loss=sum(s["coefficient"] * s["loss"] for s in stages), stages=stages,
                  logical_decay_denominator=float(denom), preclip_norm=norm,
                  clip_scale=min(1., clip / (norm + 1e-6)), clipped=norm > clip,
                  quarter_context_wall_s=quarter_seconds,
                  wall_s=end - start, gradient_wall_s=grad_end - start, clip_optimizer_wall_s=end - grad_end,
                  allocated_at_start_bytes=baseline, peak_allocated_bytes=peak,
                  peak_above_start_bytes=None if peak is None else peak - baseline)
    if cheap is not None:
        safe = cheap.clamp_min(0)
        record["cheap_visual_tokens"] = (batch["image_mask"].gather(1, safe) & (cheap >= 0)).sum(1).tolist()
        record["cheap_context_tokens"] = (cheap >= 0).sum(1).tolist()
    if draw is not None:
        record["draw"] = draw
    return gradient.cpu() if return_gradient else None, record


def compare_gradients(full, other, full_scale, other_scale, v_full, v_other, step):
    """Exact coordinate coverage with bounded host temporaries; inputs are post-clip gradients."""
    totals = defaultdict(float)
    def square(x):
        return float(torch.dot(x, x))
    for f, c, vf, vc in zip(*(t.split(1 << 20) for t in (full, other, v_full, v_other))):
        totals["f_post"] += square(f)
        totals["c_post"] += square(c)
        totals["dot"] += float(torch.dot(f, c))
        totals["post_diff"] += square(c - f)
        totals["pre_diff"] += square(c / other_scale - f / full_scale)
        vf, vc = vf / (1 - BETA2 ** step), vc / (1 - BETA2 ** step)
        totals["vf"] += square(vf)
        totals["v_diff"] += square(vc - vf)
        totals["v_mean"] += float(vc.sum(dtype=torch.float64))
        df, dc = vf.sqrt().add_(EPS), vc.sqrt().add_(EPS)
        totals["df"] += square(df)
        totals["d_diff"] += square(dc - df)
        totals["d_mean"] += float(dc.sum(dtype=torch.float64))
    def relative(delta, norm):
        return math.sqrt(delta / norm) if norm > 0 else None
    length = full.numel()
    normalizer = math.sqrt(totals["f_post"] * totals["c_post"])
    return dict(preclip_relative_l2=relative(totals["pre_diff"], totals["f_post"] / full_scale**2),
                postclip_relative_l2=relative(totals["post_diff"], totals["f_post"]),
                postclip_cosine=(totals["dot"] / normalizer if normalizer else None),
                vhat_relative_l2=relative(totals["v_diff"], totals["vf"]),
                vhat_mean=totals["v_mean"] / length,
                adam_denominator_relative_l2=relative(totals["d_diff"], totals["df"]),
                adam_denominator_mean=totals["d_mean"] / length)


def load_sources(args, cfg, *, include_parent_step=False):
    contract = json.loads(args.contract.read_text())
    dataset = FeatureDataset(args.features)
    identity = identity_from_contract(contract)
    assert_source_identity(identity, dataset.store.manifest["identity"], "control features")
    ckpt = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    if ckpt.get("algorithm") != "dflash":
        raise ValueError("a DFlash weights checkpoint is required")
    assert_identity(identity, ckpt["identity"], "control checkpoint")
    head = torch.load(args.features / "target_head.pt", map_location="cpu", mmap=True, weights_only=False)
    if head["model_fingerprint"] != identity["model_fingerprint"]:
        raise ValueError("captured target head fingerprint differs from the contract")
    if contract.get("head", {}).get("tie_word_embeddings") is False and head.get("lm_head") is None:
        raise ValueError("untied target requires a separate captured output head")
    if int(cfg["drafter"]["mask_token_id"]) != identity["mask_token_id"]:
        raise ValueError("configured draft mask token differs from the checkpoint contract")
    algorithm = get_algorithm("dflash")
    config = algorithm.build_draft_config(contract, cfg)
    module = algorithm.build_trainer_module(config, contract, cfg, head["embed_tokens"], head.get("lm_head"))
    module.configure_feature_layout(*capture_layer_layout(dataset.store.manifest, contract["text"]["hidden_size"]))
    module.draft_model.load_state_dict(ckpt["model"], strict=True)
    if (module._recipe_active() or module.visual_loss_lambda or module.visual_top_k or module.sample_from_anchor
            or not module.draft_model.spatial_rope_enabled or module.draft_model.visual_conditioning_enabled
            or getattr(config, "attention_dropout", 0.)):
        raise ValueError("control requires deterministic, unrouted fixed-anchor spatial DFlash with controlled CE")
    if include_parent_step:
        return contract, dataset, module, ckpt.get("step")
    return contract, dataset, module


def load_control_config(args):
    cfg = apply_overrides(load_config(args.config), args.set)
    train = cfg["train"]
    alg = cfg.get("algorithm", "dflash")
    if (alg.get("name") if isinstance(alg, dict) else alg) != "dflash":
        raise ValueError("select DFlash for this control")
    if int(train.get("grad_accumulation_steps", 1)) != 1:
        raise ValueError("the control measures one logical batch per update; set train.grad_accumulation_steps=1")
    if (train.get("regroup") or {}).get("mode") not in (None, "", "none", "null", "off"):
        raise ValueError("this benchmark controls physical groups; disable train.regroup")
    train.update(feature_mode="offline", seed=args.seed)
    return cfg


def place_module(module, train, device):
    compute_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[train.get("draft_dtype", "bfloat16")]
    if any(x.weight.dtype != compute_dtype for x in (module.embed_tokens, module.lm_head)):
        raise ValueError("frozen target embedding/head dtype differs from train.draft_dtype")
    module.to(device).train()
    module.draft_model.to(compute_dtype)
    module.embed_tokens.to(device)
    module.lm_head.to(device)


def load_batch(dataset, indices, image_token_id, device):
    items = [dataset[i] for i in indices]
    cpu = collate_features(items, image_token_id)
    batch = {k: cpu[k].to(device) for k in ("input_ids", "loss_mask", "hidden", "image_mask", "position3")}
    batch["lengths"] = cpu["lengths"]
    return batch, [item["sample_id"] for item in items]


def worktree_source_digest(*additional_scripts):
    source = hashlib.sha256()
    files = [Path(__file__).resolve(), *additional_scripts, *sorted((ROOT / "vlm_dflash").rglob("*.py"))]
    for file in files:
        source.update(file.relative_to(ROOT).as_posix().encode())
        source.update(file.read_bytes())
    return source.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "features", "contract", "checkpoint", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--updates", type=int, default=8)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--seed", type=int, default=42, help="shared data-order and logical-anchor seed")
    p.add_argument("--draw-seeds", nargs="+", type=int, default=[101, 211], help="independent correction streams")
    p.add_argument("--host-threads", type=int, default=min(8, torch.get_num_threads()),
                   help="CPU intra-op threads, including untimed all-coordinate diagnostics")
    p.add_argument("--image-fraction", type=float, default=.5)
    p.add_argument("--anchor-fraction", type=float, default=.5)
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args(argv)
    if (args.updates < 1 or args.warmup < 0 or args.host_threads < 1 or len(set(args.draw_seeds)) != len(args.draw_seeds)
            or not 0 < args.image_fraction <= 1 or not 0 < args.anchor_fraction <= 1):
        p.error("use positive updates/threads, nonnegative warmup, unique draw seeds, and fractions in (0, 1]")
    torch.set_num_threads(args.host_threads)
    try:
        cfg = load_control_config(args)
    except ValueError as err:
        p.error(str(err))
    train = cfg["train"]
    train["lr"] = 0.
    train["betas"] = [float(train.get("betas", [.9, BETA2])[0]), BETA2]
    validate_runtime_config(cfg, require_devices=True)
    device = torch.device(train.get("device", "cuda:0"))
    runtime.seed_all(args.seed, device)
    contract, dataset, module = load_sources(args, cfg)
    gc.collect()
    try:
        place_module(module, train, device)
    except ValueError as err:
        p.error(str(err))
    adam = AdamReplay(module, train, device)
    args.out.mkdir(parents=True, exist_ok=False)
    batch_size = int(train.get("micro_batch_size", 8))
    clip = float(train.get("max_grad_norm", 1.))
    if not math.isfinite(clip) or clip <= 0:
        p.error("max_grad_norm must be finite and positive")
    rngs = {f"ht_{seed}": random.Random(seed) for seed in args.draw_seeds}
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed)).tolist()
    image_token_id = int(contract["tokens"]["image_token_id"])
    runtime.seed_all(args.seed, device)
    series, skipped = defaultdict(list), []
    step = 0
    with (args.out / "updates.jsonl").open("x", buffering=1) as log:
        for off in range(0, len(order), batch_size):
            indices = order[off:off + batch_size]
            batch, ids = load_batch(dataset, indices, image_token_id, device)
            try:
                table = module._sample_anchor_positions(batch["input_ids"].size(1), batch["loss_mask"], device)
            except NoValidAnchorsError:
                skipped.append(dict(indices=indices, sample_ids=ids, reason="no logical anchors"))
                continue
            step += 1
            row = dict(update=step, warmup=step <= args.warmup, dataset_indices=indices, sample_ids=ids,
                       lengths=batch["lengths"].tolist(), full_visual_tokens=batch["image_mask"].sum(1).tolist(),
                       logical_anchors=[a[k].tolist() for a, k in zip(*table)], arms={})
            mean_gradient = None
            for name in ["full", "cheap", *rngs]:
                adam.load(name)
                g, values = run_arm(module, batch, table, "ht" if name in rngs else name, clip,
                                     rng=rngs.get(name), fractions=(args.image_fraction, args.anchor_fraction), adam=adam)
                v = adam.save(name)
                if name == "full":
                    full, full_v, full_scale = g, v, values["clip_scale"]
                if name in rngs:
                    if mean_gradient is None:
                        mean_gradient = torch.zeros_like(g)
                    mean_gradient.add_(g, alpha=1. / (len(rngs) * values["clip_scale"]))
                values.update(compare_gradients(full, g, full_scale, values["clip_scale"], full_v, v, step))
                row["arms"][name] = values
                if not row["warmup"]:
                    series[name].append(values)
                del g, v
            # Single-draw relative errors measure dispersion, not conditional bias.
            # Also publish the error of this finite draw mean and its sample SD.
            mean_gradient.add_(full, alpha=-1. / full_scale)
            norm = row["arms"]["full"]["preclip_norm"]
            mean_error = float(torch.linalg.vector_norm(mean_gradient)) / norm if norm > 0 else None
            errors = [row["arms"][name]["preclip_relative_l2"] for name in rngs]
            relative_sd = None
            if mean_error is not None and len(rngs) > 1:
                ss = sum(error**2 for error in errors) - len(rngs) * mean_error**2
                relative_sd = math.sqrt(max(0., ss) / (len(rngs) - 1))
            row["draw_mean"] = dict(count=len(rngs), preclip_relative_l2=mean_error,
                                    sample_sd_relative_to_full=relative_sd)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            print(f"fixed-checkpoint control update {step}/{args.warmup + args.updates}", flush=True)
            del batch, full, full_v, mean_gradient
            if step == args.warmup + args.updates:
                break
    if step != args.warmup + args.updates:
        raise ValueError(f"store exhausted after {step} usable batches; reduce --updates or --warmup")
    summary = {}
    for name, rows in series.items():
        summary[name] = {f"mean_{k}": statistics.mean(v) if (v := [r[k] for r in rows if r[k] is not None]) else None
                         for k in ("wall_s", "gradient_wall_s", "clip_optimizer_wall_s", "preclip_relative_l2",
                                   "postclip_cosine", "vhat_relative_l2", "adam_denominator_relative_l2")}
        peaks = [r["peak_allocated_bytes"] for r in rows if r["peak_allocated_bytes"] is not None]
        summary[name].update(clip_frequency=statistics.mean(int(r["clipped"]) for r in rows),
                             peak_allocated_bytes=max(peaks, default=None), measured_batches=len(rows))
    result = dict(summary=summary, seed=args.seed, draw_seeds=args.draw_seeds, host_threads=args.host_threads,
                  image_fraction=args.image_fraction,
                  anchor_fraction=args.anchor_fraction, warmup=args.warmup, updates=args.updates, skipped=skipped,
                  scope="One-device paired offline optimizer diagnostic at the supplied frozen initial checkpoint "
                        "(lr=0). Results describe these measured batches and this implementation.",
                  timing_scope="Synchronized forward, backward, FP32 signed gradient accumulation, clipping, "
                               "AdamW and FP32-master copy. HT includes quarter(all), sampling and each paired "
                               "full/quarter correction. Equal joint probabilities share a physical batch. "
                               "Data loading, common anchor generation, optimizer-state transfers between arms, "
                               "and host diagnostics run outside timed windows. Absolute peaks include the resident "
                               "batch, model, FP32 masters and only the active arm's optimizer state.",
                  moment_scope="Zero-initialized AdamW states per arm include warmup. vhat=v/(1-.95**t); "
                               "effective denominator=sqrt(vhat)+1e-8; relative L2 uses the full-view denominator.",
                  feature_digest=offline_feature_digest(args.features), checkpoint_sha256=sha256_file(args.checkpoint),
                  contract_sha256=sha256_file(args.contract), worktree_source_sha256=worktree_source_digest(),
                  torch=str(torch.__version__), device=str(device), device_name=runtime.device_name(device),
                  config=cfg, execution=module.execution_switches(), attention=module.attention_runtime_report())
    (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
