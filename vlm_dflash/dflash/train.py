"""Shared DFlash draft training for both feature sources.

``feature_mode=offline`` (default) reads captured feature shards and never
loads the target; ``feature_mode=online`` runs the frozen target in the same
process and extracts the same per-sample records live (see
:mod:`vlm_dflash.target.online`). Both modes share the collator, this training
loop, the optimizer/scheduler, checkpointing and the diagnostics; the trained
core (vendored DFlash trainer, AdamW + warmup/cosine) is identical, and both
save a random-init checkpoint (the acceptance baseline), a final checkpoint,
the training log, an overfit sanity run on a tiny subset, and the drafter
visual-dependence check.
"""

from __future__ import annotations

import json
import math
import os
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from ..algorithms import get_algorithm
from .. import runtime
from ..provenance import (
    assert_identity,
    assert_source_identity,
    identity_from_contract,
    record_stage,
)
from ..training_plan import (
    FUSION_PLAN_ALGORITHMS,
    PLAN_VERSION,
    plan_scheme_version,
    training_plan_digest,
)
from ..utils import ensure_dir, log, read_json, set_seed, write_json
from .decay_loss import DFlashDecayLoss
from .features import FeatureDataset, collate_features, offline_feature_digest
from .visual_routing import visual_probe_kwargs
from .regroup import COST_ANCHOR_WEIGHT, SampleStat, plan_groups, row_weights, sample_z_rows


def _make_optimizer_and_scheduler(parameters, train_cfg: dict, total_steps: int, device=None):
    optimizer_kwargs = {}
    foreach = train_cfg.get("optimizer_foreach")
    if foreach is not None:
        optimizer_kwargs["foreach"] = bool(foreach)
    fused = bool(train_cfg.get("optimizer_fused", False))
    if fused:
        if device is None or runtime.device_type(device) != "cuda":
            raise ValueError("train.optimizer_fused=true is supported only on CUDA; use eager AdamW on CPU/NPU.")
        optimizer_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(train_cfg.get("lr", 6e-4)),
        betas=tuple(train_cfg.get("betas", (0.9, 0.95))),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        **optimizer_kwargs,
    )
    warmup_ratio = float(train_cfg.get("warmup_ratio", 0.04))
    min_lr_ratio = float(train_cfg.get("min_lr_ratio", 0.1))
    warmup_steps = max(1, int(warmup_ratio * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def _step_with_master_weights(pairs, optimizer, scheduler, max_grad_norm, *, copy_foreach):
    """Apply the update to FP32 masters and copy them back to the compute weights."""
    sources, destinations = [], []
    for parameter, master in pairs:
        grad = None if parameter.grad is None else parameter.grad.detach()
        if copy_foreach and grad is not None and grad.dtype != master.dtype:
            master.grad = torch.empty_like(grad, dtype=master.dtype)
            sources.append(grad)
            destinations.append(master.grad)
        else:
            master.grad = None if grad is None else grad.float()
        parameter.grad = None
    if sources:
        torch._foreach_copy_(destinations, sources)
        # Gradients in the draft dtype are no longer needed for the update.
        sources.clear()
        destinations.clear()
        del grad
    norm = torch.nn.utils.clip_grad_norm_([master for _, master in pairs], max_grad_norm)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    if copy_foreach:
        draft_weights, master_weights = zip(*pairs, strict=True)
        torch._foreach_copy_(draft_weights, master_weights)
    else:
        for parameter, master in pairs:
            parameter.copy_(master)
    return norm


def compute_total_steps(dataset_len: int, train_cfg: dict, steps: int | None = None) -> int:
    """Planned optimizer steps (mirrors the loop's own loader arithmetic).

    The budget counts ``ceil(len(loader) / accumulation)`` per epoch while the
    loop accumulates micro-batches *across* epoch boundaries; when the loader
    length is not divisible by the accumulation window a run therefore may
    consume slightly more than ``num_epochs`` loader passes to reach the
    budget. The loop's loss normalization is unchanged by this: every
    optimizer step averages exactly ``accumulation`` micro-batches, partial
    tail windows included.
    """
    micro_batch = int(train_cfg.get("micro_batch_size", 8))
    accumulation = max(1, int(train_cfg.get("grad_accumulation_steps", 1)))
    epochs = int(train_cfg.get("num_epochs", 6))
    steps_per_epoch = max(1, math.ceil(math.ceil(dataset_len / micro_batch) / accumulation))
    return steps if steps is not None else steps_per_epoch * epochs


def _clone_tree(value):
    """Recursively detach/clone tensors so a saved state never aliases live buffers."""
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _clone_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_clone_tree(item) for item in value)
    return value


def _reconcile_train_log(log_path: Path, committed_step: int, step_key: str = "step") -> None:
    """Trim ``train_log.jsonl`` back to the checkpoint's committed progress.

    Rows past ``committed_step`` were written after the last resumable
    checkpoint; the resumed run replays exactly those steps, so appending to
    the untouched log would duplicate them (``[1, 2, 3]`` -> ``[1, 2, 3, 3]``).
    Uncommitted rows are preserved as a recovery artifact
    (``train_log.uncommitted.jsonl``) instead of being deleted, and a
    truncated final line from an interrupted write counts as uncommitted too.
    The timing logs use the same rule on their ``stop_step``.
    """
    if not log_path.exists():
        return
    text = log_path.read_text(encoding="utf-8")
    kept: list[str] = []
    uncommitted: list[str] = []
    for raw in text.splitlines(keepends=True):
        if not raw.strip():
            continue
        try:
            step = int(json.loads(raw)[step_key])
        except Exception:
            uncommitted.append(raw if raw.endswith("\n") else raw + "\n")
            continue
        (kept if step <= committed_step else uncommitted).append(
            raw if raw.endswith("\n") else raw + "\n"
        )
    payload = "".join(kept)
    if payload != text:
        tmp_path = log_path.with_name(log_path.name + ".tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(log_path)
    if uncommitted:
        recovery_path = log_path.with_name(log_path.stem + ".uncommitted.jsonl")
        recovery_path.write_text("".join(uncommitted), encoding="utf-8")
        log(
            f"train: reconciled {log_path.name} to committed step {committed_step} "
            f"({len(uncommitted)} uncommitted rows -> {recovery_path.name})"
        )


def _unwrap_subset(dataset):
    """Peel ``Subset`` wrappers so source flags (online main-process guard, resume
    fast-forward) keep working for diagnostics that wrap the training dataset."""
    seen = set()
    while isinstance(dataset, Subset) and id(dataset) not in seen:
        seen.add(id(dataset))
        dataset = dataset.dataset
    return dataset


def gather_train_state(
    module,
    master_parameters,
    optimizer,
    scheduler,
    *,
    step,
    micro_step,
    skipped_batches,
    history,
    steps_total_planned,
    micro_batch_size: int | None = None,
) -> dict:
    """Self-contained resume payload: weights, fp32 masters, optimizer, schedule.

    All tensors are cloned (``.cpu()`` alone does not copy on CPU devices), so
    the returned payload stays valid while training continues past the save.
    ``micro_batch_size`` also records the consumed sample count, which lets a
    fork continue the same data stream under another micro-batch geometry.
    """
    rng_state = runtime.capture_rng_state()
    state = {
        "format": "vlm-dflash-train-state-v1",
        "step": int(step),
        "micro_step": int(micro_step),
        "skipped_no_anchor_batches": int(skipped_batches),
        "steps_total_planned": int(steps_total_planned),
        "model": _clone_tree(module.draft_model.state_dict()),
        "master": _clone_tree(master_parameters),
        "optimizer": _clone_tree(optimizer.state_dict()),
        "scheduler": _clone_tree(scheduler.state_dict()),
        "history": _clone_tree(list(history)),
        # RNG states: anchor sampling consumes the torch RNG, so an exact
        # resume must restore it (otherwise resumed steps diverge from the
        # uninterrupted run even with identical weights).
        # Versioned, portable RNG payload plus the legacy keys. Old checkpoints
        # remain loadable; new ones also restore Python/NumPy and NPU state.
        "rng_state": rng_state,
        "torch_rng_state": rng_state["torch"],
        "cuda_rng_states": rng_state["cuda"],
        "npu_rng_states": rng_state["npu"],
    }
    if micro_batch_size is not None:
        state["micro_batch_size"] = int(micro_batch_size)
        state["consumed_samples"] = (int(micro_step) + int(skipped_batches)) * int(micro_batch_size)
    # Recipe runs record their schedule position so a resume cannot silently
    # cross a stage boundary. The stage is computed from the *committed* step
    # (the same step the resumed run's progress hook will feed the module),
    # not from the module's live index, which still refers to the stage of the
    # step that just finished.
    recipe = getattr(module, "train_recipe", None)
    if recipe is not None:
        state["recipe_stage"] = int(recipe.stage_index(int(step), int(steps_total_planned)))
    return state


class _ReplayIterator:
    """Recorded micro-batches (``mb*.pt``), preloaded and served in order, cycling forever."""

    def __init__(self, directory: Path):
        files = sorted(directory.glob("mb*.pt"))
        if not files:
            raise FileNotFoundError(f"train.feature_replay: no recorded micro-batches in {directory}.")
        self.batches = [torch.load(path, map_location="cpu", weights_only=False) for path in files]
        self.position = 0

    def __iter__(self):
        return self

    def __next__(self):
        batch = self.batches[self.position % len(self.batches)]
        self.position += 1
        return batch


def _expected_recipe_stage(cfg: dict, algorithm_name: str, *, step: int, total_steps: int) -> int | None:
    """The stage a run with ``cfg`` computes at ``step`` (``None`` without a recipe)."""
    from ..objectives import resolve_recipe

    recipe = resolve_recipe(cfg, algorithm_name)
    if recipe is None:
        return None
    return int(recipe.stage_index(int(step), int(total_steps)))


def _regrouped_forward(module, batch, batch_lengths, regroup, *, accumulation, spatial, device):
    """One logical batch executed as planned physical groups (``train.regroup``).

    Mirrors the D1 wave-2 semantics: the frozen anchor table is sampled once per
    logical batch (the same single sampler call the shipped forward would make),
    the planner splits the batch into physical groups, and each group runs
    ``module.forward(anchor_table=..., sample_weights=g_i)`` with the preserved
    per-sample weights of the canonical (single reference batch) objective —
    ``g_i = 1 / Z_batch`` for rows with ``Z_i > 0`` — against a raw weighted-sum
    loss (``normalize="tokens"`` with ``num_tokens=None``). Backprop happens per
    group (``loss / accumulation``, the same factor the shipped loop applies), so
    the optimizer-step cadence and update order stay identical to the shipped
    path. The returned metrics mirror a single shipped forward: additive counters
    are summed and ratios recomputed (accuracy / accept_len must not be averaged
    per group, batches have different valid-token counts).

    Identity bypass (``train.regroup.identity_bypass``, default true): when the
    planned physical layout equals the canonical layout (single group, original
    row order -- e.g. ``canonical`` mode with ``sub_batch >= batch_size``), the
    shipped forward is executed verbatim instead of the machinery path. The
    machinery path differs from shipped only in the loss reduction (fp32
    preserved-weight sum vs bf16 mean) and is mathematically equivalent but
    bf16-numerically distinct; routing identity plans to the shipped path keeps
    the identity control leg bitwise equal to ``regroup=None`` (see the D1 bug
    report #01 / convergence report). Reordered or split plans still take the
    machinery path. ``identity_bypass=false`` restores the legacy machinery
    path for the identity layout (kept as its own control group).
    """
    from .trainer_core import DFlashStepMetrics

    input_ids = batch["input_ids"]
    hidden = batch["hidden"]
    loss_mask = batch["loss_mask"]
    image_mask = batch.get("image_mask")
    position3 = batch.get("position3") if spatial else None
    teacher_hidden = batch.get("final_hidden")
    if batch_lengths is None:
        raise ValueError("train.regroup requires the collated 'lengths' field; batch is missing it.")
    bsz, seq_len = input_ids.shape
    lengths = [int(value) for value in batch_lengths.view(-1).tolist()]
    regroup_stats = regroup["stats"]
    regroup_stats["batches"] += 1

    def run_identity(anchor_table):
        """Shipped forward on the full physical batch (identity layout)."""
        regroup_stats["identity_batches"] += 1
        module.loss_fn = regroup["orig_loss_fn"]
        try:
            metrics = module(
                input_ids=input_ids,
                hidden_states=hidden,
                loss_mask=loss_mask,
                image_mask=image_mask,
                multimodal_position_ids=position3,
                teacher_hidden=teacher_hidden,
                anchor_table=anchor_table,
                **visual_probe_kwargs(module, batch),
            )
        finally:
            module.loss_fn = regroup["weighted_loss_fn"]
        if not torch.isfinite(metrics.loss):
            raise RuntimeError(
                f"Non-finite training loss (train.regroup identity bypass): {float(metrics.loss)}"
            )
        (metrics.loss / accumulation).backward()
        return metrics

    # Fast path: canonical mode with a sub-batch at least as large as the batch
    # plans the identity layout without needing per-sample stats; run the
    # shipped call (self-sampled anchors) with no plan/z overhead at all.
    if regroup["identity_bypass"] and regroup["mode"] == "canonical" and regroup["sub_batch"] >= bsz:
        return run_identity(None)

    anchors, keep = module._sample_anchor_positions(seq_len, loss_mask, device)
    anchors_cpu = anchors.detach().cpu()
    keep_cpu = keep.detach().cpu()
    z_rows = sample_z_rows(
        loss_mask.detach().cpu(),
        anchors_cpu,
        keep_cpu,
        module.block_size,
        module.first_supervised_slot,
        module.loss_decay_gamma,
    )
    sample_stats = [
        SampleStat(key=str(i), C=lengths[i], A=int(keep_cpu[i].sum().item()), Z=float(z_rows[i]), index=i)
        for i in range(bsz)
    ]
    groups = plan_groups(sample_stats, regroup["mode"], regroup["sub_batch"], regroup["cost_weight"])
    if regroup["identity_bypass"] and groups == [list(range(bsz))]:
        # Non-canonical modes can also plan the identity layout (e.g. a batch
        # whose rows happen to be sorted already). Replay the anchor table
        # sampled above -- bitwise equal to self-sampling (see
        # tests/test_regroup.py) -- so the leg stays numerically canonical.
        return run_identity((anchors, keep))
    # Reference split = one canonical microbatch (the whole logical batch), i.e.
    # the shipped single-forward mean objective; see d1-002-c0 / d1-001 §1.
    weights = row_weights([str(i) for i in range(bsz)], [list(range(bsz))], z_rows, accumulation=1)
    max_anchor = [
        int(anchors_cpu[i][keep_cpu[i]].max().item()) if bool(keep_cpu[i].any()) else -1 for i in range(bsz)
    ]

    total_loss = None
    counters = {"loss_weight": None, "correct_tokens": None, "valid_tokens": None,
                "accept_len_sum": None, "valid_blocks": None}
    pos_correct = None
    pos_count = None
    workload = {"microbatches": 1, "samples": bsz, "physical_groups": 0}
    for group in groups:
        n_g = min(module.num_anchors, max(int(keep_cpu[i].sum().item()) for i in group))
        if n_g <= 0:
            # All-invalid group (zero-anchor rows): contributes nothing by
            # construction (their weights are 0.0); skip the degenerate forward.
            continue
        s_g = max(lengths[i] for i in group)
        group_max_anchor = max(max_anchor[i] for i in group)
        if group_max_anchor >= 0:
            s_g = max(s_g, group_max_anchor + module.block_size)
        s_g = min(s_g, seq_len)
        index = torch.tensor(group, dtype=torch.long, device=device)
        group_weights = torch.tensor([weights[str(pos)] for pos in group], dtype=torch.float32, device=device)
        group_kwargs = visual_probe_kwargs(module, batch, index)
        if image_mask is not None:
            group_kwargs["image_mask"] = image_mask[index][:, :s_g]
        if position3 is not None:
            group_kwargs["multimodal_position_ids"] = position3[:, index, :s_g]
        if teacher_hidden is not None:
            group_kwargs["teacher_hidden"] = teacher_hidden[index][:, :s_g]
        metrics = module(
            input_ids=input_ids[index][:, :s_g],
            hidden_states=hidden[index][:, :s_g],
            loss_mask=loss_mask[index][:, :s_g],
            anchor_table=(anchors[index][:, :n_g], keep[index][:, :n_g]),
            sample_weights=group_weights,
            **group_kwargs,
        )
        if metrics.extra_metrics:
            raise NotImplementedError("train.regroup does not support auxiliary/recipe losses yet")
        if not torch.isfinite(metrics.loss):
            raise RuntimeError(f"Non-finite training loss (train.regroup group {group}): {float(metrics.loss)}")
        (metrics.loss / accumulation).backward()
        workload["physical_groups"] += 1
        for key, value in module.last_workload.items():
            if key == "max_sample_blocks":
                workload[key] = max(workload.get(key, 0), value)
            elif key not in {"microbatches", "samples", "physical_groups"}:
                workload[key] = workload.get(key, 0) + value
        group_loss = metrics.loss.detach()
        total_loss = group_loss if total_loss is None else total_loss + group_loss
        for key in counters:
            value = getattr(metrics, key)
            counters[key] = value if counters[key] is None else counters[key] + value
        if metrics.pos_correct is not None:
            pos_correct = metrics.pos_correct if pos_correct is None else pos_correct + metrics.pos_correct
            pos_count = metrics.pos_count if pos_count is None else pos_count + metrics.pos_count
    if total_loss is None:
        raise RuntimeError("train.regroup produced no executable groups for this batch.")
    module.last_workload = workload
    valid_tokens = counters["valid_tokens"]
    correct_tokens = counters["correct_tokens"]
    accept_len_sum = counters["accept_len_sum"]
    valid_blocks = counters["valid_blocks"]
    return DFlashStepMetrics(
        loss=total_loss,
        loss_weight=counters["loss_weight"],
        accuracy=correct_tokens / valid_tokens.clamp_min(1),
        valid_tokens=valid_tokens,
        correct_tokens=correct_tokens,
        accept_len=accept_len_sum / valid_blocks.clamp_min(1),
        accept_len_sum=accept_len_sum,
        valid_blocks=valid_blocks,
        pos_correct=pos_correct,
        pos_count=pos_count,
        extra_metrics=None,
    )


def run_training_loop(
    module,
    dataset,
    cfg: dict,
    contract: dict,
    device: torch.device,
    total_steps: int | None,
    seed: int,
    shuffle: bool,
    log_path: Path | None = None,
    resume_state: dict | None = None,
    on_checkpoint=None,
    save_every: int | None = None,
    extra_save_steps: set[int] | None = None,
    validation_hook=None,
) -> dict:
    """Run the optimizer loop.

    ``validation_hook(step, epoch_end=..., final=...)`` runs at every update
    boundary (and once before the first update); it decides itself whether to
    validate. ``train.stop_at_step`` ends the loop early once that many updates
    are done (the resumable state is still written). A ``resume_state`` carrying
    ``fork=True`` continues another run's state as a new run: its history is not
    carried over and the data position is recomputed from the consumed sample
    count, so the micro-batch geometry may differ (global batch unchanged).
    """
    train_cfg = cfg.get("train", {})
    micro_batch = int(train_cfg.get("micro_batch_size", 8))
    accumulation = max(1, int(train_cfg.get("grad_accumulation_steps", 1)))
    log_every = int(train_cfg.get("log_every_steps", 10))
    defer_step_metrics = bool(train_cfg.get("defer_step_metrics", False))
    max_grad_norm = float(train_cfg.get("max_grad_norm", 1.0))
    offline_anchor_counts = bool(train_cfg.get("offline_anchor_counts", False))
    check_loss_at_update = accumulation > 1 and bool(train_cfg.get("check_loss_at_update", False))
    master_copy_foreach = bool(train_cfg.get("master_copy_foreach", False))
    if master_copy_foreach and not hasattr(torch, "_foreach_copy_"):
        raise ValueError("train.master_copy_foreach requires a PyTorch build with foreach copy.")
    regroup_cfg = train_cfg.get("regroup") or {}
    regroup_mode = regroup_cfg.get("mode") if isinstance(regroup_cfg, dict) else None
    use_regroup = regroup_mode not in (None, "", "null", "none", "off")
    from .trainer_core import DFlashTrainerModule, NoValidAnchorsError

    base_dataset = _unwrap_subset(dataset)
    online_source = getattr(base_dataset, "require_main_process", False)
    if offline_anchor_counts and (
        online_source
        or use_regroup
        or type(module) is not DFlashTrainerModule
        or module.loss_type != "dflash"
        or module.sample_from_anchor
        or module._recipe_active()
    ):
        raise ValueError("train.offline_anchor_counts requires offline, fixed-anchor DFlash controlled CE without regrouping.")
    regroup = None
    if use_regroup:
        if getattr(module, "loss_type", None) != "dflash" or getattr(module, "sample_from_anchor", False):
            raise ValueError(
                "train.regroup supports the fixed-anchor dflash objective only "
                f"(loss_type={getattr(module, 'loss_type', None)!r}, "
                f"sample_from_anchor={getattr(module, 'sample_from_anchor', None)!r})."
            )
        sub_batch = int(regroup_cfg.get("sub_batch") or 0)
        if sub_batch <= 0:
            raise ValueError(
                f"train.regroup.sub_batch must be a positive int, got {regroup_cfg.get('sub_batch')!r}."
            )
        cost_weight = float(regroup_cfg.get("cost_weight", COST_ANCHOR_WEIGHT))
        fp32_weights = bool(regroup_cfg.get("fp32_weights", True))
        identity_bypass = bool(regroup_cfg.get("identity_bypass", True))
        # Match the validated wave-2 configuration: the weighted path reduces in fp32
        # (bf16 quantisation of the preserved per-sample weights biases the loss by
        # ~0.4%; see the D1 precise-reduction arm). train.regroup.fp32_weights=false
        # reproduces the quantisation for studies.
        weighted_loss_fn = DFlashDecayLoss(
            loss_gamma=module.loss_decay_gamma,
            normalize="tokens",
            first_slot=module.first_supervised_slot,
            weight_dtype="fp32" if fp32_weights else "auto",
        )
        regroup = {
            "mode": str(regroup_mode),
            "sub_batch": sub_batch,
            "cost_weight": cost_weight,
            # Identity layouts execute the shipped forward/loss verbatim
            # (bitwise-equal control leg); false keeps the legacy machinery
            # path as its own numerically-distinct control.
            "identity_bypass": identity_bypass,
            "orig_loss_fn": module.loss_fn,
            "weighted_loss_fn": weighted_loss_fn,
            "stats": {"batches": 0, "identity_batches": 0},
        }
        module.loss_fn = weighted_loss_fn
        log(
            f"train.regroup enabled: mode={regroup['mode']} sub_batch={sub_batch} "
            f"cost_weight={cost_weight:.1f} fp32_weights={fp32_weights} "
            f"identity_bypass={identity_bypass}"
        )
    epochs = int(train_cfg.get("num_epochs", 6))
    image_token_id = int(contract["tokens"]["image_token_id"])

    # The online feature source extracts with the target in this process, so it
    # refuses to run inside DataLoader workers (a forked worker would copy the
    # CUDA target). Offline stores stay free to enable workers explicitly.
    # Checked before anything touches the module so a misconfigured run fails
    # fast with the actionable error.
    num_workers = int(train_cfg.get("num_workers", 0))
    if online_source and num_workers != 0:
        raise ValueError(
            "feature_mode=online requires train.num_workers=0: the target model cannot be copied "
            f"into DataLoader workers (got train.num_workers={num_workers})."
        )
    spatial = bool(getattr(module, "uses_multimodal_position_ids", getattr(module.draft_model, "spatial_rope_enabled", False)))
    generator = torch.Generator().manual_seed(seed)
    base_fetch_batch = getattr(base_dataset, "fetch_batch", None)
    if base_fetch_batch is not None and getattr(base_dataset, "batched_capture", False):
        # Online batched capture: fetch_batch extracts one batch per target
        # forward while walking the same sampler order as the per-sample path
        # (see OnlineBatchIterator). Subset wrappers (the overfit-sanity slice)
        # sample subset-local indices, so map them back to base indices.
        from ..target.online import OnlineBatchIterator

        subset_wrappers = []
        node = dataset
        while node is not base_dataset:
            subset_wrappers.append(node)
            node = node.dataset

        def fetch_batch(indices, _wrappers=tuple(subset_wrappers), _base_fetch=base_fetch_batch):
            mapped = [int(index) for index in indices]
            for wrapper in _wrappers:
                mapped = [int(wrapper.indices[item]) for item in mapped]
            return _base_fetch(mapped)

        loader = OnlineBatchIterator(
            dataset,
            lambda records: collate_features(records, image_token_id),
            batch_size=micro_batch,
            shuffle=shuffle,
            generator=generator,
            capture_batch=int(train_cfg.get("online_batch_size", 1)),
            fetch_batch=fetch_batch,
        )
    else:
        pin_memory = bool(train_cfg.get("pin_memory", False))
        if pin_memory and not runtime.pin_memory_supported(device):
            raise ValueError(
                "train.pin_memory=true requires a CUDA device; CPU/NPU runs must leave it false."
            )
        non_blocking = bool(train_cfg.get("non_blocking", False))
        if non_blocking and device.type not in ("cuda", "npu"):
            raise ValueError("train.non_blocking=true requires a CUDA or NPU training device.")
        loader = DataLoader(
            dataset,
            batch_size=micro_batch,
            shuffle=shuffle,
            generator=generator,
            collate_fn=partial(collate_features, image_token_id=image_token_id),
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    steps_per_epoch = max(1, math.ceil(len(loader) / accumulation))
    if total_steps is None:
        total_steps = steps_per_epoch * epochs

    module.to(device)
    # lm_head / embed_tokens are deliberately non-registered references
    # (mirroring the reference trainer), so .to(device) does not move them.
    module.lm_head.to(device)
    module.embed_tokens.to(device)
    # Train the draft in bf16 like the reference run (the draft's rope buffers
    # must share the compute dtype to keep attention inputs consistent); keep
    # fp32 master copies for the optimizer updates. ``train.draft_dtype`` can
    # be set to float32 for debugging on CPU.
    draft_dtype_name = str(train_cfg.get("draft_dtype", "bfloat16"))
    if draft_dtype_name not in ("bfloat16", "float32"):
        raise ValueError(f"train.draft_dtype must be bfloat16 or float32, got {draft_dtype_name!r}.")
    compute_dtype = torch.bfloat16 if draft_dtype_name == "bfloat16" else torch.float32
    module.draft_model.to(compute_dtype)
    # The frozen embedding / output head must run in the *same* dtype as the
    # draft: they carry the trainable path's input embeddings and logits, so a
    # mismatch fails deep inside the first forward with an opaque linear-dtype
    # error (offline stores the head in capture.dtype; the online source casts
    # its copies to the storage dtype). Supported combinations are exactly
    # "stored head dtype == train.draft_dtype"; refuse the rest up front.
    frozen_mismatch = {}
    for name, holder in (("embed_tokens", getattr(module, "embed_tokens", None)),
                         ("lm_head", getattr(module, "lm_head", None))):
        if holder is not None and holder.weight.dtype != compute_dtype:
            frozen_mismatch[name] = str(holder.weight.dtype).replace("torch.", "")
    if frozen_mismatch:
        raise RuntimeError(
            "Frozen target head dtype mismatch: "
            + ", ".join(f"{name}={dtype}" for name, dtype in sorted(frozen_mismatch.items()))
            + f" while train.draft_dtype computes in {draft_dtype_name}. The frozen embedding/output head "
            "must be stored in the drafter's compute dtype: set train.draft_dtype to the stored dtype, or "
            "regenerate the features with a matching capture.dtype (offline) / storage dtype (online)."
        )
    master_parameters = {
        name: parameter.detach().float().clone().requires_grad_(True)
        for name, parameter in module.draft_model.named_parameters()
    }
    parameter_pairs = tuple(
        (parameter, master_parameters[name]) for name, parameter in module.draft_model.named_parameters()
    )
    optimizer, scheduler = _make_optimizer_and_scheduler(
        list(master_parameters.values()), train_cfg, total_steps, device=device
    )
    runtime.reset_peak_memory_stats(device)
    module.train()
    history, nan_seen, skipped_batches = [], False, 0
    step = 0
    micro_step = 0
    consumed = 0
    if resume_state is not None:
        if resume_state.get("format") != "vlm-dflash-train-state-v1":
            raise ValueError(f"Unrecognized resume state format: {resume_state.get('format')!r}")
        module.draft_model.load_state_dict(resume_state["model"])
        for name, parameter in master_parameters.items():
            parameter.data.copy_(resume_state["master"][name].float())
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        step = int(resume_state["step"])
        micro_step = int(resume_state.get("micro_step", 0))
        skipped_batches = int(resume_state.get("skipped_no_anchor_batches", 0))
        consumed = micro_step + skipped_batches
        history = list(resume_state.get("history", []))
        runtime.restore_rng_state(resume_state.get("rng_state") or resume_state)
        if resume_state.get("fork"):
            samples_done = int(
                resume_state.get(
                    "consumed_samples",
                    consumed * int(resume_state.get("micro_batch_size", micro_batch)),
                )
            )
            if samples_done % micro_batch:
                raise ValueError(
                    f"fork: {samples_done} consumed samples are not a whole number of micro-batches of {micro_batch}."
                )
            consumed = samples_done // micro_batch
            history = []
            override = resume_state.get("fork_step_override")
            if override is not None:
                # Layout/memory pilots only: put the schedule (and recipe stage) at
                # ``override`` updates without replaying data or training.
                step = int(override)
                consumed = 0
                scheduler.last_epoch = step - 1
                scheduler.step()
            micro_step = step * accumulation
            skipped_batches = consumed - micro_step
        log(
            f"train: {'forked' if resume_state.get('fork') else 'resumed'} from step {step} "
            f"(micro_step={micro_step}, skipped={skipped_batches}, history_rows={len(history)})"
        )
    # Let modules whose diagnostics should reflect the optimizer trajectory (not
    # the bf16 live parameter) hold a reference to their fp32 master copies.
    attach_master_parameters = getattr(module.draft_model, "set_master_parameters", None)
    if attach_master_parameters is not None:
        attach_master_parameters(master_parameters)
    stall_epochs = 0
    gradient_coverage: dict | None = None
    # Algorithms with a curriculum (Domino) can declare that their heads only
    # receive gradients after a warm-up; audit at that fraction of the run so
    # "head created but never updated" stays detectable.
    audit_fraction = float(getattr(module, "coverage_audit_fraction", 0.0) or 0.0)
    coverage_audit_step = max(0, min(total_steps - 1, int(total_steps * audit_fraction)))
    runtime.synchronize(device)
    started = time.time()
    epoch_wall_seconds: list[float] = []

    skippable_errors = tuple(getattr(module, "skippable_errors", ()) or ()) or (NoValidAnchorsError,)
    optimizer.zero_grad(set_to_none=True)
    iterator = iter(loader)
    # Fast-forward a resumed run to the same micro-batch position the original
    # uninterrupted run had reached (the shuffle order is reproducible from the
    # seed, so skipping consumed items restores the exact data order). Sources
    # that can skip without compute (the online target source) answer with
    # cheap placeholders instead of re-extracting teacher features, so a resume
    # does not pay the target forward cost again.
    # Drafter-only timing scope: ``record`` stores the first ``microbatches``
    # collated micro-batches (real teacher features) under ``dir``; ``replay``
    # preloads them into host memory and feeds them in a cycle instead of the
    # loader, so no target forward and no data fast-forward run.
    replay_cfg = train_cfg.get("feature_replay") or {}
    replay_mode = replay_cfg.get("mode")
    recorder = None
    if replay_mode == "replay":
        iterator = _ReplayIterator(Path(replay_cfg["dir"]))
        consumed = 0
        log(f"train: feature replay of {len(iterator.batches)} recorded micro-batches from {replay_cfg['dir']}")
    elif replay_mode == "record":
        recorder = {"dir": Path(replay_cfg["dir"]), "left": int(replay_cfg["microbatches"]), "index": 0}
        recorder["dir"].mkdir(parents=True, exist_ok=True)
    elif replay_mode not in (None, "", "off"):
        raise ValueError(f"train.feature_replay.mode must be record or replay, got {replay_mode!r}.")
    fast_forward_batches = consumed
    skip_begin = getattr(base_dataset, "start_fast_forward", None)
    # Online cache planning hook: a natural epoch end (never the end-of-run
    # break below) lets the pinned cache policy freeze its static plan.
    note_epoch_boundary = getattr(base_dataset, "note_epoch_boundary", None)
    if consumed > 0 and skip_begin is not None:
        skip_begin(consumed * micro_batch)
    try:
        while consumed > 0:
            try:
                next(iterator)
            except StopIteration:
                iterator = iter(loader)
            else:
                consumed -= 1
    finally:
        if skip_begin is not None:
            base_dataset.end_fast_forward()
    from .instrument import LoopInstrument

    def train_state() -> dict:
        return gather_train_state(
            module,
            master_parameters,
            optimizer,
            scheduler,
            step=step,
            micro_step=micro_step,
            skipped_batches=skipped_batches,
            history=history,
            steps_total_planned=total_steps,
            micro_batch_size=micro_batch,
        )

    instrument = LoopInstrument(
        train_cfg,
        device,
        source=getattr(base_dataset, "source", None),
        out_dir=log_path.parent if log_path is not None else None,
    )
    pending_update = None

    def read_update(step_number, metrics, grad_norm, lr):
        row = {
            "step": step_number,
            "loss": float(metrics.loss.detach()),
            "accuracy": float(metrics.accuracy),
            "accept_len": float(metrics.accept_len),
            "valid_tokens": int(metrics.valid_tokens),
            "lr": lr,
            "grad_norm": float(grad_norm),
        }
        if getattr(metrics, "extra_metrics", None):
            row.update({key: float(value) for key, value in metrics.extra_metrics.items()})
        if metrics.pos_correct is not None and metrics.pos_count is not None:
            row["slot0_accuracy"] = float(metrics.pos_correct[0] / metrics.pos_count[0].clamp_min(1))
        return row

    def record_update(row, log_fields):
        history.append(row)
        if log_path is not None:
            measured = {
                key: int(value) if torch.is_tensor(value) else value for key, value in log_fields.items()
            }
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({**row, **measured}) + "\n")
        if log_every and row["step"] % log_every == 0:
            log(f"step {row['step']}/{total_steps} loss={row['loss']:.4f} acc={row['accuracy']:.3f} "
                f"al={row['accept_len']:.2f}")

    def flush_update():
        nonlocal pending_update
        if pending_update is not None:
            values, log_fields = pending_update
            pending_update = None
            record_update(read_update(*values), log_fields)

    stop_at_step = train_cfg.get("stop_at_step")
    stop_at_step = None if stop_at_step is None else int(stop_at_step)
    instrument.start(step)
    if validation_hook is not None:
        instrument.aux("validation", validation_hook, step, epoch_end=False, final=step >= total_steps)
    stopping = stop_at_step is not None and step >= stop_at_step
    pending_losses = []
    while step < total_steps and not stopping:
        # Epochs may end before the accumulation window is full: with a small
        # dataset, one optimizer step can span several epochs. The stall guard
        # below therefore tracks *valid micro-batches* (a successful forward +
        # backward that deposited gradient), not optimizer steps — a pending
        # accumulation window is progress, not a stall.
        valid_micro = 0
        epoch_started = time.time()
        epoch_complete = True
        while True:
            fetch_started = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                flush_update()
                break
            except Exception:
                flush_update()
                raise
            instrument.data_s += time.perf_counter() - fetch_started
            # CPU collation can run while the preceding optimizer kernels are
            # still in flight. Read that update before launching this forward.
            flush_update()
            compute_started = time.perf_counter()
            if recorder is not None and recorder["left"] > 0:
                torch.save(batch, recorder["dir"] / f"mb{recorder['index']:06d}.pt")
                recorder["index"] += 1
                recorder["left"] -= 1
            batch_lengths = batch.get("lengths")
            anchor_options = {}
            if offline_anchor_counts:
                mask = batch["loss_mask"]
                candidate_end = max(mask.size(1) - module.block_size, 0) + 1
                anchor_options["anchor_counts"] = tuple((mask[:, :candidate_end] > 0.5).sum(dim=1).tolist())
            batch = {key: value for key, value in batch.items() if key != "lengths"}
            batch = {
                key: value.to(device, non_blocking=bool(train_cfg.get("non_blocking", False)))
                if torch.is_tensor(value)
                else value
                for key, value in batch.items()
            }
            # Algorithm progress hook: curricula (e.g. Domino's lambda_base)
            # need the optimizer-step counter before the forward runs. Modules
            # that do not define it (DFlash, DSpark) are unaffected.
            progress_hook = getattr(module, "set_training_progress", None)
            if progress_hook is not None:
                progress_hook(step, total_steps)
            try:
                if regroup is None:
                    metrics = module(
                        input_ids=batch["input_ids"],
                        hidden_states=batch["hidden"],
                        loss_mask=batch["loss_mask"],
                        image_mask=batch["image_mask"],
                        multimodal_position_ids=batch["position3"] if spatial else None,
                        # Capture-v2 feature stores carry the target's final hidden
                        # states for distillation objectives (JetSpec); older stores
                        # do not have the key and pass None.
                        teacher_hidden=batch.get("final_hidden"),
                        **anchor_options,
                        **visual_probe_kwargs(module, batch),
                    )
                else:
                    metrics = _regrouped_forward(
                        module, batch, batch_lengths, regroup,
                        accumulation=accumulation, spatial=spatial, device=device,
                    )
            except skippable_errors:
                skipped_batches += 1
                instrument.compute_s += time.perf_counter() - compute_started
                instrument.add_workload({"skipped_microbatches": 1})
                continue
            valid_micro += 1
            loss = metrics.loss
            if check_loss_at_update:
                pending_losses.append(loss.detach())
            elif not torch.isfinite(loss):
                nan_seen = True
                module.draft_model.zero_grad(set_to_none=True)
                raise RuntimeError(f"Non-finite training loss at step {step}: {loss.item()}")
            if regroup is None:
                # Regrouped forwards backprop per physical group inside
                # ``_regrouped_forward`` — same total gradient (the weights encode
                # the reference microbatch-mean objective) and the same
                # optimizer-step cadence / update order as the shipped path.
                (loss / accumulation).backward()
            instrument.compute_s += time.perf_counter() - compute_started
            instrument.add_workload(getattr(module, "last_workload", None))
            instrument.samples += int(batch["input_ids"].shape[0])
            micro_step += 1
            if micro_step % accumulation == 0:
                if pending_losses:
                    losses_to_check = torch.stack(pending_losses)
                    pending_losses.clear()
                    if not torch.isfinite(losses_to_check).all():
                        nan_seen = True
                        # A retry may reuse this module after the failed window.
                        module.draft_model.zero_grad(set_to_none=True)
                        bad_loss = next(value for value in losses_to_check.tolist() if not math.isfinite(value))
                        raise RuntimeError(f"Non-finite training loss at step {step}: {bad_loss}")
                if step == coverage_audit_step:
                    # Gradient coverage audit (GOAL §13): a new head that never
                    # receives a gradient still trains the rest of the model and
                    # looks plausible, so audit while the current backward's .grad
                    # is still present — the fp32 master sync below clears it, and
                    # auditing after that reports a misleading 0/N.
                    from ..utils import gradient_coverage_report

                    coverage = gradient_coverage_report(module)
                    coverage["source"] = "optimizer_step_micro_batch"
                    coverage["audit_step"] = step
                    coverage["audit_fraction"] = audit_fraction
                    gradient_coverage = coverage
                    log(
                        "gradient coverage: "
                        f"{coverage['params_with_grad']}/{coverage['trainable_tensors']} trainable tensors "
                        f"with grad ({coverage['fraction_with_grad']:.3f} of trainable elements)"
                    )
                    for group in coverage["groups"]:
                        if group["trainable_params"] or group["group"] == "frozen":
                            log(
                                f"  {group['group']}: trainable={group['trainable_tensors']} tensors/"
                                f"{group['trainable_params']} elements with_grad={group['params_with_grad']} "
                                f"grad_norm={group['grad_norm']:.4g}"
                            )
                optim_started = time.perf_counter()
                grad_norm = _step_with_master_weights(
                    parameter_pairs, optimizer, scheduler, max_grad_norm, copy_foreach=master_copy_foreach
                )
                instrument.optim_s += time.perf_counter() - optim_started
                step += 1
                stopping = stop_at_step is not None and step >= stop_at_step
                finished = step >= total_steps or stopping
                defer_update = defer_step_metrics and not finished
                values = (step, metrics, grad_norm, float(scheduler.get_last_lr()[0]))
                row = None if defer_update else read_update(*values)
                measured = instrument.finish_update(step, defer_workload_read=defer_update)
                # Timing is log-only. Resumable history has the same numeric
                # training metrics in both modes.
                log_fields = {
                    **measured,
                    "micro_step": micro_step,
                    "consumed_microbatches": micro_step + skipped_batches,
                    "recipe_stage": getattr(module, "recipe_stage_index", None),
                }
                if defer_update:
                    pending_update = values, log_fields
                else:
                    record_update(row, log_fields)
                if (
                    on_checkpoint is not None
                    and save_every
                    and (step % save_every == 0 or step in (extra_save_steps or ()))
                    and step < total_steps
                ):
                    flush_update()
                    instrument.aux("checkpoint", lambda: on_checkpoint(train_state()))
                if validation_hook is not None:
                    flush_update()
                    instrument.aux("validation", validation_hook, step, epoch_end=False, final=step >= total_steps)
                instrument.boundary(step, before_sync=flush_update)
                if finished:
                    epoch_wall_seconds.append(time.time() - epoch_started)
                    epoch_complete = False
                    break
        if epoch_complete:
            # Natural epoch end (the break above skips this): the cache
            # policy's planning point for the next epoch.
            epoch_seconds = time.time() - epoch_started
            epoch_wall_seconds.append(epoch_seconds)
            log(f"train: epoch end at step {step}/{total_steps} in {epoch_seconds:.1f}s")
            if validation_hook is not None:
                instrument.aux("validation", validation_hook, step, epoch_end=True, final=step >= total_steps)
            if note_epoch_boundary is not None:
                frozen_plan = note_epoch_boundary()
                if frozen_plan:
                    log(
                        "online cache: pinned plan frozen at epoch end "
                        f"({frozen_plan['n_pinned']} records, "
                        f"{frozen_plan['planned_bytes'] / (1 << 20):.1f} MiB planned of "
                        f"{frozen_plan['budget_bytes'] / (1 << 20):.1f} MiB budget)"
                    )
        iterator = iter(loader)
        if valid_micro == 0:
            stall_epochs += 1
            if stall_epochs >= 3:
                raise RuntimeError(
                    "Training saw no valid supervision for 3 full epochs (every batch raised "
                    "NoValidAnchorsError); check that loss_mask covers at least block_size+1 tokens per sample."
                )
        else:
            stall_epochs = 0

    flush_update()
    if on_checkpoint is not None and bool(train_cfg.get("save_final_state", True)):
        # Persist the completed run as the resumable state: a later exact
        # resume of a finished run has zero steps left to replay instead of
        # re-emitting the already-logged tail. (Interrupted runs keep their
        # last mid-run checkpoint; the log reconciliation in the caller keeps
        # that replay duplicate-free.)
        instrument.aux("checkpoint", lambda: on_checkpoint(train_state()))

    runtime.synchronize(device)
    losses = [row["loss"] for row in history]
    window = max(1, len(losses) // 10)
    summary = {
        "steps": len(losses),
        "completed_step": int(step),
        "stopped_at_step": int(step) if stopping and step < total_steps else None,
        # Peaks below are since the instrument's last reset; ``instrument.run_peak``
        # is the whole run's maximum per device.
        "instrument": instrument.summary(),
        "first10_mean_loss": sum(losses[:window]) / window if losses else None,
        "last10_mean_loss": sum(losses[-window:]) / window if losses else None,
        "final_loss": losses[-1] if losses else None,
        "loss_decreased": bool(losses and (sum(losses[-window:]) / window) < (sum(losses[:window]) / window)),
        "nan_seen": nan_seen,
        "skipped_no_anchor_batches": skipped_batches,
        "resumed_from_step": int(resume_state["step"]) if resume_state is not None else 0,
        "resume_fast_forward_batches": int(fast_forward_batches) if resume_state is not None else 0,
        "resume_fast_forward_reduced_cost": bool(
            resume_state is not None and skip_begin is not None and fast_forward_batches > 0
        ),
        "wall_seconds": time.time() - started,
        "epoch_wall_seconds": epoch_wall_seconds,
        # ``peak_gpu_mem_gb`` is retained for readers of older summaries; the
        # backend-neutral fields are authoritative for CPU/CUDA/NPU.
        "peak_gpu_mem_gb": (
            runtime.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
        ),
        "peak_accelerator_mem_gb": (
            None
            if runtime.max_memory_allocated(device) is None
            else runtime.max_memory_allocated(device) / 1e9
        ),
        "gpu_name": runtime.device_name(device) if device.type == "cuda" else None,
        "device_name": runtime.device_name(device),
        "device": str(device),
        "device_type": device.type,
        "backend": device.type,
        "attention": (
            module.attention_runtime_report()
            if hasattr(module, "attention_runtime_report")
            else {"requested_backend": getattr(module, "attention_backend", None)}
        ),
    }
    if regroup is not None:
        summary["regroup"] = {
            "mode": regroup["mode"],
            "sub_batch": regroup["sub_batch"],
            "cost_weight": regroup["cost_weight"],
            "identity_bypass": regroup["identity_bypass"],
            "batches": regroup["stats"]["batches"],
            "identity_batches": regroup["stats"]["identity_batches"],
        }
    final_state = train_state()
    return {
        "summary": summary,
        "history": history,
        "gradient_coverage": gradient_coverage,
        # Final counters for the completed-run resumable state written by the
        # caller (a later exact resume then has nothing left to replay).
        "micro_step": micro_step,
        "skipped_batches": skipped_batches,
        # Complete portable state at the committed step. Callers that only
        # train (tests, embedding workflows) can resume without re-deriving the
        # fp32 masters / optimizer / scheduler from private loop state.
        "final_state": final_state,
    }


def run_overfit_sanity(cfg: dict, contract: dict, dataset_factory, run_dir: Path, device, module, init_state) -> dict:
    """Overfit a tiny subset as a trainability sanity check.

    ``dataset_factory()`` returns the active feature source's dataset (offline
    store or online live extraction); the check runs through the same collator,
    trainer module and optimizer plumbing as the real loop.
    """
    overfit_cfg = (cfg.get("train", {}).get("overfit_sanity", {}) or {})
    result_path = run_dir / "train" / "overfit_sanity.json"
    if not overfit_cfg.get("enabled", True):
        result = {"enabled": False}
        write_json(result_path, result)
        return result
    num_samples = int(overfit_cfg.get("num_samples", 16))
    steps = int(overfit_cfg.get("steps", 200))
    dataset = dataset_factory()
    subset = Subset(dataset, list(range(min(num_samples, len(dataset)))))
    run_cfg = dict(cfg)
    # Loop controls of the real run (bounded segments, timing windows) do not
    # apply to the sanity loop.
    run_controls = ("stop_at_step", "timing_windows", "timing_segment_every")
    run_cfg["train"] = {
        **{key: value for key, value in cfg.get("train", {}).items() if key not in run_controls},
        "micro_batch_size": min(num_samples, len(subset)),
        "grad_accumulation_steps": 1,
        "num_epochs": 1,
    }
    module.draft_model.load_state_dict(init_state)
    output = run_training_loop(
        module,
        subset,
        run_cfg,
        contract,
        device,
        total_steps=steps,
        seed=int(cfg.get("train", {}).get("seed", 42)),
        shuffle=False,
    )
    history = output["history"]
    initial = history[0]["loss"] if history else None
    final = max(1e-9, sum(row["loss"] for row in history[-max(1, len(history) // 10):]) / max(1, len(history) // 10))
    drop = 1.0 - final / initial if initial else 0.0
    slot0 = history[-1].get("slot0_accuracy") if history else None
    ce_drop_threshold = float(overfit_cfg.get("ce_drop", 0.6))
    slot0_threshold = float(overfit_cfg.get("slot0_acc", 0.9))
    result = {
        "enabled": True,
        "num_samples": len(subset),
        "steps": len(history),
        "initial_loss": initial,
        "final_loss": final,
        "ce_drop_fraction": drop,
        "slot0_accuracy_final": slot0,
        "thresholds": {"ce_drop": ce_drop_threshold, "slot0_acc": slot0_threshold},
        "passed": bool(drop >= ce_drop_threshold and (slot0 is not None and slot0 >= slot0_threshold)),
    }
    write_json(result_path, result)
    log(f"overfit sanity: drop={drop:.3f} slot0={slot0} passed={result['passed']}")
    return result


def validate_resume_state(
    resume_state: dict,
    *,
    algorithm_name: str,
    mode: str,
    feature_source_digest: str,
    total_steps: int,
    contract: dict,
    plan_version: str,
    plan_digest: str,
    recipe_stage: int | None = None,
    backend: str | None = None,
    allow_cross_backend: bool = False,
) -> None:
    """Refuse resuming across algorithm / feature-mode / data / plan changes.

    Checkpoints written before the feature-mode tag existed are interpreted as
    offline (the only mode that produced them) and can never be resumed as an
    online run. When the recorded feature-source digest is present it must match
    the current source exactly; nothing here is bypassable.

    Training-plan identity is versioned: a state without a recorded plan
    version/digest predates this gate and cannot be resumed exactly (fabricating
    the missing fields would claim an exactness that was never verified), so it
    is refused with a request to start a new run. A recorded version that does
    not match the current scheme is refused the same way; the digest is only
    compared within one scheme.
    """
    if resume_state.get("format") != "vlm-dflash-train-state-v1":
        raise ValueError(f"Unrecognized resume state format: {resume_state.get('format')!r}")
    recorded_algorithm = resume_state.get("algorithm")
    if recorded_algorithm is not None and str(recorded_algorithm) != str(algorithm_name):
        raise ValueError(
            f"Resume algorithm mismatch: checkpoint was trained with algorithm={recorded_algorithm!r}, "
            f"this run resolves algorithm={algorithm_name!r}."
        )
    recorded_mode = resume_state.get("feature_mode")
    if recorded_mode is None:
        recorded_mode = "offline"
    recorded_mode = str(recorded_mode).lower()
    if recorded_mode != str(mode).lower():
        raise ValueError(
            f"Resume mode mismatch: checkpoint was produced with feature_mode={recorded_mode!r} but this "
            f"run is feature_mode={mode!r}. Start a new run directory (or pass matching --mode/--features)."
        )
    recorded_digest = resume_state.get("feature_source_digest")
    if recorded_digest is None:
        if recorded_mode != "offline":
            raise ValueError("Resume state claims feature_mode=online but records no feature-source digest.")
    elif recorded_digest != feature_source_digest:
        raise ValueError(
            "Resume feature-source mismatch: the checkpoint was trained from a different source "
            f"(recorded digest {str(recorded_digest)[:12]} != current {str(feature_source_digest)[:12]}). "
            "Re-run with the original --limit / modes / extraction settings, or start a new run."
        )
    planned = int(resume_state.get("steps_total_planned", -1))
    if planned != total_steps:
        raise ValueError(
            f"Resume plan mismatch: checkpoint planned {planned} total steps, this config computes "
            f"{total_steps}. Re-run with the same --steps / epochs / dataset slice."
        )
    recorded_plan_version = resume_state.get("training_plan_version")
    recorded_plan_digest = resume_state.get("training_plan_digest")
    if recorded_plan_version is None or recorded_plan_digest is None:
        raise ValueError(
            "Resume state predates the training-plan gate (no recorded plan version/digest): it cannot "
            "be resumed exactly. Start a new run directory, or retrain without --resume."
        )
    if str(recorded_plan_version) != str(plan_version):
        if algorithm_name in FUSION_PLAN_ALGORITHMS and str(recorded_plan_version) == PLAN_VERSION:
            raise ValueError(
                "Resume plan-version mismatch: this DFlare/DFly checkpoint was written under "
                f"{PLAN_VERSION!r}, whose digest did not cover the method's fusion knobs (context "
                "layers / K-V layout / fusion / hidden correction). Its plan cannot be compared "
                f"against the current {plan_version!r} scheme and is not silently back-filled: start "
                "a new run directory (or retrain without --resume)."
            )
        raise ValueError(
            f"Resume plan-version mismatch: checkpoint recorded {recorded_plan_version!r}, this build "
            f"uses {plan_version!r}. The plan encoding changed; start a new run directory."
        )
    if str(recorded_plan_digest) != str(plan_digest):
        raise ValueError(
            "Resume training-plan mismatch: the checkpoint was trained with a different effective plan "
            "(seed / batch geometry / accumulation / epochs / optimizer / schedule / dtype / drafter / "
            "loss knobs / dataset length). Exact resume requires the original plan; start a new run "
            "directory or retrain instead."
        )
    recorded_recipe_stage = resume_state.get("recipe_stage")
    if (recorded_recipe_stage is None) != (recipe_stage is None):
        written = (
            "no recipe stage" if recorded_recipe_stage is None else f"recipe stage {int(recorded_recipe_stage)}"
        )
        wanted = "no recipe" if recipe_stage is None else f"recipe stage {int(recipe_stage)}"
        raise ValueError(
            f"Resume recipe mismatch: the checkpoint records {written} but this run resolves {wanted}. "
            "Recipe schedules are not cross-resumable; start a new run directory or restore the original "
            "algorithm.train_recipe."
        )
    if recipe_stage is not None and int(recorded_recipe_stage) != int(recipe_stage):
        raise ValueError(
            f"Resume recipe-stage mismatch: the checkpoint is at stage {int(recorded_recipe_stage)} for "
            f"step {int(resume_state.get('step', 0))}, this run computes stage {int(recipe_stage)}. "
            "The stage boundary (algorithm.train_recipe.cold_start_fraction) differs; start a new run "
            "directory or match the original recipe."
        )
    if resume_state.get("identity") is not None:
        assert_identity(identity_from_contract(contract), resume_state["identity"], "resume vs contract")
    recorded_backend = resume_state.get("draft_backend")
    if backend is not None and recorded_backend is not None and str(recorded_backend) != str(backend):
        if not allow_cross_backend:
            raise ValueError(
                "Resume backend mismatch: the checkpoint was trained on "
                f"draft_backend={recorded_backend!r}, this run targets {backend!r}. Exact resume is only "
                "defined within one backend. Start a new run directory, or set "
                "train.allow_cross_backend_resume=true for an explicitly documented continuation."
            )


def preflight_resume(
    cfg: dict,
    run_dir: str | Path,
    contract: dict,
    *,
    steps: int | None = None,
    limit: int | None = None,
    features_dir: str | Path | None = None,
    feature_mode: str | None = None,
) -> dict:
    """Read-only exact-resume gate, meant to run before any artifact is written.

    Computes the current training plan and feature-source digest exactly the
    way :func:`train_dflash` will, loads ``train/ckpt_last.pt`` and validates it
    against both. Nothing under ``run_dir`` is modified, so a refused resume
    leaves the original config, checkpoints, logs, provenance and diagnostics
    byte-identical. The target model is *not* loaded: the online digest is
    derived from the consumed rows and image bytes directly.
    """
    run_dir = Path(run_dir)
    mode = str(feature_mode or (cfg.get("train", {}) or {}).get("feature_mode", "offline")).lower()
    if mode not in ("offline", "online"):
        raise ValueError(f"train.feature_mode must be 'offline' or 'online', got {mode!r}.")
    algorithm = get_algorithm(cfg.get("algorithm"))
    algorithm.validate_config(cfg)
    if mode == "online":
        if features_dir is not None:
            raise ValueError(
                "feature_mode=online extracts teacher features live and cannot reuse an offline "
                "feature store."
            )
        from ..target.online import load_online_rows, online_source_digest

        rows, media_dir = load_online_rows(run_dir, limit=limit)
        feature_source_digest = online_source_digest(cfg, contract, rows, media_dir, run_dir)
        dataset_len = len(rows)
    else:
        store_dir = Path(features_dir) if features_dir is not None else run_dir / "features"
        store = FeatureDataset(store_dir)
        assert_source_identity(
            identity_from_contract(contract), store.store.manifest["identity"], "train vs features"
        )
        dataset_len = len(store) if limit is None else min(limit, len(store))
        feature_source_digest = offline_feature_digest(store_dir)
    resume_path = run_dir / "train" / "ckpt_last.pt"
    if not resume_path.exists():
        raise FileNotFoundError(f"no resume checkpoint at {resume_path}.")
    total_steps = compute_total_steps(dataset_len, cfg.get("train", {}), steps)
    plan_digest = training_plan_digest(
        cfg, algorithm.name, dataset_len=dataset_len, contract=contract
    )
    resume_state = torch.load(resume_path, map_location="cpu", weights_only=False)
    plan_version = plan_scheme_version(algorithm.name)
    validate_resume_state(
        resume_state,
        algorithm_name=algorithm.name,
        mode=mode,
        feature_source_digest=feature_source_digest,
        total_steps=total_steps,
        contract=contract,
        plan_version=plan_version,
        plan_digest=plan_digest,
        recipe_stage=_expected_recipe_stage(
            cfg, algorithm.name, step=int(resume_state.get("step", 0)), total_steps=total_steps
        ),
        backend=runtime.device_type((cfg.get("train", {}) or {}).get("device", "cuda:0")),
        allow_cross_backend=bool((cfg.get("train", {}) or {}).get("allow_cross_backend_resume", False)),
    )
    return {
        "mode": mode,
        "algorithm": algorithm.name,
        "feature_source_digest": feature_source_digest,
        "plan_version": plan_version,
        "plan_digest": plan_digest,
        "total_steps": total_steps,
        "step": int(resume_state.get("step", 0)),
    }


def train_dflash(
    cfg: dict,
    run_dir: str | Path,
    contract: dict,
    steps: int | None = None,
    limit: int | None = None,
    resume: bool = False,
    features_dir: str | Path | None = None,
    feature_mode: str | None = None,
) -> dict:
    """Train a drafter from a captured feature store (offline) or live target features (online).

    Offline (``feature_mode=offline``, the default): ``features_dir`` defaults
    to ``run_dir/features``; passing an explicit store lets several algorithms
    train from one capture (same target, same protocol). The store's identity,
    manifest and target head are verified against the live contract before any
    training, and the reuse is recorded in ``provenance.json``.

    Online (``feature_mode=online``): the frozen target runs in this process
    and extracts the same per-sample records on the fly (pre-generated regen
    answers stay the supervision targets). Both modes share the collator,
    training loop, optimizer/scheduler, checkpointing, evaluation and export;
    the run records its mode, backend, devices and extraction cost.
    """
    run_dir = Path(run_dir)
    mode = str(feature_mode or (cfg.get("train", {}) or {}).get("feature_mode", "offline")).lower()
    if mode not in ("offline", "online"):
        raise ValueError(f"train.feature_mode must be 'offline' or 'online', got {mode!r}.")
    if mode == "online" and features_dir is not None:
        raise ValueError(
            "feature_mode=online extracts teacher features live and cannot reuse an offline feature "
            "store; drop --features (or run with --mode offline to reuse a capture)."
        )

    algorithm = get_algorithm(cfg.get("algorithm"))
    algorithm.validate_config(cfg)

    train_cfg = cfg.get("train", {})
    seed = int(train_cfg.get("seed", 42))
    device = runtime.resolve_device(train_cfg.get("device", "cuda:0"), context="train.device")
    set_seed(seed, device=device)

    online_source = None
    online_pair_path = None
    online_visual_check = None
    try:
        if mode == "online":
            num_workers = int(train_cfg.get("num_workers", 0))
            if num_workers != 0:
                raise ValueError(
                    f"feature_mode=online extracts target features in the main process and requires "
                    f"train.num_workers=0 (got train.num_workers={num_workers})."
                )
            from ..target.online import OnlineFeatureSource

            online_source = OnlineFeatureSource(cfg, contract, run_dir, limit=limit)
            dataset = online_source.dataset()
            dataset_factory = online_source.dataset
            manifest = online_source.manifest()
            embed_weight = online_source.embed_weight
            lm_head_weight = online_source.lm_head_weight
            tied_head = online_source.tied_head
            feature_source_digest = online_source.digest()
            log(
                f"train: feature_mode=online (live {online_source.backend} target on "
                f"{online_source.target_device}; {manifest['num_samples']} samples, "
                f"seq {manifest['seq_length']}; target resident for the whole run)"
            )
            # Fresh swap pair for this run (never a leftover staged capture's):
            # the same live model that trains the drafter also produces the
            # visual-path evidence.
            online_pair_path = run_dir / "online" / "swap_pair.pt"
            capture_cfg = cfg.get("capture") or {}
            if resume:
                # An exact resume reuses the original evidence instead of rerunning
                # (and rewriting) it: the source digest already pins the same
                # content, and nothing under run_dir may change before the gate
                # passes. The recorded check file is only read here.
                check_path = run_dir / "online" / "visual_path_check.json"
                if check_path.exists():
                    online_visual_check = read_json(check_path)
                    log("train: feature_mode=online resume; reusing the recorded visual-path check")
                else:
                    log("train: feature_mode=online resume without a recorded visual-path check; skipping it")
                if not online_pair_path.exists():
                    online_pair_path = None
            elif bool(capture_cfg.get("visual_path_check", True)) and len(online_source.rows) >= 2:
                from ..target.visual_check import run_visual_path_check

                online_source.set_phase("visual_check")
                try:
                    online_visual_check = run_visual_path_check(
                        cfg,
                        run_dir,
                        contract,
                        online_source.model,
                        online_source.processor,
                        online_source.rows,
                        online_source.media_dir,
                        online_source.dtype,
                        limit=min(int(capture_cfg.get("visual_check_samples", 2)), len(online_source.rows)),
                        check_path=run_dir / "online" / "visual_path_check.json",
                        pair_path=online_pair_path,
                    )
                finally:
                    online_source.set_phase("train")
        else:
            features_dir = Path(features_dir) if features_dir is not None else run_dir / "features"
            dataset_factory = partial(FeatureDataset, features_dir, mmap=bool(train_cfg.get("offline_feature_mmap", False)))
            dataset = dataset_factory()
            manifest = dataset.store.manifest
            if limit is not None:
                dataset = Subset(dataset, list(range(min(limit, len(dataset)))))
            assert_source_identity(identity_from_contract(contract), manifest["identity"], "train vs features")
            # Resume/provenance digest: content-only over the manifest, index and
            # shard/head bytes (absolute model paths are audit info; moving the
            # same store to another directory must not invalidate a resume), and
            # versioned so a changed digest scheme refuses instead of mis-matching.
            feature_source_digest = offline_feature_digest(features_dir)
            log(
                f"train: features from {features_dir.resolve()} "
                f"({manifest.get('num_samples')} samples, seq {manifest.get('seq_length')}, "
                f"{manifest.get('storage_dtype')}, format {manifest.get('format')})"
            )
            target_head = torch.load(features_dir / "target_head.pt", map_location="cpu", weights_only=False)
            if target_head["model_fingerprint"] != contract["target"]["model_fingerprint"]:
                raise RuntimeError("features/target_head.pt was produced from a different target fingerprint.")
            tied_head = bool(target_head.get("tie_word_embeddings", True))
            lm_head_weight = target_head.get("lm_head")
            if not tied_head and lm_head_weight is None:
                raise RuntimeError(
                    "features/target_head.pt has no untied lm_head weight (captured before the head fix). "
                    "Re-run capture_features so training uses the same output head as inference."
                )
            if tied_head and lm_head_weight is not None:
                raise RuntimeError("features/target_head.pt records a tied target but also stores a separate lm_head.")
            embed_weight = target_head["embed_tokens"]

        draft_config = algorithm.build_draft_config(contract, cfg)
        module = algorithm.build_trainer_module(
            draft_config, contract, cfg, embed_weight, lm_head_weight=lm_head_weight
        )
        # Feature layout (ordered capture layers + per-layer width) is a property of
        # the store/source, and it must agree with the frozen contract before any
        # batch is sliced. Consumers pick explicit layer subsets by id; nothing is
        # inferred from tensor shapes.
        from ..contract import contract_capture_layer_ids
        from ..dflash.features import capture_layer_layout

        contract_capture = contract_capture_layer_ids(contract)
        store_capture, store_hidden_size = capture_layer_layout(
            manifest, contract_hidden_size=int(contract["text"]["hidden_size"])
        )
        if store_capture != contract_capture:
            raise RuntimeError(
                f"feature source holds layers {store_capture} but the frozen contract declares "
                f"capture_layer_ids {contract_capture}; set drafter.capture_layer_ids to the store's list "
                "(or recapture) before training."
            )
        module.configure_feature_layout(store_capture, store_hidden_size)
        # A teacher-distillation recipe consumes the target's final hidden
        # states on every step; a source that never captured them would only
        # fail deep inside the first forward, so refuse it up front.
        if getattr(module, "recipe_needs_teacher", False) and not bool(
            manifest.get("stores_final_hidden", False)
        ):
            raise RuntimeError(
                f"algorithm={algorithm.name} train_recipe={module.train_recipe.name!r} distills the "
                "target distribution, but this feature source does not carry the target's final hidden "
                f"states (stores_final_hidden={manifest.get('stores_final_hidden')!r}). Recapture with "
                "capture.store_final_hidden=true, or point --features at a store captured with it."
            )
        init_state = {key: value.clone() for key, value in module.draft_model.state_dict().items()}

        train_dir = ensure_dir(run_dir / "train")
        total_steps = compute_total_steps(len(dataset), train_cfg, steps)
        plan_digest = training_plan_digest(
            cfg, algorithm.name, dataset_len=len(dataset), contract=contract
        )
        plan_version = plan_scheme_version(algorithm.name)
        # Effective dtype of every stage of the path, recorded in the summary.
        # The frozen head must be stored in the drafter's compute dtype; a
        # mismatch is refused in the training loop with an actionable error.
        dtype_report = {
            "feature_storage": manifest.get("storage_dtype"),
            "target_native": (
                str(next(online_source.model.parameters()).dtype).replace("torch.", "")
                if online_source is not None
                else None
            ),
            "drafter_compute": str(train_cfg.get("draft_dtype", "bfloat16")),
            "frozen_embed": str(module.embed_tokens.weight.dtype).replace("torch.", ""),
            "frozen_head": str(module.lm_head.weight.dtype).replace("torch.", ""),
        }
        log(f"train: dtypes {dtype_report}")
        checkpoint_common = {
            "format": "vlm-dflash-ckpt-v1",
            # Which drafter algorithm trained these weights: eval/export hard-fail
            # when a checkpoint is scored with a different algorithm than it was
            # trained with (same idea as the head/identity tags below).
            "algorithm": algorithm.name,
            **algorithm.checkpoint_metadata(contract, cfg, draft_config),
            # Which frozen output head the draft logits were trained against. Eval
            # refuses checkpoints whose head does not match the target's tie state.
            "head": "tied_embedding" if tied_head else "target_lm_head",
            "identity": identity_from_contract(contract),
            # The ordered layer list the training features were captured with (the
            # draft's consumed subset is ``target_layer_ids`` / method context ids).
            "capture_layer_ids": contract_capture_layer_ids(contract),
            # Which feature source trained these weights: resume refuses to mix
            # modes or data, and eval/export surface the mode.
            "feature_mode": mode,
            "feature_source_digest": feature_source_digest,
            "feature_backend": "huggingface" if online_source is not None else "feature_store",
            "draft_device": str(device),
            "draft_backend": device.type,
            # Versioned training-plan identity (seed / batch geometry / optimizer /
            # schedule / dtype / drafter / loss / dataset length): exact resume
            # refuses checkpoints written under a different plan, or before this
            # gate existed.
            "training_plan_version": plan_version,
            "training_plan_digest": plan_digest,
        }
        if checkpoint_common.get("visual_routing"):
            if not manifest.get("visual_probe"):
                raise ValueError("routed training requires single-pass probe metadata in the feature source")
            checkpoint_common["visual_routing"]["probe"] = manifest["visual_probe"]
        if online_source is not None:
            checkpoint_common["target_device"] = str(online_source.target_device)

        resume_state = None
        cross_backend_resume = False
        fork_path = train_cfg.get("fork_state")
        if fork_path and resume:
            raise ValueError("train.fork_state starts a new run from another state; it cannot be combined with --resume.")
        if fork_path:
            # A fork continues another run's exact state (weights, fp32 masters,
            # optimizer, schedule, RNG, data position) as a new run: paired timing
            # windows and batch-geometry points branch from one snapshot. The
            # data and the schedule horizon must be the same; the plan digest may
            # differ only in batch geometry, which the loop re-derives from the
            # consumed sample count.
            resume_state = torch.load(fork_path, map_location="cpu", weights_only=False)
            for key, expected in (
                ("algorithm", algorithm.name),
                ("feature_source_digest", feature_source_digest),
                ("steps_total_planned", total_steps),
            ):
                if resume_state.get(key) != expected:
                    raise RuntimeError(
                        f"train.fork_state {fork_path}: {key}={resume_state.get(key)!r} does not match this run's "
                        f"{expected!r}."
                    )
            resume_state["fork"] = True
            if train_cfg.get("fork_step_override") is not None:
                resume_state["fork_step_override"] = int(train_cfg["fork_step_override"])
            overfit = {"enabled": False, "forked_from": str(fork_path), "fork_step": int(resume_state["step"])}
        elif resume:
            # Read-only gate before any write: a refused resume must leave
            # config / ckpt_init / logs / provenance byte-identical, and a legal
            # resume keeps the original ckpt_init instead of regenerating it.
            resume_dir_cfg2 = train_cfg.get("resume_state_dir")
            resume_read_dir = Path(str(resume_dir_cfg2)) if resume_dir_cfg2 else train_dir
            resume_path = resume_read_dir / "ckpt_last.pt"
            if not resume_path.exists():
                raise FileNotFoundError(f"--resume requested but no resume checkpoint at {resume_path}.")
            resume_state = torch.load(resume_path, map_location="cpu", weights_only=False)
            recorded_backend = resume_state.get("draft_backend")
            cross_backend_resume = recorded_backend is not None and str(recorded_backend) != device.type
            validate_resume_state(
                resume_state,
                algorithm_name=algorithm.name,
                mode=mode,
                feature_source_digest=feature_source_digest,
                total_steps=total_steps,
                contract=contract,
                plan_version=plan_version,
                plan_digest=plan_digest,
                recipe_stage=_expected_recipe_stage(
                    cfg, algorithm.name, step=int(resume_state.get("step", 0)), total_steps=total_steps
                ),
                backend=device.type,
                allow_cross_backend=bool(train_cfg.get("allow_cross_backend_resume", False)),
            )
            overfit = {"enabled": True, "resumed": True}
        else:
            torch.save({**checkpoint_common, "step": 0, "model": init_state}, train_dir / "ckpt_init.pt")
            if online_source is not None:
                online_source.set_phase("overfit")
            try:
                overfit = run_overfit_sanity(cfg, contract, dataset_factory, run_dir, device, module, init_state)
            finally:
                if online_source is not None:
                    online_source.set_phase("train")
            module.draft_model.load_state_dict(init_state)

        log_path = train_dir / "train_log.jsonl"
        if resume_state is None or resume_state.get("fork"):
            if log_path.exists():
                log_path.unlink()
        else:
            # Exact-resume gate passed: make the log reflect the checkpoint's
            # committed progress before the replay appends new rows.
            _reconcile_train_log(log_path, int(resume_state["step"]))
            for name in ("timing_windows.jsonl", "timing_segments.jsonl"):
                _reconcile_train_log(train_dir / name, int(resume_state["step"]), step_key="stop_step")
        epochs_for_cadence = max(1, int(train_cfg.get("num_epochs", 6)))
        steps_per_epoch = max(1, total_steps // epochs_for_cadence)
        cadence_fraction = train_cfg.get("save_every_fraction_of_epoch")
        if cadence_fraction is not None:
            save_every = max(1, int(round(steps_per_epoch * float(cadence_fraction))))
        else:
            save_every = int(train_cfg.get("save_every_steps", max(1, total_steps // 4)))
        milestone_snapshots = bool(train_cfg.get("milestone_snapshots", False))
        from ..objectives import resolve_recipe as _resolve_recipe

        _recipe = _resolve_recipe(cfg, algorithm.name)
        boundary_step = _recipe.split_step(total_steps) if _recipe is not None else None
        extra_save_steps = set()
        if boundary_step is not None and 0 < int(boundary_step) < total_steps:
            extra_save_steps.add(int(boundary_step))
        # Full resumable-state snapshots (model, fp32 masters, optimizer,
        # schedule, RNG, data position) that paired windows fork from.
        snapshot_steps = {int(item) for item in train_cfg.get("snapshot_steps") or [] if 0 < int(item) < total_steps}
        extra_save_steps |= snapshot_steps
        log(
            f"train: save cadence every {save_every} steps "
            f"(stage boundary step={boundary_step}, milestone_snapshots={milestone_snapshots})"
        )

        resume_dir_cfg = train_cfg.get("resume_state_dir")
        resume_state_dir = ensure_dir(Path(str(resume_dir_cfg))) if resume_dir_cfg else train_dir
        if resume_state is not None and resume_state_dir != train_dir:
            log(f"train: resumable state is staged at {resume_state_dir}")

        def write_train_state(state: dict) -> None:
            tmp_path = resume_state_dir / "ckpt_last.pt.tmp"
            torch.save({**checkpoint_common, **state}, tmp_path)
            tmp_path.replace(resume_state_dir / "ckpt_last.pt")
            log(
                f"train: wrote resumable checkpoint (step {state['step']}) -> "
                f"{resume_state_dir / 'ckpt_last.pt'}"
            )
            if int(state["step"]) in snapshot_steps:
                snapshot_state = resume_state_dir / f"state_step{int(state['step']):07d}.pt"
                if not snapshot_state.exists():
                    # A hard link keeps this inode when ckpt_last.pt is replaced later.
                    os.link(resume_state_dir / "ckpt_last.pt", snapshot_state)
                    log(f"train: kept full-state snapshot -> {snapshot_state.name}")
            # Milestone eval-format snapshot: the train-state above is only the
            # resume payload (the eval/export loaders reject it by design), so
            # every scheduled save ALSO drops the pure trainable weights in the
            # same ``vlm-dflash-ckpt-v1`` format eval loads. The final step is
            # covered by ckpt_final.pt and is skipped here.
            if milestone_snapshots and int(state["step"]) < total_steps:
                snapshot_path = train_dir / f"ckpt_step{int(state['step']):07d}.pt"
                snapshot_tmp = snapshot_path.with_name(snapshot_path.name + ".tmp")
                torch.save(
                    {**checkpoint_common, "step": int(state["step"]), "model": state["model"]},
                    snapshot_tmp,
                )
                snapshot_tmp.replace(snapshot_path)
                log(f"train: wrote eval-format milestone snapshot (step {state['step']}) -> {snapshot_path.name}")

        validator = None
        if bool((cfg.get("validation") or {}).get("enabled", False)):
            if online_source is None:
                raise ValueError("validation.enabled needs feature_mode=online (the live target extracts the splits).")
            from .validation import ObjectiveValidator

            validator = ObjectiveValidator(
                cfg, contract, module, online_source, device, train_dir / "validation.jsonl", total_steps=total_steps
            )
        output = run_training_loop(
            module,
            dataset,
            cfg,
            contract,
            device,
            total_steps=total_steps,
            seed=seed,
            shuffle=True,
            log_path=log_path,
            resume_state=resume_state,
            on_checkpoint=write_train_state,
            save_every=save_every,
            extra_save_steps=extra_save_steps,
            validation_hook=validator,
        )
        execution = module.execution_switches() if hasattr(module, "execution_switches") else {}
        if output["summary"].get("stopped_at_step") is not None:
            # train.stop_at_step: a bounded segment (init state, timing window,
            # pilot). The resumable state is written; no final checkpoint or
            # post-training diagnostics, and the train stage is not recorded.
            partial_summary = {
                **output["summary"],
                "partial": True,
                "overfit_sanity": overfit,
                "execution_switches": execution,
                "feature_mode": mode,
                "dtypes": dtype_report,
                "draft_device": str(device),
                "feature_source": online_source.summary() if online_source is not None else None,
            }
            write_json(train_dir / "train_summary.json", partial_summary)
            return partial_summary
        torch.save({**checkpoint_common, "step": output["summary"]["steps"], "model": module.draft_model.state_dict()},
                   train_dir / "ckpt_final.pt")

        from .visual_check import check_drafter_visual_dependence

        visual = check_drafter_visual_dependence(cfg, contract, run_dir, device, module, pair_path=online_pair_path)
        if output.get("gradient_coverage"):
            write_json(train_dir / "gradient_coverage.json", output["gradient_coverage"])
        # Algorithm-specific calibration diagnostics (e.g. DSpark's confidence
        # head): only modules that implement the hook produce an artifact. The
        # calibration pass reads from the same feature source as training, so an
        # online run produces it without a staged capture.
        calibration = None
        if hasattr(module, "calibration_report"):
            from torch.utils.data import DataLoader

            calibration_dataset = dataset_factory()
            calibration_image_token_id = int(contract["tokens"]["image_token_id"])
            calibration_loader = DataLoader(
                calibration_dataset,
                batch_size=int(train_cfg.get("micro_batch_size", 8)),
                shuffle=False,
                collate_fn=lambda batch: collate_features(batch, calibration_image_token_id),
            )
            if online_source is not None:
                online_source.set_phase("calibration")
            try:
                calibration = module.calibration_report(calibration_loader, device)
            finally:
                if online_source is not None:
                    online_source.set_phase("train")
            if calibration is not None:
                calibration["source"] = (
                    "online_target_head_batches" if online_source is not None else "train_features_head_batches"
                )
                write_json(train_dir / "confidence_calibration.json", calibration)
                log(f"train: confidence calibration -> {train_dir / 'confidence_calibration.json'}")
        summary = {
            **output["summary"],
            "overfit_sanity": overfit,
            "visual_dependence": visual,
            "confidence_calibration": calibration,
            "feature_mode": mode,
            "dtypes": dtype_report,
            # Which objective recipe (if any) trained these weights — the same
            # block the checkpoints record, echoed into train_summary.json.
            "train_recipe": checkpoint_common.get("train_recipe"),
            "draft_device": str(device),
            "draft_backend": device.type,
            "cross_backend_resume": cross_backend_resume,
            "execution_switches": execution,
        }
        if online_source is not None:
            summary["feature_source"] = online_source.summary()
            summary["visual_path_check"] = online_visual_check
            summary["draft_device"] = str(device)
        feature_source_record = (
            online_source.summary()
            if online_source is not None
            else {
                "feature_mode": "offline",
                "backend": "feature_store",
                "dir": str(features_dir.resolve()),
                "external": features_dir.resolve() != (run_dir / "features").resolve(),
                "format": manifest.get("format"),
                "num_samples": manifest.get("num_samples"),
                "seq_length": manifest.get("seq_length"),
                "storage_dtype": manifest.get("storage_dtype"),
                "digest": feature_source_digest,
            }
        )
        write_json(train_dir / "train_summary.json", summary)
        if online_source is not None:
            cache = summary.get("feature_source", {}).get("feature_cache") or {}
            if cache.get("enabled"):
                pinned = cache.get("pinned") or {}
                log(
                    f"online cache: policy={cache.get('policy')} hits={cache.get('hits')} "
                    f"misses={cache.get('misses')} hit_rate={cache.get('hit_rate')} "
                    f"evictions={cache.get('evictions')} saved_extractions={cache.get('saved_extractions')}"
                    + (
                        f" admitted={cache.get('admitted_records')} rejected={cache.get('rejected_records')} "
                        f"pinned_records={pinned.get('pinned_records')} pinned_bytes={pinned.get('pinned_bytes')}"
                        if pinned
                        else ""
                    )
                )
        record_stage(
            run_dir,
            "train",
            {
                "identity": identity_from_contract(contract),
                "summary": summary,
                "code": "vlm_dflash.dflash.train.train_dflash",
                "feature_mode": mode,
                "feature_source": feature_source_record,
            },
        )
        return summary
    finally:
        # Free the teacher on every exit path (success and exceptions), so a
        # failed or interrupted run does not leave the target resident in-process.
        if online_source is not None:
            online_source.close()
