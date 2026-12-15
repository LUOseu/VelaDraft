"""Compare initial and trained P-EAGLE predictions on identical offline prefixes."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from vlm_dflash import runtime
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.dflash.features import FeatureStore, capture_layer_layout, offline_feature_digest
from vlm_dflash.jetspec.kd_loss import forward_kl_per_token
from vlm_dflash.provenance import assert_identity, assert_source_identity, identity_from_contract
from vlm_dflash.utils import read_json


def select_anchors(record, width):
    """Up to four evenly spaced known tokens followed by a full answer block."""
    mask = record["loss_mask"] > 0.5
    start, end = record["image_span"]
    if 0 <= start <= end:
        mask[start:end + 1] = False
    # x[1] is the first possible anchor because it needs h[0].
    if mask.numel() < width + 2:
        return []
    eligible = mask[2:].unfold(0, width, 1).all(-1).nonzero().flatten() + 1
    if not eligible.numel():
        return []
    picks = torch.linspace(0, len(eligible) - 1, steps=min(4, len(eligible))).round().long()
    return eligible[picks].tolist()


def _measure(module, store, selected, width, device):
    predictions, teachers = [Counter() for _ in range(width)], [Counter() for _ in range(width)]
    correct = torch.zeros(width, dtype=torch.long)
    total_kl = torch.zeros(width, dtype=torch.float64)
    dtype = module.lm_head.weight.dtype
    for i, (sample_id, positions) in enumerate(selected):
        if not positions:
            continue
        row = store.get(i)
        anchors = torch.tensor([positions], device=device)
        logits = module.draft_logits(
            row["input_ids"][None].to(device=device, dtype=torch.long),
            row["hidden"][None].to(device=device, dtype=dtype), anchors,
        )
        # Slot j predicts x[a+j+1] from the teacher state at a+j.
        hidden = row["final_hidden"].to(device=device, dtype=dtype)
        teacher = module.lm_head(hidden[anchors[..., None] + torch.arange(width, device=device)])
        kl = forward_kl_per_token(teacher.float().log_softmax(-1), logits.float().log_softmax(-1))
        if not torch.isfinite(kl).all():
            raise ValueError(f"Non-finite KL on sample {sample_id!r}.")
        total_kl += kl.double().sum((0, 1)).cpu()
        pred, truth = logits[0].argmax(-1).cpu(), teacher[0].argmax(-1).cpu()
        correct += pred.eq(truth).sum(0)
        for j in range(width):
            predictions[j].update(pred[:, j].tolist())
            teachers[j].update(truth[:, j].tolist())

    count = sum(len(positions) for _, positions in selected)
    slots = []
    for j, hist in enumerate(predictions):
        token, frequency = hist.most_common(1)[0]
        slots.append(dict(
            position=j + 1, count=count, top_id=token, top_fraction=frequency / count,
            constant_top1=len(hist) == 1, mode_baseline_correct=teachers[j][token],
            unique_top_ids=len(hist), teacher_unique_top_ids=len(teachers[j]),
            correct=int(correct[j]), accuracy=int(correct[j]) / count, mean_kl=float(total_kl[j]) / count,
        ))
    return dict(mean_kl=float(total_kl.mean()) / count, slots=slots)


@torch.inference_mode()
def diagnose(run_dir: Path, *, features=None, device=None):
    cfg, contract = read_json(run_dir / "config.json"), read_json(run_dir / "contract.json")
    algo = get_algorithm(cfg["algorithm"])
    if algo.name != "peagle":
        raise ValueError("Expected an offline P-EAGLE run.")
    draft = algo.build_draft_config(contract, cfg)
    width = draft.block_size - 1
    device = device or cfg["train"].get("device", "cpu")
    if runtime.device_type(device) not in ("cpu", "cuda"):
        raise ValueError("Use a CPU or CUDA device for P-EAGLE diagnostics.")
    device = runtime.resolve_device(device)
    store = FeatureStore(features or run_dir / "features", mmap=True)
    algo.validate_feature_manifest(store.manifest, index=store.rows)
    identity = identity_from_contract(contract)
    assert_source_identity(identity, store.manifest["identity"], "diagnostic vs features")
    digest = offline_feature_digest(store.dir)
    head = torch.load(store.dir / "target_head.pt", map_location="cpu", weights_only=True, mmap=True)
    if head["model_fingerprint"] != identity["model_fingerprint"]:
        raise ValueError("Frozen vocabulary weights do not match the target.")
    head_mode = "target_lm_head" if head.get("lm_head") is not None else "tied_embedding"
    checkpoints = {}
    for phase, name in (("before", "ckpt_init.pt"), ("after", "ckpt_final.pt")):
        ckpt = torch.load(run_dir / "train" / name, map_location="cpu", weights_only=True, mmap=True)
        assert_identity(identity, ckpt["identity"], f"diagnostic vs {name}")
        if ckpt.get("feature_source_digest") != digest:
            raise ValueError(f"{name} was trained on a different capture. Check --features.")
        if (ckpt.get("algorithm") != algo.name or ckpt.get("feature_mode") != "offline"
                or ckpt.get("head") != head_mode or ckpt["block_size"] != draft.block_size
                or ckpt.get("peagle") != algo.plan_knobs(cfg)
                or ckpt["capture_layer_ids"] != identity["capture_layer_ids"]
                or ckpt["target_layer_ids"] != draft.target_layer_ids):
            raise ValueError(f"Incompatible P-EAGLE checkpoint {name}.")
        checkpoints[phase] = ckpt
    before, after = checkpoints["before"], checkpoints["after"]
    if before["step"] != 0 or after["step"] <= 0:
        raise ValueError("Expected an initial checkpoint and a trained checkpoint.")
    if before["training_plan_digest"] != after["training_plan_digest"]:
        raise ValueError("Initial and final checkpoints use different training plans.")

    module = algo.build_trainer_module(draft, contract, cfg, head["embed_tokens"], head.get("lm_head"))
    del head
    module.configure_feature_layout(*capture_layer_layout(store.manifest, draft.hidden_size))
    module.eval()
    # The frozen tables are deliberately not registered as draft parameters.
    module.embed_tokens.to(device)
    module.lm_head.to(device)
    module.draft_model.to(device=device, dtype=module.lm_head.weight.dtype)
    selected = [(row["sample_id"], select_anchors(store.get(i), width)) for i, row in enumerate(store.rows)]
    count = sum(len(p) for _, p in selected)
    if not count:
        raise ValueError("No full supervised continuations in this capture.")
    report = dict(
        feature_source_digest=digest, selected_prefixes=count,
        skipped_short_samples=sum(not p for _, p in selected),
        prefix_sha256=hashlib.sha256(json.dumps(selected, separators=(",", ":")).encode()).hexdigest(),
    )
    for phase, ckpt in checkpoints.items():
        module.draft_model.load_state_dict(ckpt["model"], strict=True)
        report[phase] = _measure(module, store, selected, width, device)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--features", type=Path, help="External capture used by training")
    parser.add_argument("--device", help="CPU or CUDA device, defaults to the training device")
    args = parser.parse_args()
    print(json.dumps(diagnose(args.run, features=args.features, device=args.device), indent=2, allow_nan=False))
