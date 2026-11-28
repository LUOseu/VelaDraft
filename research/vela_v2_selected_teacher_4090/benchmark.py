"""Measure the native branch teacher's prefill allocation and output parity."""

import argparse
import hashlib
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_branch_teacher import _synchronized
from scripts.benchmark_video_branch_teacher import prepare
from scripts.capture_video_features import chunked_vision_rope
from vlm_dflash import runtime
from vlm_dflash.config import load_config
from vlm_dflash.dflash.factory import load_checkpoint
from vlm_dflash.dflash.on_policy import draft_anchor_states, sample_proposals
from vlm_dflash.dflash.train_opd import eligible_anchors
from vlm_dflash.provenance import assert_identity, identity_from_contract
from vlm_dflash.target.branch_scoring import prefill_branch_teacher, score_teacher_branches
from vlm_dflash.target.load import load_target
from vlm_dflash.utils import read_json, sha256_file, write_json


def tensor_digest(tensor):
    data = tensor.contiguous().cpu().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def logical_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def run_window(model, draft, inputs, anchors, mode, *, audit):
    device = model.device
    layer_ids = draft.target_layer_ids
    runtime.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    state, elapsed = _synchronized(
        lambda: prefill_branch_teacher(model, inputs, hidden_layer_ids=layer_ids if mode == "selected" else None),
        device,
    )
    used = {
        "mode": mode,
        "prefill_seconds": elapsed,
        "start_allocated_bytes": baseline,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "live_after_prefill_bytes": torch.cuda.memory_allocated(device),
        "retained_hidden_slots": [i for i, value in enumerate(state.hidden_states) if value is not None],
        "retained_hidden_bytes": logical_bytes(state.hidden_states),
        "retained_kv_bytes": sum(logical_bytes((layer.keys, layer.values)) for layer in state.past_key_values.layers),
    }
    if audit:
        features = draft_anchor_states(draft, model, state, inputs["input_ids"], anchors, horizon=7, backend="vela_attn")
        paths = sample_proposals(
            model.lm_head, features, temperature=1.0, branches=2, chunk_rows=64,
            generator=torch.Generator(device=device).manual_seed(42),
        ).flatten(0, 1)
        scores = score_teacher_branches(model, state, anchors.repeat_interleave(2), paths, mode="tree")
        used["audit"] = {
            "mrope_sha256": tensor_digest(state.position_ids[:, 0].to(torch.int32)),
            "layer_sha256": {str(i): tensor_digest(state.hidden_states[i + 1]) for i in layer_ids},
            "final_sha256": tensor_digest(state.hidden_states[-1]),
            "draft_sha256": tensor_digest(features),
            "proposal_sha256": tensor_digest(paths),
            "teacher_sha256": tensor_digest(scores),
            "head_sha256": tensor_digest(model.lm_head(scores)),
        }
    return used


@torch.no_grad()
def run(args):
    cfg, contract = load_config(args.config), read_json(args.contract)
    identity = identity_from_contract(contract)
    model, processor = load_target(cfg, contract, device="cuda:0")
    model.eval().requires_grad_(False)
    draft, metadata = load_checkpoint(args.checkpoint)
    assert_identity(identity, metadata["identity"], "selected teacher checkpoint")
    dtype = model.get_input_embeddings().weight.dtype
    draft.to(device=model.device, dtype=dtype).eval()
    draft.config._attn_implementation = "sdpa"
    inputs, ref, ref_sha = prepare(processor, model, args.case, identity)
    candidates = eligible_anchors(torch.arange(inputs["input_ids"].numel()) >= ref["prompt_tokens"], 7)
    anchors = candidates[torch.randperm(len(candidates), generator=torch.Generator().manual_seed(42))[:4]].sort().values
    anchors = anchors.to(model.device)
    report = {
        "complete": False, "options": {"modes": args.modes, "warmup": args.warmup, "vision_rope_chunk_rows": args.rope_chunk},
        "device": runtime.device_name(model.device), "torch": str(torch.__version__), "dtype": str(dtype),
        "target_attention_backend": model.config.text_config._attn_implementation,
        "draft_layer_ids": draft.target_layer_ids,
        "checkpoint_sha256": sha256_file(args.checkpoint), "reference_sha256": ref_sha,
        "video_tokens": ref["video_tokens"], "sequence_tokens": ref["sequence_tokens"],
        "prompt_ids_sha256": ref["prompt_ids_sha256"], "mrope_sha256": ref["position3_sha256"],
        "anchors": anchors.tolist(), "windows": [],
    }
    write_json(args.output, report)
    try:
        with chunked_vision_rope(args.rope_chunk):
            if args.warmup:
                for mode in dict.fromkeys(args.modes):
                    run_window(model, draft, inputs, anchors, mode, audit=False)
            audited = set()
            for mode in args.modes:
                row = run_window(model, draft, inputs, anchors, mode, audit=mode not in audited)
                if "audit" in row and row["audit"]["mrope_sha256"] != ref["position3_sha256"]:
                    raise ValueError("The native capture and teacher used different MRoPE positions.")
                audited.add(mode)
                report["windows"].append(row)
                write_json(args.output, report)
                print(mode, row["prefill_seconds"], row["peak_allocated_bytes"], flush=True)
    except torch.OutOfMemoryError:
        report["out_of_memory"] = True
        write_json(args.output, report)
        raise
    report["complete"] = True
    write_json(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "contract", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--case", required=True, nargs=3, type=Path)
    parser.add_argument("--modes", required=True, nargs="+", choices=("all", "selected"))
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--rope-chunk", type=int, default=0)
    run(parser.parse_args())
