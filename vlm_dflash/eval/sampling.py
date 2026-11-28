"""Paired HF target-only and sequential target-verifier sampling checks."""

from __future__ import annotations

import hashlib
import time
import unicodedata
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image
from transformers import GenerationConfig

from .. import runtime
from ..adapters import adapter_for_model
from ..data.sharegpt import row_image_paths
from ..dflash.draft_model import verify_sdpa_backend_parity
from ..target.prompts import encode_conversation, messages_from_row
from ..utils import sha256_json
from .accept import summarize_samples


def prepare_request(processor, row: dict, media_dir: Path) -> dict:
    """Render the held-out prompt with its image and any previous chat turns."""
    last_user = max(index for index, turn in enumerate(row["conversations"])
                    if str(turn.get("from", "")).lower() in {"human", "user"})
    messages, image_indices = messages_from_row(row, upto=last_user + 1)
    if not image_indices:
        raise ValueError(f"Request {row['id']!r} has no images in its rendered conversation.")
    paths = row_image_paths(row, media_dir)
    images = []
    for index in image_indices:
        with Image.open(paths[index]) as image:
            images.append(image.convert("RGB"))
    return dict(encode_conversation(processor, messages, images, add_generation_prompt=True))


def input_fingerprints(inputs: dict) -> dict:
    return {
        name: {
            "shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "sha256": hashlib.sha256(tensor.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
        }
        for name, tensor in inputs.items()
    }


def request_seed(request_id: str, seed: int) -> int:
    """Derive a seed independent of request order, shared by both arms."""
    return int(sha256_json([request_id, seed])[:16], 16)


@contextmanager
def _seeded_rng(device: torch.device, seed: int):
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        yield


def _target_only(model, input_ids, kwargs, max_new_tokens, stop_ids, temperature):
    original = model.generation_config
    do_sample = temperature == 1.0
    config = GenerationConfig(
        do_sample=do_sample, temperature=1.0, num_beams=1, num_return_sequences=1,
        top_k=0 if do_sample else None, top_p=1.0, typical_p=1.0, repetition_penalty=1.0,
        max_new_tokens=max_new_tokens, eos_token_id=stop_ids, pad_token_id=original.pad_token_id,
        bos_token_id=original.bos_token_id, use_cache=True, cache_implementation="dynamic", disable_compile=True,
    )
    # Pass generation settings explicitly so that None also clears inherited
    # filters and stopping rules without mutating the shared model.
    settings = {
        key: value for key, value in vars(config).items()
        if not key.startswith("_") and key != "transformers_version"
        and (value is not None or getattr(original, key, None) is not None)
    }
    return model.generate(input_ids=input_ids, **kwargs, **settings)


@torch.inference_mode()
def run_pair(model, draft, inputs: dict, *, temperature: float, seed: int, max_new_tokens: int,
             stop_ids: list[int], target_first: bool, tokenizer=None) -> dict:
    """Run unwarped HF generate() and spec_generate() with the same RNG seed."""
    if temperature not in (0.0, 1.0):
        raise ValueError("Use temperature 0 or 1 for the paired sampling protocol.")
    input_ids = inputs["input_ids"]
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("Run exactly one prompt per pair.")
    device = input_ids.device
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("The paired RNG protocol supports CPU and CUDA.")
    kwargs = adapter_for_model(model).forward_kwargs_from_inputs(inputs)
    order = ("target_only", "drafter") if target_first else ("drafter", "target_only")
    result = {"arm_order": list(order)}
    calls = 0

    def count_target_forward(_module, _args):
        nonlocal calls
        calls += 1

    handle = model.register_forward_pre_hook(count_target_forward)
    try:
        for arm in order:
            calls = 0
            with _seeded_rng(device, seed):
                runtime.synchronize(device)
                start = time.perf_counter()
                if arm == "target_only":
                    output = _target_only(model, input_ids, kwargs, max_new_tokens, stop_ids, temperature)
                    stats = {}
                else:
                    with verify_sdpa_backend_parity():
                        output, stats = draft.spec_generate(
                            model, input_ids, max_new_tokens, stop_ids, temperature, target_kwargs=kwargs,
                            sequential_target_verification=True, return_stats=True,
                        )
                runtime.synchronize(device)
                wall_seconds = time.perf_counter() - start
            if arm == "drafter" and stats["target_forward_calls"] != calls:
                raise RuntimeError("Speculative target-forward count differs from observed target calls.")
            prompt_len = input_ids.shape[1]
            tokens = output[0, prompt_len:].tolist()
            reason = "eos" if tokens and tokens[-1] in stop_ids else "length" if len(tokens) == max_new_tokens else "short"
            result[arm] = {
                **stats, "tokens": tokens, "new_tokens": len(tokens), "finish_reason": reason,
                "prefix_preserved": torch.equal(output[:, :prompt_len], input_ids),
                "target_forward_calls": calls, "wall_seconds": wall_seconds,
            }
            if tokenizer is not None:
                result[arm]["text"] = tokenizer.decode(tokens, skip_special_tokens=True)
    finally:
        handle.remove()
    target, verified = result["target_only"], result["drafter"]
    left, right = target["tokens"], verified["tokens"]
    result["token_exact"] = target["prefix_preserved"] and verified["prefix_preserved"] and left == right
    result["first_differing_output_index"] = None if left == right else next(
        (index for index, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)),
    )
    return result


def summarize_pairs(records: list[dict], block_size: int) -> dict:
    # summarize_samples follows the DFlash convention, where block size includes the anchor.
    exact = sum(row["token_exact"] for row in records)
    return {
        "pairs": len(records), "token_exact_pairs": exact, "token_mismatch_pairs": len(records) - exact,
        "target_only": {
            "new_tokens": sum(row["target_only"]["new_tokens"] for row in records),
            "target_forward_calls": sum(row["target_only"]["target_forward_calls"] for row in records),
            "eos": sum(row["target_only"]["finish_reason"] == "eos" for row in records),
        },
        "drafter": {
            **summarize_samples([row["drafter"] for row in records], block_size),
            "eos": sum(row["drafter"]["finish_reason"] == "eos" for row in records),
        },
    }


@dataclass(frozen=True)
class Reference:
    task: str
    answers: tuple[str, ...]


def _normalize_answer(answer: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", answer).casefold().split())


def score_pair(pair: dict, reference: Reference) -> None:
    """Whole-answer normalized exact match against explicit reference answers."""
    normalized = {_normalize_answer(answer) for answer in reference.answers}
    pair["task"] = reference.task
    for arm in ("target_only", "drafter"):
        item = pair[arm]
        item["reference_score"] = int(_normalize_answer(item["text"]) in normalized)


def summarize_references(records: list[dict], *, bootstrap_resamples: int, bootstrap_seed: int) -> dict:
    """Average seeds within a request and resample intact request-level pairs."""
    by_task = defaultdict(lambda: defaultdict(list))
    for row in records:
        by_task[row["task"]][row["id"]].append(row)
    rng = np.random.default_rng(bootstrap_seed)
    report = {}
    for task, requests in sorted(by_task.items()):
        target, drafter = (np.array([
            mean(row[arm]["reference_score"] for row in rows) for _, rows in sorted(requests.items())
        ]) for arm in ("target_only", "drafter"))
        differences = drafter - target
        count = len(requests)
        interval = None
        if count >= 2:
            draws = rng.integers(count, size=(bootstrap_resamples, count))
            interval = np.quantile(differences[draws].mean(axis=1), [0.025, 0.975]).tolist()
        report[task] = {
            "requests": count, "pairs": sum(len(rows) for rows in requests.values()),
            "target_only_mean": float(target.mean()), "drafter_mean": float(drafter.mean()),
            "drafter_minus_target": float(differences.mean()), "paired_request_bootstrap_95ci": interval,
        }
    return report
