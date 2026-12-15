"""Greedy P-EAGLE reference evaluation on a single Qwen2.5-VL or Qwen3-VL image.

Only the target caches its prefix. Recomputing the draft from committed
features keeps this a correctness check independent of draft KV rollback.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import DynamicCache

from .. import runtime
from ..dflash.draft_model import (
    _bounded_acceptance_counts,
    extract_context_feature,
    verify_sdpa_backend_switch_enabled,
)


def _propose(draft, target, tokens, features, depth):
    # For a known anchor at a, pair x[1:a+1] with h[0:a] just as in training.
    embeddings = target.get_input_embeddings()(tokens[:, 1:])
    states = draft(embeddings, features, depth)
    head = target.get_output_embeddings()
    return head(states.to(head.weight)).argmax(dim=-1)[0].tolist()


def _verify_backend(target, device):
    if (verify_sdpa_backend_switch_enabled() and device.type == "cuda"
            and target.config._attn_implementation == "sdpa"):
        return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])
    return nullcontext()


@torch.inference_mode()
def spec_generate(
    draft,
    target,
    input_ids,
    max_new_tokens,
    stop_token_ids,
    temperature,
    target_kwargs=None,
    return_stats=False,
    sequential_target_verification=True,
    strict_parallel_margin=None,
    *,
    timing_devices=None,
):
    """Verify proposals one token at a time. Only committed tokens enter the target cache."""
    if not sequential_target_verification or strict_parallel_margin is not None:
        raise ValueError("P-EAGLE requires sequential target verification (eval.verification=sequential).")
    if temperature != 0:
        raise ValueError("P-EAGLE reference evaluation supports greedy decoding only.")
    if target.config.model_type not in {"qwen2_5_vl", "qwen3_vl"}:
        raise ValueError("P-EAGLE requires a Qwen2.5-VL or dense Qwen3-VL target.")
    if input_ids.ndim != 2 or input_ids.size(0) != 1 or not input_ids.size(1):
        raise ValueError("P-EAGLE requires a single nonempty prompt.")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative.")
    kwargs = dict(target_kwargs or {})
    grid = kwargs.get("image_grid_thw")
    types = kwargs.get("mm_token_type_ids")
    if (grid is None or grid.shape != (1, 3) or kwargs.get("pixel_values") is None
            or types is None or types.shape != input_ids.shape or not (types == 1).any()
            or (types == 2).any() or kwargs.get("video_grid_thw") is not None
            or kwargs.get("pixel_values_videos") is not None):
        raise ValueError("P-EAGLE requires one image with pixel_values, image_grid_thw and mm_token_type_ids.")
    mask = kwargs.setdefault("attention_mask", torch.ones_like(input_ids))
    if mask.shape != input_ids.shape or not mask.all():
        raise ValueError("P-EAGLE requires an unpadded prompt.")

    device = input_ids.device
    events = []
    phases = {"target_prefill": [], "draft": [], "target_verify": []}

    @contextmanager
    def timed(name):
        if not return_stats:
            yield
            return
        run = runtime.TimingRun.start(device, devices=timing_devices)
        yield
        run.stop()
        phases[name].append(run)

    prompt = input_ids.size(1)
    limit = prompt + max_new_tokens
    tokens = input_ids.new_empty((1, limit))
    tokens[:, :prompt] = input_ids
    count = prompt
    calls = 0
    stop = set(stop_token_ids or ())
    if max_new_tokens:
        attention = mask.new_ones((1, limit))
        layers = draft.config.target_layer_ids
        cache = DynamicCache(config=target.config)
        with timed("target_prefill"):
            # HF builds the text axis and three multimodal axes. Increment
            # all four from the final prompt position for generated text.
            positions = target._prepare_position_ids_for_generation(input_ids, kwargs)
            out = target(input_ids=input_ids, **kwargs, position_ids=positions, past_key_values=cache,
                         use_cache=True, output_hidden_states=True, logits_to_keep=1)
            first = int(out.logits[0, -1].argmax())
            tokens[0, prompt] = first
            features = extract_context_feature(out.hidden_states, layers, device=device)
            history = features.new_empty((1, limit, features.size(-1)))
            history[:, :prompt] = features
            del out, features
        calls = 1
        count += 1
        stopped = first in stop
        anchor = prompt
        while anchor < limit:
            remaining = limit - count
            depth = min(draft.config.block_size - 1, remaining) if not stopped else 0
            accepted = 0
            if depth:
                with timed("draft"):
                    proposal = _propose(draft, target, tokens[:, :count], history[:, :anchor], depth)
                # An extra target step after a fully accepted block supplies the next anchor.
                for slot in range(min(depth + 1, remaining)):
                    pos = count - 1
                    with timed("target_verify"), _verify_backend(target, device):
                        out = target(input_ids=tokens[:, pos:count], attention_mask=attention[:, :count],
                                     position_ids=positions[..., -1:] + (count - prompt),
                                     past_key_values=cache, use_cache=True, output_hidden_states=True,
                                     logits_to_keep=1)
                        history[:, pos:count] = extract_context_feature(out.hidden_states, layers, device=device)
                        winner = int(out.logits[0, -1].argmax())
                        del out
                    calls += 1
                    tokens[0, count] = winner
                    count += 1
                    stopped = winner in stop
                    matched = slot < depth and proposal[slot] == winner
                    accepted += int(matched)
                    if stopped or not matched:
                        break

            # Match the shared accounting: an anchor at the budget boundary
            # contributes a round with zero in-range proposal opportunities.
            offered, accepted = _bounded_acceptance_counts(
                start=anchor, max_length=count if stopped else limit,
                block_size=draft.config.block_size, acceptance_length=accepted,
            )
            events.append({"generated_position": anchor - prompt + 1,
                           "draft_tokens": offered, "accepted_tokens": accepted})
            if stopped:
                break
            anchor += accepted + 1

    result = tokens[:, :count]
    if not return_stats:
        return result
    return result, {
        "draft_tokens": sum(e["draft_tokens"] for e in events),
        "accepted_tokens": sum(e["accepted_tokens"] for e in events),
        "verify_steps": len(events),
        "target_forward_calls": calls,
        "acceptance_events": events,
        **{f"{name}_seconds": sum(run.elapsed_seconds() for run in runs) for name, runs in phases.items()},
    }
