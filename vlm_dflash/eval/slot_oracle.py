"""Measure fixed-anchor trunk and proposal-head quality on two causal histories."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite

import torch

from ..adapters import adapter_for_model
from ..dflash.draft_model import verify_sdpa_backend_parity
from ..dflash.on_policy import draft_anchor_states
from ..dspark.model import Qwen3DSparkDraftModel
from ..target.branch_scoring import prefill_branch_teacher, score_teacher_branches
from ..utils import sha256_json
from .accept import summarize_samples
from .equivalence import sequences_equal


def full_vocab_overlap(draft_logits, target_logits, *, temperature):
    """Return 1−TV of the draft and target laws on the same causal prefix."""
    if not isfinite(temperature) or temperature <= 0 or draft_logits.shape != target_logits.shape:
        raise ValueError("Full-vocabulary overlap requires aligned logits and a finite positive temperature.")
    dtype = torch.float64 if torch.float64 in (draft_logits.dtype, target_logits.dtype) else torch.float32
    q = (draft_logits.to(dtype) / temperature).softmax(-1)
    p = (target_logits.to(dtype) / temperature).softmax(-1)
    return torch.minimum(p, q).sum(-1).clamp(max=1)


def selector_overlap(scores, candidate_ids, target_logits, *, temperature):
    """Return selector overlap and the teacher's full-vocabulary mass on its support."""
    if (not isfinite(temperature) or temperature <= 0 or scores.shape != candidate_ids.shape
            or scores.shape[:-1] != target_logits.shape[:-1]):
        raise ValueError("Selector overlap requires aligned scores, candidate IDs, logits and positive temperature.")
    dtype = torch.float64 if torch.float64 in (scores.dtype, target_logits.dtype) else torch.float32
    q = (scores.to(dtype) / temperature).softmax(-1)
    p = (target_logits.to(dtype) / temperature).softmax(-1).gather(-1, candidate_ids)
    return torch.minimum(p, q).sum(-1).clamp(max=1), p.sum(-1).clamp(max=1)


def _predecessors(anchor_tokens, suffix_tokens):
    return torch.cat((anchor_tokens[:, None], suffix_tokens[:, :-1]), dim=-1)


def draft_proposal_width(draft):
    """Count drafted suffix positions in a full verification round."""
    return draft.block_size if draft.sample_from_anchor else draft.block_size - 1


def proposal_choices(draft, unary, states, anchor_tokens, reference_tokens, *, top_k, include_scores=False):
    """Return unary candidates and served proposals on the two predecessor walks."""
    markov = getattr(draft, "markov_head", None)
    if markov is not None:
        proposed, self_logits = markov.sample_block_tokens(
            unary, first_prev_token_ids=anchor_tokens, hidden_states=states,
        )
        prev_embeddings = markov.get_prev_embeddings(_predecessors(anchor_tokens, reference_tokens))
        features = markov.conditional_block_features(prev_embeddings, states)
        forced_logits = unary + markov.project_bias(features)
        choices = (unary.topk(top_k, dim=-1).indices, forced_logits.argmax(-1), proposed)
        return (*choices, forced_logits, self_logits) if include_scores else choices
    selector = getattr(draft, "candidate_selector", None)
    if selector is None:
        top1 = unary.argmax(-1)
        choices = (unary.topk(top_k, dim=-1).indices, top1, top1)
        return (*choices, None, None) if include_scores else choices
    if top_k != selector.top_k:
        raise ValueError(f"DFlash2 serves selector_top_k={selector.top_k}, got diagnostic top_k={top_k}.")
    forced_predecessors = _predecessors(anchor_tokens, reference_tokens)
    self_predecessor = anchor_tokens[:, None]
    candidates, forced, proposed = [], [], []
    forced_logits, self_logits = [], []
    for slot in range(unary.size(1)):
        slot_logits = unary[:, slot:slot + 1, :]
        slot_states = states[:, slot:slot + 1, :]
        ids, scores = selector.select(slot_logits, slot_states, self_predecessor)
        forced_scores = selector.score_candidates(
            slot_logits, slot_states, forced_predecessors[:, slot:slot + 1], ids
        )
        self_predecessor = ids.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
        candidates.append(ids)
        proposed.append(self_predecessor)
        forced.append(ids.gather(-1, forced_scores.argmax(-1, keepdim=True)).squeeze(-1))
        if include_scores:
            forced_logits.append(forced_scores)
            self_logits.append(scores)
    choices = (torch.cat(candidates, dim=1), torch.cat(forced, dim=1), torch.cat(proposed, dim=1))
    return (*choices, torch.cat(forced_logits, dim=1), torch.cat(self_logits, dim=1)) if include_scores else choices


def _reference_trunk(target, inputs, reference_prefix):
    state = prefill_branch_teacher(target, inputs)
    # The native text decoder continues the visual prefill with its original
    # positions. Generated control-token IDs are text embeddings here.
    offsets = torch.arange(1, reference_prefix.size(1) + 1, device=reference_prefix.device)
    positions = state.position_ids[..., -1:] + offsets
    continuation = target.model.language_model(
        input_ids=reference_prefix,
        position_ids=positions,
        past_key_values=state.past_key_values,
        use_cache=True,
        output_hidden_states=True,
        return_dict=True,
    )
    return replace(
        state,
        hidden_states=tuple(torch.cat((prefix, suffix), dim=1)
                            for prefix, suffix in zip(state.hidden_states, continuation.hidden_states, strict=True)),
        position_ids=torch.cat((state.position_ids, positions), dim=-1),
        past_key_values=continuation.past_key_values,
        text_mask=torch.cat((state.text_mask, torch.ones_like(reference_prefix[0], dtype=torch.bool))),
    )


def _observe(target, trunk, anchors, paths, unary, candidates, choices, *, temperature, teacher_mode,
             selector_logits, markov_logits, confidence):
    teacher_states = score_teacher_branches(target, trunk, anchors, paths, mode=teacher_mode)
    logits = target.lm_head(teacher_states)
    target_top1 = logits.argmax(-1)
    # Transfer once per tensor, then build auditable rows on the host.
    columns = (
        target_top1.tolist(),
        unary.argmax(-1).tolist(),
        candidates.tolist(),
        choices.tolist(),
        full_vocab_overlap(unary, logits, temperature=temperature).tolist(),
    )
    metrics = {}
    if selector_logits is not None:
        overlap, mass = selector_overlap(selector_logits, candidates, logits, temperature=temperature)
        metrics.update(selector_one_minus_tv=overlap.tolist(), target_candidate_mass=mass.tolist())
    if markov_logits is not None:
        metrics["markov_one_minus_tv"] = full_vocab_overlap(markov_logits, logits, temperature=temperature).tolist()
    if confidence is not None:
        metrics["confidence_probability"] = confidence.tolist()
    return ((observation, {key: values[index] for key, values in metrics.items()})
            for index, observation in enumerate(zip(*columns, strict=True)))


def _rows(observation, *, width):
    columns, metrics = observation
    for slot, (target, top1, candidates, picked, overlap) in enumerate(zip(*columns, strict=True)):
        if slot == width:
            break
        row = {
            "slot": slot,
            "target_token_id": target,
            "trunk_top1_id": top1,
            "trunk_topK_ids": candidates,
            "draft_token_id": picked,
            "one_minus_tv": overlap,
            "trunk_topK_hit": target in candidates,
            "trunk_top1_hit": top1 == target,
            "selector_hit": picked == target if "selector_one_minus_tv" in metrics else None,
            "proposal_hit": picked == target,
        }
        row.update((key, values[slot]) for key, values in metrics.items())
        yield row


def _oracle_anchors(target, draft, inputs, reference, *, max_new_tokens, max_anchors, top_k,
                    temperature, teacher_mode, stop_ids):
    eligible = len(reference) - 1
    if eligible < 1:
        return []
    width = draft_proposal_width(draft)
    count = min(eligible, max_anchors)
    offsets = [i * (eligible - 1) // (count - 1) for i in range(count)] if count > 1 else [0]
    prompt = inputs["input_ids"]
    output = prompt.new_tensor(reference)
    generated_anchors = prompt.new_tensor(offsets)
    anchors = generated_anchors + prompt.size(1)
    prefix = output[:offsets[-1] + 1].unsqueeze(0)
    ids = torch.cat((prompt, prefix), dim=1)
    trunk = _reference_trunk(target, inputs, prefix)
    # The block mask exposes only context strictly before each anchor. Both
    # histories use the same unary logits from the anchor token and mask block.
    states = draft_anchor_states(draft, target, trunk, ids, anchors, horizon=width, backend="sdpa")
    unary = target.lm_head(states)
    reference_offsets = generated_anchors[:, None] + torch.arange(1, width + 1, device=ids.device)
    # Tail padding keeps the teacher batch rectangular. Only real slots are reported.
    forced_paths = output[reference_offsets.clamp(max=len(reference) - 1)]
    anchor_tokens = output[generated_anchors]
    candidates, forced_choices, self_paths, forced_logits, self_logits = proposal_choices(
        draft, unary, states, anchor_tokens, forced_paths, top_k=top_k, include_scores=True
    )
    has_selector = getattr(draft, "candidate_selector", None) is not None
    markov = getattr(draft, "markov_head", None)

    def observe(paths, choices, proposal_logits):
        confidence = None
        if getattr(draft, "confidence_head", None) is not None:
            prev_embeddings = (markov.get_prev_embeddings(_predecessors(anchor_tokens, paths))
                               if draft.confidence_head_with_markov else None)
            confidence = draft.confidence_logits(states, prev_embeddings).float().sigmoid()
        return _observe(
            target, trunk, anchors, paths, unary, candidates, choices,
            temperature=temperature, teacher_mode=teacher_mode, confidence=confidence,
            selector_logits=proposal_logits if has_selector else None,
            markov_logits=proposal_logits if markov is not None else None,
        )

    forced = observe(forced_paths, forced_choices, forced_logits)
    self_draft = observe(self_paths, self_paths, self_logits)
    records = []
    for offset, forced_obs, self_obs in zip(offsets, forced, self_draft, strict=True):
        true_suffix = reference[offset + 1:offset + width + 1]
        forced_rows = list(_rows(forced_obs, width=len(true_suffix)))
        for slot, true_id in zip(forced_rows, true_suffix, strict=True):
            slot["reference_token_id"] = true_id
            slot["target_matches_reference"] = slot["target_token_id"] == true_id
        first_rejection = None
        still_on_reference = True
        self_rows = []
        self_width = min(width, max_new_tokens - offset - 1)
        for slot in _rows(self_obs, width=self_width):
            index = slot["slot"]
            true_id = true_suffix[index] if index < len(true_suffix) else None
            slot["reference_token_id"] = true_id
            slot["history_matches_reference"] = still_on_reference
            slot["after_first_rejection"] = first_rejection is not None
            if first_rejection is None and not slot["proposal_hit"]:
                first_rejection = index
            slot["accepted_in_prefix"] = first_rejection is None
            self_rows.append(slot)
            still_on_reference = still_on_reference and slot["draft_token_id"] == true_id
            if slot["draft_token_id"] in stop_ids:
                break
        records.append({
            "generated_anchor_index": offset,
            "absolute_anchor_index": prompt.size(1) + offset,
            "anchor_token_id": reference[offset],
            "teacher_forced": forced_rows,
            "self_draft": self_rows,
            "accepted_prefix": len(self_rows) if first_rejection is None else first_rejection,
            "first_rejection_slot": first_rejection,
        })
    return records


@torch.inference_mode()
def diagnose_prompt(target, draft, entry, *, max_new_tokens, max_anchors, top_k, temperature, teacher_mode, stop_ids):
    """Evaluate paired fixed anchors and separately execute the normal greedy decoder."""
    dspark = isinstance(draft, Qwen3DSparkDraftModel)
    if (draft.training or draft.inference_in_block_causal or draft.projector_type
            or (draft.sample_from_anchor and not dspark)
            or draft.visual_conditioning_enabled or draft.config._attn_implementation != "sdpa"):
        raise ValueError("The slot Oracle requires a full-context, bidirectional, fixed-anchor SDPA draft in eval mode.")
    if not 1 <= top_k <= target.lm_head.weight.size(0):
        raise ValueError("top_k must fall within the target vocabulary size.")
    inputs = entry["inputs"]
    ids = inputs["input_ids"]
    kwargs = adapter_for_model(target).forward_kwargs_from_inputs(inputs)
    reference = entry["tokens"]
    anchors = _oracle_anchors(
        target, draft, {**kwargs, "input_ids": ids}, reference, max_new_tokens=max_new_tokens,
        max_anchors=max_anchors, top_k=top_k, temperature=temperature, teacher_mode=teacher_mode, stop_ids=stop_ids,
    )
    with verify_sdpa_backend_parity():
        output, stats = draft.spec_generate(
            target=target, input_ids=ids, max_new_tokens=max_new_tokens, stop_token_ids=sorted(stop_ids),
            temperature=0.0, target_kwargs=kwargs, return_stats=True, sequential_target_verification=True,
        )
    deployed = output[0, entry["prompt_len"]:].tolist()
    events = [
        {**event, "first_rejection_slot": (event["accepted_tokens"]
            if event["accepted_tokens"] < event["draft_tokens"] else None)}
        for event in stats["acceptance_events"]
    ]
    return {
        "id": entry["id"],
        "prompt_tokens": entry["prompt_len"],
        "prompt_ids_sha256": sha256_json(ids[0].tolist()),
        "image_tokens": int(ids.eq(target.config.image_token_id).sum()),
        "target_greedy_ids": reference,
        **({"proposal_width": draft_proposal_width(draft)} if dspark else {}),
        "anchors": anchors,
        "deployed_greedy": {
            "generated_ids": deployed,
            "token_exact": sequences_equal(deployed, reference, stop_ids),
            "new_tokens": len(deployed),
            "verify_steps": int(stats["verify_steps"]),
            "target_forward_calls": int(stats["target_forward_calls"]),
            "accepted_tokens": int(stats["accepted_tokens"]),
            "draft_tokens": int(stats["draft_tokens"]),
            "acceptance_events": events,
        },
    }


def _slot_summary(rows, slot, *, probability_keys):
    def mean(key, subset=rows):
        values = [row[key] for row in subset if row.get(key) is not None]
        return sum(values) / len(values) if values else None

    return {
        "slot": slot,
        "observations": len(rows),
        "one_minus_tv": mean("one_minus_tv"),
        "trunk_topK_hit": mean("trunk_topK_hit"),
        "trunk_top1_hit": mean("trunk_top1_hit"),
        "selector_hit": mean("selector_hit"),
        "selector_hit_given_trunk_topK": mean("selector_hit", [row for row in rows if row["trunk_topK_hit"]]),
        "proposal_hit": mean("proposal_hit"),
        "target_matches_reference": mean("target_matches_reference"),
        **{key: mean(key) for key in probability_keys},
    }


def _paired_history_deltas(anchors, slot, *, has_markov_probabilities):
    pairs = [(anchor["teacher_forced"][slot], anchor["self_draft"][slot]) for anchor in anchors
             if min(len(anchor["teacher_forced"]), len(anchor["self_draft"])) > slot]

    def delta(key):
        values = [self_draft[key] - forced[key] for forced, self_draft in pairs
                  if self_draft.get(key) is not None and forced.get(key) is not None]
        return sum(values) / len(values) if values else None

    return {
        "slot": slot,
        "paired_observations": len(pairs),
        "diverged_histories": sum(not self_draft["history_matches_reference"] for _, self_draft in pairs),
        "one_minus_tv_self_minus_forced": delta("one_minus_tv"),
        **({"markov_one_minus_tv_self_minus_forced": delta("markov_one_minus_tv")}
           if has_markov_probabilities else {}),
    }


def summarize_oracle(samples, *, block_size, proposal_width=None):
    """Aggregate rates with explicit denominators and original verifier rounds."""
    if proposal_width is None:
        legacy_width = block_size - 1
        proposal_width = max((sample.get("proposal_width", legacy_width) for sample in samples), default=legacy_width)
    anchors = [anchor for sample in samples for anchor in sample["anchors"]]
    slots = range(proposal_width)
    histories = {path: [row for anchor in anchors for row in anchor[path]] for path in ("teacher_forced", "self_draft")}
    self_rows = histories["self_draft"]
    probability_keys = []
    if any("selector_one_minus_tv" in row for row in self_rows):
        probability_keys.extend(("selector_one_minus_tv", "target_candidate_mass"))
    probability_keys.extend(key for key in ("markov_one_minus_tv", "confidence_probability")
                            if any(key in row for row in self_rows))
    has_markov_probabilities = "markov_one_minus_tv" in probability_keys
    histories["self_draft_after_rejection"] = [row for row in self_rows if row["after_first_rejection"]]
    oracle = {
        "anchors": len(anchors),
        "num_prompts_with_anchors": sum(bool(sample["anchors"]) for sample in samples),
        "mean_accepted_prefix": sum(anchor["accepted_prefix"] for anchor in anchors) / len(anchors) if anchors else None,
        "first_rejection_slot_counts": [sum(anchor["first_rejection_slot"] == slot for anchor in anchors)
                                        for slot in slots],
        "all_offered_accepted": sum(anchor["first_rejection_slot"] is None for anchor in anchors),
        "paired_history_deltas": [_paired_history_deltas(anchors, slot, has_markov_probabilities=has_markov_probabilities)
                                  for slot in slots],
        **{name: [_slot_summary([row for row in rows if row["slot"] == slot], slot,
                                probability_keys=probability_keys) for slot in slots]
           for name, rows in histories.items()},
    }
    deployments = [sample["deployed_greedy"] for sample in samples]
    # summarize_samples takes the verifier window width, including the known anchor.
    deployed = summarize_samples(deployments, proposal_width + 1)
    for key in ("wall_seconds_per_sample", "target_verify_seconds_per_sample",
                "target_prefill_seconds_per_sample", "draft_seconds_per_sample"):
        del deployed[key]
    deployed["token_exact"] = bool(deployments) and all(sample["token_exact"] for sample in deployments)
    events = [event for sample in deployments for event in sample["acceptance_events"]]
    deployed["first_rejection_slot_counts"] = [sum(event["first_rejection_slot"] == slot for event in events)
                                               for slot in slots]
    return oracle, deployed
