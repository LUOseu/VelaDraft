"""Checkpoint continuation with shared-trunk, branch-local on-policy training."""

from __future__ import annotations

import math
import time
from collections import Counter
from contextlib import contextmanager
from copy import copy
from dataclasses import asdict, replace
from errno import EXDEV
from fractions import Fraction
from functools import lru_cache, partial

import torch

from .. import runtime
from ..adapters import adapter_for_model
from ..adapters.qwen3_vl import qwen3_vl_visual_token_mask
from ..algorithms import get_algorithm
from ..config import apply_overrides, load_config, validate_runtime_config
from ..contract import contract_defaults_from_config, resolve_contract
from ..data.sharegpt import load_sharegpt, row_image_paths
from ..dspark.factory import resolve_dspark_config
from ..dspark.model import Qwen3DSparkDraftModel
from ..dspark.on_policy import MarkovDraftBlock, confidence_objective
from ..objectives import resolve_recipe
from ..provenance import assert_identity, identity_from_contract
from ..target.branch_scoring import (
    AnchorPageSummaryConfig, prefill_branch_teacher, prefill_page_summary_route, prefill_prompt_route,
    score_teacher_branches,
)
from ..target.branch_scoring_gdn import (
    GDN_MODEL_TYPES,
    GDNBranchState,
    gdn_teacher_provenance,
    prefill_gdn_branch_teacher,
    score_gdn_teacher_branches,
)
from ..target.load import load_target, require_single_device_target
from ..target.sample_capture import extend_mm_token_type_ids, prepare_sample_record
from ..target.video_inputs import chunked_vision_rope, load_video_panel, prepare_video_reference
from ..target.teacher_prefill_cache import ReferencePrefillCache, ReferencePrefillTransfer, VideoTeacherPrefillCache, video_file_stamp
from ..target.visual_probe import SinglePassVisualProbe, visual_probe_from_config
from ..utils import append_jsonl, read_jsonl, sha256_file, sha256_json, write_json
from .factory import model_attention_implementation
from .post_attention_value_bridge import (
    PAVB_SCORE_EXTENSIONS, configure_pavb, enable_pavb_score_extensions, pavb_query_rope, validate_pavb_mapping,
)
from .on_policy import (
    SelectorDraftBlock,
    branch_tv_objective,
    draft_anchor_states,
    reference_ce_objective,
    reference_distribution_stats,
    sample_proposals,
)
from .train import _clone_tree, _make_optimizer_and_scheduler, _reconcile_train_log

_STATE_FORMAT = "vlm-dflash-opd-state-v1"
_PLAN_VERSION = "vlm-dflash-opd-training-plan-v1"


def eligible_anchors(loss_mask, horizon):
    """Select starts with a known answer token followed by one supervised block."""
    if loss_mask.ndim != 1 or horizon < 1:
        raise ValueError("Expected a one-dimensional supervision mask and a positive horizon.")
    if loss_mask.numel() <= horizon:
        return loss_mask.new_empty((0,), dtype=torch.long)
    return loss_mask.bool().unfold(0, horizon + 1, 1).all(dim=-1).nonzero().flatten()


@lru_cache(maxsize=2)
def _epoch_order(row_count, seed):
    return torch.randperm(row_count, generator=torch.Generator().manual_seed(seed))


def next_training_row(cursor, row_count, seed):
    epoch, offset = divmod(cursor, row_count)
    return int(_epoch_order(row_count, seed + epoch)[offset])


def _mixed_video_updates(step, ratio):
    """Count video updates before this optimizer boundary."""
    return step * ratio.numerator // ratio.denominator


def video_next_uses(rows, cursor, seed, objective, horizon, limit):
    """First upcoming eligible uses of each video in the bounded shuffle trace."""
    first_uses = {}
    if not limit:
        return first_uses
    minimum = {"edr": 3, "reference_ce": 1}.get(objective, horizon + 1)
    eligible_offset = 0
    for index in range(cursor, cursor + (limit + 1) * len(rows)):
        row = rows[next_training_row(index, len(rows), seed)]
        if len(row["reference"]["answer_ids"]) >= minimum:
            first_uses.setdefault(row["id"], eligible_offset)
            eligible_offset += 1
            if eligible_offset == limit:
                break
    return first_uses


def next_supervised_example(rows, cursor, seed, prepare, objective, horizon):
    """Scan distinct rows across the shuffle boundary and retain the consumed cursor."""
    visited = set()
    while len(visited) < len(rows):
        index = next_training_row(cursor, len(rows), seed)
        cursor += 1
        if index in visited:
            continue
        visited.add(index)
        row = rows[index]
        prepared = prepare(row)
        candidates = _select_anchors(prepared, objective, horizon)
        if candidates.numel():
            return cursor, row, prepared, candidates
    raise ValueError("No eligible supervised anchor in any regenerated example.")


def build_target_inputs(model, prepared, device):
    ids = prepared["full_ids"].unsqueeze(0)
    kwargs = adapter_for_model(model).capture_forward_inputs([prepared], device)
    mm_types = prepared["inputs"].get("mm_token_type_ids")
    if mm_types is not None:
        kwargs["mm_token_type_ids"] = extend_mm_token_type_ids(mm_types, ids.shape[1]).to(device)
    return {**kwargs, "input_ids": ids.to(device)}


def _select_anchors(prepared, objective, horizon):
    mask = prepared["meta"]["loss_mask"].bool()
    if objective == "reference_ce":
        # A one-token OCR answer can be taught from its preceding prompt row.
        # Keep only text anchors and let the CE mask clip short answer tails.
        next_supervised = mask[1:].clone()
        types = prepared.get("inputs", {}).get("mm_token_type_ids")
        if types is not None:
            prefix = types.flatten()[:next_supervised.numel()]
            next_supervised[:prefix.numel()] &= prefix.eq(0)
        return next_supervised.nonzero().flatten()
    if objective != "edr":
        return eligible_anchors(mask, horizon)
    # Fixed-horizon EDR uses a contiguous known output path. Each position
    # after the initial clean answer token is predicted until the recorded end.
    positions = mask.nonzero().flatten()
    if positions.numel() < 3:
        return positions[:0]
    if (positions[1:] != positions[:-1] + 1).any() or positions[-1] != mask.numel() - 1:
        raise ValueError("EDR expects one contiguous supervised answer ending at the reference boundary.")
    return positions[:-1]


def _reference_positions(ids, anchors, width):
    return (anchors[:, None] + torch.arange(width, device=ids.device)).clamp(max=ids.size(1) - 2)


def _reference_rows(state, ids, anchors, width):
    positions = _reference_positions(ids, anchors, width)
    return state.hidden_states[-1][0, positions].clone(), ids[0, positions + 1]


def _reference_ce_rows(ids, anchors, loss_mask, horizon):
    positions = anchors[:, None] + torch.arange(1, horizon + 1, device=ids.device)
    safe = positions.clamp(max=ids.size(1) - 1)
    present = (positions < ids.size(1)) & loss_mask.to(device=ids.device, dtype=torch.bool)[safe]
    # NPU aclnnCumprod rejects bool inputs; int64 prefix products are identical.
    return ids[0, safe], present.long().cumprod(dim=-1).bool()


def _prefill(model, model_inputs, candidates, probe_config, priority, *, replay_anchors, hidden_layer_ids=None,
             mlp_chunk_rows=0, branch_tail_rows=0):
    prefill = (partial(prefill_gdn_branch_teacher, anchors=replay_anchors)
               if model.config.model_type in GDN_MODEL_TYPES
               else partial(prefill_branch_teacher, hidden_layer_ids=hidden_layer_ids, mlp_chunk_rows=mlp_chunk_rows,
                            **({"branch_tail_rows": branch_tail_rows} if branch_tail_rows else {})))
    if not priority:
        return prefill(model, model_inputs), None
    ids = model_inputs["input_ids"][0]
    # A proposal round already knows the token at its anchor. Probe attention
    # and entropy at that same prefix for sampling priority, both under no grad.
    visible = (qwen3_vl_visual_token_mask(ids, model.config) if model.config.model_type == "qwen3_vl"
               else ids.eq(model.config.image_token_id))
    probe = SinglePassVisualProbe(
        probe_config, [candidates], [visible.nonzero().flatten()], [torch.ones_like(ids, dtype=torch.bool)]
    )
    with probe.observe(model):
        state = prefill(model, model_inputs)
    record = probe.records(model, state.hidden_states[-1])[0]
    proxy = record["visual_mass"] * record["target_entropy"] / math.log(model.lm_head.weight.size(0))
    return state, 1 + priority * proxy.to(ids.device)


def _selected_visual(state, selection, budget, anchors):
    if state.reference_topk is not None:
        topk = state.reference_topk
        if selection != "topk_attn" or budget != topk.budget:
            raise ValueError(f"Compact reference prefill requires Top-K selection with visual budget {topk.budget}.")
        return topk.visual_positions, None
    if selection == "page_summary":
        if state.anchor_visual_routes is None:
            raise ValueError("Page-summary selection requires captured causal anchor routes.")
        routes = state.anchor_visual_routes.for_anchors(anchors)
        return routes[routes >= 0].unique(sorted=True), routes
    if selection == "topk_attn":
        if state.visual_ranking is None:
            raise ValueError("Top-K selection requires a final-prompt attention ranking.")
        return state.visual_ranking[:budget].sort().values, None
    rows = (~state.text_mask).nonzero().flatten()
    return (rows if selection == "full" else rows[:budget]), None


def _visual_membership(positions, routes):
    # Each route lists positions from the shared visual union. Scatter padding
    # to an extra column so it never changes the visibility of a real row.
    count = positions.numel()
    columns = torch.searchsorted(positions, routes).masked_fill_(routes < 0, count)
    allowed = routes.new_zeros((routes.size(0), count + 1), dtype=torch.bool)
    return allowed.scatter_(1, columns, True)[:, :count]


def _borrowed_anchor_states(draft, target, state, ids, anchors, *, horizon, options, visual_contributions=None):
    from ..serving.shared_visual_proposer import (
        _BorrowedVisualRound, _draft_round, _native_pages, _validate_borrowed_reference,
    )

    _validate_borrowed_reference(draft, target, state, ids)
    validate_pavb_mapping(draft, options["target_layer_ids"])
    if not state.text_mask[anchors].all():
        raise ValueError("Borrowed visual KV requires known text anchors.")
    seq = ids.size(1)
    visual, routes = _selected_visual(state, options.get("visual_selection", "prefix"), options["visual_budget"], anchors)
    slots = visual[None]
    if routes is not None and options.get("frozen_visual_backward"):
        raise ValueError("Per-anchor page routes require gathered borrowed attention without frozen visual backward.")
    cached_pages = state.native_visual_kv is not None
    if cached_pages:
        pages = tuple(state.native_visual_kv[layer] for layer in options["target_layer_ids"])
        visual_rows = visual if state.reference_topk is not None else (~state.text_mask).nonzero().flatten()
    else:
        pages = _native_pages(draft, target, state.past_key_values, options["target_layer_ids"], seq=seq, device=ids.device)
    if options.get("anchor_execution") == "packed":
        end = anchors.max()
        visible = torch.arange(seq, device=ids.device) < end
        text = (state.text_mask & visible).nonzero().flatten()
        slots = slots[:, slots[0] < end]
        page_slots = torch.searchsorted(visual_rows, slots) if cached_pages else slots
        return _packed_anchor_states(draft, target, state, ids, anchors, text, horizon=horizon, pages=pages,
                                     slots=slots, page_slots=page_slots, visual_routes=routes,
                                     frozen_visual_backward=options.get("frozen_visual_backward", False),
                                     visual_contributions=visual_contributions)
    if cached_pages:
        raise ValueError("A compact reference cache requires packed borrowed anchors.")
    rows = []
    for row, anchor in enumerate(anchors.tolist()):
        text = state.text_mask[:anchor].nonzero().flatten()
        visible = slots if routes is None else routes[row:row + 1]
        visible = visible.masked_fill(visible >= anchor, -1)
        borrowed = _BorrowedVisualRound(pages, visible, materialize_reference=True)
        output = _draft_round(draft, target, state, ids, anchor, text, borrowed)
        rows.append(output[:, 1:horizon + 1])
    return torch.cat(rows)


def _projected_anchor_states(draft, target, state, ids, anchors, *, horizon, budget, selection="prefix",
                             routed_attention=False, visual_contributions=None):
    from ..serving.shared_visual_proposer import _validate_borrowed_reference

    _validate_borrowed_reference(draft, target, state, ids)
    if not state.text_mask[anchors].all():
        raise ValueError("Budgeted projection requires known text anchors.")
    visible = torch.arange(ids.size(1), device=ids.device) < anchors.max()
    text = (state.text_mask & visible).nonzero().flatten()
    visual, routes = _selected_visual(state, selection, budget, anchors)
    visual = visual[visible[visual]]
    context = torch.cat((text, visual)).sort().values
    return _packed_anchor_states(draft, target, state, ids, anchors, context, horizon=horizon,
                                 visual_routes=routes, routed_attention=routed_attention,
                                 visual_contributions=visual_contributions)


def _packed_anchor_states(draft, target, state, ids, anchors, context, *, horizon, pages=None, slots=None, page_slots=None,
                          visual_routes=None, frozen_visual_backward=False, routed_attention=False,
                          visual_contributions=None):
    from ..serving.shared_visual_proposer import _BorrowedVisualRound

    block = draft.block_size
    if not anchors.numel() or not 1 <= horizon < block:
        raise ValueError("Packed training requires text anchors and a valid draft horizon.")
    target_hidden = torch.cat([
        state.hidden_states[layer + 1].index_select(1, state.hidden_row_indices(layer + 1, context))
        for layer in draft.target_layer_ids
    ], -1)
    offsets = torch.arange(block, device=ids.device)
    noise = ids.new_full((anchors.numel(), block), draft.mask_token_id)
    noise[:, 0] = ids[0, anchors]
    with torch.no_grad():
        embeddings = target.get_input_embeddings()(noise.flatten().unsqueeze(0))
    noise_positions = (anchors[:, None] + offsets).flatten()
    positions = torch.cat((context, noise_positions)).unsqueeze(0)
    multimodal = None
    has_pavb = pages is not None and draft.config.dflash_config.get("pavb") is not None
    if draft.spatial_rope_enabled or has_pavb:
        noise_mrope = state.position_ids.index_select(-1, anchors).unsqueeze(-1) + offsets
    if draft.spatial_rope_enabled:
        multimodal = torch.cat((state.position_ids.index_select(-1, context), noise_mrope.flatten(2)), -1)
    borrowed, attention_mask = None, None
    if routed_attention:
        from .tri_attention import build_tri_attention_spec

        # The projection packs the union of selected rows before FC. Translate
        # original causal positions into compact context rows for the kernel.
        compact_cutoff = torch.searchsorted(context, anchors)[None]
        images = ~state.text_mask[context]
        if visual_routes is None:
            compact_visual = images.nonzero().flatten()[None, None].expand(1, anchors.numel(), -1)
        else:
            compact_visual = torch.searchsorted(context, visual_routes).masked_fill_(visual_routes < 0, -1)[None]
        attention_mask = build_tri_attention_spec(
            compact_cutoff, torch.ones_like(compact_cutoff, dtype=torch.bool), images[None], block,
            routed_visual_indices=compact_visual,
        )
    else:
        context_visible = context < anchors[:, None]
        if pages is None and visual_routes is not None:
            images = ~state.text_mask[context]
            context_visible[:, images] &= _visual_membership(context[images], visual_routes)
        noise_blocks = torch.arange(anchors.numel(), device=ids.device).repeat_interleave(block)
        visibility = torch.cat((context_visible.repeat_interleave(block, dim=0),
                                noise_blocks[:, None] == noise_blocks[None]), dim=1)
        if pages is None:
            attention_mask = visibility[None, None]
        elif frozen_visual_backward:
            borrowed = _BorrowedVisualRound(pages, page_slots, materialize_reference=True, visibility=visibility,
                                            frozen_prefix=(anchors.repeat_interleave(block), slots[0]))
        else:
            visual_visible = slots < anchors[:, None]
            if visual_routes is not None:
                visual_visible &= _visual_membership(slots[0], visual_routes)
            visibility = torch.cat((visual_visible.repeat_interleave(block, dim=0), visibility), dim=1)
            borrowed = _BorrowedVisualRound(pages, page_slots, materialize_reference=True, visibility=visibility)
    if has_pavb:
        borrowed = replace(borrowed, visual_query_rope=pavb_query_rope(draft, target, noise_mrope.flatten(2)))
    bridge_capture = {}
    if visual_contributions is not None:
        bridge_capture["visual_contributions"] = visual_contributions
        if pages is None:
            visual_mask = torch.cat((~state.text_mask[context], context.new_zeros(noise_positions.numel()).bool()))
            bridge_capture["pavb_reference_partition"] = (visual_mask.nonzero().flatten(), (~visual_mask).nonzero().flatten())
    output = draft(position_ids=positions, multimodal_position_ids=multimodal, target_hidden=target_hidden,
                   noise_embedding=embeddings, attention_mask=attention_mask, borrowed_visual_kv=borrowed, **bridge_capture)
    return output.reshape(anchors.numel(), block, -1)[:, 1:horizon + 1]


def _pavb_output_distillation(draft, target, state, ids, anchors, horizon, visible, borrowed):
    projected, adapted = [], []
    with torch.no_grad():
        _projected_anchor_states(
            draft, target, state, ids, anchors, horizon=horizon, budget=borrowed["visual_budget"],
            selection=borrowed.get("visual_selection", "prefix"), visual_contributions=projected,
        )
    _borrowed_anchor_states(
        draft, target, state, ids, anchors, horizon=horizon, options=borrowed, visual_contributions=adapted,
    )
    def proposals(rows):
        return rows.reshape(anchors.numel(), draft.block_size, -1)[:, 1:horizon + 1][visible].float()
    return torch.stack([
        (proposals(p) - proposals(a)).square().mean() for p, a in zip(projected, adapted, strict=True)
    ]).mean()


def _objective(model, draft, model_inputs, candidates, args, generator, probe_config, teacher_mode, backend, backward,
               *, borrowed_visual=None, contiguous_context=False, dspark_confidence_coef=0.0,
               teacher_hidden_capture="all", teacher_mlp_chunk_rows=0, cached_prefill=None, store_prefill=None,
               reference_loss_mask=None, prefetched_state=None, page_summary=None):
    ids = model_inputs["input_ids"]
    head = model.lm_head
    selector = getattr(draft, "candidate_selector", None)
    dspark = isinstance(draft, Qwen3DSparkDraftModel)
    count = min(args.anchors, candidates.numel())
    mode, horizon = args.objective, args.horizon
    replay_anchors = candidates[:0]
    if mode != "edr":
        permutation = torch.randperm(candidates.numel(), device=ids.device, generator=generator)
        selected = candidates[permutation[:count]].sort().values
        if mode == "on_policy_tv":
            replay_anchors = selected
    metrics = {}
    selection = getattr(args, "visual_selection", "prefix")
    if cached_prefill is None:
        hidden_layers = draft.target_layer_ids if teacher_hidden_capture == "selected" else None
        reserve = count * args.branches * (horizon - 1) if mode == "on_policy_tv" and teacher_mode == "tree" else 0
        if selection == "topk_attn":
            state = prefill_prompt_route(model, model_inputs, candidates[0], args.visual_route_layers,
                                         hidden_layer_ids=hidden_layers, mlp_chunk_rows=teacher_mlp_chunk_rows)
            priorities = None
        elif page_summary is not None:
            anchors_to_capture = selected if store_prefill is None else candidates
            state = prefill_page_summary_route(
                model, model_inputs, anchors_to_capture, page_summary, hidden_layer_ids=hidden_layers,
                mlp_chunk_rows=teacher_mlp_chunk_rows, branch_tail_rows=reserve,
            )
            priorities = None
        else:
            state, priorities = _prefill(
                model, model_inputs, candidates, probe_config, args.edr_visual_priority, replay_anchors=replay_anchors,
                hidden_layer_ids=hidden_layers, mlp_chunk_rows=teacher_mlp_chunk_rows, branch_tail_rows=reserve,
            )
        if store_prefill is not None:
            metrics["teacher_prefill_cache"] = store_prefill(state, priorities)
    else:
        state, priorities = cached_prefill.restore(model, ids.device) if prefetched_state is None else (prefetched_state, None)
        metrics["teacher_prefill_cache"] = "hit"
        if getattr(state, "reference_topk", None) is not None and (
            mode != "reference_ce" or (borrowed_visual is None and getattr(args, "projected_visual_budget", None) is None)
        ):
            raise ValueError("Compact reference prefill requires projected or packed borrowed Top-K reference CE.")
    hybrid = isinstance(state, GDNBranchState)
    if hybrid:
        metrics["teacher_replay"] = {
            key: state.provenance[key]
            for key in ("vision_calls", "reference_segments", "snapshot_count", "snapshot_bytes", "full_kv_bytes",
                        "conv_state_dtype", "recurrent_state_dtype")
        }

    def states(anchors):
        if borrowed_visual is not None:
            return _borrowed_anchor_states(draft, model, state, ids, anchors, horizon=horizon, options=borrowed_visual)
        projected_budget = getattr(args, "projected_visual_budget", None)
        if projected_budget is not None or selection == "full":
            return _projected_anchor_states(draft, model, state, ids, anchors, horizon=horizon, budget=projected_budget,
                                            selection=selection,
                                            routed_attention=getattr(args, "projected_topk_vela_attn", False))
        return draft_anchor_states(
            draft, model, state, ids, anchors, horizon=horizon, backend=backend, backward_mode=backward,
            contiguous_context=contiguous_context,
        )

    def proposal_block(student):
        if dspark:
            return MarkovDraftBlock(head, draft.markov_head, draft.confidence_logits, student,
                                    args.temperature, args.chunk_rows, dspark_confidence_coef)
        if selector is not None:
            return SelectorDraftBlock.project(head, selector, student, chunk_rows=args.chunk_rows,
                                              temperature=args.temperature)
        return None

    if mode == "edr":
        from ..edr import expected_rounds_objective

        def reference_stats(anchors, *, include_confidence=False):
            target, labels = _reference_rows(state, ids, anchors, horizon)
            student = states(anchors)
            block = proposal_block(student)
            if dspark:
                return block.reference_stats(target, ids[0, anchors], labels, include_confidence=include_confidence)
            if block is not None:
                accept, overlap = block.reference_stats(target, ids[0, anchors], labels)
            else:
                accept, overlap = reference_distribution_stats(
                    head, student, target, labels, args.chunk_rows, args.temperature,
                )
            return accept, overlap, None

        # Estimate occupancy and successors over the full retained trajectory.
        # Replay only the selected anchors with a differentiable draft forward.
        with torch.no_grad():
            stats = [reference_stats(anchor_batch)[:2] for anchor_batch in candidates.split(args.anchors)]
            all_accept, all_overlap = [torch.cat(part) for part in zip(*stats, strict=True)]
            plan = expected_rounds_objective(
                all_accept,
                all_overlap,
                budget=count,
                generator=generator,
                priorities=priorities,
                terminal="fixed_horizon",
            )
        selected = candidates.index_select(0, plan.selected_indices)
        accept, overlap, confidence = reference_stats(selected, include_confidence=True)
        # EDR's full-trajectory sum, divided by fixed sequence length to set
        # scale for this continuation. This establishes the explicit per-row
        # weighting when shorter and longer records contribute to one update.
        loss = plan.surrogate(accept, overlap) / candidates.numel()
        if confidence is not None:
            aux, confidence_metrics = confidence_objective(confidence, overlap, plan.cost_weights)
            loss = loss + dspark_confidence_coef * aux
            metrics.update(confidence_metrics)
        return loss, {
            **metrics,
            "anchor_count": selected.numel(),
            "available_anchors": candidates.numel(),
            "conditional_rounds": float(plan.expected_rounds),
            "sampling_coverage": float(plan.coverage),
            "branch_rows": 0,
            "student_proposal_slots": selected.numel() * horizon,
        }

    if mode == "reference_ce":
        labels, visible = _reference_ce_rows(ids, selected, reference_loss_mask, horizon)
        labels = labels[visible]
        if getattr(args, "pavb_distill", False):
            loss = _pavb_output_distillation(draft, model, state, ids, selected, horizon, visible, borrowed_visual)
            metrics["pavb_visual_mse"] = float(loss.detach())
        else:
            kl_weight = getattr(args, "reference_kl_weight", 0.)
            teacher = None
            if kl_weight:
                positions = _reference_positions(ids, selected, horizon)[visible]
                teacher = state.hidden_states[-1][0, state.hidden_row_indices(-1, positions)]
            loss = reference_ce_objective(
                head, states(selected)[visible], labels, chunk_rows=args.chunk_rows,
                teacher_states=teacher, kl_weight=kl_weight,
            )
        return loss, {
            **metrics, "anchor_count": count, "available_anchors": candidates.numel(), "branch_rows": 0,
            "student_proposal_slots": count * horizon, "supervised_reference_slots": labels.numel(),
        }
    student = states(selected)
    block = proposal_block(student)
    anchor_tokens = ids[0, selected] if block is not None else None
    if mode == "on_policy_tv":
        score_branches = score_gdn_teacher_branches if hybrid else score_teacher_branches
        paths = (
            block.sample(anchor_tokens, branches=args.branches, generator=generator) if block is not None
            else sample_proposals(head, student, temperature=args.temperature, branches=args.branches,
                                  chunk_rows=args.chunk_rows, generator=generator)
        )
        replicas = selected.repeat_interleave(args.branches)
        target = score_branches(model, state, replicas, paths.flatten(0, 1), mode=teacher_mode)
        # The target result may use inference-only storage. The vocabulary
        # checkpoint receives ordinary, detached inputs even in that case.
        target = target.clone().reshape(count, args.branches, horizon, -1)
        branch_rows = count * args.branches
    else:
        reference, labels = _reference_rows(state, ids, selected, horizon)
        target = reference.unsqueeze(1)
        paths = labels.unsqueeze(1)
        branch_rows = 0
    if block is not None:
        loss, accepted, proposal_metrics = block.branch_objective(target, anchor_tokens, paths)
        metrics.update(proposal_metrics)
    else:
        loss, accepted = branch_tv_objective(
            head, student, target, temperature=args.temperature, chunk_rows=args.chunk_rows
        )
    return loss, {
        **metrics,
        "anchor_count": count,
        "available_anchors": candidates.numel(),
        "surrogate_accepted_draft_tokens": float(accepted),
        "branch_rows": branch_rows,
        "student_proposal_slots": count * horizon,
    }


def _source_digest(rows_file, meta_file, rows, media):
    paths = sorted({p for row in rows for p in row_image_paths(row, media)})
    return sha256_json(
        {
            "regen": sha256_file(rows_file),
            "meta": sha256_file(meta_file),
            "images": [
                (str(p.relative_to(media)) if p.is_relative_to(media) else str(p), sha256_file(p)) for p in paths
            ],
        }
    )


def _atomic_save(value, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def _atomic_link_checkpoint(source, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.unlink(missing_ok=True)
    if path.is_file() and path.samefile(source):
        return
    tmp.hardlink_to(source)
    tmp.replace(path)


def _link_training_seed(source, path):
    source = source.resolve(strict=True)
    try:
        _atomic_link_checkpoint(source, path)
        return "hardlink"
    except OSError as error:
        if error.errno != EXDEV:
            raise
        # The guarded launcher validates the immutable source digest and can
        # use a source on a different mount without allocating a second copy.
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.symlink_to(source)
        tmp.replace(path)
        return "symlink"


def _reconcile_milestone_checkpoints(directory, committed_step):
    """Discard generated weights for updates that the resume state will replay."""
    for path in directory.glob("ckpt_step*.pt*"):
        digits, _, suffix = path.name.removeprefix("ckpt_step").partition(".")
        if suffix in ("pt", "pt.tmp") and digits.isdecimal() and int(digits) > committed_step:
            path.unlink()


def _validate_reference_sources(args):
    image = getattr(args, "dataset_run", None) is not None
    video = getattr(args, "video_panel", None) is not None
    ratio = getattr(args, "video_mix_ratio", None)
    if ratio is None and image == video:
        raise ValueError("Supply --dataset-run or --video-panel, or use --video-mix-ratio with both.")
    if ratio is not None and not (image and video and math.isfinite(ratio) and 0 < ratio < 1):
        raise ValueError("--video-mix-ratio must be between zero and one and requires --dataset-run and --video-panel.")
    if ratio is not None and getattr(args, "prepare_reference_prefill_cache", False):
        raise ValueError("Prepare the shared image cache with --dataset-run before using --video-mix-ratio.")


def _validate_args(args):
    _validate_reference_sources(args)
    if min(args.steps, args.anchors, args.branches, args.chunk_rows) < 1 or args.save_every < 0:
        raise ValueError("Use positive steps, anchors, branches and chunk rows, and a nonnegative save interval.")
    if getattr(args, "save_weights_only", False) and (args.resume or args.save_every):
        raise ValueError("--save-weights-only cannot be combined with --resume or a positive --save-every.")
    if getattr(args, "link_initial_checkpoint", False) and not getattr(args, "save_weights_only", False):
        raise ValueError("--link-initial-checkpoint requires --save-weights-only.")
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        raise ValueError("--stop-after must lie inside the planned optimizer horizon.")
    budget = getattr(args, "time_budget_seconds", None)
    if budget is not None and (not math.isfinite(budget) or budget <= 0):
        raise ValueError("--time-budget-seconds must be finite and positive.")
    if any(not math.isfinite(t) or t <= 0 for t in getattr(args, "time_milestones_seconds", ())):
        raise ValueError("--time-milestones-seconds must contain finite positive values.")
    if any(step < 1 or step > args.steps for step in getattr(args, "checkpoint_milestone_steps", ())):
        raise ValueError("--checkpoint-milestone-steps must fall within the planned optimizer horizon.")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("Branch training requires a finite positive temperature.")
    kl_weight = getattr(args, "reference_kl_weight", 0.)
    if (not math.isfinite(kl_weight) or kl_weight < 0
            or kl_weight and (args.objective != "reference_ce" or getattr(args, "pavb_distill", False))):
        raise ValueError("Reference KL needs a finite nonnegative weight and the reference CE objective.")
    if getattr(args, "reference_cache_compact_topk", False) and (
        getattr(args, "reference_prefill_cache", None) is None or getattr(args, "visual_selection", "prefix") != "topk_attn"
    ):
        raise ValueError("--reference-cache-compact-topk requires a shared reference cache and Top-K visual selection.")
    rope_chunk = getattr(args, "video_rope_chunk_rows", 0)
    if rope_chunk < 0 or (rope_chunk and getattr(args, "video_panel", None) is None):
        raise ValueError("--video-rope-chunk-rows must be nonnegative and requires --video-panel when set.")
    if getattr(args, "teacher_mlp_chunk_rows", 0) < 0:
        raise ValueError("--teacher-mlp-chunk-rows must be nonnegative.")
    budget = getattr(args, "teacher_prefill_cache_mib", 0)
    if budget < 0 or (budget and (getattr(args, "video_panel", None) is None
                                 or getattr(args, "teacher_hidden_capture", "all") != "selected")):
        raise ValueError("--teacher-prefill-cache-mib requires a nonnegative budget, a video panel and selected capture.")
    lookahead = getattr(args, "teacher_prefill_cache_lookahead", 0)
    if lookahead < 0 or (lookahead and not budget):
        raise ValueError("--teacher-prefill-cache-lookahead requires a nonnegative window and an enabled cache.")
    priority = args.edr_visual_priority
    if not math.isfinite(priority) or priority < 0 or priority and args.objective != "edr":
        raise ValueError("--edr-visual-priority is a finite nonnegative EDR-only option.")


def _borrowed_visual_options(args):
    layers = getattr(args, "borrowed_visual_layers", None)
    budget = getattr(args, "borrowed_visual_budget", None)
    execution = getattr(args, "borrowed_anchor_execution", "serial")
    frozen_backward = getattr(args, "borrowed_frozen_visual_backward", False)
    if layers is None and budget is None:
        if frozen_backward:
            raise ValueError("Frozen visual backward requires borrowed target K/V.")
        if execution != "serial":
            raise ValueError("--borrowed-anchor-execution requires borrowed visual KV training.")
        return None
    if not layers or budget is None:
        raise ValueError("Set --borrowed-visual-layers and --borrowed-visual-budget together.")
    selection = getattr(args, "visual_selection", "prefix")
    if (budget < 1 and (selection != "full" or budget != 0)) or min(layers) < 0:
        raise ValueError("Borrowed visual KV requires a positive budget and zero-based target layer indices.")
    if args.objective not in ("on_policy_tv", "off_policy_tv", "reference_ce"):
        raise ValueError("Borrowed visual KV training requires on_policy_tv, off_policy_tv or reference_ce.")
    options = {"target_layer_ids": list(layers), "visual_budget": budget, "selection": "first_prefix_image_rows"}
    if selection != "prefix":
        options.update(visual_selection=selection, selection=selection)
    if execution != "serial":
        options["anchor_execution"] = execution
    if frozen_backward:
        if execution != "packed":
            raise ValueError("Frozen visual backward requires packed anchors.")
        options["frozen_visual_backward"] = True
    return options


def _page_summary_options(args, route_layers, projected_budget, borrowed):
    layer = getattr(args, "visual_summary_layer", None)
    page_size = getattr(args, "visual_summary_page_size", None)
    stride = getattr(args, "visual_summary_stride", None)
    if getattr(args, "visual_selection", "prefix") != "page_summary":
        if any(value is not None for value in (layer, page_size, stride)):
            raise ValueError("Visual summary options require --visual-selection page_summary.")
        return None
    if borrowed is not None and borrowed.get("frozen_visual_backward"):
        raise ValueError("Per-anchor page routes require gathered borrowed attention without frozen visual backward.")
    budget = borrowed["visual_budget"] if borrowed is not None else projected_budget
    if budget is None:
        raise ValueError("Page-summary routing requires a projected or borrowed visual budget.")
    if layer is None:
        if not route_layers:
            raise ValueError("Page-summary routing requires a verifier layer.")
        layer = route_layers[-1]
    geometry = {} if page_size is None else {"page_size": page_size}
    return AnchorPageSummaryConfig(layer=layer, budget=budget, stride=stride, **geometry)


def _pavb_training_options(args, draft, borrowed):
    mode = getattr(args, "pavb_mode", None)
    initialization = getattr(args, "pavb_init", None)
    trainable = getattr(args, "pavb_trainable", "all")
    distill = getattr(args, "pavb_distill", False)
    checkpoint = draft.config.dflash_config.get("pavb")
    extensions = {name: True for name in PAVB_SCORE_EXTENSIONS
                  if getattr(args, f"pavb_{name}", False) or (checkpoint or {}).get(name, False)}
    if checkpoint is None and mode is None and initialization is None and trainable == "all" and not distill and not extensions:
        return None
    if borrowed is None:
        raise ValueError("PAVB and the query-only control require borrowed visual KV training.")
    if checkpoint is not None:
        validate_pavb_mapping(draft, borrowed["target_layer_ids"])
        if mode not in (None, checkpoint["mode"]) or initialization is not None:
            raise ValueError("A PAVB checkpoint already specifies the bridge architecture and weights.")
        mode, initialization = checkpoint["mode"], "checkpoint"
    elif initialization is not None and mode is None:
        raise ValueError("--pavb-init requires a bridge mode.")
    elif mode is not None:
        initialization = initialization or "draft"
    if extensions and mode is None:
        raise ValueError("PAVB score extensions require --pavb-mode or an existing PAVB checkpoint.")
    if (trainable == "bridge" and mode is None) or (trainable == "query" and mode is not None):
        raise ValueError("Bridge-only training needs PAVB. The query-only control uses no value bridge.")
    if distill and (trainable != "bridge" or args.objective != "reference_ce" or borrowed.get("anchor_execution") != "packed"):
        raise ValueError("PAVB output distillation requires packed anchors, reference CE sampling and bridge-only training.")
    return {"mode": mode, "initialization": initialization, "trainable": trainable, "distill": distill, **extensions}


def _initialize_pavb(draft, model, options, borrowed):
    mode, initialization = options["mode"], options["initialization"]
    if mode is not None and initialization != "checkpoint":
        configure_pavb(draft, mode, borrowed["target_layer_ids"], target=model if initialization == "target" else None)
    if mode is not None:
        enable_pavb_score_extensions(draft, **{name: options[name] for name in PAVB_SCORE_EXTENSIONS if name in options})
    if options["trainable"] == "all":
        return
    draft.requires_grad_(False)
    for layer in draft.layers:
        attention = layer.self_attn
        if options["trainable"] == "query":
            attention.q_proj.requires_grad_(True)
            attention.q_norm.requires_grad_(True)
        else:
            attention.pavb.requires_grad_(True)
            if attention.pavb_query is not None:
                attention.pavb_query.requires_grad_(True)
                attention.pavb_query_norm.requires_grad_(True)


@contextmanager
def exclusive_run_directory(path):
    """Prevent another process from overwriting an active run's journal or checkpoint."""
    import fcntl

    path.mkdir(parents=True, exist_ok=True)
    with (path / ".opd.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"OPD run directory is already in use: {path}") from exc
        yield


def validate_opd_config(cfg):
    method = get_algorithm(cfg.get("algorithm")).name
    if method not in {"dflash", "dflare", "dflash2", "dspark"}:
        raise ValueError("train-opd supports DFlash, DFlare, DFlash2 and DSpark.")
    drafter = cfg.get("drafter") or {}
    backend = str(drafter.get("attention_backend", "flex_attention"))
    recipe = resolve_recipe(cfg, method)
    allowed_recipes = {"controlled_ce", "upstream_dspark"} if method == "dspark" else {"controlled_ce"}
    if (
        backend not in {"vela_attn", "flex_attention", "sdpa"}
        or drafter.get("visual_top_k")
        or (recipe is not None and recipe.name not in allowed_recipes)
    ):
        raise ValueError("Use a full-context config and vela_attn, flex_attention or sdpa.")
    regroup = (cfg.get("train") or {}).get("regroup") or {}
    if drafter.get("visual_loss_lambda") or regroup.get("mode") not in (None, "", "null", "none", "off"):
        raise ValueError("The branch objective manages its own anchor weights and physical layout.")
    return backend


def _resolve_teacher_mode(model_type, args, attention):
    if model_type in GDN_MODEL_TYPES:
        if args.objective != "on_policy_tv":
            return None
        # The historical CLI default is tree. Qwen3.5 batches independent
        # recurrent states using indexed replay, with serial as an oracle.
        return "indexed" if args.teacher_mode == "tree" else args.teacher_mode
    if model_type != "qwen3_vl":
        raise ValueError("train-opd requires a Qwen3-VL, Qwen3.5 or Qwen3.5-MoE target.")
    if args.teacher_mode == "indexed":
        raise ValueError("--teacher-mode indexed requires Qwen3.5 or Qwen3.5-MoE.")
    if args.objective == "on_policy_tv" and args.teacher_mode == "tree" and attention not in {"sdpa", "eager"}:
        raise ValueError("On-policy tree scoring requires target.attn_implementation=sdpa or eager.")
    return args.teacher_mode


def _shared_training_device(cfg):
    require_single_device_target(cfg, "train-opd")
    validate_runtime_config(cfg)
    train = (cfg.get("train") or {}).get("device", "cuda:0")
    target = (cfg.get("target") or {}).get("device") or train

    def placement(value):
        # Parse the configured string without materialising a torch.device:
        # building one for an NPU requires torch_npu to be imported first.
        text = str(value).strip().lower()
        kind = runtime.device_type(text)
        index = text.split(":", 1)[1] if ":" in text else None
        # The runtime resolves an unspecified accelerator index to zero and
        # all CPU spellings to its single host device.
        return kind, 0 if kind == "cpu" or index is None else int(index)

    if placement(train) != placement(target):
        raise ValueError(f"train.device={train} and target.device={target} must identify one device for the shared head.")
    return runtime.ensure_runtime_device(train, context="train-opd shared device")


def _continuation_metadata(original, identity, *, training_backend, draft_device, target_device, references_per_update):
    """Keep the inference contract and describe which training produced the new weights."""
    inference_fields = ("format", "algorithm", "draft_config", "head", "identity", "mask_token_id", "block_size",
                        "target_layer_ids", "capture_layer_ids", "dflare")
    metadata = {k: original[k] for k in inference_fields if k in original}
    prior = {k: v for k, v in original.items() if k not in inference_fields and k != "model"}
    prior["sha256"] = identity["draft_checkpoint_sha256"]
    digest = sha256_json(identity)
    options = identity["options"]
    inference = model_attention_implementation(original.get("inference_attention_backend",
                                                           original.get("attention_backend", "flex_attention")))
    return {
        **metadata,
        "base_checkpoint": prior,
        # load_checkpoint uses attention_backend to dispatch inference.
        "attention_backend": inference,
        "inference_attention_backend": inference,
        "training_attention_backend": training_backend,
        "draft_device": str(draft_device),
        "draft_backend": draft_device.type,
        "target_device": str(target_device),
        "feature_mode": "online",
        "feature_backend": "huggingface",
        "feature_source_digest": identity["dataset_sha256"],
        "feature_source_digest_scope": {
            "native_video": "native video panel and capture/media manifests with verified frame hashes",
            "mixed_image_video": "regenerated image reference digest and native video reference digest",
        }.get(options.get("reference_source"), "regenerated reference rows, dataset metadata and image bytes"),
        "training_plan_version": _PLAN_VERSION,
        "training_plan_digest": digest,
        "objective_profile": options["objective"],
        "train_recipe": {"name": options["objective"], "scheme": _PLAN_VERSION},
        "num_anchors": options["anchors"],
        "loss_decay_gamma": None,
        "on_policy_training": {
            **options, "digest": digest, "initial_step": original.get("step"),
            "config_sha256": identity["config_sha256"], "references_per_microstep": 1,
            "references_per_update": references_per_update,
        },
    }


def _update_measurements(records):
    peaks = [r["peak_allocated_bytes"] for r in records if r.get("peak_allocated_bytes") is not None]
    return {
        "updates": len(records),
        "completed_update_wall_seconds": sum(r["wall_seconds"] for r in records),
        "peak_allocated_bytes": max(peaks, default=None),
        "updates_with_memory_peak": len(peaks),
    }


def _teacher_prefill_measurements(records, cache):
    actions = Counter()
    reference_count, peak, evictions = 0, 0, 0
    for record in records:
        for row in record.get("micro_batches", ()):
            action = row.get("teacher_prefill_cache")
            if action is None or row.get("reference_modality") == "image":
                continue
            actions[action] += 1
            if "teacher_prefill_cache_tensor_bytes" in row:
                reference_count += 1
                peak = max(peak, row["teacher_prefill_cache_tensor_bytes"])
                evictions += row["teacher_prefill_cache_evictions"]
    accesses = sum(actions.values())
    return {
        "actions": dict(actions),
        "hit_rate": actions["hit"] / accesses if accesses else None,
        "peak_tensor_bytes": max(peak, cache.peak_bytes),
        "evictions": max(evictions, cache.evictions),
        "residency_reference_count": reference_count,
    }


@torch.no_grad()
def _dflare_fusion_snapshot(draft, master):
    return {
        "live_dtype": str(draft.layer_fusion_weights.dtype),
        "live_logits": draft.layer_fusion_weights.float().tolist(),
        "live_probabilities": draft.fusion_probabilities().float().tolist(),
        "master_logits": None if master is None else master.tolist(),
    }


def run(args):
    _validate_args(args)
    borrowed_visual = _borrowed_visual_options(args)
    with exclusive_run_directory(args.run_dir):
        if args.resume and not (args.run_dir / "train" / "opd_last.pt").is_file():
            raise FileNotFoundError(
                f"OPD resume state is missing under {args.run_dir / 'train'}. "
                "Use a saved weights checkpoint with --checkpoint and start a new run to warm-start."
            )
        return _run_locked(args, borrowed_visual=borrowed_visual)


def _run_locked(args, *, borrowed_visual=None):
    time_budget = getattr(args, "time_budget_seconds", None)
    milestone_targets = sorted(set(getattr(args, "time_milestones_seconds", ())))
    step_milestones = sorted(set(getattr(args, "checkpoint_milestone_steps", ())))
    weights_only = getattr(args, "save_weights_only", False)
    checkpoint_policy = "weights_only" if weights_only else "resumable"
    cfg = apply_overrides(load_config(args.config), args.set)
    backend = validate_opd_config(cfg)
    algorithm = get_algorithm(cfg.get("algorithm"))
    training_backend = ("frozen_visual_shard" if borrowed_visual and borrowed_visual.get("frozen_visual_backward")
                        else "gathered_sdpa" if borrowed_visual is not None else backend)
    device = _shared_training_device(cfg)
    train = cfg.get("train") or {}
    drafter = cfg["drafter"]
    accumulation = int(train.get("grad_accumulation_steps", 1))
    if accumulation < 1:
        raise ValueError("Gradient accumulation must be positive.")
    seed = int(train.get("seed", 42))
    runtime.seed_all(seed, device)
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    model_type = contract["target"]["model_type"]
    projected_budget = getattr(args, "projected_visual_budget", None)
    projected_routed = getattr(args, "projected_topk_vela_attn", False)
    selection = getattr(args, "visual_selection", "prefix")
    video_panel = getattr(args, "video_panel", None)
    ratio = getattr(args, "video_mix_ratio", None)
    mix_ratio = Fraction(str(ratio)) if ratio is not None else None
    video_only = video_panel is not None and mix_ratio is None
    video_args = copy(args) if mix_ratio is not None else args
    reference_cache_path = getattr(args, "reference_prefill_cache", None)
    cache_final_hidden = getattr(args, "reference_cache_final_hidden", False)
    if cache_final_hidden and reference_cache_path is None:
        raise ValueError("--reference-cache-final-hidden requires a shared reference cache.")
    prepare_reference_cache = getattr(args, "prepare_reference_prefill_cache", False)
    route_layers = tuple(getattr(args, "visual_route_layers", (24, 28, 33)))
    video_borrowed = borrowed_visual
    if mix_ratio is not None and selection == "topk_attn":
        # The existing image cache stores compact final-prompt Top-K rows.
        # Online long videos use bounded per-anchor routes instead.
        page_summary = None
        video_args.visual_selection = "page_summary"
        if getattr(args, "visual_summary_page_size", None) is None:
            video_args.visual_summary_page_size = 64
        if getattr(args, "visual_summary_stride", None) is None:
            video_args.visual_summary_stride = 32
        if borrowed_visual is not None:
            video_borrowed = dict(borrowed_visual, selection="page_summary", visual_selection="page_summary")
            video_borrowed.pop("frozen_visual_backward", None)
        video_summary = _page_summary_options(video_args, route_layers, projected_budget, video_borrowed)
    else:
        page_summary = video_summary = _page_summary_options(args, route_layers, projected_budget, borrowed_visual)
    if projected_budget is not None and (projected_budget < 1 or borrowed_visual is not None or backend != "sdpa"):
        raise ValueError("A projected visual budget requires a positive row count, SDPA and no borrowed visual KV.")
    if (projected_budget is not None or args.objective == "reference_ce") and (algorithm.name != "dflash" or model_type != "qwen3_vl"):
        raise ValueError("Budgeted projection and reference CE in train-opd require plain Qwen3-VL DFlash.")
    if selection in ("full", "topk_attn") or reference_cache_path is not None:
        if args.objective != "reference_ce" or backend != "sdpa":
            raise ValueError("Full/Top-K selection and the shared cache require reference CE with SDPA.")
    for summary in (page_summary, video_summary):
        if summary is None:
            continue
        if algorithm.name != "dflash" or model_type != "qwen3_vl" or args.objective == "edr":
            raise ValueError("Page-summary training requires Qwen3-VL DFlash reference CE or TV.")
        if summary.layer >= contract["text"]["num_target_layers"]:
            raise ValueError("Page-summary verifier layer is outside the target decoder.")
    if selection == "topk_attn" and projected_budget is None and borrowed_visual is None:
        raise ValueError("Top-K projected training requires a projected visual budget.")
    if projected_routed:
        if selection not in ("topk_attn", "page_summary") or borrowed_visual is not None:
            raise ValueError("Routed VelaAttn requires projected Top-K or page-summary selection.")
        training_backend = "routed_vela_attn"
    if selection == "full" and (projected_budget is not None or (borrowed_visual is not None and borrowed_visual["visual_budget"])):
        raise ValueError("Full visual selection does not accept a visual limit.")
    if prepare_reference_cache and (reference_cache_path is None or args.resume):
        raise ValueError("Cache preparation requires a destination and a fresh run.")
    if reference_cache_path is not None and (
        (mix_ratio is None and getattr(args, "teacher_prefill_cache_mib", 0))
        or (borrowed_visual and borrowed_visual.get("anchor_execution") != "packed")
    ):
        raise ValueError("The shared reference cache uses packed anchors and is independent of the native-video LRU.")
    if selection == "topk_attn" or reference_cache_path is not None:
        if (not route_layers or min(route_layers) < 0 or max(route_layers) >= contract["text"]["num_target_layers"]
                or len(set(route_layers)) != len(route_layers)):
            raise ValueError("Specify valid distinct verifier layers for the final-prompt routing probe.")
        if reference_cache_path is not None and borrowed_visual and set(borrowed_visual["target_layer_ids"]) - set(route_layers):
            raise ValueError("The shared cache must include every native borrowed visual layer.")
    rope_chunk = getattr(args, "video_rope_chunk_rows", 0)
    mlp_chunk = getattr(args, "teacher_mlp_chunk_rows", 0)
    image_mlp_chunk = 0 if mix_ratio is not None else mlp_chunk
    if mlp_chunk and model_type != "qwen3_vl":
        raise ValueError("Chunked teacher MLP prefill requires Qwen3-VL.")
    teacher_hidden_capture = getattr(args, "teacher_hidden_capture", "all")
    if teacher_hidden_capture == "selected" and model_type != "qwen3_vl":
        raise ValueError("Selected teacher hidden capture requires Qwen3-VL.")
    if borrowed_visual is not None:
        if algorithm.name != "dflash":
            raise ValueError("Borrowed visual KV training requires a plain DFlash checkpoint.")
        if model_type != "qwen3_vl":
            raise ValueError("Borrowed visual KV training requires a Qwen3-VL target.")
        if max(borrowed_visual["target_layer_ids"]) >= contract["text"]["num_target_layers"]:
            raise ValueError("Borrowed visual KV layer index is outside the target decoder.")
    teacher_mode = _resolve_teacher_mode(model_type, args, cfg["target"].get("attn_implementation", "sdpa"))
    frozen_identity = identity_from_contract(contract)
    video_rows = None
    if video_panel is not None:
        if model_type != "qwen3_vl":
            raise ValueError("Native video panels require Qwen3-VL.")
        if video_borrowed is not None and video_summary is None:
            video_borrowed = {**video_borrowed, "selection": "first_prefix_visual_rows"}
        video_rows, video_digest = load_video_panel(video_panel)
    if video_only:
        rows, dataset_digest = video_rows, video_digest
        borrowed_visual = video_borrowed
    else:
        rows_file = args.dataset_run / "regen" / "target_data.jsonl"
        meta_file = args.dataset_run / "data" / "meta.json"
        rows, media = load_sharegpt(rows_file, meta_path=meta_file)
        if not rows:
            raise ValueError("The regenerated training set is empty.")
        dataset_digest = _source_digest(rows_file, meta_file, rows, media)
    shared_cache_dataset_digest = dataset_digest
    if mix_ratio is not None:
        source_digests = {"image": dataset_digest, "video": video_digest}
        dataset_digest = sha256_json(source_digests)
    probe_config = visual_probe_from_config(cfg, contract) if args.edr_visual_priority else None
    if args.edr_visual_priority and probe_config is None:
        raise ValueError("Visual EDR priority needs capture.visual_probe with explicit target layers.")
    draft, original = algorithm.load_decoder(args.checkpoint)
    assert_identity(frozen_identity, original["identity"], "on-policy checkpoint")
    if original.get("algorithm", "dflash") != algorithm.name or original.get("block_size") != int(drafter["block_size"]):
        raise ValueError("Continuation requires the configured checkpoint algorithm and block size.")
    pavb = _pavb_training_options(args, draft, borrowed_visual)
    if pavb is not None and pavb["mode"] is not None and training_backend == "gathered_sdpa":
        training_backend = "pavb_reference"
    proposal_slots = draft.block_size - int(not draft.sample_from_anchor)
    args.horizon = proposal_slots if args.horizon is None else args.horizon
    video_args.horizon = args.horizon
    if not 1 <= args.horizon <= proposal_slots:
        raise ValueError(f"The checkpoint supports a proposal horizon in [1, {proposal_slots}].")
    dspark_confidence_coef = 0.0
    if algorithm.name == "dspark" and draft.confidence_head is not None:
        recipe = resolve_recipe(cfg, "dspark")
        dspark_confidence_coef = float(
            recipe.stages[0].confidence_coef if recipe is not None and recipe.name == "upstream_dspark"
            else resolve_dspark_config(cfg)["confidence_head_alpha"]
        )
        if not math.isfinite(dspark_confidence_coef) or dspark_confidence_coef < 0:
            raise ValueError("The DSpark confidence coefficient must be finite and nonnegative.")
    opts = {
        key: getattr(args, key)
        for key in (
            "steps",
            "horizon",
            "anchors",
            "branches",
            "temperature",
            "objective",
            "chunk_rows",
            "edr_visual_priority",
        )
    }
    opts["teacher_mode"] = teacher_mode
    if teacher_hidden_capture == "selected":
        opts["teacher_hidden_capture"] = teacher_hidden_capture
    if video_only:
        opts.update(reference_source="native_video", video_rope_chunk_rows=rope_chunk)
    if mix_ratio is not None:
        opts.update(
            reference_source="mixed_image_video", reference_source_digests=source_digests,
            video_mix_ratio=ratio, mixed_schedule="fixed_ratio_optimizer_updates_v1",
            video_rope_chunk_rows=rope_chunk, video_visual_selection=getattr(video_args, "visual_selection", "prefix"),
        )
        if video_summary is not None:
            opts["video_visual_page_summary"] = asdict(video_summary)
    if mlp_chunk:
        opts["teacher_mlp_chunk_rows"] = mlp_chunk
    cache_mib = getattr(args, "teacher_prefill_cache_mib", 0)
    cache_lookahead = getattr(args, "teacher_prefill_cache_lookahead", 0)
    if cache_mib:
        opts["teacher_prefill_cache_mib"] = cache_mib
    if cache_lookahead:
        opts["teacher_prefill_cache_lookahead"] = cache_lookahead
    if algorithm.name == "dspark":
        opts["dspark_confidence_coef"] = dspark_confidence_coef
    if borrowed_visual is not None:
        opts["borrowed_visual_kv"] = borrowed_visual
    if pavb is not None:
        opts["pavb"] = pavb
    if getattr(args, "reference_kl_weight", 0.):
        opts["reference_kl_weight"] = args.reference_kl_weight
    if projected_budget is not None:
        opts["projected_visual_budget"] = projected_budget
    if projected_routed:
        opts["projected_topk_vela_attn"] = True
    if selection != "prefix":
        opts["visual_selection"] = selection
    if selection == "topk_attn":
        opts["visual_route_layers"] = list(route_layers)
    if page_summary is not None:
        opts["visual_page_summary"] = asdict(page_summary)
    seq_len = int((cfg.get("capture") or {}).get("seq_length", 2048))
    reference_cache = None
    if reference_cache_path is not None:
        cache_identity = {
            "dataset_sha256": shared_cache_dataset_digest, "target": frozen_identity,
            "hidden_layers": list(draft.target_layer_ids), "route_and_native_layers": list(route_layers),
            "target_dtype": cfg["target"].get("dtype", "bfloat16"),
            "target_attention_backend": cfg["target"].get("attn_implementation", "sdpa"),
            "sequence_length": seq_len, "video_rope_chunk_rows": 0 if mix_ratio is not None else rope_chunk,
            "teacher_mlp_chunk_rows": image_mlp_chunk,
        }
        if cache_final_hidden or getattr(args, "reference_kl_weight", 0.):
            cache_identity["include_final_hidden"] = True
        if getattr(args, "reference_cache_compact_topk", False):
            budget = projected_budget if borrowed_visual is None else borrowed_visual["visual_budget"]
            cache_identity["visual_compaction"] = {"selection": selection, "budget": budget}
        if page_summary is not None:
            cache_identity["page_summary"] = asdict(page_summary)
        if not prepare_reference_cache:
            reference_cache = ReferencePrefillCache(reference_cache_path, cache_identity)
            opts["reference_prefill_cache_sha256"] = sha256_file(reference_cache.manifest_path)
    if step_milestones:
        opts["checkpoint_milestone_steps"] = step_milestones
    identity = {
        "config_sha256": sha256_json(cfg),
        "dataset_sha256": dataset_digest,
        "draft_checkpoint_sha256": sha256_file(args.checkpoint),
        "options": opts,
    }
    if model_type in GDN_MODEL_TYPES or borrowed_visual is not None or video_panel is not None:
        identity["target_identity"] = frozen_identity
    digest = sha256_json(identity)
    directory = args.run_dir / "train"
    initial_checkpoint = directory / "ckpt_init.pt"
    state_file = directory / "opd_last.pt"
    log_path = directory / "train_log.jsonl"
    if args.resume:
        saved = torch.load(state_file, map_location="cpu", weights_only=True)
        if saved.get("format") != _STATE_FORMAT or saved["digest"] != digest:
            raise ValueError(
                "OPD resume requires the same resolved config, data, initial weights and optimizer horizon."
            )
    else:
        if any(p.name != ".opd.lock" for p in args.run_dir.iterdir()):
            raise FileExistsError("Use a fresh continuation directory or request --resume.")
        saved = None

    if algorithm.name == "dflash2" and draft.candidate_selector.top_k < 2:
        raise ValueError("DFlash2 branch training requires at least two candidates to differentiate selector scores.")
    if getattr(draft.config, "attention_dropout", 0):
        raise ValueError("Branch checkpoint replay requires a deterministic drafter with zero attention dropout.")
    if borrowed_visual is not None or projected_budget is not None or args.objective == "reference_ce":
        if borrowed_visual is not None and len(borrowed_visual["target_layer_ids"]) != len(draft.layers):
            raise ValueError("Specify one borrowed visual KV target layer per draft layer.")
        if (draft.sample_from_anchor or draft.inference_in_block_causal or draft.visual_conditioning_enabled
                or draft.projector_type is not None):
            raise ValueError("Budgeted visual and reference CE training require plain fixed-anchor DFlash with a bidirectional block.")
    draft.config._attn_implementation = model_attention_implementation(backend)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(
        train.get("draft_dtype", "bfloat16")
    )
    if dtype is None:
        raise ValueError("train.draft_dtype must be bfloat16, float16 or float32.")
    model, processor = load_target(cfg, contract, device=str(device))
    model.eval().requires_grad_(False)
    teacher = None
    if model_type in GDN_MODEL_TYPES:
        teacher = {
            **gdn_teacher_provenance(model, replay_branches=teacher_mode is not None), "mode": teacher_mode,
        }
        if probe_config is not None:
            teacher["visual_probe"] = probe_config.manifest()
        if saved is not None and saved.get("teacher") != teacher:
            raise ValueError("OPD resume requires the same native GDN decoder and kernels.")
    if model.get_input_embeddings().weight.dtype != dtype:
        raise ValueError("Use matching train.draft_dtype and target.dtype for the shared target head.")
    video_prepare = partial(prepare_video_reference, processor, model, identity=frozen_identity)
    image_prepare = None if video_only else partial(prepare_sample_record, processor, media_dir=media, seq_length=seq_len)
    reference_prepare = video_prepare if video_only else image_prepare
    if prepare_reference_cache:
        reference_cache = ReferencePrefillCache(reference_cache_path, cache_identity, create=True)
        start = time.perf_counter()
        for row in rows:
            prepared = reference_prepare(row)
            candidates = _select_anchors(prepared, args.objective, args.horizon)
            if not candidates.numel():
                continue
            inputs = build_target_inputs(model, prepared, device)
            with chunked_vision_rope(rope_chunk):
                capture = prefill_prompt_route if page_summary is None else prefill_page_summary_route
                capture_args = (candidates[0], route_layers) if page_summary is None else (candidates, page_summary)
                state = capture(model, inputs, *capture_args, hidden_layer_ids=draft.target_layer_ids,
                                mlp_chunk_rows=mlp_chunk)
            reference_cache.save(row["id"], prepared, state, route_layers, hidden_layer_ids=draft.target_layer_ids)
            del state, inputs
        runtime.synchronize(device)
        reference_cache.commit(time.perf_counter() - start)
        return 0
    draft = draft.to(device=device, dtype=dtype).train()
    if pavb is not None:
        _initialize_pavb(draft, model, pavb, borrowed_visual)
    params = dict(draft.named_parameters())
    masters = {
        name: torch.nn.Parameter(p.detach().float().clone()) for name, p in params.items() if p.requires_grad
    }
    attach_master_parameters = getattr(draft, "set_master_parameters", None)
    if attach_master_parameters is not None:
        # Diagnostics share storage without registering the optimizer's
        # master Parameters as part of the drafter checkpoint.
        attach_master_parameters({name: master.detach() for name, master in masters.items()})
    initial_fusion = None
    if algorithm.name == "dflare":
        initial_fusion = _dflare_fusion_snapshot(draft, masters.get("layer_fusion_weights"))
    optimizer, scheduler = _make_optimizer_and_scheduler(list(masters.values()), train, args.steps, device)
    step, cursor, video_cursor = 0, 0, 0
    elapsed = 0.0
    clock_complete = True
    initial_link = None
    directory.mkdir(parents=True, exist_ok=True)
    if saved is not None:
        step, cursor = saved["step"], saved["cursor"]
        if mix_ratio is not None:
            video_cursor = saved["video_cursor"]
        draft.load_state_dict(saved["model"], strict=True)
        with torch.no_grad():
            for name, master in masters.items():
                master.copy_(saved["master"][name])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        _reconcile_train_log(log_path, step)
        _reconcile_milestone_checkpoints(directory, step)
        records = read_jsonl(log_path) if log_path.exists() else []
        elapsed = saved.get("completed_update_wall_seconds")
        if elapsed is None:
            # Legacy resume files have per-update timings in the committed journal.
            clock_complete = len(records) == step
            if not clock_complete and (time_budget is not None or milestone_targets):
                raise ValueError("OPD time-based resume needs the complete committed train_log.jsonl of a legacy run.")
            elapsed = float(sum(record["wall_seconds"] for record in records))
        del records
        del saved
    else:
        write_json(args.run_dir / "contract.json", contract)
        write_json(args.run_dir / "config.json", cfg)
        if getattr(args, "link_initial_checkpoint", False):
            initial_link = _link_training_seed(args.checkpoint, initial_checkpoint)
        elif weights_only and original.get("initialization", {}).get("mode") == "random":
            try:
                _atomic_link_checkpoint(args.checkpoint, initial_checkpoint)
            except OSError as error:
                if error.errno != EXDEV:
                    raise
                _atomic_save(original, initial_checkpoint)
        else:
            _atomic_save(original, initial_checkpoint)
    export_metadata = _continuation_metadata(
        original, identity, training_backend=training_backend, draft_device=next(draft.parameters()).device,
        target_device=model.lm_head.weight.device, references_per_update=accumulation,
    )
    export_metadata["on_policy_training"]["checkpoint_policy"] = checkpoint_policy
    if pavb is not None and pavb["mode"] is not None:
        export_metadata["draft_config"] = draft.config.to_dict()
    if teacher is not None:
        export_metadata["on_policy_training"]["teacher"] = teacher
    proposal_policy = None
    if algorithm.name == "dflash2":
        # The original split-loss flags stay in the parent metadata. Only
        # architecture settings describe the continued DFlash2 here.
        export_metadata["dflash2"] = {
            key: getattr(draft, key) for key in ("conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k")
        }
        proposal_policy = {
            "name": "dflash2_candidate_selector",
            "candidate_top_k": draft.candidate_selector.top_k,
            "target_distribution": "full_vocabulary",
            "predecessors": "draft_sampled" if args.objective == "on_policy_tv" else "reference",
        }
    elif algorithm.name == "dspark":
        export_metadata["dspark"] = {
            **{key: getattr(draft, key) for key in ("markov_rank", "markov_head_type", "enable_confidence_head",
                                                   "confidence_head_with_markov", "sample_from_anchor")},
            "confidence_head_alpha": dspark_confidence_coef,
        }
        proposal_policy = {
            "name": "dspark_markov" if draft.markov_head is not None else "dspark_unary",
            "markov_head_type": draft.markov_head_type if draft.markov_head is not None else None,
            "proposal_slots": proposal_slots,
            "sample_from_anchor": draft.sample_from_anchor,
            "target_distribution": "full_vocabulary",
            "predecessors": "draft_sampled" if args.objective == "on_policy_tv" else "reference",
            "confidence_coef": dspark_confidence_coef,
            "confidence_target": "detached_token_overlap" if dspark_confidence_coef else None,
        }
    if proposal_policy is not None:
        export_metadata["on_policy_training"]["proposal_policy"] = proposal_policy
    del original

    def save_progress(snapshot=None):
        _atomic_save(
            {
                "format": _STATE_FORMAT,
                "digest": digest,
                "step": step,
                "cursor": cursor,
                **({"video_cursor": video_cursor} if mix_ratio is not None else {}),
                "completed_update_wall_seconds": elapsed if clock_complete else None,
                "model": _clone_tree(draft.state_dict()) if snapshot is None else snapshot,
                "master": _clone_tree(masters),
                "optimizer": _clone_tree(optimizer.state_dict()),
                "scheduler": _clone_tree(scheduler.state_dict()),
                **({"teacher": teacher} if teacher is not None else {}),
            },
            state_file,
        )

    ceiling = args.stop_after or args.steps
    prefill_cache = VideoTeacherPrefillCache(cache_mib << 20) if cache_mib else None
    reference_transfer = ReferencePrefillTransfer(model, device) if reference_cache is not None else None
    if reference_cache is not None:
        def prepare_shared_reference(row):
            key = row["id"]
            staged = reference_transfer.take(key)
            if staged is not None:
                entry, state = staged
                return {**entry.prepared(), "prefetched_state": state}
            if key in reference_cache.rows:
                return reference_cache.get(key).prepared()
            missing = reference_prepare(row)
            if _select_anchors(missing, args.objective, args.horizon).numel():
                raise ValueError(f"Committed reference cache is missing eligible sample {key!r}.")
            return missing
    prepare_video = video_prepare
    if prefill_cache is not None:
        def prepare_video(row):
            entry = prefill_cache.get(row)
            if entry is not None:
                return {"full_ids": entry.full_ids, "meta": entry.meta, "cached_prefill": entry}
            stamp = video_file_stamp(row)
            return {**video_prepare(row), "cache_source_stamp": stamp}
    backward = drafter.get("vela_backward", "atomic")
    contiguous_context = bool(drafter.get("vela_contiguous_context", False))
    print(
        f"OPD batches: one reference per microstep, {accumulation} reference(s) per optimizer update.", flush=True
    )
    resumed_step = step
    snapshot = None
    budget_reached = time_budget is not None and elapsed >= time_budget
    while step < ceiling and not budget_reached:
        snapshot = None
        runtime.synchronize(device)
        peak_reset = runtime.reset_peak_memory_stats(device)
        start = time.perf_counter()
        batch_log = []
        rng = torch.Generator(device=device).manual_seed(seed + 1_000_003 * (step + 1))
        optimizer.zero_grad(set_to_none=True)
        draft.zero_grad(set_to_none=True)
        use_video = video_only or (
            mix_ratio is not None and _mixed_video_updates(step + 1, mix_ratio) > _mixed_video_updates(step, mix_ratio)
        )
        use_shared = reference_cache is not None and (mix_ratio is None or not use_video)
        use_video_cache = prefill_cache is not None and use_video
        step_rows = video_rows if use_video else rows
        step_prepare = prepare_shared_reference if use_shared else prepare_video if use_video else image_prepare
        step_args = video_args if use_video else args
        step_page_summary = video_summary if use_video else page_summary
        step_borrowed = video_borrowed if use_video else borrowed_visual
        video_steps_remaining = (ceiling - step - 1 if mix_ratio is None else
                                 _mixed_video_updates(ceiling, mix_ratio) - _mixed_video_updates(step + 1, mix_ratio))
        for micro in range(accumulation):
            step_cursor = video_cursor if use_video and mix_ratio is not None else cursor
            next_cursor, row, prepared, candidates = next_supervised_example(
                step_rows, step_cursor, seed, step_prepare, args.objective, args.horizon
            )
            if use_video and mix_ratio is not None:
                video_cursor = next_cursor
            else:
                cursor = next_cursor
            candidates = candidates.to(device)
            cached_prefill = prepared.get("cached_prefill")
            prefetched_state = prepared.get("prefetched_state")
            if use_shared and reference_transfer.stream is not None and micro + 1 < accumulation:
                next_id = step_rows[next_training_row(next_cursor, len(step_rows), seed)]["id"]
                if next_id in reference_cache.rows:
                    reference_transfer.stage(next_id, reference_cache.get(next_id))
            cache_evictions_before = prefill_cache.evictions if use_video_cache else 0
            store_prefill = None
            if cached_prefill is None:
                inputs = build_target_inputs(model, prepared, device)
                if use_video_cache:
                    future_uses = None
                    if cache_lookahead:
                        remaining = (video_steps_remaining + 1) * accumulation - micro - 1
                        future_uses = video_next_uses(
                            step_rows, next_cursor, seed, args.objective, args.horizon, min(remaining, cache_lookahead)
                        )
                    store_prefill = partial(prefill_cache.save, row, prepared, future_uses=future_uses)
            else:
                inputs = {"input_ids": (prefetched_state.input_ids if prefetched_state is not None
                                        else prepared["full_ids"].unsqueeze(0).to(device))}
            with chunked_vision_rope(rope_chunk if use_video else 0):
                loss, counts = _objective(
                    model, draft, inputs, candidates, step_args, rng, probe_config, teacher_mode, backend, backward,
                    borrowed_visual=step_borrowed, contiguous_context=contiguous_context,
                    dspark_confidence_coef=dspark_confidence_coef, teacher_hidden_capture=teacher_hidden_capture,
                    teacher_mlp_chunk_rows=mlp_chunk if use_video else image_mlp_chunk,
                    cached_prefill=cached_prefill, store_prefill=store_prefill,
                    prefetched_state=prefetched_state, page_summary=step_page_summary,
                    reference_loss_mask=prepared["meta"]["loss_mask"] if args.objective == "reference_ce" else None,
                )
            if use_video:
                counts["video_tokens"] = prepared["meta"]["video_tokens"]
            if mix_ratio is not None:
                counts["reference_modality"] = "video" if use_video else "image"
            if use_video_cache:
                counts["teacher_prefill_cache_tensor_bytes"] = prefill_cache.used_bytes
                counts["teacher_prefill_cache_evictions"] = prefill_cache.evictions - cache_evictions_before
            (loss / accumulation).backward()
            batch_log.append(
                {
                    **counts,
                    "id": row.get("id"),
                    "loss": float(loss.detach()),
                    "reference_length": inputs["input_ids"].shape[1],
                }
            )
        for name, master in masters.items():
            gradient = params[name].grad
            master.grad = None if gradient is None else gradient.detach().float()
        norm = torch.nn.utils.clip_grad_norm_(
            list(masters.values()), float(train.get("max_grad_norm", 1.0)), error_if_nonfinite=True
        )
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            for name, master in masters.items():
                params[name].copy_(master)
        runtime.synchronize(device)
        step += 1
        wall_seconds = time.perf_counter() - start
        previous_elapsed = elapsed
        elapsed += wall_seconds
        crossed = [target for target in milestone_targets if previous_elapsed < target <= elapsed]
        budget_reached = time_budget is not None and elapsed >= time_budget
        milestone_checkpoint = directory / f"ckpt_step{step:07d}.pt" if crossed or step in step_milestones else None
        milestones = [
            {
                "target_seconds": target,
                "completed_update_wall_seconds": elapsed,
                "overshoot_seconds": elapsed - target,
                "step": step,
                "checkpoint": milestone_checkpoint.name,
            }
            for target in crossed
        ]
        record = {
            "step": step,
            "wall_seconds": wall_seconds,
            "completed_update_wall_seconds": elapsed,
            "time_milestones": milestones,
            **({"milestone_checkpoint": milestone_checkpoint.name} if milestone_checkpoint is not None else {}),
            "peak_allocated_bytes": runtime.max_memory_allocated(device) if peak_reset else None,
            "grad_norm": float(norm),
            "cursor": cursor,
            **({"video_cursor": video_cursor} if mix_ratio is not None else {}),
            "lr": scheduler.get_last_lr()[0],
            "micro_batches": batch_log,
        }
        # On resume the journal and numbered weights roll back to the saved state.
        append_jsonl(log_path, record)
        print(f"OPD {step}/{args.steps} loss={batch_log[-1]['loss']:.5f} grad={float(norm):.4f}", flush=True)
        if milestone_checkpoint is not None:
            snapshot = _clone_tree(draft.state_dict())
            _atomic_save({**export_metadata, "step": step, "model": snapshot, "time_milestones": milestones},
                         milestone_checkpoint)
        if args.save_every and step % args.save_every == 0 and step < ceiling and not budget_reached:
            save_progress(snapshot)
    if step > resumed_step and not weights_only:
        snapshot = _clone_tree(draft.state_dict()) if snapshot is None else snapshot
        save_progress(snapshot)
    final_checkpoint = directory / "ckpt_final.pt"
    final_milestone = directory / f"ckpt_step{step:07d}.pt"
    if final_milestone.is_file():
        _atomic_link_checkpoint(final_milestone, final_checkpoint)
    else:
        snapshot = _clone_tree(draft.state_dict()) if snapshot is None else snapshot
        _atomic_save({**export_metadata, "step": step, "model": snapshot}, final_checkpoint)
    records = read_jsonl(log_path) if log_path.exists() else []
    fusion = None
    if initial_fusion is not None:
        fusion = {
            "context_layer_ids": draft.context_layer_ids,
            "initial": initial_fusion,
            "final": _dflare_fusion_snapshot(draft, masters.get("layer_fusion_weights")),
        }
    checkpoint_bytes = {
        kind: path.stat().st_size if path.is_file() else 0
        for kind, path in (
            ("initial_weights", initial_checkpoint), ("final_weights", final_checkpoint), ("resume_state", state_file),
        )
    }
    write_json(
        directory / "train_summary.json",
        {
            "run": identity,
            **({"teacher_prefill_cache": _teacher_prefill_measurements(records, prefill_cache)}
               if prefill_cache is not None else {}),
            **({"teacher": teacher} if teacher is not None else {}),
            **({"proposal_policy": proposal_policy} if proposal_policy is not None else {}),
            **({"dflare_fusion": fusion} if fusion is not None else {}),
            "checkpoint_policy": checkpoint_policy,
            "checkpoint_bytes": checkpoint_bytes,
            **({"initial_checkpoint_link": initial_link} if initial_link is not None else {}),
            "stopped_at": step,
            **_update_measurements(records),
            "completed_update_wall_seconds": elapsed,
            "stop_reason": "time_budget" if budget_reached else "steps" if step >= args.steps else "stop_after",
            "time_budget_seconds": time_budget,
            "time_budget_overshoot_seconds": max(0.0, elapsed - time_budget) if time_budget is not None else None,
            "time_milestones_seconds": milestone_targets,
            **({"checkpoint_milestone_steps": step_milestones} if step_milestones else {}),
            "time_milestones": [item for record in records for item in record.get("time_milestones", ())],
            "objective": args.objective,
            **({"updates_by_modality": dict(Counter(record["micro_batches"][0]["reference_modality"] for record in records))}
               if mix_ratio is not None else {}),
            "references_per_update": accumulation,
            "backend": training_backend,
            "target_device": export_metadata["target_device"],
            "draft_device": export_metadata["draft_device"],
            "end": records[-1] if records else None,
        },
    )
    return 0
