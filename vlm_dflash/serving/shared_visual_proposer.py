"""HF DFlash proposals over native Qwen3-VL visual K/V."""
from __future__ import annotations

import math
import operator
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration, Qwen3VLTextAttention

from ..dflash.post_attention_value_bridge import pavb_query_rope, validate_pavb_mapping
from ..target.branch_scoring import BranchTeacherState, _ReservedTailLayer
from .shared_visual_kv import _reference, _resolved_visual_kv_attention


@dataclass(frozen=True, eq=False)
class _BorrowedVisualRound:
    pages: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    slots: torch.Tensor
    materialize_reference: bool
    visual_logit_biases: tuple[float, ...] | None = None
    visibility: torch.Tensor | None = None
    frozen_prefix: tuple[torch.Tensor, torch.Tensor] | None = None
    visual_query_rope: tuple[torch.Tensor, torch.Tensor] | None = None

    def _frozen_attention(self, index, q, local_k, local_v, *, visual_query=None, visual_lse_bias=None,
                          return_components=False):
        from ..dflash.visual_sharded_attention import visual_sharded_attention

        cutoffs, positions = self.frozen_prefix
        indices = self.slots[0].long()
        keys, values = (page[0].detach().index_select(0, indices).transpose(0, 1)
                        for page in self.pages[index])
        output = visual_sharded_attention(
            q[0], cutoffs, keys, values, positions, local_k[0], local_v[0], self.visibility,
            fused_visual=True, visual_query=None if visual_query is None else visual_query[0],
            visual_lse_bias=visual_lse_bias, return_components=return_components,
        )
        return tuple(t.unsqueeze(0) for t in output) if return_components else output.unsqueeze(0)

    def attend_components(self, index, q, local_k, local_v, scale, *, visual_query=None, visual_lse_bias=None):
        pk, pv = self.pages[index]
        bias = self.visual_logit_biases[index] if self.visual_logit_biases is not None else 0.
        if self.frozen_prefix is not None:
            return self._frozen_attention(
                index, q, local_k, local_v, visual_query=visual_query, visual_lse_bias=visual_lse_bias,
                return_components=True,
            )
        if not self.materialize_reference:
            if self.visibility is not None:
                raise ValueError("Per-query borrowed visibility requires materialized attention.")
            return _resolved_visual_kv_attention(
                q, pk, pv, self.slots, local_k, local_v, scale=scale, visual_logit_bias=bias,
                visual_query=visual_query, visual_lse_bias=visual_lse_bias, return_components=True,
            )
        visual_mask, local_mask = None, None
        if self.visibility is not None:
            visual_mask, local_mask = self.visibility.unsqueeze(0).split(
                (self.visibility.size(-1) - local_k.size(2), local_k.size(2)), dim=-1,
            )
        return _reference(
            q, pk.detach(), pv.detach(), self.slots, local_k, local_v, local_mask, scale, bias,
            visual_query=visual_query, visual_visibility=visual_mask, visual_lse_bias=visual_lse_bias,
            return_components=True,
        )

    def attend(self, index, q, local_k, local_v, scale):
        pk, pv = self.pages[index]
        bias = self.visual_logit_biases[index] if self.visual_logit_biases is not None else 0.
        if self.frozen_prefix is not None:
            return self._frozen_attention(index, q, local_k, local_v)
        if not self.materialize_reference:
            if self.visibility is not None:
                raise ValueError("Per-query borrowed visibility requires gathered SDPA.")
            return _resolved_visual_kv_attention(q, pk, pv, self.slots, local_k, local_v, scale=scale, visual_logit_bias=bias)
        # Independent SDPA comparator on the same target representation. Only
        # the comparator builds separate visual K/V tensors and concatenates them.
        take = self.slots[0][self.slots[0] >= 0].long()
        common_heads = math.lcm(pk.size(2), local_k.size(1))
        def gather_and_join(pages, local):
            visual = pages[0].index_select(0, take).transpose(0, 1).unsqueeze(0)
            if visual.size(1) != common_heads:
                visual = visual.repeat_interleave(common_heads // visual.size(1), 1)
            if local.size(1) != common_heads:
                local = local.repeat_interleave(common_heads // local.size(1), 1)
            return torch.cat((visual, local), 2)
        k, v = gather_and_join(pk, local_k), gather_and_join(pv, local_v)
        mask = self.visibility
        if bias and take.numel():
            offsets = torch.zeros((1, k.size(2)), dtype=q.dtype, device=q.device)
            offsets[:, :take.numel()] = bias
            mask = offsets if mask is None else offsets.masked_fill(~mask, -torch.inf)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=q.size(1) != common_heads)


def _validate_visual_logit_biases(draft, biases):
    if biases is not None and (len(biases) != len(draft.layers) or not all(math.isfinite(bias) for bias in biases)):
        raise ValueError("Supply one finite visual logit bias per draft layer.")


def _validate_borrowed_reference(draft, target, state, ids):
    if not isinstance(state, BranchTeacherState) or state._model is not target or target.training:
        raise ValueError("Use the original verifier in eval mode that owns this Qwen3-VL request.")
    if ids.dtype != torch.long or not torch.equal(ids, state.input_ids):
        if ids.shape == state.input_ids.shape and any(
            not torch.equal(ids.eq(token), state.input_ids.eq(token))
            for token in (target.config.image_token_id, target.config.video_token_id)
        ):
            raise ValueError("The supplied token row and verifier state have different visual positions or modalities.")
        raise ValueError("The anchor and prefix token IDs must match this verifier request.")
    layers = state.hidden_states
    if any(i < 0 or i + 1 >= len(layers) or layers[i + 1] is None for i in draft.target_layer_ids):
        raise ValueError("The checkpoint's selected target hidden layers are absent from this request.")


def _visual_slots(visual_rows, anchor, selected):
    if selected is None:
        return visual_rows[:anchor].nonzero().reshape(1, -1)
    slots = torch.as_tensor(selected, device=visual_rows.device)
    if slots.numel() == 0:
        slots = slots.long()
    if slots.ndim == 1:
        slots = slots.unsqueeze(0)
    if slots.ndim != 2 or slots.size(0) != 1 or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("visual slots must be integer context positions [K] or [1,K]")
    if ((slots < -1) | (slots >= anchor)).any():
        raise ValueError("visual slots must be -1 or strictly before this anchor")
    active = slots[slots >= 0].long()
    if active.unique().numel() != active.numel() or not visual_rows.index_select(0, active).all():
        raise ValueError("visual slots must be distinct visual rows of this request")
    return slots


def _native_pages(draft, target, cache, source_layers, *, seq, device):
    validate_pavb_mapping(draft, source_layers)
    language = target.model.language_model
    if not isinstance(cache, DynamicCache) or len(cache.layers) != len(language.layers):
        raise ValueError("expected the original full-attention target DynamicCache")
    if len(source_layers) != len(draft.layers):
        raise ValueError("specify one target cache layer per draft layer")
    pages = []
    for draft_layer, i in zip(draft.layers, source_layers, strict=True):
        if i < 0 or i >= len(cache.layers):
            raise ValueError("target KV layer index is outside the verifier")
        cache_layer, attn = cache.layers[i], language.layers[i].self_attn
        local = draft_layer.self_attn
        if (type(cache_layer) not in (DynamicLayer, _ReservedTailLayer) or not cache_layer.is_initialized
                or type(attn) is not Qwen3VLTextAttention or attn.layer_idx != i
                or getattr(attn, "layer_type", None) not in (None, "full_attention")):
            raise ValueError("expected a native Qwen3-VL post-RoPE full-attention cache layer")
        k, v = cache_layer.keys, cache_layer.values
        nheads = language.config.num_key_value_heads
        expected = (1, nheads, seq, attn.head_dim)
        weight = local.q_proj.weight
        if (k.shape != expected or v.shape != expected or local.head_dim != attn.head_dim
                or local.config.num_attention_heads % nheads or k.dtype != weight.dtype or v.dtype != weight.dtype
                or k.device != weight.device or v.device != weight.device or k.device != device):
            raise ValueError("verifier KV shape, head dimension, GQA grouping, dtype or device is incompatible with draft")
        # The native cache updated after target K normalization and MRoPE.
        # The request owns one page; transposition changes strides only.
        pages.append((k.transpose(1, 2), v.transpose(1, 2)))
    return tuple(pages)


@torch.inference_mode()
def draft_with_borrowed_visual_kv(draft, target, state, input_ids, anchor, target_layer_ids, *,
                                  visual_slots=None, materialize_reference=False, visual_logit_biases=None):
    """Return normalized [1, block_size, hidden] for one known text anchor.

    ``state`` is the original verifier's single-request ``prefill_branch_teacher``
    result. The state owns the live DynamicCache. ``target_layer_ids[j]`` selects
    the native post-MRoPE K/V cache read by draft layer j. The checkpoint's own
    ``draft.target_layer_ids`` still selects the hidden features used for text.
    All selected visual and local text rows are strictly before ``anchor``.
    ``visual_slots=None`` uses every preceding image or video token. Optional explicit
    slot tensors use absolute context positions, with -1 padding. For standard
    DFlash the proposed-token logits are ``target.lm_head(output[:, 1:])``.
    """
    if not isinstance(state, BranchTeacherState) or not isinstance(target, Qwen3VLForConditionalGeneration):
        raise ValueError("use the original verifier in eval mode that owns this Qwen3-VL request")
    if (draft.training or draft.sample_from_anchor or draft.inference_in_block_causal
            or draft.visual_conditioning_enabled or draft.projector_type is not None):
        raise ValueError("borrowed visual KV requires a fixed-anchor bidirectional DFlash checkpoint in eval mode")
    seq = state.text_mask.numel()
    if (state.text_mask.dtype != torch.bool or state.text_mask.shape != (seq,) or state.position_ids.shape != (3, 1, seq)
            or input_ids.dtype != torch.long or input_ids.shape != (1, seq)):
        raise ValueError("expected matching native MRoPE, text mask and original [1,S] token IDs")
    device = state.position_ids.device
    ids = input_ids.to(device)
    _validate_borrowed_reference(draft, target, state, ids)
    anchor = operator.index(anchor)
    if not 0 <= anchor < seq or not state.text_mask[anchor]:
        raise ValueError("the anchor must be a known text token inside this verifier request")
    slots = _visual_slots(~state.text_mask, anchor, visual_slots)
    sources = tuple(operator.index(i) for i in target_layer_ids)
    _validate_visual_logit_biases(draft, visual_logit_biases)
    pages = _native_pages(draft, target, state.past_key_values, sources, seq=seq, device=device)
    text_rows = state.text_mask[:anchor].nonzero().flatten()
    return _draft_round(
        draft, target, state, ids, anchor, text_rows,
        _BorrowedVisualRound(pages, slots, materialize_reference, visual_logit_biases)
    )


def _draft_round(draft, target, state, ids, anchor, context_rows, borrowed=None):
    selected = draft.target_layer_ids
    # Select context before FC and the layer projections. In borrowed mode
    # context_rows contains only the preceding text.
    features = torch.cat([state.hidden_states[i + 1].index_select(1, context_rows) for i in selected], -1)
    block = draft.block_size
    token = ids[0, anchor]
    if token < 0 or token >= target.get_input_embeddings().num_embeddings:
        raise ValueError("the known anchor token lies outside the verifier vocabulary")
    noise = ids.new_full((1, block), draft.mask_token_id)
    noise[0, 0] = token
    embedding = target.get_input_embeddings()(noise)
    offsets = torch.arange(block, device=ids.device)
    positions = torch.cat((context_rows, anchor + offsets)).unsqueeze(0)
    multimodal = None
    noise_mrope = state.position_ids[..., anchor:anchor + 1] + offsets
    if draft.spatial_rope_enabled:
        multimodal = torch.cat((state.position_ids.index_select(-1, context_rows), noise_mrope), -1)
    if borrowed is not None and draft.config.dflash_config.get("pavb") is not None:
        borrowed = replace(borrowed, visual_query_rope=pavb_query_rope(draft, target, noise_mrope))
    return draft(position_ids=positions, multimodal_position_ids=multimodal, target_hidden=features,
                 noise_embedding=embedding, borrowed_visual_kv=borrowed)


@torch.inference_mode()
def _representation_readout(draft, target, state, ids, anchor, mapping, slots):
    """Compare argmax prefix agreement when native KV replaces projected features."""
    borrowed = draft_with_borrowed_visual_kv(draft, target, state, ids, anchor, mapping, visual_slots=slots)
    ids = ids.to(state.position_ids.device)
    selected = _visual_slots(~state.text_mask, anchor, slots)
    rows = torch.arange(anchor, device=ids.device)
    text = rows[state.text_mask[:anchor]]
    matched_rows = torch.cat((text, selected[selected >= 0].long())).sort().values
    full = _draft_round(draft, target, state, ids, anchor, rows)
    matched = full if matched_rows.numel() == rows.numel() else _draft_round(
        draft, target, state, ids, anchor, matched_rows
    )
    teacher_rows = state.hidden_states[-1][:, anchor:anchor + draft.block_size - 1]
    if teacher_rows.size(1) != draft.block_size - 1:
        raise ValueError("representation comparison needs a full reference proposal horizon")
    teacher = target.lm_head(teacher_rows).argmax(-1)[0]
    arms = {}
    for name, output in (("published_full", full), ("published_matched", matched), ("borrowed_matched", borrowed)):
        pred = target.lm_head(output[:, 1:]).argmax(-1)[0]
        hits = pred.eq(teacher)
        arms[name] = dict(
            matched_prefix=int(hits.long().cumprod(0).sum()), slot0_hit=bool(hits[0]), draft_ids=pred.tolist()
        )
    return dict(
        teacher_ids=teacher.tolist(), visible_visual_rows=anchor - text.numel(),
        selected_visual_rows=matched_rows.numel() - text.numel(), arms=arms,
    )


@torch.inference_mode()
def _measure_round(draft, target, state, ids, anchor, mapping, slots, *, warmup, repeats):
    import time
    from statistics import median
    from .. import runtime

    device = state.position_ids.device
    def native_pointers():
        return [(layer.keys.data_ptr(), layer.values.data_ptr()) for layer in state.past_key_values.layers]
    before = native_pointers()
    pairs, snapshots = [], {}
    modes = ("borrowed", "gathered_sdpa")
    for repeat in range(-warmup, repeats):
        pair = {}
        for mode in (modes if repeat % 2 == 0 else reversed(modes)):
            runtime.synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            hidden = draft_with_borrowed_visual_kv(draft, target, state, ids, anchor, mapping, visual_slots=slots,
                                                  materialize_reference=mode == "gathered_sdpa")
            logits = target.lm_head(hidden[:, 1:])
            proposals = logits.argmax(-1)
            runtime.synchronize(device)
            elapsed = (time.perf_counter() - start) * 1000
            if repeat >= 0:
                pair[mode] = dict(wall_ms=elapsed, peak_allocated_bytes=(torch.cuda.max_memory_allocated(device)
                                                                         if device.type == "cuda" else None))
            if repeat == 0:
                snapshots[mode] = (hidden.float().cpu(), logits.float().cpu(), proposals.cpu())
            del hidden, logits, proposals
        if repeat >= 0:
            pairs.append(pair)
    a, b = snapshots["borrowed"], snapshots["gathered_sdpa"]
    tol = 2.5e-2 if target.get_input_embeddings().weight.element_size() == 2 else 1e-4
    measures = {}
    for name, val, ref in zip(("hidden", "logits"), a[:2], b[:2], strict=True):
        finite = bool(torch.isfinite(val).all() & torch.isfinite(ref).all())
        error = val.double() - ref.double()
        rel = float(error.norm() / ref.double().norm().clamp_min(1e-30)) if finite else None
        measures[name] = dict(relative_l2=rel, max_absolute=float(error.abs().max()) if finite else None,
                              finite=finite, passed=finite and rel <= tol)
    matches = int((a[2] == b[2]).sum())
    preserved = native_pointers() == before
    parity = dict(reference="gathered_sdpa", relative_l2_tolerance=tol, tensors=measures,
                  equal_greedy_slots=matches, compared_proposal_slots=a[2].numel(),
                  borrowed_ids=a[2].tolist(), reference_ids=b[2].tolist(),
                  passed=preserved and matches == a[2].numel() and all(m["passed"] for m in measures.values()))
    return dict(anchor=anchor, selected_visual_rows=int((_visual_slots(~state.text_mask, anchor, slots) >= 0).sum()),
                projected_text_rows=int(state.text_mask[:anchor].sum()), target_cache_pointers_preserved=preserved,
                pairs=pairs, median_ms={m: median(p[m]["wall_ms"] for p in pairs) for m in modes}, parity=parity)


def _main():
    import argparse
    import hashlib
    import time
    from pathlib import Path
    from .. import runtime
    from ..config import apply_overrides, load_config
    from ..contract import contract_defaults_from_config, resolve_contract
    from ..data.sharegpt import load_sharegpt
    from ..dflash.draft_model import build_target_layer_ids
    from ..dflash.factory import load_checkpoint
    from ..dflash.train_opd import build_target_inputs, eligible_anchors, next_training_row
    from ..provenance import assert_identity, identity_from_contract
    from ..target.branch_scoring import prefill_branch_teacher
    from ..target.load import load_target
    from ..target.sample_capture import prepare_sample_record
    from ..utils import sha256_file, write_json

    p = argparse.ArgumentParser(description="Measure real Qwen3-VL/DFlash single-round proposals on prefilled native KV")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--dataset-run", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--target-layer-ids", type=int, nargs="+", help="ordered cache-layer mapping for draft layers")
    p.add_argument("--visual-limit", type=int, help="use the first N eligible physical image rows")
    p.add_argument("--compare-representation", action="store_true",
                   help="also compare reference-conditioned prefix matches against projected DFlash features")
    p.add_argument("--set", action="append", default=[])
    args = p.parse_args()
    if min(args.limit, args.repeats) < 1 or args.warmup < 0 or args.visual_limit is not None and args.visual_limit < 0:
        p.error("limit and repeats must be positive; warmup and visual-limit must be nonnegative")
    cfg = apply_overrides(load_config(args.config), args.set)
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    draft, checkpoint = load_checkpoint(args.checkpoint)
    assert_identity(identity_from_contract(contract), checkpoint["identity"], "shared visual KV proposer checkpoint")
    del checkpoint
    target, processor = load_target(cfg, contract, device=args.device)
    target.eval().requires_grad_(False)
    device = torch.device(args.device)
    draft.to(device=device, dtype=target.get_input_embeddings().weight.dtype).eval()
    mapping = args.target_layer_ids
    if mapping is None:
        mapping = (draft.target_layer_ids if len(draft.target_layer_ids) == len(draft.layers)
                   else build_target_layer_ids(len(target.model.language_model.layers), len(draft.layers)))
    data = args.dataset_run / "regen" / "target_data.jsonl"
    rows, media = load_sharegpt(data, meta_path=args.dataset_run / "data" / "meta.json")
    root = Path(__file__).resolve().parents[2]
    sources = ["vlm_dflash/serving/shared_visual_proposer.py", "vlm_dflash/serving/shared_visual_kv.py",
               "vlm_dflash/serving/_shared_visual_kv_triton.py", "vlm_dflash/dflash/draft_model.py",
               "vlm_dflash/target/branch_scoring.py"]
    report = dict(scope="HF one-round proposer including context selection, draft layers, target vocabulary head and argmax",
                  reference="same native target KV, explicit gather and SDPA", device=runtime.device_name(device),
                  torch=torch.__version__, dtype=str(target.get_input_embeddings().weight.dtype),
                  target_cache_layer_ids=list(mapping), text_feature_layer_ids=list(draft.target_layer_ids),
                  checkpoint_sha256=sha256_file(args.checkpoint), dataset_sha256=sha256_file(data),
                  source_sha256={s: hashlib.sha256((root / s).read_bytes()).hexdigest() for s in sources},
                  arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, samples=[], skipped=[],
                  complete=False)
    if args.compare_representation:
        report["representation_scope"] = (
            "One fixed reference anchor per image, shared checkpoint; compare against greedy teacher "
            "on the retained reference prefix, with the same visible rows in the matched arms."
        )
    for i in range(len(rows)):
        row = rows[next_training_row(i, len(rows), args.seed)]
        prepared = prepare_sample_record(processor, row, media, seq_length=cfg["capture"]["seq_length"])
        eligible = eligible_anchors(prepared["meta"]["loss_mask"], draft.block_size - 1)
        image = prepared["full_ids"].eq(target.config.image_token_id)
        prefix_visual = torch.nn.functional.pad(image.cumsum(0), (1, 0))
        eligible = eligible[(prefix_visual[eligible] > 0) & ~image[eligible]]
        if not eligible.numel():
            report["skipped"].append(row.get("id"))
            continue
        generator = torch.Generator().manual_seed(args.seed + i)
        anchor = int(eligible[torch.randint(len(eligible), (), generator=generator)])
        inputs = build_target_inputs(target, prepared, device)
        runtime.synchronize(device)
        start = time.perf_counter()
        state = prefill_branch_teacher(target, inputs)
        runtime.synchronize(device)
        prefill_ms = (time.perf_counter() - start) * 1000
        slots = None if args.visual_limit is None else (~state.text_mask[:anchor]).nonzero().flatten()[:args.visual_limit]
        record = _measure_round(draft, target, state, inputs["input_ids"], anchor, mapping, slots,
                                warmup=args.warmup, repeats=args.repeats)
        if args.compare_representation:
            record["representation"] = _representation_readout(
                draft, target, state, inputs["input_ids"], anchor, mapping, slots
            )
        report["samples"].append(dict(id=row.get("id"), prefill_ms=prefill_ms, **record))
        write_json(args.output, report)
        del state, inputs
        if len(report["samples"]) == args.limit:
            break
    report["complete"] = len(report["samples"]) == args.limit
    report["passed"] = report["complete"] and all(x["parity"]["passed"] for x in report["samples"])
    write_json(args.output, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
