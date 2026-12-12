"""Opt-in VelaServe draft plugin for SGLang 0.5.23's DFlashWorkerV2."""

from __future__ import annotations

import logging
import os
from bisect import bisect_left
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass, field
from functools import partial
from importlib.metadata import version
from weakref import WeakKeyDictionary, WeakMethod, WeakSet, ref

import torch

from ._sglang_compact_verify_graph import COMPACT_GRAPH_ENV, CompactGraphConfig
from ._sglang_decode_replay import DECODE_REPLAY_ENV, NativeDecodeReplay, decode_replay_requested
from ._sglang_dual_verify_graph import install_dual_verify_graph
from ._sglang_mm_identity import (
    capture_before_mm_transport, certify_tokenizer_media, preserve_mm_executor_context,
)
from ._sglang_pavb import PAVB_ARCH, validate_pavb_config
from ._sglang_prefix_cache import (
    PREFIX_BYTES_ENV, PREFIX_ENTRIES_ENV, _VelaPrefixCache, prepare_prefix_match, retain_admitted_prefix,
)
from ._sglang_prefill_capture import (
    activate_prefill_capture, active_prefill_capture, build_prefill_capture, install_text_only_capture,
    text_only_prefill_enabled, text_positions,
)
from ._sglang_proposal_graph import ProposalGraph, ProposalGraphConfig, attend_packed_local, page_storage_signature
from ._sglang_splitkv_verify import install_native_splitkv, splitkv_requested
from ._sglang_text_kv_pool import (
    TEXT_KV_POOL_ENV, TextKVPool, copy_text_chunks, install_text_kv_pool_sizing, parse_text_kv_pool_tokens,
)
from ._sglang_verify_budget import (
    VERIFY_CALIBRATION_ENV, VERIFY_ROOFLINE_AR_ENV, VERIFY_ROOFLINE_ENTROPY_ENV, VERIFY_ROOFLINE_ENV,
    VERIFY_ROOFLINE_2D_CONFIG_ENV, VERIFY_ROOFLINE_2D_ENV,
    VERIFY_ROOFLINE_MIXED_EMA_ENV, VERIFY_WIDTH_ENV, NativeVerifyBudget, OnlineAcceptance,
    accept_verified_prefix, verification_policy,
)
from ._sglang_visual_route import (
    BACKEND_ENV, FUSED_ROUTE_ENV, ROUTE_ENV, ROUTE_TRACE_ENV, STATIC_ROUTE_ENV,
    NativeVisualRouter, PageRouteState, VisualRoute,
)
from .native_visual_kv import NativeVisualRound, borrow_sglang_visual_round

SGLANG_PIN = "0.5.23"
_LAYER_ENV = "VELA_SGLANG_TARGET_LAYERS"
_CAPTURE_ENV = "VELA_SGLANG_CAPTURE_ONLY"
_LOGGER = logging.getLogger(__name__)


def _layer_mapping(value):
    try:
        layers = tuple(int(item) for item in value.split(","))
        if any(layer < 0 for layer in layers):
            raise ValueError
    except ValueError as exc:
        raise ValueError(
            f"{_LAYER_ENV} requires comma-separated nonnegative layer IDs."
        ) from exc
    return layers


def _roofline_option_enabled(option):
    value = os.environ.get(option, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{option} expects 0 or 1.")
    return value == "1"


@dataclass
class _RequestText:
    visual_positions: tuple[int, ...]
    rope_delta: int
    prefix_len: int = 0
    text_tokens: int = 0
    chunks: list[torch.Tensor] = field(default_factory=list)
    route_query: torch.Tensor | None = None
    route_positions: torch.Tensor | None = None
    page_route: PageRouteState | None = None
    ar_hidden: list[torch.Tensor] = field(default_factory=list)
    acceptance: OnlineAcceptance = field(default_factory=OnlineAcceptance)
    lease_owners: tuple[torch.Tensor, ...] = ()

    @classmethod
    def from_request(cls, request):
        media = request.multimodal_inputs
        if media is None:
            return cls((), 0)
        if (
            not isinstance(media.mrope_position_delta, torch.Tensor)
            or media.mrope_position_delta.numel() != 1
        ):
            raise ValueError(
                "VelaServe requires SGLang's Qwen3-VL rotary position delta."
            )
        spans = []
        for item in media.mm_items:
            if not (item.is_image() or item.is_video()) or not item.offsets:
                raise ValueError(
                    "VelaServe requires Qwen3-VL image or video prompt offsets."
                )
            spans.extend(item.offsets)
        visual = []
        for start, end in sorted(spans):
            if not 0 <= start <= end < len(request.origin_input_ids) or (
                visual and start <= visual[-1]
            ):
                raise ValueError(
                    "VelaServe got invalid or overlapping visual token offsets."
                )
            visual.extend(range(start, end + 1))
        return cls(tuple(visual), int(media.mrope_position_delta.item()))


@dataclass(frozen=True)
class _TextAppend:
    request: _RequestText
    end: int
    feature_rows: torch.Tensor
    rope_positions: torch.Tensor


@dataclass(frozen=True)
class _ProposalRound:
    borrowed: NativeVisualRound
    requests: tuple[_RequestText, ...]
    rope_deltas: torch.Tensor
    text_width: int
    block_size: int

    def attend(self, layer_index, q, k, v, attention, *, visual_query=None, return_components=False):
        batch_size = len(self.requests)
        block_size = self.block_size
        local = k.new_zeros(
            (
                batch_size,
                2,
                self.text_width + block_size,
                attention.num_kv_heads,
                attention.head_dim,
            )
        )
        local[:, 0, self.text_width :].copy_(
            k.reshape_as(local[:, 0, self.text_width :])
        )
        local[:, 1, self.text_width :].copy_(
            v.reshape_as(local[:, 1, self.text_width :])
        )
        for row, request in enumerate(self.requests):
            copy_text_chunks(request.chunks, local[row, :, :request.text_tokens], layer_index=layer_index)
        return attend_packed_local(
            self.borrowed, layer_index, q, local, attention,
            visual_query=visual_query, return_components=return_components,
        )


class _AcceptedTextKV:
    """Request-owned ordered text chunks, optionally leased from a shared pool."""

    def __init__(self, draft_model, *, use_target_rope=True, pool_capacity=None, prefix_cache=None):
        self.draft = draft_model
        self.use_target_rope = use_target_rope
        self.requests = WeakKeyDictionary()
        self._request_pools = WeakSet()
        self.pool = None
        self.prefix_cache = prefix_cache
        self._prefill_rows_planned = self._prefill_rows_captured = 0
        if pool_capacity is not None:
            attention = draft_model.layers[0].self_attn
            self.pool = TextKVPool(
                pool_capacity, layers=len(draft_model.layers), heads=attention.num_kv_heads,
                head_dim=attention.head_dim,
            )

    def attach_request_pool(self, pool):
        if pool in self._request_pools:
            return
        native_free = WeakMethod(pool.free)
        requests = ref(self.requests)
        prefix_cache = self.prefix_cache

        def free(req):
            if (prefix_cache is not None and (entries := requests()) is not None
                    and req.finished() and (entry := entries.get(req)) is not None):
                prefix_cache.remember(req, entry)
            result = native_free()(req)
            if (entries := requests()) is not None:
                entries.pop(req, None)
            return result

        pool.free = free
        self._request_pools.add(pool)

    def release_inactive(self):
        # The same Req can be queued for re-prefill after the scheduler frees
        # its old pool row. Drop its chunks before using the newly allocated row.
        for request in list(self.requests):
            if request.kv.req_pool_idx is None:
                del self.requests[request]

    def release_finished(self, rid):
        for request in list(self.requests):
            if request.rid == rid:
                del self.requests[request]

    def usage(self):
        entries = tuple(self.requests.values())
        return {
            "text_tokens": sum(entry.text_tokens for entry in entries),
            "text_kv_bytes": sum(
                chunk.numel() * chunk.element_size()
                for entry in entries
                for chunk in entry.chunks
            ),
            **(self.pool.stats() if self.pool is not None else {}),
            **(self.prefix_cache.stats() if self.prefix_cache is not None else {}),
            **({"prefill_native_capture_rows": self._prefill_rows_planned,
                "prefill_text_capture_rows": self._prefill_rows_captured}
               if self._prefill_rows_planned else {}),
        }

    def remember_prefix(self, request, entry):
        if self.prefix_cache is not None:
            self.prefix_cache.remember(request, entry)

    def _restore_prefix(self, request, start):
        if self.prefix_cache is None:
            return None
        ticket = getattr(request, "_vela_adopted_prefix", None)
        request._vela_adopted_prefix = None
        snapshot = ticket[1] if ticket is not None and ticket[0] == start else None
        if snapshot is None:
            matched, snapshot = self.prefix_cache.match(request, start, page_size=1)
            if matched != start or snapshot is None:
                return None
        entry = _RequestText(snapshot.visual_positions, snapshot.rope_delta, prefix_len=start)
        entry.text_tokens = start - bisect_left(entry.visual_positions, start)
        remaining = entry.text_tokens
        entry.lease_owners = snapshot.lease_owners
        for chunk in snapshot.chunks:
            if remaining == 0:
                break
            if chunk.size(2) > remaining:
                entry.chunks.append(chunk[:, :, :remaining])
                entry.lease_owners += (chunk,)
                remaining = 0
            else:
                entry.chunks.append(chunk)
                remaining -= chunk.size(2)
        if remaining:
            raise RuntimeError("VelaServe cached draft prefix did not cover its text rows.")
        if snapshot.selection is not None and (
            entry.visual_positions[-1] < start or snapshot.shares_visual_prefix(request)
        ):
            # An aligned hit can end inside the final visual page. The target
            # replays the suffix before routing and the matching visual tokens
            # have the same causal history as the saved envelope.
            selected = snapshot.frozen_pages
            entry.page_route = PageRouteState(
                snapshot.selection, snapshot.selection.fixed if selected is None else selected,
                None, needs_prefill_query=selected is None,
            )
        self.prefix_cache.hits += 1
        return entry

    def prefill_capture(self, batch):
        visual = []
        for request, start in zip(batch.reqs, batch.prefix_lens, strict=True):
            entry = self.requests.get(request)
            if entry is None:
                ticket = getattr(request, "_vela_adopted_prefix", None)
                entry = ticket[1] if ticket is not None and ticket[0] == start else _RequestText.from_request(request)
            visual.append(entry.visual_positions)
        return build_prefill_capture(batch.prefix_lens, batch.extend_lens, visual)

    @torch.inference_mode()
    def prefill(self, batch, hidden, native_rows, *, capture=None):
        if len(batch.reqs) != len(batch.prefix_lens) or len(batch.reqs) != len(
            batch.extend_lens
        ):
            raise ValueError(
                "VelaServe requires aligned SGLang prefill request lengths."
            )
        if (sum(batch.extend_lens) != native_rows
                or (capture is None and hidden.size(0) < native_rows)
                or (capture is not None and (capture.native_rows != native_rows or hidden.size(0) != capture.text_rows))):
            raise ValueError("VelaServe prefill hidden rows do not match SGLang's write plan.")
        if capture is not None:
            self._prefill_rows_planned += native_rows
            self._prefill_rows_captured += capture.text_rows
        pending = []
        replacements = []
        offset = 0
        for row, (request, start, count) in enumerate(zip(
            batch.reqs, batch.prefix_lens, batch.extend_lens, strict=True,
        )):
            if start == 0:
                entry = _RequestText.from_request(request)
                replacements.append((request, entry))
            else:
                entry = self.requests.get(request)
                if entry is None:
                    entry = self._restore_prefix(request, start)
                    if entry is not None:
                        replacements.append((request, entry))
            if entry is None or entry.prefix_len != start:
                raise ValueError("VelaServe is missing text K/V for a prefill prefix.")
            end = start + count
            original = (text_positions(start, end, entry.visual_positions)
                        if capture is None else capture.positions[row])
            feature_rows = (original + (offset - start) if capture is None
                            else torch.arange(offset, offset + original.numel(), dtype=torch.long))
            media = request.multimodal_inputs
            if media is None or not self.use_target_rope:
                rope = original
            else:
                all_rope = media.mrope_positions
                if (
                    not isinstance(all_rope, torch.Tensor)
                    or all_rope.ndim != 2
                    or all_rope.size(0) != 3
                    or all_rope.size(1) < end
                ):
                    raise ValueError(
                        "VelaServe requires SGLang's complete Qwen3-VL prefill MRoPE positions."
                    )
                text_rope = all_rope.index_select(1, original.to(all_rope.device))
                if not torch.equal(text_rope, text_rope[:1].expand_as(text_rope)):
                    raise ValueError(
                        "VelaServe requires equal-axis rotary coordinates for text."
                    )
                rope = text_rope[0]
            pending.append(_TextAppend(entry, end, feature_rows, rope))
            offset += count if capture is None else original.numel()
        self._append(hidden, pending)
        self.requests.update(replacements)

    @torch.inference_mode()
    def defer_ar(self, requests, hidden):
        if hidden.ndim != 2 or hidden.size(0) != len(requests):
            raise ValueError("VelaServe exact AR requires a single target auxiliary hidden row per request.")
        flush = []
        # Native decode graphs overwrite their static auxiliary output. Retain
        # the newest committed hidden rows in request order for deferred KV.
        for request, feature in zip(requests, hidden.clone(), strict=True):
            entry = self.requests[request]
            entry.ar_hidden.append(feature)
            entry.prefix_len += 1
            # Bound retained hidden state for services that stay above the knee
            # for a long decode. Flush a chunk instead of projecting each row.
            if len(entry.ar_hidden) == 32:
                flush.append(request)
        self.flush_ar(flush)

    @torch.inference_mode()
    def flush_ar(self, requests):
        pending, features = [], []
        for request in requests:
            entry = self.requests[request]
            count = len(entry.ar_hidden)
            if not count:
                continue
            ids = torch.arange(count, dtype=torch.long)
            start = entry.prefix_len - count
            pending.append(_TextAppend(
                entry, entry.prefix_len, ids + len(features),
                ids + start + (entry.rope_delta if self.use_target_rope else 0),
            ))
            features.extend(entry.ar_hidden)
        if pending:
            self._append(torch.stack(features), pending)
            for part in pending:
                part.request.ar_hidden.clear()

    @torch.inference_mode()
    def commit(self, requests, hidden, commit_lens, block_size, *, ar_rows=()):
        counts = commit_lens.tolist()
        if len(requests) != len(counts) or any(
            not 1 <= count <= block_size for count in counts
        ):
            raise ValueError(
                "VelaServe received invalid SGLang committed block lengths."
            )
        if hidden.size(0) != len(requests) * block_size:
            raise ValueError(
                "VelaServe verify hidden rows do not match SGLang's fixed block size."
            )
        pending = []
        deferred = set(ar_rows)
        for row, (request, count) in enumerate(zip(requests, counts)):
            if row in deferred:
                if count != 1:
                    raise RuntimeError("A request without drafts must commit exactly one row.")
                continue
            entry = self.requests[request]
            ids = torch.arange(count, dtype=torch.long)
            start = entry.prefix_len
            pending.append(
                _TextAppend(
                    entry,
                    start + count,
                    ids + row * block_size,
                    ids + start + (entry.rope_delta if self.use_target_rope else 0),
                )
            )
        self._append(hidden, pending)
        if ar_rows:
            rows = torch.tensor(ar_rows, dtype=torch.long, device=hidden.device) * block_size
            self.defer_ar([requests[row] for row in ar_rows], hidden.index_select(0, rows))
        return counts

    def _append(self, hidden, pending):
        live = [part for part in pending if part.feature_rows.numel()]
        if live:
            indices = torch.cat([part.feature_rows for part in live]).to(hidden.device)
            positions = torch.cat(
                [part.rope_positions.to(hidden.device) for part in live]
            )
            context = self.draft.project_target_hidden(hidden.index_select(0, indices))
            counts = [part.feature_rows.numel() for part in live]
            if self.pool is None:
                first_attention = self.draft.layers[0].self_attn
                allocations = nullcontext([
                    [context.new_empty((len(self.draft.layers), 2, count,
                                        first_attention.num_kv_heads, first_attention.head_dim))]
                    for count in counts
                ])
            else:
                allocations = self.pool.allocations(counts, like=context)
            with allocations as per_request:
                chunks = [chunk for group in per_request for chunk in group]
                widths = [chunk.size(2) for chunk in chunks]
                for index, layer in enumerate(self.draft.layers):
                    attn = layer.self_attn
                    features = self.draft.prepare_context_hidden_for_kv(layer, context)
                    key, value = attn.kv_proj_only(features)
                    key = attn.apply_k_rope(positions, attn.apply_k_norm(key))
                    shape = (-1, attn.num_kv_heads, attn.head_dim)
                    keys = key.reshape(shape).split(widths)
                    values = value.reshape(shape).split(widths)
                    for chunk, part_key, part_value in zip(chunks, keys, values, strict=True):
                        chunk[index, 0].copy_(part_key)
                        chunk[index, 1].copy_(part_value)
            for part, count, group in zip(live, counts, per_request, strict=True):
                part.request.chunks.extend(group)
                part.request.text_tokens += count
        for part in pending:
            part.request.prefix_len = part.end

    def proposal(self, runner, batch, target_layers, block_size, route=None, router=None):
        requests = tuple(self.requests.get(request) for request in batch.reqs)
        if any(request is None for request in requests) or tuple(
            request.prefix_len for request in requests
        ) != tuple(batch.seq_lens.tolist()):
            raise ValueError(
                "VelaServe draft text does not cover the current committed prefix."
            )
        if any(
            request.visual_positions
            and request.visual_positions[-1] >= request.prefix_len
            for request in requests
        ):
            raise ValueError(
                "VelaServe requires the full visual prompt before its first proposal."
            )
        if self.pool is not None and self.pool.spill_tokens and self.pool.available_tokens:
            for request in requests:
                self.pool.recover(request.chunks)
        text_width = max(request.text_tokens for request in requests)
        device = batch.seq_lens.device
        if route is None:
            visual_width = max(1, max(len(request.visual_positions) for request in requests))
            visual_positions = torch.tensor([
                request.visual_positions + (-1,) * (visual_width - len(request.visual_positions))
                for request in requests
            ], dtype=torch.long, device=device)
        elif router is not None:
            visual_positions = router.select_batch(runner, batch, requests)
        else:
            selected = [
                batch.seq_lens.new_tensor(request.visual_positions[::route.stride], dtype=torch.long)
                for request in requests
            ]
            visual_positions = torch.nn.utils.rnn.pad_sequence(selected, batch_first=True, padding_value=-1)
            if not visual_positions.size(1):
                visual_positions = visual_positions.new_full((len(requests), 1), -1)
        rope_deltas = torch.tensor(
            [[request.rope_delta] for request in requests],
            dtype=torch.long,
            device=device,
        )
        text_lengths = torch.tensor(
            [request.text_tokens for request in requests], device=device
        )
        visible = torch.cat(
            (
                torch.arange(text_width, device=device) < text_lengths[:, None],
                torch.ones(
                    (len(requests), block_size), dtype=torch.bool, device=device
                ),
            ),
            dim=1,
        )
        borrowed = borrow_sglang_visual_round(
            runner,
            batch,
            target_layers,
            visual_positions,
            committed_lens=batch.seq_lens,
            anchor_positions=batch.seq_lens,
            local_visibility=visible[:, None, :].expand(-1, block_size, -1),
        )
        return _ProposalRound(borrowed, requests, rope_deltas, text_width, block_size)


def _runner_output(logits_output):
    from sglang.srt.model_executor.model_runner import ModelRunnerOutput

    return ModelRunnerOutput(logits_output=logits_output, can_run_graph=False)


def _rope_signature(rotary):
    return rotary.head_size, rotary.rotary_dim, rotary.base, rotary.is_neox_style


def _wire_qwen3_vl_capture(target, layer_ids):
    language = target.model
    layers = list(layer_ids or ())
    if (
        not layers
        or layers != sorted(set(layers))
        or layers[0] < 0
        or layers[-1] >= len(language.layers) - 1
    ):
        raise ValueError(
            "VelaServe requires ordered Qwen3-VL capture layers before the final decoder layer."
        )
    # The pinned outer VL model sets the flag and translates layer-output IDs
    # to before-layer coordinates, but calls a missing callback on its backbone.
    if not hasattr(language, "set_dflash_layers_to_capture"):
        language.set_dflash_layers_to_capture = partial(
            setattr, language, "layers_to_capture"
        )


def _install_exact_ar_graph(target_runner):
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    decode_graph = target_runner._decode_cuda_graph_runner_cls()

    class ExactARGraph(decode_graph):
        vela_exact_ar = True

        def __init__(self, runner):
            # Capture width 1 with the stock target DECODE kernels. Preserve the
            # DFlash auxiliary hidden buffer used to keep the draft resumable.
            spec_algorithm = runner.spec_algorithm
            hidden_width = runner.get_aux_hidden_states_width()
            prior_width = vars(runner).get("get_aux_hidden_states_width")
            runner.spec_algorithm = SpeculativeAlgorithm.NONE
            runner.get_aux_hidden_states_width = lambda: hidden_width
            try:
                super().__init__(runner)
            finally:
                runner.spec_algorithm = spec_algorithm
                if prior_width is None:
                    del runner.get_aux_hidden_states_width
                else:
                    runner.get_aux_hidden_states_width = prior_width

        def get_spec_info(self, num_tokens):
            self.capture_hidden_mode = CaptureHiddenMode.FULL
            return None

        def can_run_graph(self, forward_batch):
            return forward_batch.forward_mode.is_decode() and super().can_run_graph(forward_batch)

    target_runner._decode_cuda_graph_runner_cls = lambda: ExactARGraph


class _VelaWorker:
    """Mixin over the pinned worker. All verify and scheduler outputs are upstream."""

    def __init__(self, server_args, gpu_id, nccl_port, target_worker):
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
        from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
        from sglang.srt.models.dflash import DFlashDraftModel
        from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
        from sglang.srt.runtime_context import (
            get_disagg,
            get_exec,
            get_memory,
            get_parallel,
            get_schedule,
            get_spec,
        )
        from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN

        parallel, schedule, memory, disagg = (
            get_parallel(),
            get_schedule(),
            get_memory(),
            get_disagg(),
        )
        if (
            torch.device(target_worker.device).type != "cuda"
            or torch.version.hip is not None
            or any(
                size != 1
                for size in (
                    parallel.tp_size,
                    parallel.pp_size,
                    parallel.dp_size,
                    parallel.attn_cp_size,
                    parallel.attn_dcp_size,
                )
            )
        ):
            raise ValueError(
                "VelaServe requires one NVIDIA CUDA replica without model or cache sharding."
            )
        if not schedule.disable_overlap_schedule:
            raise ValueError("VelaServe requires --disable-overlap-schedule.")
        if not memory.disable_radix_cache and int(os.environ.get(PREFIX_ENTRIES_ENV, 0)) < 1:
            raise ValueError(f"Enable {PREFIX_ENTRIES_ENV} to use VelaServe with RadixAttention.")
        if (
            schedule.enable_mixed_chunk
            or memory.enable_hierarchical_cache
            or memory.enable_unified_memory
            or memory.enable_unified_cache_external_linker
            or memory.enable_session_radix_cache
            or disagg.disaggregation_mode != "null"
            or disagg.disaggregation_decode_enable_offload_kvcache
            or SIMULATE_ACC_LEN > 0
            or get_exec().deterministic.rl_on_policy_target is not None
            or get_spec().speculative_draft_window_size is not None
        ):
            raise ValueError(
                "VelaServe requires resident full attention, separate prefill/decode batches and real acceptance."
            )

        target_runner = target_worker.model_runner
        target = target_runner.model
        if (
            type(target) is not Qwen3VLForConditionalGeneration
            or not target.is_mrope_enabled
        ):
            raise ValueError("VelaServe requires a dense Qwen3-VL target using MRoPE.")
        draft_config = getattr(target_runner.spec_aux_config, "draft_model_config", None)
        draft_hf_config = getattr(draft_config, "hf_config", None)
        draft_class = DFlashDraftModel
        if PAVB_ARCH in (getattr(draft_hf_config, "architectures", None) or ()):
            from ._sglang_pavb_model import register_sglang_pavb

            draft_class = register_sglang_pavb()
        super().__init__(server_args, gpu_id, nccl_port, target_worker)

        model, draft_runner = self.draft_model, self.draft_model_runner
        options = getattr(model.config, "dflash_config", None) or {}
        pavb = options.get("pavb")
        if pavb is not None and draft_class is DFlashDraftModel:
            raise ValueError(f"Convert the PAVB checkpoint to the {PAVB_ARCH} architecture before serving.")
        if (
            type(model) is not draft_class
            or self.selector is not None
            or self.lilicorr is not None
            or model.is_nemotron_35_draft
            or model.get_attention_sliding_window_size() is not None
            or model.projector_type is not None
            or options.get("visual_num_query_tokens")
            or options.get("inference_in_block_causal")
            or options.get("sample_from_anchor")
            or options.get("layer_routing_enabled")
            or options.get("pure_draft_prefix_len")
            or (
                options.get("spatial_rope_enabled")
                and options.get("spatial_rope_mode") != "replace"
            )
            or draft_runner.model_config.quantization is not None
            or target_runner.model_config.quantization is not None
            or draft_runner.dtype != target_runner.dtype
            or draft_runner.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            raise ValueError(
                "VelaServe requires unquantized, fixed-anchor bidirectional DFlash."
            )

        layers = _layer_mapping(os.environ[_LAYER_ENV])
        if len(layers) != len(model.layers) or max(layers) >= len(target.model.layers):
            raise ValueError(
                f"{_LAYER_ENV} requires one valid target layer ID per draft layer."
            )
        converted = getattr(model.config, "vela_serve", None)
        if (
            converted is not None
            and tuple(converted["visual_target_layer_ids"]) != layers
        ):
            raise ValueError(
                f"{_LAYER_ENV} must match the converted draft's visual target layers."
            )
        if pavb is not None:
            validate_pavb_config(pavb, layers)
        for draft_layer, target_id in zip(model.layers, layers):
            draft_attn, target_attn = (
                draft_layer.self_attn,
                target.model.layers[target_id].self_attn,
            )
            draft_rope, target_rope = draft_attn.rotary_emb, target_attn.rotary_emb
            if (
                type(draft_rope) not in (RotaryEmbedding, MRotaryEmbedding)
                or type(target_rope) is not MRotaryEmbedding
                or _rope_signature(draft_rope) != _rope_signature(target_rope)
                or draft_attn.head_dim > 256
                or draft_attn.head_dim != target_attn.head_dim
                or draft_attn.num_heads % target_attn.num_kv_heads
                or draft_attn.attention_sink_bias is not None
            ):
                raise ValueError(
                    "VelaServe requires matching draft/target rotary coordinates and compatible GQA heads."
                )
            if pavb is not None and pavb["separate_query"]:
                if (
                    draft_attn.num_heads != target_attn.num_heads
                    or target_attn.qkv_proj.bias is not None
                    or draft_attn.pavb_query_norm.variance_epsilon != target_attn.q_norm.variance_epsilon
                ):
                    raise ValueError("SGLang PAVB requires matching verifier query geometry and RMSNorm.")
                draft_attn.pavb_visual_rotary = target_rope.__call__
        _wire_qwen3_vl_capture(
            target, target_runner.spec_aux_config.dflash_target_layer_ids
        )
        self._vela_configure(layers)
        if not memory.disable_radix_cache:
            self._vela_text.prefix_cache = _VelaPrefixCache.from_environment(
                os.environ, self._vela_text.pool, static_route=self._vela_static_route,
            )
        if self._vela_static_route and self._vela_text.prefix_cache is None:
            raise ValueError(f"{STATIC_ROUTE_ENV} requires the borrowed RadixAttention prefix cache.")
        self._vela_compact_prefill_capture = (
            text_only_prefill_enabled() and get_exec().graph.cuda_graph_config.prefill.backend == "disabled"
        )
        if self._vela_compact_prefill_capture:
            from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList

            install_text_only_capture(AuxHiddenStateList, target.logits_processor)
        from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
        from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

        memory_saver = TorchMemorySaverAdapter.create(enable=get_exec().features.enable_memory_saver)
        install_text_kv_pool_sizing(
            target_runner, self._vela_text.pool, device=torch.device("cuda", gpu_id), dtype=draft_runner.dtype,
            allocation_region=partial(memory_saver.region, GPU_MEMORY_TYPE_KV_CACHE),
        )
        if self._vela_decode_replay is not None:
            graph = get_exec().graph.cuda_graph_config
            if (not get_exec().deterministic.enable_deterministic_inference
                    or server_args.attention_backend != "triton"
                    or server_args.prefill_attention_backend not in (None, "triton")
                    or server_args.decode_attention_backend not in (None, "triton")
                    or graph.decode.backend != "disabled" or graph.prefill.backend != "disabled"
                    or target_runner.dtype != torch.bfloat16):
                raise ValueError(
                    "Verifier decode replay requires BF16 deterministic Triton and disabled built-in target graphs."
                )
        graph = get_exec().graph.cuda_graph_config
        budget = self._vela_verify_budget
        exact_ar_graph = False
        dual_graph = bool(budget is not None and budget.roofline_2d)
        if budget is not None:
            exact_ar_graph = budget.native_ar_fallback and graph.decode.backend == "full"
            if dual_graph and not exact_ar_graph:
                raise ValueError("2D Roofline requires full native target CUDA graphs.")
            if graph.prefill.backend != "disabled" or (graph.decode.backend != "disabled" and not exact_ar_graph):
                raise ValueError("Compact verification requires no built-in graphs except the full native AR decode graph.")
            budget.verify_block_size(self.block_size)
            budget.validate_runtime(server_args, target_runner.dtype, os.environ.get(ROUTE_ENV), self._vela_route_backend)
            budget.hardware = torch.cuda.get_device_name(target_worker.device)
            budget.install(self, target_runner)
            if dual_graph:
                install_dual_verify_graph(target_runner)
            elif exact_ar_graph:
                _install_exact_ar_graph(target_runner)
        self._vela_exact_ar_graph = exact_ar_graph
        route = self._vela_route
        if (self._vela_verify_budget is not None and self._vela_verify_budget.capture_features
                and (route is None or route.mode != "attention" or self._vela_route_backend != "triton")):
            raise ValueError("Native calibrated verification requires live Triton attention routing.")
        if route is not None and route.uses_query:
            if graph.decode.backend not in ("disabled", "full") or graph.prefill.backend != "disabled":
                raise ValueError("Native query routing requires eager target prefill and eager or full-graph verification.")
            layer_id = layers[-1] if route.layer is None else route.layer
            if layer_id >= len(target.model.layers):
                raise ValueError("Native visual routing layer is outside the target decoder.")
            self._vela_router = NativeVisualRouter(
                route, layer_id, self._vela_route_backend, fused=self._vela_fused_route,
                trace_selection=_roofline_option_enabled(ROUTE_TRACE_ENV),
                measure_entropy=self._vela_verify_budget is not None and self._vela_verify_budget.visual_entropy,
                static_route=self._vela_static_route,
            )
            self._vela_router.install(
                target.model.layers[layer_id].self_attn,
                target_runner=target_runner if graph.decode.backend == "full" else None,
                block_size=self.block_size, exact_ar_graph=exact_ar_graph, dual_graph=dual_graph,
            )
        _LOGGER.info(
            "VelaServe SGLang enabled with visual target layers %s and request-owned draft text K/V",
            layers,
        )

    def _vela_configure(self, layers):
        self._vela_layers = layers
        entropy = _roofline_option_enabled(VERIFY_ROOFLINE_ENTROPY_ENV)
        widths = verification_policy(
            os.environ.get(VERIFY_WIDTH_ENV), os.environ.get(VERIFY_CALIBRATION_ENV), os.environ.get(VERIFY_ROOFLINE_ENV),
            visual_entropy=entropy, ar_fallback=_roofline_option_enabled(VERIFY_ROOFLINE_AR_ENV),
            mixed_ema=_roofline_option_enabled(VERIFY_ROOFLINE_MIXED_EMA_ENV),
            roofline_2d=_roofline_option_enabled(VERIFY_ROOFLINE_2D_ENV),
            roofline_2d_config=os.environ.get(VERIFY_ROOFLINE_2D_CONFIG_ENV),
        )
        compact_graph = CompactGraphConfig.parse(os.environ.get(COMPACT_GRAPH_ENV))
        if compact_graph is not None and widths is None:
            raise ValueError(f"{COMPACT_GRAPH_ENV} requires a native verification-width policy.")
        self._vela_decode_replay = NativeDecodeReplay() if decode_replay_requested() else None
        self._vela_splitkv_requested = splitkv_requested() and self._vela_decode_replay is None
        self._vela_splitkv_installed = False
        self._vela_verify_budget = None if widths is None else NativeVerifyBudget(
            widths, compact_graph, decode_replay=self._vela_decode_replay is not None,
        )
        self._vela_route = VisualRoute.parse(os.environ.get(ROUTE_ENV))
        self._vela_static_route = _roofline_option_enabled(STATIC_ROUTE_ENV)
        if self._vela_static_route and (self._vela_route is None or self._vela_route.summary is None):
            raise ValueError(f"{STATIC_ROUTE_ENV} requires page-summary routing.")
        if entropy and (self._vela_route is None or self._vela_route.summary is None):
            raise ValueError("Roofline visual entropy requires page-summary routing.")
        self._vela_route_backend = os.environ.get(BACKEND_ENV, "torch")
        if (self._vela_route_backend not in ("torch", "triton")
                or (self._vela_route_backend == "triton"
                    and (self._vela_route is None or self._vela_route.mode != "attention"))):
            raise ValueError(f"{BACKEND_ENV} expects torch or triton; triton requires attention routing.")
        fused_route = os.environ.get(FUSED_ROUTE_ENV, "0")
        if fused_route not in ("0", "1") or (fused_route == "1" and self._vela_route_backend != "triton"):
            raise ValueError(f"{FUSED_ROUTE_ENV} expects 0 or 1 and requires the Triton backend when enabled.")
        self._vela_fused_route = fused_route == "1"
        self._vela_router = None
        options = getattr(getattr(self.draft_model, "config", None), "dflash_config", None) or {}
        self._vela_pavb = options.get("pavb")
        self._vela_text = _AcceptedTextKV(
            self.draft_model,
            use_target_rope=self._vela_pavb is None or bool(options.get("spatial_rope_enabled")),
            pool_capacity=parse_text_kv_pool_tokens(os.environ.get(TEXT_KV_POOL_ENV)),
        )
        self._vela_batch = None
        self._vela_round = None
        self._vela_proposals = 0
        self._vela_max_batch = 0
        self._vela_peak_visual = None
        self._vela_peak_text = 0
        self._vela_target_alias = None
        self._vela_graph_config = ProposalGraphConfig.from_environment(os.environ)
        self._vela_graphs = {}
        self._vela_graph_pages = None
        self._vela_graph_captures = 0
        self._vela_graph_replays = {}
        self._vela_graph_eager = 0
        self.draft_model_runner.forward = self._vela_forward
        for idx, layer in enumerate(self.draft_model.layers):
            attention = layer.self_attn
            forward = partial(self._vela_attention, idx, attention)
            if self._vela_pavb is None:
                attention.attn.forward = forward
            else:
                attention.borrowed_attention = forward

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        # The inherited worker binds a write plan for the draft ForwardBatch.
        # Its slot IDs are harmless metadata: this proposal never issues that write.
        runner = self.model_runner
        translator, pool = runner.kv_index_translator, runner.token_to_kv_pool
        if (
            translator.needs_read_translate
            or req_to_token_pool is not runner.req_to_token_pool
            or translator.req_to_token is not runner.req_to_token_pool.req_to_token
            or pool.kv_cache_layout not in ("nhd", "hnd")
            or pool.is_quantized_kv_cache
            or pool.dtype != pool.store_dtype
            or pool.dtype != runner.dtype
        ):
            raise ValueError(
                "VelaServe requires a direct unquantized target MHA page pool."
            )
        self.draft_model_runner.kv_index_translator = translator
        self.draft_model_runner.token_to_kv_pool = None
        # SGLang also frees request rows for prefill finishes and retractions,
        # which can bypass the draft worker's decode finish callback.
        self._vela_text.attach_request_pool(req_to_token_pool)

    def _draft_model_runners(self):
        # No stock draft pool to export or finalize during post-graph KV sizing.
        return ()

    def init_attention_backends(self):
        # Draft layers use the VelaServe attention primitive directly.
        budget = getattr(self, "_vela_verify_budget", None)
        backend = self.model_runner.attn_backend
        if budget is not None:
            budget.validate_attention(backend)
        if self._vela_splitkv_requested:
            self._vela_splitkv_installed = install_native_splitkv(backend)

    def _init_fused_kv_helper(self):
        self._use_fused_kv_materialize = False

    def init_cuda_graphs(self):
        # The target captures first. Borrowed proposals bind their finalized
        # target pool on the first eligible live batch.
        target = self._target_worker.model_runner
        graph = target.decode_cuda_graph_runner
        if getattr(graph, "vela_exact_ar", False):
            # SGLang classified this phase before the custom runner constructor
            # selected DECODE. Keep its measured memory and time under decode.
            for metric in (target.graph_memory_usage, target.graph_time_usage):
                if "target_verify" in metric:
                    metric["decode"] = metric.pop("target_verify")
            _LOGGER.info("VelaServe native one-row AR CUDA Graph captured for batches %s", graph.capture_bs)

    @property
    def spec_v2_attn_backends(self):
        return (self.model_runner.attn_backend,)

    def clear_cache_pool(self):
        self._vela_text.requests.clear()
        if self._vela_text.prefix_cache is not None:
            self._vela_text.prefix_cache.clear()
        self._vela_graphs.clear()
        self._vela_graph_pages = None
        if self._vela_verify_budget is not None and self._vela_verify_budget.graphs is not None:
            self._vela_verify_budget.graphs.clear()

    def note_request_finished(self, *, rid, natural_stop):
        self._vela_text.release_finished(rid)

    def _validate_phase1_sampling_support(self, batch):
        if batch.sampling_info is not None and not batch.sampling_info.is_all_greedy:
            raise ValueError("VelaServe requires the greedy SGLang verifier.")

    @property
    def vela_cache_usage(self):
        return {**self._vela_text.usage(), "stock_draft_kv_pool_bytes": 0, "draft_visual_kv_bytes": 0}

    @property
    def vela_runtime_stats(self):
        # SGLang serves this readback on the same non-overlapping scheduler stream.
        peak_visual = self._vela_peak_visual
        return {
            **self.vela_cache_usage,
            "pavb": self._vela_pavb,
            "live_requests": len(self._vela_text.requests),
            "proposal_calls": self._vela_proposals,
            "max_proposal_batch": self._vela_max_batch,
            "peak_proposal_borrowed_visual_tokens": 0 if peak_visual is None else int(peak_visual),
            "peak_proposal_text_tokens": self._vela_peak_text,
            "borrowed_pages_alias_target_storage": self._vela_target_alias,
            "stock_draft_kv_pool_allocated": self.draft_model_runner.token_to_kv_pool is not None,
            "verify_splitkv": self._vela_splitkv_installed,
            "verify_splitkv_planned_layers": getattr(getattr(self.model_runner, "attn_backend", None), "vela_splitkv_planned_layers", 0),
            "verify_budget": None if self._vela_verify_budget is None else self._vela_verify_budget.stats(),
            **({"verify_decode_replay": self._vela_decode_replay.stats()}
               if self._vela_decode_replay is not None else {}),
            "visual_route": None if self._vela_route is None else {
                "mode": self._vela_route.mode, "stride": self._vela_route.stride,
                "layer": None if self._vela_router is None else self._vela_router.layer,
                "score_backend": None if self._vela_router is None else self._vela_router.backend,
                "scored_requests": 0 if self._vela_router is None else self._vela_router.calls,
                "fused_score_groups": 0 if self._vela_router is None else self._vela_router.fused_groups,
                "fused_fallback_groups": 0 if self._vela_router is None else self._vela_router.fused_fallback_groups,
                "target_query_graph_forwards": 0 if self._vela_router is None else self._vela_router.graph_forwards,
                "target_query_padded_graph_forwards": 0 if self._vela_router is None else self._vela_router.graph_padded_forwards,
                "target_query_captured_rows": [] if self._vela_router is None else sorted(self._vela_router.captured_query_rows),
                **(self._vela_router.page_summary_stats()
                   if self._vela_router is not None and self._vela_route.summary is not None else {}),
            },
            "proposal_graph": {
                "captures": self._vela_graph_captures,
                "replays": sum(self._vela_graph_replays.values()),
                "replays_by_batch": dict(self._vela_graph_replays),
                "eager_fallbacks": self._vela_graph_eager,
                "resident_batches": sorted(self._vela_graphs),
                "staging_bytes": sum(entry.staging_bytes for entry in self._vela_graphs.values()),
            },
        }

    def _vela_prefill_capture_scope(self, batch):
        if (getattr(self, "_vela_compact_prefill_capture", False)
                and batch.forward_mode.is_extend() and not batch.return_hidden_states
                and batch.prefix_lens is not None and batch.extend_lens is not None):
            plan = self._vela_text.prefill_capture(batch)
            if plan.text_rows < plan.native_rows:
                return activate_prefill_capture(plan)
        return nullcontext()

    def forward_batch_generation(
        self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None
    ):
        self._vela_text.release_inactive()
        self._vela_batch = batch
        try:
            if self._vela_decode_replay is not None:
                self._vela_decode_replay.install(self._target_worker.model_runner.attn_backend)
            budget = self._vela_verify_budget
            decode = budget is not None and not batch.is_extend_in_batch and batch.forward_mode.is_decode()
            if (decode and budget.adaptive_acceptance and not batch.return_hidden_states
                    and all(getattr(request, "lora_id", None) is None for request in batch.reqs)
                    and self._can_skip_verify_logits(batch, batch.sampling_info)):
                pool = self._target_worker.model_runner.token_to_kv_pool if self._vela_exact_ar_graph else None
                budget.plan_mixed_batch(self, batch.reqs, pool=pool)
            if decode and budget.use_exact_ar(len(batch.reqs), self.block_size):
                result = self._vela_exact_ar(batch, on_publish, pp_proxy_tensors)
                budget.record_exact_ar(len(batch.reqs), self.block_size, can_run_graph=result.can_run_cuda_graph)
                if budget.adaptive_acceptance:
                    budget.record_mixed_acceptance(self, batch.reqs, (1,) * len(batch.reqs))
            else:
                if decode and budget.native_ar_fallback and not budget.adaptive_acceptance:
                    self._vela_text.flush_ar(batch.reqs)
                with self._vela_prefill_capture_scope(batch):
                    result = super().forward_batch_generation(
                        batch,
                        on_publish=on_publish,
                        grammar_barrier=grammar_barrier,
                        pp_proxy_tensors=pp_proxy_tensors,
                    )
            if budget is not None and budget.last_widths is not None:
                result.cap_lens = torch.tensor(budget.last_widths, dtype=torch.int32, device="cpu")
            return result
        finally:
            self._vela_batch = None
            self._vela_round = None
            if self._vela_router is not None:
                self._vela_router.pending = None
            if self._vela_verify_budget is not None:
                self._vela_verify_budget.clear()

    def _vela_exact_ar(self, batch, on_publish, pp_proxy_tensors):
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        self._validate_phase1_sampling_support(batch)
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError("Exact AR fallback requires the active DFlash draft input.")
        prefix = batch.seq_lens
        new_seq_lens = prefix + 1
        # The DFlash scheduler has already reserved the next slot in every row.
        # Give the target a normal DECODE view with the pending bonus as input.
        decode = copy(batch)
        decode.spec_algorithm = SpeculativeAlgorithm.NONE
        decode.spec_info = None
        decode.input_ids = draft_input.bonus_tokens
        decode.out_cache_loc = self.model_runner.req_to_token_pool.req_to_token[batch.req_pool_indices, prefix].long()
        decode.seq_lens = new_seq_lens
        decode.seq_lens_cpu = batch.seq_lens_cpu + 1
        decode.orig_seq_lens = new_seq_lens.to(dtype=batch.orig_seq_lens.dtype)
        decode.seq_lens_sum = batch.seq_lens_sum + len(batch.reqs)
        result = self._target_worker.forward_batch_generation(
            decode, pp_proxy_tensors=pp_proxy_tensors, capture_hidden_mode=CaptureHiddenMode.FULL,
        )

        # The scheduler commits and handles stopping through the V2 result contract.
        result.new_seq_lens = new_seq_lens
        result.accept_lens = torch.ones_like(prefix, dtype=torch.int32)
        result.speculative_num_draft_tokens = result.speculative_output_stride = 1
        result.next_draft_input = self._make_next_draft_input_decode(
            bonus_tokens=result.next_token_ids, new_seq_lens=new_seq_lens,
        )
        if on_publish is not None:
            on_publish(new_seq_lens)

        logits = result.logits_output
        if logits.hidden_states is None:
            raise RuntimeError("Exact AR fallback requires target auxiliary hidden capture for speculative resume.")
        self._vela_text.defer_ar(batch.reqs, logits.hidden_states)
        self._vela_commit_route(batch, 1, result.accept_lens, [1] * len(batch.reqs), defer_page_refresh=True)
        logits.hidden_states = None
        if batch.return_logprob:
            # Standard sampling produces one scalar per row. V2 indexes a row
            # of accepted-token logprobs. Other logprob fields are already flat.
            logits.next_token_logprobs = logits.next_token_logprobs.reshape(-1, 1)
        return result

    def _accept_block(self, *, candidates, next_token_logits, sampling_info,
                      draft_input, prefix_lens, bs, target_predict=None):
        budget = self._vela_verify_budget
        if budget is None or budget.layout is None:
            return super()._accept_block(
                candidates=candidates, next_token_logits=next_token_logits, sampling_info=sampling_info,
                draft_input=draft_input, prefix_lens=prefix_lens, bs=bs, target_predict=target_predict,
            )
        from sglang.srt.speculative.dflash_worker_v2 import _commit_accept

        if target_predict is None:
            raise RuntimeError("Compact verification requires native greedy target predictions.")
        accepted, bonus = accept_verified_prefix(candidates, target_predict, budget.layout)
        tokens, committed = _commit_accept(candidates, accepted, bonus)
        return accepted, committed, bonus, tokens, prefix_lens + committed.to(prefix_lens.dtype)

    def _greedy_sample_from_vocab_parallel_head(self, *, hidden_states, lm_head, chunk_size=256):
        budget = self._vela_verify_budget
        widths = None if budget is None else getattr(budget, "planned_widths", None)
        if widths is not None and min(widths) < self.block_size:
            stride = self.block_size - 1
            rows = [row * stride + draft for row, width in enumerate(widths) for draft in range(width - 1)]
            indices = torch.tensor(rows, dtype=torch.long, device=hidden_states.device)
            selected = super()._greedy_sample_from_vocab_parallel_head(
                hidden_states=hidden_states.index_select(0, indices), lm_head=lm_head, chunk_size=chunk_size,
            )
            return selected.new_zeros(hidden_states.size(0)).index_copy_(0, indices, selected)
        weight = getattr(lm_head, "weight", None)
        shard = getattr(lm_head, "shard_indices", None)
        if (budget is None or not budget.active_features or not isinstance(weight, torch.Tensor)
                or weight.ndim != 2 or (shard is not None and shard.num_added_elements)):
            return super()._greedy_sample_from_vocab_parallel_head(
                hidden_states=hidden_states, lm_head=lm_head, chunk_size=chunk_size,
            )
        base = weight if shard is None else weight[:shard.num_org_elements]
        offset = 0 if shard is None else shard.org_vocab_start_index
        if base.size(0) < 2:
            return super()._greedy_sample_from_vocab_parallel_head(
                hidden_states=hidden_states, lm_head=lm_head, chunk_size=chunk_size,
            )
        offered = self.block_size - 1
        chunk_size = max(int(chunk_size), 1024) if shard is not None else int(chunk_size)
        tokens, margins = [], []
        for start in range(0, hidden_states.size(0), chunk_size):
            logits = hidden_states[start:start + chunk_size].to(base.dtype) @ base.T
            tokens.append(logits.argmax(-1) + offset)
            top = logits[(-start) % offered::offered].topk(2, dim=1).values.float()
            margins.append(top[:, 0] - top[:, 1])
        budget.first_slot_margins = torch.cat(margins)
        return torch.cat(tokens)

    def _append_target_hidden_to_draft_kv_by_loc(
        self,
        *,
        target_hidden,
        cache_loc,
        positions,
        cache_loc_2d=None,
        commit_lens=None,
        extend_lens=None,
    ):
        batch = self._vela_batch
        budget = self._vela_verify_budget
        widths = None if budget is None else budget.planned_widths
        ar_rows = () if widths is None else tuple(i for i, width in enumerate(widths) if width == 1)
        counts = None
        if commit_lens is None:
            self._vela_text.prefill(batch, target_hidden, cache_loc.numel(), capture=active_prefill_capture())
        else:
            counts = self._vela_text.commit(
                batch.reqs, target_hidden, commit_lens, self.block_size, ar_rows=ar_rows,
            )
        defer_prefill_summary = (counts is None and budget is not None and budget.native_ar_fallback
                                 and self._vela_text.prefix_cache is None)
        self._vela_commit_route(
            batch, self.block_size, commit_lens, counts, defer_page_refresh=defer_prefill_summary, ar_rows=ar_rows,
        )
        if counts is None and self._vela_text.prefix_cache is not None:
            for request in batch.reqs:
                entry = self._vela_text.requests[request]
                if entry.prefix_len >= len(request.origin_input_ids):
                    self._vela_text.remember_prefix(request, entry)
        if counts is not None and widths is not None:
            budget.record_mixed_acceptance(self, batch.reqs, counts)

    def _vela_commit_route(self, batch, block_size, commit_lens, counts, *, defer_page_refresh=False, ar_rows=()):
        router = self._vela_router
        if router is not None:
            packed = None if self._vela_verify_budget is None else self._vela_verify_budget.layout
            queries = router.take(commit_lens, block_size, len(batch.reqs), packed=packed)
            entries = [self._vela_text.requests[request] for request in batch.reqs]
            if router.route.summary is not None:
                if defer_page_refresh:
                    router.defer_page_queries(entries, queries)
                elif counts is None:
                    router.prefill_page_summaries(self.model_runner, batch, entries, queries)
                elif ar_rows:
                    deferred = set(ar_rows)
                    active = [row for row in range(len(counts)) if row not in deferred]
                    router.defer_page_queries([entries[i] for i in ar_rows], queries[list(ar_rows)])
                    router.commit_page_queries([entries[i] for i in active], queries[active], [counts[i] for i in active])
                else:
                    router.commit_page_queries(entries, queries, counts)
            else:
                for entry, query in zip(entries, queries):
                    entry.route_query = query if entry.visual_positions else None

    def _vela_forward(self, forward_batch):
        batch = self._vela_batch
        actual_rows = tuple(batch.req_pool_indices_cpu.tolist())
        if any(row <= 0 for row in actual_rows) or actual_rows != tuple(
            req.kv.req_pool_idx for req in batch.reqs
        ):
            raise ValueError(
                "VelaServe requires the current SGLang request and page row order."
            )
        block_size = self.block_size
        budget = self._vela_verify_budget
        draft_rows = None
        if budget is not None and budget.adaptive_acceptance:
            widths = budget.planned_widths
            if widths is not None and min(widths) == 1 and block_size > 1:
                active = [row for row, width in enumerate(widths) if width > 1]
                batch, forward_batch, draft_rows = self._vela_select_draft_batch(batch, forward_batch, active)
            self._vela_text.flush_ar(batch.reqs)
        if self._vela_router is not None and budget is not None:
            lengths = [self._vela_text.requests[request].prefix_len for request in batch.reqs]
            remaining = None
            if budget.decode_replay and budget.graphs is not None and budget.capture_features:
                remaining = tuple(
                    None if req.sampling_params.max_new_tokens is None else
                    max(0, req.sampling_params.max_new_tokens - len(req.output_ids)) for req in batch.reqs
                )
            self._vela_router.measure_mass = budget.begin_proposal(
                lengths, self.model_runner.token_to_kv_pool, remaining_tokens=remaining,
            )
        round_ = self._vela_text.proposal(
            self.model_runner, batch, self._vela_layers, block_size, self._vela_route, self._vela_router,
        )
        positions = forward_batch.positions.flatten()
        separate_query = self._vela_pavb is not None and self._vela_pavb["separate_query"]
        if self._vela_text.use_target_rope or separate_query:
            target_positions = (positions.reshape(-1, block_size) + round_.rope_deltas).flatten()
            if self._vela_text.use_target_rope:
                positions = target_positions
            if separate_query:
                positions = torch.stack((positions, target_positions))
        logits_output = self._vela_propose(round_, forward_batch, positions)
        if budget is not None and budget.planned_widths is not None:
            budget.mixed_ema_stats["forwarded_requests"] += len(round_.requests)
        text_count = sum(request.text_tokens for request in round_.requests)
        self._vela_proposals += 1
        self._vela_max_batch = max(self._vela_max_batch, len(round_.requests))
        self._vela_peak_text = max(self._vela_peak_text, text_count)
        if any(request.visual_positions for request in round_.requests):
            visual_count = (round_.borrowed.slots >= 0).sum()
            peak_visual = self._vela_peak_visual
            if peak_visual is None:
                self._vela_peak_visual = visual_count
            else:
                torch.maximum(peak_visual, visual_count, out=peak_visual)
            # Check storage identity on the first round that uses visual slots.
            if self._vela_target_alias is None and (observed_visual := int(visual_count)):
                pool = self.model_runner.token_to_kv_pool
                self._vela_target_alias = all(
                    view.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
                    for pages, layer in zip(round_.borrowed.pages, self._vela_layers, strict=True)
                    for view, source in zip(pages, pool.get_kv_buffer(layer), strict=True)
                )
                _LOGGER.info(
                    "VelaServe proposed with %d borrowed visual rows, target storage alias %s, draft allocation %s",
                    observed_visual,
                    self._vela_target_alias,
                    self.vela_cache_usage,
                )
        if draft_rows is not None:
            logits_output = copy(logits_output)
            hidden = logits_output.hidden_states
            logits_output.hidden_states = hidden.new_zeros(
                (len(actual_rows) * block_size, hidden.size(1)),
            ).index_copy_(0, draft_rows, hidden)
        return _runner_output(logits_output)

    def _vela_select_draft_batch(self, schedule, forward_batch, active):
        # DFlash uses bidirectional noise attention. Keep the trained full
        # noise block for every active request and remove only K=0 requests.
        requests = schedule.reqs
        selected = schedule.req_pool_indices.new_tensor(active, dtype=torch.long)
        cpu_rows = torch.tensor(active, dtype=torch.long)
        block = self.block_size
        rows = (selected[:, None] * block + torch.arange(block, device=selected.device)).flatten()

        schedule = copy(schedule)
        schedule.reqs = [requests[row] for row in active]
        schedule.req_pool_indices = schedule.req_pool_indices.index_select(0, selected)
        schedule.seq_lens = schedule.seq_lens.index_select(0, selected)
        schedule.req_pool_indices_cpu = schedule.req_pool_indices_cpu.index_select(0, cpu_rows)

        draft = copy(forward_batch)
        draft.batch_size = len(active)
        draft.req_pool_indices = schedule.req_pool_indices
        draft.seq_lens = schedule.seq_lens
        draft.seq_lens_cpu = draft.seq_lens_cpu.index_select(0, cpu_rows)
        draft.seq_lens_sum = int(draft.seq_lens_cpu.sum())
        draft.input_ids = draft.input_ids.index_select(0, rows)
        draft.positions = draft.positions.flatten().index_select(0, rows)
        draft.input_embeds = draft.input_embeds.index_select(0, rows)
        draft.out_cache_loc = draft.out_cache_loc.index_select(0, rows)
        row_count = rows.numel()
        if draft.num_token_non_padded is not None:
            draft.num_token_non_padded = draft.num_token_non_padded.new_full((), row_count)
        draft.global_num_token_non_padded_cpu = row_count
        return schedule, draft, rows

    def _vela_propose(self, proposal, forward_batch, positions):
        config = self._vela_graph_config
        if config is not None:
            pool = self._vela_text.pool
            storage = page_storage_signature(proposal.borrowed.pages)
            if pool is not None and pool.storage is not None:
                storage = (storage, pool.storage.untyped_storage().data_ptr())
            if storage != self._vela_graph_pages:
                self._vela_graphs.clear()
                self._vela_graph_pages = storage
            resident_text = pool is None or (pool.storage is not None and not pool.spill_tokens)
            if config.fits(proposal) and resident_text:
                embeds = forward_batch.input_embeds
                batch_size = len(proposal.requests)
                entry = self._vela_graphs.get(batch_size)
                new_capture = entry is None
                if new_capture:
                    entry = ProposalGraph(config, proposal, embeds, positions, self.draft_model, text_pool=pool)
                entry.stage(proposal, embeds, positions)
                self._vela_round = entry
                output = entry.run(self.draft_model)
                if new_capture:
                    self._vela_graphs[batch_size] = entry
                    self._vela_graph_captures += 1
                self._vela_graph_replays[batch_size] = self._vela_graph_replays.get(batch_size, 0) + 1
                return output
            self._vela_graph_eager += 1
        self._vela_round = proposal
        return self.draft_model(
            input_ids=forward_batch.input_ids, positions=positions, forward_batch=forward_batch,
            input_embeds=forward_batch.input_embeds,
        )

    def _vela_attention(
        self, layer_index, attention, q, k, v, forward_batch=None, *,
        visual_query=None, return_components=False,
    ):
        return self._vela_round.attend(
            layer_index, q, k, v, attention,
            visual_query=visual_query, return_components=return_components,
        )


class _Qwen3VLCaptureOnly:
    """Wire the missing callback while keeping the native draft and verifier."""

    def __init__(self, server_args, gpu_id, nccl_port, target_worker):
        from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration

        super().__init__(server_args, gpu_id, nccl_port, target_worker)
        runner = target_worker.model_runner
        if type(runner.model) is Qwen3VLForConditionalGeneration:
            _wire_qwen3_vl_capture(runner.model, runner.spec_aux_config.dflash_target_layer_ids)


def _select_worker(original, algorithm, server_args):
    if not algorithm.is_dflash():
        return original(algorithm, server_args)
    if version("sglang").split("+", 1)[0] != SGLANG_PIN:
        raise ValueError(f"VelaServe requires SGLang {SGLANG_PIN}.")
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    if original(algorithm, server_args) is not DFlashWorkerV2:
        raise ValueError("VelaServe requires SGLang's native DFlashWorkerV2.")

    if _LAYER_ENV not in os.environ:
        class Qwen3VLCaptureDFlashWorker(_Qwen3VLCaptureOnly, DFlashWorkerV2):
            pass

        return Qwen3VLCaptureDFlashWorker

    class VelaServeDFlashWorker(_VelaWorker, DFlashWorkerV2):
        pass

    return VelaServeDFlashWorker


def _validate_request(original, request, enable_overlap):
    from sglang.srt.runtime_context import get_spec

    result = original(request, enable_overlap)
    if result is not None or get_spec().speculative_algorithm != "DFLASH":
        return result
    if request.sampling_params.top_k != 1:
        return "VelaServe supports greedy decoding (temperature=0 or top_k=1)."
    if request.session is not None:
        return "VelaServe does not support streaming sessions."
    return None


def _runtime_state(original, scheduler, request):
    output = original(scheduler, request)
    worker = scheduler.model_worker
    if isinstance(worker, _VelaWorker):
        output.internal_state["velaserve"] = worker.vela_runtime_stats
    return output


def _bind_prefix_cache(original, scheduler, *args, **kwargs):
    result = original(scheduler, *args, **kwargs)
    worker = scheduler.model_worker
    if isinstance(worker, _VelaWorker) and worker._vela_text.prefix_cache is not None:
        scheduler.tree_cache._vela_prefix_cache = worker._vela_text.prefix_cache
    return result


def _init_prefix_request(original, request, tree_cache=None, *args, **kwargs):
    cache = getattr(tree_cache, "_vela_prefix_cache", None)
    if cache is None:
        return original(request, tree_cache, *args, **kwargs)
    from sglang.srt.mem_cache.common import match_kv_cache

    return prepare_prefix_match(cache, original, request, tree_cache, args, kwargs, match_kv_cache)


def register_sglang_worker():
    """Install borrowed-page execution or the native capture-only control."""
    if os.environ.get("VELA_SUITE_NATIVE_TIMING_PATH"):
        from scripts.velaserve_suite.native_timing import install

        install()
    if os.environ.get("VELA_SUITE_STAGE_PATH"):
        from scripts.velaserve_suite.stage_timing import install as install_stage_timing

        install_stage_timing(_VelaWorker, _AcceptedTextKV)
    borrowed = _LAYER_ENV in os.environ
    capture_only = os.environ.get(_CAPTURE_ENV) == "1"
    if decode_replay_requested() and not borrowed:
        raise ValueError(f"{DECODE_REPLAY_ENV} requires borrowed DFlash.")
    for option in (VERIFY_ROOFLINE_ENTROPY_ENV, VERIFY_ROOFLINE_AR_ENV, VERIFY_ROOFLINE_MIXED_EMA_ENV,
                   VERIFY_ROOFLINE_2D_ENV):
        if _roofline_option_enabled(option) and not borrowed:
            raise ValueError(f"{option} requires borrowed DFlash.")
    for option in (TEXT_KV_POOL_ENV, VERIFY_ROOFLINE_ENV, VERIFY_ROOFLINE_2D_CONFIG_ENV,
                   PREFIX_ENTRIES_ENV, PREFIX_BYTES_ENV):
        if option in os.environ and not borrowed:
            raise ValueError(f"{option} requires borrowed DFlash.")
    if not borrowed and not capture_only:
        return
    if borrowed and capture_only:
        raise ValueError(f"Set either {_LAYER_ENV} or {_CAPTURE_ENV}=1 for a SGLang process.")
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.speculative.spec_info.SpeculativeAlgorithm.create_worker",
        _select_worker,
        HookType.AROUND,
    )
    if not borrowed:
        return
    HookRegistry.register(
        "sglang.srt.managers.scheduler.validate_dflash_request",
        _validate_request,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.get_internal_state",
        _runtime_state,
        HookType.AROUND,
    )
    if PREFIX_ENTRIES_ENV in os.environ:
        for target, hook in (
            ("sglang.srt.managers.tokenizer_manager.TokenizerManager._tokenize_one_request", certify_tokenizer_media),
            ("sglang.srt.multimodal.processors.base_processor.BaseMultimodalProcessor._prepare_mm_items_for_transport",
             capture_before_mm_transport),
            ("sglang.srt.multimodal.processors.executor.MultimodalProcessorExecutor.run", preserve_mm_executor_context),
        ):
            HookRegistry.register(target, hook, HookType.AROUND)
        HookRegistry.register(
            "sglang.srt.managers.scheduler.Scheduler.__init__", _bind_prefix_cache, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.managers.schedule_batch.Req.init_next_round_input", _init_prefix_request, HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.managers.schedule_policy.PrefillAdder.add_one_req", retain_admitted_prefix, HookType.AROUND,
        )
