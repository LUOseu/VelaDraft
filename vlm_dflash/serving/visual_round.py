"""Causal visual routing from the verifier's already-executed Qwen3-VL attention."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from numbers import Integral

import torch

from ..adapters import adapter_for_model


@dataclass(frozen=True)
class VisualRoundConfig:
    """Target text layers and a fixed image-slot budget including any sinks."""

    layer_ids: tuple[int, ...]
    top_k: int = 32
    sink_tokens: int = 0
    key_chunk_size: int = 1024

    def __post_init__(self):
        layers = tuple(self.layer_ids)
        if not layers or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in layers):
            raise ValueError("visual round layer_ids must be nonnegative decoder layer indices")
        if len(set(layers)) != len(layers):
            raise ValueError("visual round layer_ids must be distinct")
        object.__setattr__(self, "layer_ids", tuple(sorted(layers)))
        for name in ("top_k", "sink_tokens", "key_chunk_size"):
            value = getattr(self, name)
            minimum = 0 if name == "sink_tokens" else 1
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"visual round {name} must be an integer >= {minimum}")
        if self.sink_tokens > self.top_k:
            raise ValueError("visual round sinks must fit in the top_k slot budget")


@dataclass(frozen=True, eq=False)
class VisualRoundSignal:
    """Previous committed query and its visual attention summary on the target device.

    ``slots`` and ``slot_scores`` have shape [1,K]. Slots are absolute logical
    image positions in ascending order, with -1 padding and zero pad scores.
    Mass includes every visible image key, including those outside the route.
    """

    query_position: int
    slots: torch.Tensor
    slot_scores: torch.Tensor
    visual_mass: torch.Tensor


class VisualRoundObserver:
    """Observe one single-device request with an ordinary contiguous DynamicCache.

    Start a capture around each actual target forward. When acceptance is
    known, consume the capture at the last committed absolute query. Starting
    another capture discards the previous one, including a parallel attempt
    replaced by sequential verification. Prefill can retain only its final Q.
    A packed verifier commits the matched ancestry while K is still in packed
    order, before moving or cropping its accepted rows.

    Setup resolves image positions and chunk boundaries once. The round
    reduction and fixed-width route stay on the device. The caller's dynamic
    HF cache and host-controlled acceptance loop still run in eager mode.
    """

    def __init__(self, model, config: VisualRoundConfig, image_rows: torch.Tensor,
                 prompt_key_mask: torch.Tensor | None = None):
        if model.config.model_type != "qwen3_vl" or model.training:
            raise ValueError("visual round observation requires an eval-mode Qwen3-VL target")
        if image_rows.ndim != 1 or not image_rows.numel() or image_rows.dtype != torch.bool:
            raise ValueError("image_rows must be a nonempty 1-D Boolean prompt mask")
        if prompt_key_mask is None:
            prompt_key_mask = torch.ones_like(image_rows)
        if prompt_key_mask.shape != image_rows.shape:
            raise ValueError("prompt key mask must match the 1-D image row mask")
        self._key_mask = prompt_key_mask.to(device=image_rows.device, dtype=torch.bool)
        self._image_positions = (image_rows & self._key_mask).nonzero().flatten()
        self._sinks = torch.arange(self._image_positions.numel(), device=image_rows.device) < config.sink_tokens
        key_chunk = config.key_chunk_size
        chunk_ends = torch.arange(key_chunk, image_rows.numel() + key_chunk, key_chunk, device=image_rows.device)
        self._image_offsets = (0, *torch.searchsorted(self._image_positions, chunk_ends).tolist())
        self._model = model
        self._adapter = adapter_for_model(model)
        self._config = config
        self._layers: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = {}
        self._query_window: tuple[int, int] | None = None
        self._packed = False

    @contextmanager
    def observe(self, query_start: int, query_count: int, *, tail_only: bool = False, packed: bool = False):
        """Capture Q and updated K from the model's chosen attention invocation."""
        self.discard()
        if query_start < 0 or query_count < 1:
            raise ValueError("a visual round forward needs a nonempty absolute query range")
        if packed and (tail_only or query_start < self._key_mask.numel()):
            raise ValueError("packed visual observation requires all branch queries after the prompt")
        end = query_start + query_count
        self._query_window = (end - 1 if tail_only else query_start, end)
        self._packed = packed

        def capture(layer_id, query, key, scale):
            if layer_id in self._layers:
                raise RuntimeError("a visual round capture requires exactly one verifier forward")
            if (query.ndim != 4 or key.ndim != 4 or query.shape[0] != 1 or key.shape[0] != 1
                    or query.shape[-2] != query_count or key.shape[-2] != end
                    or query.device != self._image_positions.device or key.device != query.device):
                raise ValueError("visual round capture requires single-device contiguous dynamic verifier KV")
            # Copy only the prefill tail so a view does not pin the full Q tensor.
            queries = query[0, :, -1:].clone() if tail_only else query[0]
            self._layers[layer_id] = (queries, key[0], scale)

        try:
            with self._adapter.observe_text_attention(self._model, self._config.layer_ids, capture):
                yield
        except BaseException:
            self.discard()
            raise

    def discard(self) -> None:
        """Release borrowed forward tensors and invalidate the pending capture."""
        self._layers.clear()
        self._query_window = None
        self._packed = False

    def commit(self, query_position: int) -> VisualRoundSignal:
        """Reduce the latest capture at a query on the retained target prefix."""
        window = self._query_window
        if window is None or not window[0] <= query_position < window[1]:
            raise ValueError("visual query must belong to the latest verifier capture")
        if self._packed:
            raise ValueError("packed visual attention requires the accepted tree path")
        return self._summarize(query_position, query_position - window[0], query_position + 1, None)

    def commit_tree(self, path: tuple[int, ...]) -> VisualRoundSignal:
        """Use the matched root-to-leaf node indices from the latest packed forward."""
        window = self._query_window
        if window is None or not self._packed:
            raise ValueError("no packed verifier capture is available for the visual readout")
        prefix_length, packed_end = window
        if (not path or path[0] != 0 or path[-1] >= packed_end - prefix_length
                or any(parent >= child for parent, child in pairwise(path))):
            raise ValueError("the accepted tree path must follow the packed node order from the root")
        packed_rows = self._image_positions.new_tensor(path) + prefix_length
        return self._summarize(prefix_length + len(path) - 1, path[-1], prefix_length, packed_rows)

    @torch.inference_mode()
    def _summarize(self, query_position, query_index, prefix_length, packed_rows):
        try:
            if len(self._layers) != len(self._config.layer_ids):
                raise RuntimeError("the verifier did not execute all selected visual round layers")
            images = self._image_positions
            visible = images < prefix_length
            visual = images.new_zeros(images.numel(), dtype=torch.float32)
            if images.numel():
                with torch.autocast(device_type=images.device.type, enabled=False):
                    for layer_id in self._config.layer_ids:
                        queries, key, scale = self._layers[layer_id]
                        visual.add_(self._layer_visual_probabilities(
                            queries[:, query_index], key, scale, prefix_length, visible, packed_rows,
                        ))
                visual.div_(len(self._config.layer_ids))
            return self._route(query_position, visual, visible)
        finally:
            self.discard()

    def _layer_visual_probabilities(self, query, key, scale, prefix_length, visible_images, packed_rows):
        nheads, head_dim = query.shape
        groups = key.shape[0]
        query = query.float().reshape(groups, nheads // groups, head_dim)
        log_norm = query.new_full(query.shape[:2], -torch.inf)
        visual_logits = query.new_full((*query.shape[:2], visible_images.numel()), -torch.inf)
        key_chunk = self._config.key_chunk_size
        for chunk, start in enumerate(range(0, prefix_length, key_chunk)):
            stop = min(start + key_chunk, prefix_length)
            logits = torch.bmm(query, key[:, start:stop].float().transpose(1, 2)) * scale
            if start < self._key_mask.numel():
                valid = self._key_mask[start:stop]
                logits[..., :valid.numel()].masked_fill_(~valid, -torch.inf)
                first, last = self._image_offsets[chunk:chunk + 2]
                if first != last:
                    logical = self._image_positions[first:last]
                    within_chunk = (logical - start).clamp_max(stop - start - 1)
                    visual_logits[..., first:last] = logits.index_select(-1, within_chunk)
            log_norm = torch.logaddexp(log_norm, logits.logsumexp(-1))
        if packed_rows is not None:
            branch_keys = key.index_select(1, packed_rows).float()
            branch_logits = torch.bmm(query, branch_keys.transpose(1, 2)) * scale
            log_norm = torch.logaddexp(log_norm, branch_logits.logsumexp(-1))
        # The final chunk may end before some of its pre-indexed image candidates.
        probability = (visual_logits - log_norm.unsqueeze(-1)).exp().masked_fill_(~visible_images, 0)
        return probability.mean((0, 1))

    def _route(self, query_position, visual, visible):
        images, budget = self._image_positions, self._config.top_k
        # Ordered image positions break equal scores. Earliest image sinks get
        # priority within the same budget, and the result uses logical KV order.
        priority = visual.masked_fill(self._sinks, torch.inf).masked_fill_(~visible, -torch.inf)
        rank = priority.argsort(descending=True, stable=True)[:budget]
        logical = images[rank].masked_fill(~visible[rank], self._key_mask.numel())
        logical, order = logical.sort()
        valid = logical < self._key_mask.numel()
        slots = images.new_full((1, budget), -1)
        scores = visual.new_zeros((1, budget))
        slots[0, :rank.numel()] = logical.masked_fill(~valid, -1)
        scores[0, :rank.numel()] = visual[rank[order]].masked_fill(~valid, 0)
        return VisualRoundSignal(query_position, slots, scores, visual.sum().clamp_(0, 1))
