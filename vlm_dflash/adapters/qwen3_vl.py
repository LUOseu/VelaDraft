"""Qwen3-VL adapter.

Shares the capture/position-id interface with Qwen2.5-VL (the model exposes
``compute_3d_position_ids`` and the processor emits ``mm_token_type_ids``), but
keeps its own registry entry so family quirks stay isolated. The MRoPE sections
are resolved from the target config at runtime (Qwen3-VL defaults to
``[24, 20, 20]``); the YAML default is only a validation target.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import partial

import torch

from .base import AdapterInfo, VLMAdapter, observe_hf_text_attention


_active_hidden_capture = ContextVar("qwen3vl_hidden_capture", default=None)


def qwen3_vl_visual_token_mask(input_ids: torch.Tensor, config) -> torch.Tensor:
    """Find native image and video placeholders on the original token axis."""
    return input_ids.eq(config.image_token_id) | input_ids.eq(config.video_token_id)


class Qwen3VLAdapter(VLMAdapter):
    info = AdapterInfo(
        name="qwen3_vl",
        family="qwen-vl",
        model_types=("qwen3_vl",),
        model_class="Qwen3VLForConditionalGeneration",
        forward_input_keys=(*AdapterInfo.forward_input_keys, "pixel_values_videos", "video_grid_thw"),
        notes=(
            "Same staged-capture interface as Qwen2.5-VL (compute_3d_position_ids + "
            "mm_token_type_ids). Verify the resolved mask token id and mrope sections "
            "against the downloaded checkpoint via `vlm-dflash doctor` before training."
        ),
    )

    def observe_text_attention(self, model, layer_ids, observer):
        """Tap the selected text layers' native Q/K in this caller's forward."""
        from transformers.models.qwen3_vl import modeling_qwen3_vl as hf

        return observe_hf_text_attention(hf, model, layer_ids, hf.Qwen3VLTextAttention, observer)

    @contextmanager
    def capture_hidden_layers(self, model, layer_ids, *, include_final=False, positions=None):
        """Retain the requested native hidden states for a single HF forward."""
        from transformers.models.qwen3_vl import modeling_qwen3_vl as hf

        if not isinstance(model, hf.Qwen3VLForConditionalGeneration):
            raise ValueError("Selected hidden capture requires the native HF Qwen3-VL model.")
        language = model.model.language_model
        last = len(language.layers) - 1
        requested = set(layer_ids)
        if not requested or any(type(i) is not int or not 0 <= i <= last for i in requested):
            raise ValueError("Selected hidden capture needs valid zero-based decoder layer IDs.")
        if include_final:
            requested.add(last)
        owner = object()
        captured = {}

        def remember(index, _module, _args, output):
            if _active_hidden_capture.get() is not owner:
                return
            if index in captured:
                raise RuntimeError("Selected hidden capture expects exactly one target forward.")
            if index == last:
                # HF replaces the last decoder entry with the normalized output.
                value = output.last_hidden_state
            else:
                value = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(value) or value.ndim != 3:
                raise RuntimeError(f"Qwen3-VL layer {index} did not return batched hidden states.")
            captured[index] = value if positions is None else value.index_select(1, positions.to(value.device))

        with ExitStack() as hooks:
            for index in sorted(requested):
                module = language if index == last else language.layers[index]
                hooks.enter_context(module.register_forward_hook(partial(remember, index)))
            token = _active_hidden_capture.set(owner)
            try:
                yield captured
                if captured.keys() != requested:
                    raise RuntimeError("The target forward did not produce every requested hidden state.")
            except BaseException:
                captured.clear()
                raise
            finally:
                _active_hidden_capture.reset(token)
