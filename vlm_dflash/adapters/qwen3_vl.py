"""Qwen3-VL adapter.

Shares the capture/position-id interface with Qwen2.5-VL (the model exposes
``compute_3d_position_ids`` and the processor emits ``mm_token_type_ids``), but
keeps its own registry entry so family quirks stay isolated. The MRoPE sections
are resolved from the target config at runtime (Qwen3-VL defaults to
``[24, 20, 20]``); the YAML default is only a validation target.
"""

from __future__ import annotations

import torch

from .base import AdapterInfo, VLMAdapter, observe_hf_text_attention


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
