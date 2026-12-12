"""Adapters with plain 1-D positions on the image/text sequence."""

from __future__ import annotations

import torch

from ..contract import ContractError
from .base import VLMAdapter


class SequencePositionAdapter(VLMAdapter):
    def resolve_rope(self, config, text_config, head_dim: int, defaults: dict) -> dict:
        rope, rope_source = None, None
        for holder, holder_name, attr in (
            (text_config, "text_config", "rope_parameters"),
            (text_config, "text_config", "rope_scaling"),
            (config, "config", "rope_scaling"),
            (config, "config", "rope_parameters"),
        ):
            value = getattr(holder, attr, None)
            if isinstance(value, dict) and value:
                rope, rope_source = value, f"{holder_name}.{attr}"
                break
        rope = rope or {}
        default_sections = defaults.get("spatial_rope_sections")
        if default_sections is not None:
            raise ContractError(
                f"YAML spatial_rope_sections {default_sections} set for a family without mrope_section."
            )
        if defaults.get("spatial_rope_interleaved"):
            raise ContractError("YAML spatial_rope_interleaved set for a family without MRoPE.")
        return {
            "type": rope.get("type") or rope.get("rope_type") or "default",
            "mode": "1d",
            "sections": None,
            "interleaved": False,
            "source": (
                f"target {rope_source} (no mrope_section)"
                if rope_source
                else "target config has no rope mapping; plain sequence positions"
            ),
        }

    def compute_multimodal_positions(
        self,
        model,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
        mm_token_type_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        past_key_values=None,
    ) -> torch.Tensor:
        """Three identical axes of 1-D positions (schema-compatible stand-in).

        A 1-D-family draft trains with ``spatial_rope_enabled=false``, so these
        values are never consumed; they keep the feature-store schema unchanged
        and are exactly what an equal-axes MRoPE merge would produce.
        """
        length = int(input_ids.shape[-1])
        row = torch.arange(length, device=input_ids.device, dtype=torch.long)
        return row.unsqueeze(0).expand(3, -1).contiguous()
