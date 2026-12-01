"""Record native Qwen3-VL visual K/V during one teacher-forced forward."""

from __future__ import annotations

import torch
from transformers import DynamicCache


class BorrowedVisualCapture(DynamicCache):
    """Observe a fresh prefix without retaining per-layer GPU cache storage."""

    def __init__(self, config, layer_ids, visual_positions):
        super().__init__(config=config)
        self.layer_ids = set(layer_ids)
        if (not self.layer_ids or len(self.layer_ids) != len(layer_ids)
                or any(type(layer) is not int or not 0 <= layer < config.num_hidden_layers for layer in layer_ids)):
            raise ValueError("Borrowed visual capture needs distinct valid zero-based decoder layers.")
        self.visual_positions = visual_positions
        self.visual_kv = {}

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        # Qwen3-VL supplies post-k_norm, post-MRoPE keys and unmodified values.
        if layer_idx in self.layer_ids:
            if layer_idx in self.visual_kv or key_states.size(0) != 1:
                raise RuntimeError("Borrowed visual capture requires one unpadded target forward.")
            positions = self.visual_positions.to(key_states.device)
            self.visual_kv[layer_idx] = tuple(
                states[0].transpose(0, 1).index_select(0, positions).cpu() for states in (key_states, value_states)
            )
        return key_states, value_states

    def captured_layers(self) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        if self.visual_kv.keys() != self.layer_ids:
            raise RuntimeError("The native forward did not produce every borrowed visual K/V layer.")
        return self.visual_kv
