"""Causal P-EAGLE draft network shared by training and sequential verification."""

from __future__ import annotations

import torch
from torch import nn
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm, LlamaRotaryEmbedding


class PEagleDraftModel(nn.Module):
    """Predict K hidden states from shifted tokens and three frozen target layers.

    The caller owns both vocabulary tables. Only the observed token embeddings
    and target features up to the previous position enter the draft network.
    """

    sample_from_anchor = False
    inference_in_block_causal = True

    def __init__(self, config: LlamaConfig):
        super().__init__()
        width = config.hidden_size
        if config.num_hidden_layers not in (1, 2):
            raise ValueError("P-EAGLE supports one or two draft layers.")
        if config.head_dim % 2 or config.head_dim * config.num_attention_heads != width:
            raise ValueError("P-EAGLE requires an even RoPE dimension and heads spanning the hidden width.")
        if config.num_key_value_heads != config.num_attention_heads:
            raise ValueError("P-EAGLE requires the same number of query and key/value heads.")
        self.target_layer_ids = list(config.target_layer_ids)
        if (len(self.target_layer_ids) != 3 or len(set(self.target_layer_ids)) != 3
                or any(i < 0 for i in self.target_layer_ids)):
            raise ValueError("P-EAGLE requires three distinct nonnegative target layer IDs.")
        self.block_size = config.block_size
        self.mask_token_id = config.mask_token_id
        # LlamaConfig.to_dict() omits the backend. Eager attention would
        # silently ignore is_causal=True without an explicit attention mask.
        config._attn_implementation = "sdpa"
        self.config = config

        self.project = nn.Linear(3 * width, width, bias=False)
        self.mask_hidden = nn.Parameter(torch.empty(1, 3 * width))
        self.mask_embedding = nn.Parameter(torch.empty(1, width))
        nn.init.normal_(self.mask_hidden, std=config.initializer_range)
        nn.init.normal_(self.mask_embedding, std=config.initializer_range)
        self.rotary = LlamaRotaryEmbedding(config)
        self.layer = LlamaDecoderLayer(config, layer_idx=0)
        # Only the first attention consumes the concatenated embedding and
        # hidden streams. Its residual and all subsequent layers have width H.
        for name in ("q_proj", "k_proj", "v_proj"):
            setattr(self.layer.self_attn, name, nn.Linear(2 * width, width, bias=False))
        self.hidden_norm = LlamaRMSNorm(width, eps=config.rms_norm_eps)
        self.final_norm = LlamaRMSNorm(width, eps=config.rms_norm_eps)
        self.extra_layers = nn.ModuleList(
            LlamaDecoderLayer(config, layer_idx=i) for i in range(1, config.num_hidden_layers)
        )

    def forward(
        self,
        prefix_embeddings: torch.Tensor,
        preceding_hidden: torch.Tensor,
        depth: int,
        *,
        prefix_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pair x[1:a+1] with h[0:a] and return [batch, depth, width] for x[a+1:]."""
        if prefix_embeddings.ndim != 3 or prefix_embeddings.size(-1) != self.config.hidden_size:
            raise ValueError("Expected prefix embeddings of shape [batch, length, hidden_size].")
        batch, length, width = prefix_embeddings.shape
        if batch < 1 or length < 1 or preceding_hidden.shape != (batch, length, 3 * width):
            raise ValueError("Each nonempty prefix needs aligned preceding features from three target layers.")
        if not 1 <= depth < self.block_size:
            raise ValueError("P-EAGLE depth must be between 1 and block_size - 1.")
        device = prefix_embeddings.device
        positions = torch.arange(length + depth - 1, device=device).unsqueeze(0)
        if prefix_lengths is not None:
            if prefix_lengths.shape != (batch,) or prefix_lengths.dtype not in (torch.int32, torch.int64):
                raise ValueError("Expected one integer prefix length per example.")
            prefix_lengths = prefix_lengths.to(device=device, dtype=torch.long)
            if ((prefix_lengths < 1) | (prefix_lengths > length)).any():
                raise ValueError("Prefix lengths must fit the right-padded batch and be positive.")

        def append_masks(values, mask):
            values = values.to(dtype=mask.dtype)
            if prefix_lengths is not None:
                # Put placeholders directly after each real prefix. Extra
                # trailing positions cannot influence any selected query.
                valid = positions[:, :length] < prefix_lengths[:, None]
                values = torch.where(valid.unsqueeze(-1), values, mask)
            return torch.cat((values, mask.expand(batch, depth - 1, -1)), dim=1)

        def proposals(states):
            if prefix_lengths is None:
                return states[:, -depth:]
            slots = prefix_lengths[:, None] - 1 + torch.arange(depth, device=device)
            return states[torch.arange(batch, device=device)[:, None], slots]

        token = append_masks(prefix_embeddings, self.mask_embedding)
        hidden = self.project(append_masks(preceding_hidden, self.mask_hidden))
        joint = torch.cat((self.layer.input_layernorm(token), self.hidden_norm(hidden)), dim=-1)
        rope = self.rotary(joint, positions)
        attention, _ = self.layer.self_attn(joint, position_embeddings=rope, attention_mask=None, is_causal=True)
        hidden = hidden + attention
        if not self.extra_layers:
            hidden = proposals(hidden)
        hidden = hidden + self.layer.mlp(self.layer.post_attention_layernorm(hidden))
        for layer in self.extra_layers:
            hidden = layer(hidden, position_embeddings=rope, attention_mask=None, is_causal=True)
        if self.extra_layers:
            hidden = proposals(hidden)
        return self.final_norm(hidden)

    def spec_generate(self, *args, **kwargs):
        from .decode import spec_generate

        return spec_generate(self, *args, **kwargs)
