"""PAVB extension of SGLang 0.5.23's dense native DFlash model."""

import torch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.models.dflash import DFlashAttention, DFlashDecoderLayer, DFlashDraftModel
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.models.utils import apply_qk_norm
from torch import nn

from ..dflash.post_attention_value_bridge import PostAttentionValueBridge
from ._sglang_pavb import PAVB_ARCH, validate_pavb_config


class _PavbAttention(DFlashAttention):
    def __init__(self, config, layer_id, quant_config=None, prefix=""):
        super().__init__(config, layer_id=layer_id, quant_config=quant_config, prefix=prefix)
        settings = config.dflash_config["pavb"]
        self.pavb = PostAttentionValueBridge(
            settings["mode"], self.num_heads, self.head_dim, self.hidden_size,
            visual_lse_bias=settings.get("visual_lse_bias", False), key_bridge=settings.get("key_bridge", False),
        )
        self.pavb_query = None
        if settings["separate_query"]:
            self.pavb_query = nn.Linear(self.hidden_size, self.q_size, bias=False)
            self.pavb_query_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.pavb_visual_rotary = None
        self.borrowed_attention = None

    def forward(self, positions, hidden_states, forward_batch):
        if self.borrowed_attention is None:
            raise ValueError("SGLang PAVB requires the VelaServe borrowed worker.")
        visual_query = None
        if self.pavb_query is not None:
            if self.pavb_visual_rotary is None or positions.ndim != 2 or positions.size(0) != 2:
                raise ValueError("SGLang PAVB visual queries require staged MRoPE positions.")
            positions, target_positions = positions.unbind(0)
            visual_query = self.pavb_query(hidden_states)
            query_heads = visual_query.view(-1, self.head_dim)
            visual_query = self.pavb_query_norm(query_heads).view_as(visual_query)
            # The generated block is text. The three native axes have the
            # same request-specific offset from absolute token positions.
            native_positions = target_positions.unsqueeze(0).expand(3, -1)
            rope_scratch = visual_query.new_zeros((visual_query.size(0), self.head_dim))
            visual_query, _ = self.pavb_visual_rotary(native_positions, visual_query, rope_scratch)

        # Keep the pinned draft's local QKV preparation. Its stock forward
        # always projects a single attention aggregate through the local O.
        qkv, _ = self.qkv_proj(hidden_states)
        if self.use_table_qk_norm_rope and qkv.dtype == torch.bfloat16:
            from sglang.kernels.ops.attention.table_qk_norm_rope import table_qk_norm_rope_

            table_qk_norm_rope_(
                qkv, positions, self.q_norm.weight, self.k_norm.weight,
                self.rotary_emb.cos_sin_cache, self.num_heads, self.num_kv_heads,
                self.head_dim, self.q_norm.variance_epsilon,
            )
            q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        else:
            q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
            q, k = apply_qk_norm(
                q, k, self.q_norm, self.k_norm, self.head_dim,
                allow_inplace=not self.use_gemma_norm,
            )
            q, k = self.rotary_emb(positions, q, k)
        if self.v_scale is not None:
            v = v * self.v_scale
        if self.pavb.key_bridge is not None:
            visual_query = q if visual_query is None else visual_query
            visual_query = self.pavb.transform_visual_query(
                visual_query.unflatten(-1, (self.num_heads, self.head_dim)),
            ).flatten(-2)
        local, visual = self.borrowed_attention(
            q, k, v, visual_query=visual_query, return_components=True,
        )
        return self.pavb.combine(local, visual, self._project_local).flatten(0, 1)

    def _project_local(self, rows):
        projected, _ = self.o_proj(rows.flatten(0, 1))
        return projected.view(*rows.shape[:-1], self.hidden_size)


class _PavbLayer(DFlashDecoderLayer):
    attention_cls = _PavbAttention


class VelaPavbDFlashDraftModel(DFlashDraftModel):
    decoder_layer_cls = _PavbLayer

    def __init__(self, config, quant_config=None, prefix=""):
        converted = getattr(config, "vela_serve", None) or {}
        options = getattr(config, "dflash_config", None) or {}
        validate_pavb_config(options.get("pavb"), converted.get("visual_target_layer_ids") or ())
        if quant_config is not None or getattr(config, "attention_bias", False):
            raise ValueError("SGLang PAVB requires dense unquantized weights and bias-free attention.")
        super().__init__(config, quant_config=quant_config, prefix=prefix)

    def load_weights(self, weights):
        expected = {
            name: tuple(parameter.shape)
            for name, parameter in self.named_parameters()
            if ".self_attn.pavb" in name
        }
        pending = set(expected)

        def checked_weights():
            for name, weight in weights:
                key = name.removeprefix("model.")
                if ".self_attn.pavb" in key:
                    if key not in pending:
                        raise ValueError(f"Unexpected or duplicate SGLang PAVB weight {name!r}.")
                    if tuple(weight.shape) != expected[key] or weight.dtype not in (
                        torch.float16, torch.bfloat16, torch.float32,
                    ):
                        raise ValueError(f"SGLang PAVB weight {name!r} has an invalid shape or dtype.")
                    pending.remove(key)
                yield name, weight

        result = super().load_weights(checked_weights())
        if pending:
            raise ValueError(f"SGLang PAVB checkpoint is missing weights: {sorted(pending)}.")
        return result


def register_sglang_pavb():
    registered = ModelRegistry.models.setdefault(PAVB_ARCH, VelaPavbDFlashDraftModel)
    if registered is not VelaPavbDFlashDraftModel:
        raise ValueError(f"Conflicting SGLang model registration for {PAVB_ARCH}.")
    return registered
