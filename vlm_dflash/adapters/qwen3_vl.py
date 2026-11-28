"""Qwen3-VL adapter.

Shares the capture/position-id interface with Qwen2.5-VL (the model exposes
``compute_3d_position_ids`` and the processor emits ``mm_token_type_ids``), but
keeps its own registry entry so family quirks stay isolated. The MRoPE sections
are resolved from the target config at runtime (Qwen3-VL defaults to
``[24, 20, 20]``); the YAML default is only a validation target.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from functools import partial
from threading import Lock

from .base import AdapterInfo, VLMAdapter


_active_probe = ContextVar("qwen3_vl_attention_probe", default=None)
_registry_lock = Lock()
_registry_users = 0
_original_registry = None


def _probe_interface(registry, attn_implementation, default):
    backend = registry.get_interface(attn_implementation, default)
    active = _active_probe.get()
    if active is None:
        return backend
    modules, observer = active

    def observed(module, query, key, *args, **kwargs):
        if module in modules:
            observer(module.layer_idx, query, key, kwargs["scaling"])
        return backend(module, query, key, *args, **kwargs)

    return observed


@contextmanager
def _observe_backends(hf, modules, observer):
    # HF resolves the backend immediately before passing post-RoPE Q/K to it.
    # Share a view of its registry while observers overlap. Every call reads
    # its own observer, and the underlying registry and model configs stay intact.
    global _registry_users, _original_registry
    with _registry_lock:
        if _registry_users == 0:
            _original_registry = hf.ALL_ATTENTION_FUNCTIONS
            local_registry = copy(_original_registry)
            local_registry.get_interface = partial(_probe_interface, _original_registry)
            hf.ALL_ATTENTION_FUNCTIONS = local_registry
        _registry_users += 1
    token = _active_probe.set((modules, observer))
    try:
        yield
    finally:
        _active_probe.reset(token)
        with _registry_lock:
            _registry_users -= 1
            if _registry_users == 0:
                hf.ALL_ATTENTION_FUNCTIONS = _original_registry
                _original_registry = None


class Qwen3VLAdapter(VLMAdapter):
    info = AdapterInfo(
        name="qwen3_vl",
        family="qwen-vl",
        model_types=("qwen3_vl",),
        model_class="Qwen3VLForConditionalGeneration",
        notes=(
            "Same staged-capture interface as Qwen2.5-VL (compute_3d_position_ids + "
            "mm_token_type_ids). Verify the resolved mask token id and mrope sections "
            "against the downloaded checkpoint via `vlm-dflash doctor` before training."
        ),
    )

    def observe_text_attention(self, model, layer_ids, observer):
        """Tap the selected text layers' native Q/K in this caller's forward."""
        from transformers.models.qwen3_vl import modeling_qwen3_vl as hf

        layers = model.model.language_model.layers
        selected = set()
        for layer_id in layer_ids:
            if not 0 <= layer_id < len(layers):
                raise ValueError(f"Visual probe layer {layer_id} is outside the {len(layers)} text layers.")
            attn = layers[layer_id].self_attn
            if not isinstance(attn, hf.Qwen3VLTextAttention) or getattr(attn, "layer_type", None) not in (
                None, "full_attention",
            ) or not attn.is_causal:
                raise ValueError(f"Visual probe requires full causal Qwen3-VL text attention at layer {layer_id}.")
            selected.add(attn)
        return _observe_backends(hf, selected, observer)
