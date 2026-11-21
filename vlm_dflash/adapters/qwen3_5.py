"""Qwen3.5 dense target adapter and shared hybrid-model loading behavior."""

from __future__ import annotations

import os
from contextlib import contextmanager
from importlib import import_module

from .base import AdapterInfo, VLMAdapter


class Qwen35Adapter(VLMAdapter):
    info = AdapterInfo(
        name="qwen3_5",
        family="qwen-vl",
        model_types=("qwen3_5",),
        model_class="Qwen3_5ForConditionalGeneration",
        cache_crop_rollback=False,
        notes=(
            "Dense hybrid Gated DeltaNet / full-attention target. Partial rotary and "
            "interleaved MRoPE are resolved from the target config."
        ),
    )

    def load_model(
        self,
        model_path: str,
        *,
        dtype,
        attn_implementation: str,
        local_files_only: bool,
        backend_hint: str | None = None,
        **load_kwargs,
    ):
        """Load the target, selecting the Gated DeltaNet execution path per backend.

        Upstream transformers selects FLA/causal-conv1d solely by package
        availability, before the model is moved to its device. On NPU the FLA
        Triton kernels are not assumed to exist and the RMSNorm-gated module's
        constructor calls ``torch.cuda.current_device()``. We therefore force the
        tracked, upstream PyTorch reference functions while constructing the
        model on NPU. CUDA keeps the fast path; CPU can opt in with
        ``VLM_DFLASH_QWEN35_TORCH_REFERENCE=1``.
        """
        force_reference = backend_hint == "npu" or os.environ.get(
            "VLM_DFLASH_QWEN35_TORCH_REFERENCE", ""
        ).lower() in ("1", "true", "yes")
        if not force_reference:
            return super().load_model(
                model_path,
                dtype=dtype,
                attn_implementation=attn_implementation,
                local_files_only=local_files_only,
                backend_hint=backend_hint,
                **load_kwargs,
            )
        with _torch_reference_gated_delta(self.info.model_types[0]):
            model = super().load_model(
                model_path,
                dtype=dtype,
                attn_implementation=attn_implementation,
                local_files_only=local_files_only,
                backend_hint=backend_hint,
                **load_kwargs,
            )
        setattr(model, "_vlm_dflash_gated_delta_backend", "torch_reference")
        return model


@contextmanager
def _torch_reference_gated_delta(model_type: str):
    """Temporarily make the selected Qwen3.5 model use its PyTorch fallbacks.

    Instances capture the selected functions at construction time, so restoring
    the module globals afterwards does not alter the loaded model. No file in
    ``site-packages`` is modified.
    """
    module = import_module(f"transformers.models.{model_type}.modeling_{model_type}")
    names = (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
        "FusedRMSNormGated",
        "is_fast_path_available",
    )
    saved = {name: getattr(module, name, None) for name in names}
    try:
        for name in names[:-1]:
            setattr(module, name, None)
        module.is_fast_path_available = False
        yield
    finally:
        for name, value in saved.items():
            setattr(module, name, value)


__all__ = ["Qwen35Adapter"]
