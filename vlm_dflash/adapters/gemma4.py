"""Gemma 4 image/text target with pooled patches and 1-D text positions."""

from __future__ import annotations

import torch

from ..contract import ContractError
from .base import AdapterInfo
from .sequence_positions import SequencePositionAdapter


class Gemma4Adapter(SequencePositionAdapter):
    info = AdapterInfo(
        name="gemma4",
        family="gemma4",
        model_types=("gemma4",),
        model_class="Gemma4ForConditionalGeneration",
        notes="Single-image DFlash on Gemma 4 E4B-it, with native vision pooling for training.",
        position_mode="1d",
        image_token_mode="pooled_patches",
        forward_input_keys=("pixel_values", "image_position_ids", "mm_token_type_ids"),
        # A sliding-window cache may already have evicted the rejected block's prefix.
        cache_crop_rollback=False,
        supports_spec_decode=False,
    )

    def processor_kwargs(self, contract: dict) -> dict:
        # The saved processor sets its own soft-token budget.
        return {}

    def processor_pixel_bounds(self, processor, model_dir) -> dict:
        image = processor.image_processor
        patch = int(image.patch_size)
        pool = int(image.pooling_kernel_size)
        max_tokens = int(image.max_soft_tokens)
        if min(patch, pool, max_tokens) <= 0:
            raise ContractError("Gemma 4 image patch size, pooling size and soft-token budget must be positive.")
        pixels_per_token = (patch * pool) ** 2
        return {
            "min_pixels": pixels_per_token,
            "max_pixels": max_tokens * pixels_per_token,
            "patch_size": patch,
            "merge_size": pool,
            "fixed": True,
            "source": "processor.image_processor patch_size, pooling_kernel_size and max_soft_tokens",
        }

    def resolve_tokens(self, tokenizer, config, text_config) -> dict[str, int]:
        result = {}
        for name, token in (
            ("image_token_id", "<|image|>"),
            ("boi_token_id", "<|image>"),
            ("eoi_token_id", "<image|>"),
        ):
            expected = getattr(config, name, None)
            actual = tokenizer.convert_tokens_to_ids(token)
            if expected != actual or actual is None or actual == tokenizer.unk_token_id:
                raise ContractError(f"Gemma 4 {name} disagrees for {token!r}: config={expected}, tokenizer={actual}.")
            result[name] = int(actual)
        return result

    def review_mask_token(self, token_str: str | None) -> str:
        if token_str == "<mask>":
            return "Gemma 4 tokenizer's dedicated masking token"
        return super().review_mask_token(token_str)

    def input_embedding_scale(self, text_config) -> float:
        return float(text_config.hidden_size) ** 0.5

    def batch_processor_images(self, images: list) -> list:
        return [[image] for image in images]

    def capture_forward_inputs(self, prepared_list: list[dict], device) -> dict:
        # RGB patches and their 2-D coordinates use the same padding budget.
        # sample_capture independently extends mm_token_type_ids over the answer.
        forward_kwargs = {}
        for key in ("pixel_values", "image_position_ids"):
            values = [row["inputs"].get(key) for row in prepared_list]
            if any(value is None for value in values):
                raise ValueError(f"Gemma 4 image capture requires {key} in every row.")
            if any(value.shape[1:] != values[0].shape[1:] for value in values):
                raise ValueError(f"Gemma 4 batch capture requires matching {key} dimensions after the image axis.")
            forward_kwargs[key] = (values[0] if len(values) == 1 else torch.cat(values, dim=0)).to(device)
        return forward_kwargs

    def expected_image_token_counts(self, inputs: dict, *, merge_size: int | None, model_config=None):
        coords = inputs.get("image_position_ids")
        if coords is None:
            raise ValueError("Gemma 4 capture requires image_position_ids from the image processor.")
        pool = int(model_config.vision_config.pooling_kernel_size) if model_config is not None else merge_size
        if not pool or pool < 1:
            raise ValueError("Gemma 4 requires a positive vision pooling_kernel_size.")
        if merge_size is not None and merge_size != pool:
            raise ValueError("Gemma 4 pooling size disagrees with the saved feature contract.")
        if coords.ndim != 3 or coords.shape[-1] != 2:
            raise ValueError("Gemma 4 image_position_ids must have shape [images, patches, 2].")
        counts = (coords >= 0).all(dim=-1).sum(dim=-1).tolist()
        if any(n == 0 or n % (pool * pool) for n in counts):
            raise ValueError("Gemma 4 unpadded patch counts must be positive multiples of pooling_kernel_size squared.")
        return [n // (pool * pool) for n in counts]
