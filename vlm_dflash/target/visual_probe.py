"""Sparse causal attention measurements from a single Qwen multimodal forward."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Integral

import torch

from ..utils import sha256_json


PROBE_TENSORS = ("probe_positions", "visual_mass", "target_entropy", "visual_topk_indices", "visual_topk_scores")
_PROBE_FORMATS = {
    "qwen3_vl": "vlm-dflash-qwen3vl-visual-probe-v1",
    "qwen3_5": "vlm-dflash-qwen35-visual-probe-v1",
    "qwen3_5_moe": "vlm-dflash-qwen35-visual-probe-v1",
}


@dataclass(frozen=True)
class VisualProbeConfig:
    """Zero-based full-attention layers with separate attention and entropy chunks."""

    layer_ids: tuple[int, ...]
    top_k: int = 32
    query_chunk_size: int = 8
    model_fingerprint: str | None = None
    processor_fingerprint: str | None = None
    target_dtype: str | None = None
    attn_implementation: str | None = None
    entropy_chunk_size: int | None = None
    model_type: str = "qwen3_vl"

    def __post_init__(self):
        if self.model_type not in _PROBE_FORMATS:
            raise ValueError("The single-pass visual probe requires Qwen3-VL or Qwen3.5 full text attention.")
        if not self.layer_ids or any(
            isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in self.layer_ids
        ) or len(set(self.layer_ids)) != len(self.layer_ids):
            raise ValueError("visual_probe.layer_ids must contain unique nonnegative decoder layer indices.")
        object.__setattr__(self, "layer_ids", tuple(sorted(self.layer_ids)))
        for name in ("top_k", "query_chunk_size", "entropy_chunk_size"):
            value = getattr(self, name)
            if name == "entropy_chunk_size" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"visual_probe.{name} must be a positive integer.")

    def manifest(self) -> dict:
        description = {
            "format": _PROBE_FORMATS[self.model_type],
            "layer_ids": list(self.layer_ids),
            "top_k": self.top_k,
            "query_chunk_size": self.query_chunk_size,
            "model_fingerprint": self.model_fingerprint,
            "processor_fingerprint": self.processor_fingerprint,
            "target_dtype": self.target_dtype,
            "attn_implementation": self.attn_implementation,
            "probe_positions": "absolute causal query p predicting token p+1",
            "visual_mass": "sum over image tokens of mean head/layer attention; softmax over all visible keys",
            "visual_topk_indices": "absolute input sequence positions; descending mean attention, earliest index breaks ties; -1 padding",
            "visual_topk_scores": "absolute attention probabilities; 0 padding",
            "target_entropy": "full-vocabulary target Shannon entropy at p in nats",
        }
        # Identical projection batch sizes share the legacy fingerprint.
        if self.entropy_chunk_size is not None and self.entropy_chunk_size != self.query_chunk_size:
            description["entropy_chunk_size"] = int(self.entropy_chunk_size)
        if self.model_type != "qwen3_vl":
            description["model_type"] = self.model_type
        return {**description, "fingerprint": sha256_json(description)}


def visual_probe_from_config(cfg: dict, contract: dict) -> VisualProbeConfig | None:
    raw = (cfg.get("capture") or {}).get("visual_probe")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError("capture.visual_probe requires a mapping with explicit layer_ids.")
    if raw.get("enabled") is False:
        return None
    unknown = set(raw) - {"enabled", "layer_ids", "top_k", "query_chunk_size", "entropy_chunk_size"}
    if unknown:
        raise ValueError(f"Unknown capture.visual_probe fields: {sorted(unknown)}.")
    if not isinstance(raw.get("layer_ids"), (tuple, list)):
        raise ValueError("capture.visual_probe.layer_ids must be an explicit list of decoder layers.")
    identity = contract["target"]
    target = cfg.get("target") or {}
    settings = VisualProbeConfig(
        layer_ids=tuple(raw["layer_ids"]), top_k=raw.get("top_k", 32),
        query_chunk_size=raw.get("query_chunk_size", 8), model_fingerprint=identity["model_fingerprint"],
        processor_fingerprint=identity["processor_fingerprint"], target_dtype=target.get("dtype", "bfloat16"),
        attn_implementation=target.get("attn_implementation", "sdpa"),
        entropy_chunk_size=raw.get("entropy_chunk_size"),
        model_type=identity["model_type"],
    )
    if max(settings.layer_ids) >= contract["text"]["num_target_layers"]:
        raise ValueError("visual_probe.layer_ids exceed the target decoder depth.")
    return settings


def predecessor_positions(prepared: dict) -> torch.Tensor:
    """The final prompt state predicts the first answer token, including at later turns."""
    if "probe_positions" in prepared:
        return torch.as_tensor(prepared["probe_positions"], dtype=torch.long)
    loss_mask = prepared.get("meta", {}).get("loss_mask")
    if loss_mask is not None:
        return loss_mask[1:].nonzero().flatten()
    # Low-level single-turn API: the processor supplied just the prompt. A
    # prompt-only call measures its last state, as at serving prefill.
    length = int(prepared["full_ids"].numel())
    prompt_length = int(prepared["inputs"]["input_ids"].shape[-1])
    if not 1 <= prompt_length <= length:
        raise ValueError("Explicit probe_positions or a loss mask are required for this input.")
    return torch.arange(prompt_length - 1, max(prompt_length, length - 1))


def summarize_visual_attention(
    layers, positions, image_positions, key_mask, *, top_k, query_chunk_size, collect_head_mass=False,
):
    """Mean head/layer probability per original visual token, with bounded softmax rows.

    Each layer supplies (post-RoPE selected Q [H,R,D], all K [G,S,D], scale).
    The GQA grouping avoids expanding K to H heads. Only [chunk, images] crosses
    devices when the verifier is sharded, along with optional per-head masses.
    The returned summaries live on the CPU.
    """
    device = layers[0][0].device
    count = positions.numel()
    masses = torch.empty(count, dtype=torch.float32, device=device)
    scores = torch.zeros(count, top_k, dtype=torch.float32, device=device)
    indices = torch.full((count, top_k), -1, dtype=torch.int32, device=device)
    head_masses = None
    if collect_head_mass:
        heads = layers[0][0].shape[0]
        if any(query.shape[0] != heads for query, _, _ in layers):
            raise ValueError("Auditing visual head mass requires the same number of query heads at each layer.")
        head_masses = torch.empty(count, len(layers), heads, dtype=torch.float32, device=device)
    positions = positions.to(device=device, dtype=torch.long)
    image_positions = image_positions.to(device=device, dtype=torch.long)
    key_mask = key_mask.to(device=device, dtype=torch.bool)
    width = min(top_k, image_positions.numel())
    for start in range(0, count, query_chunk_size):
        stop = min(start + query_chunk_size, count)
        selected = positions[start:stop]
        visual = torch.zeros(stop - start, image_positions.numel(), dtype=torch.float32, device=device)
        for layer_index, (query, key, scale) in enumerate(layers):
            heads, _, dim = query.shape
            groups, length, _ = key.shape
            q = query[:, start:stop].float().reshape(groups, heads // groups, stop - start, dim)
            logits = torch.einsum("gnrd,gsd->gnrs", q, key.float()) * scale
            visible = (torch.arange(length, device=key.device) <= selected.to(key.device)[:, None])
            visible = visible & key_mask.to(key.device)
            logits.masked_fill_(~visible, -torch.inf)
            probabilities = logits.softmax(-1)
            image_probabilities = probabilities.index_select(-1, image_positions.to(key.device))
            image_weights = image_probabilities.mean((0, 1))
            if head_masses is not None:
                by_head = image_probabilities.sum(-1).reshape(heads, stop - start).T
                head_masses[start:stop, layer_index] = by_head.to(device)
            del image_probabilities
            visual.add_(image_weights.to(device))
        visual.div_(len(layers))
        masses[start:stop] = visual.sum(-1)
        visible_images = (image_positions <= selected[:, None]) & key_mask[image_positions]
        # Stable ranking uses sequence order to resolve equal scores, including
        # underflow to zero. Invisible positions always sort after visible ones.
        rank = visual.masked_fill(~visible_images, -torch.inf).argsort(dim=-1, descending=True, stable=True)[:, :width]
        kept = visible_images.gather(1, rank)
        indices[start:stop, :width] = image_positions[rank].masked_fill(~kept, -1).int()
        scores[start:stop, :width] = visual.gather(1, rank).masked_fill(~kept, 0)
    result = {"visual_mass": masses.cpu(), "visual_topk_indices": indices.cpu(), "visual_topk_scores": scores.cpu()}
    if head_masses is not None:
        result["visual_head_mass"] = head_masses.cpu()
    return result


@torch.inference_mode()
def _target_entropy(head, hidden, positions, chunk_size):
    """Project at most chunk_size rows over the full vocabulary and compute FP32 entropy."""
    entropy = torch.empty(len(positions), dtype=torch.float32, device=head.weight.device)
    for start in range(0, len(positions), chunk_size):
        rows = positions[start:start + chunk_size].to(hidden.device)
        logits = head(hidden.index_select(0, rows).to(head.weight.device)).float()
        log_prob = logits.log_softmax(-1)
        entropy[start:start + len(rows)] = -(log_prob.exp() * log_prob).sum(-1)
    return entropy.cpu()


class SinglePassVisualProbe:
    """Observe one full or DynamicCache forward over ordinary, unpacked causal rows.

    Supply original KV-coordinate image positions and a complete valid-key mask
    per row. For a cached call query positions must belong to the newly evaluated
    suffix. A serving caller chooses a committed prefix position before routing.
    Each in-flight forward uses its own probe instance.
    """

    def __init__(self, config: VisualProbeConfig, query_positions, image_positions, key_masks):
        self.config = config
        self.positions = [torch.as_tensor(p, dtype=torch.long, device="cpu") for p in query_positions]
        self.image_positions = image_positions
        self.key_masks = key_masks
        self.layers = {}
        self.query_offset = None
        if not (len(self.positions) == len(image_positions) == len(key_masks)):
            raise ValueError("The visual probe needs one query list, image list and key mask per row.")
        for positions, mask in zip(self.positions, key_masks):
            if positions.ndim != 1 or (positions < 0).any() or (positions >= len(mask)).any():
                raise ValueError("Visual probe query positions must be valid absolute token indices.")
            if not torch.all(mask[positions.to(mask.device)].bool()):
                raise ValueError("Visual probe query positions cannot refer to padding.")

    @contextmanager
    def observe(self, model):
        from ..adapters import adapter_for_model

        adapter = adapter_for_model(model)
        if model.config.model_type != self.config.model_type:
            raise ValueError(
                f"Visual probe was configured for {self.config.model_type}, got {model.config.model_type}."
            )
        try:
            with adapter.observe_text_attention(model, self.config.layer_ids, self._observe_layer):
                yield
        except BaseException:
            self.layers.clear()
            self.query_offset = None
            raise

    def _observe_layer(self, layer_id, query, key, scale):
        if key.shape[-2] != max(map(len, self.key_masks)) or query.shape[0] != len(self.positions):
            raise ValueError("Probe masks must match the complete batch and dynamic KV length.")
        offset = key.shape[-2] - query.shape[-2]
        self.query_offset = offset
        if layer_id in self.layers or any((p < offset).any() for p in self.positions):
            raise ValueError("Probe query positions must belong to the current verifier forward.")
        self.layers[layer_id] = [
            (query[row].index_select(1, (p - offset).to(query.device)),
             key[row, :, :len(self.key_masks[row])], scale)
            for row, p in enumerate(self.positions)
        ]

    @torch.inference_mode()
    def records(self, model, final_hidden: torch.Tensor, *, collect_head_mass=False) -> list[dict]:
        """Return capture records with optional benchmark-only mass in [query, layer, head] order."""
        try:
            if set(self.layers) != set(self.config.layer_ids):
                raise RuntimeError("The verifier did not execute all selected visual-probe layers.")
            manifest = self.config.manifest()
            entropy_chunk_size = self.config.entropy_chunk_size or self.config.query_chunk_size
            records = []
            for row, positions in enumerate(self.positions):
                layers = [self.layers[i][row] for i in self.config.layer_ids]
                record = summarize_visual_attention(
                    layers, positions, self.image_positions[row], self.key_masks[row],
                    top_k=self.config.top_k, query_chunk_size=self.config.query_chunk_size,
                    collect_head_mass=collect_head_mass,
                )
                record.update(
                    probe_positions=positions.int(),
                    target_entropy=_target_entropy(
                        model.lm_head, final_hidden[row], positions - self.query_offset, entropy_chunk_size,
                    ),
                    visual_probe=manifest,
                    visual_probe_fingerprint=manifest["fingerprint"],
                )
                records.append(record)
            return records
        finally:
            self.layers.clear()
            self.query_offset = None
