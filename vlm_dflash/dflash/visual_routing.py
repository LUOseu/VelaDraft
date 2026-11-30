"""Select only visual rows available before each training anchor."""

from __future__ import annotations

import torch


def select_anchor_visual_indices(
    anchors, keep, image_mask, probe_positions, visual_topk_indices, *, top_k, sink_tokens
):
    """Return sorted original context indices [B,N,K], padded with -1.

    Sinks get first priority, followed by the score ranking from the latest
    predecessor available strictly before the anchor. No future query votes.
    """
    if top_k < 1 or not 0 <= sink_tokens <= top_k:
        raise ValueError("visual routing requires 0 <= sink_tokens <= top_k and positive top_k")
    bsz, seq = image_mask.shape
    if (
        anchors.ndim != 2
        or keep.shape != anchors.shape
        or anchors.shape[0] != bsz
        or probe_positions.ndim != 2
        or probe_positions.shape[0] != bsz
        or visual_topk_indices.ndim != 3
        or visual_topk_indices.shape[:2] != probe_positions.shape
    ):
        raise ValueError("incompatible anchor, image mask and visual probe shapes")
    device = image_mask.device
    n = anchors.shape[1]
    sentinel = seq
    rows = torch.arange(bsz, device=device)
    indices = torch.arange(seq, device=device).expand_as(image_mask)
    sinks = indices.masked_fill(~image_mask.bool(), sentinel).topk(min(sink_tokens, seq), largest=False).values
    candidates = sinks[:, None, :].expand(-1, n, -1)
    if probe_positions.shape[1]:
        # Collation right-pads valid, increasing absolute probe positions.
        ordered = probe_positions.masked_fill(probe_positions < 0, sentinel).contiguous()
        before = torch.searchsorted(ordered, anchors.contiguous()) - 1
        ranked = visual_topk_indices[rows[:, None], before.clamp_min(0)]
        ranked = ranked.masked_fill((before < 0).unsqueeze(-1), sentinel)
        candidates = torch.cat((candidates, ranked), dim=-1)
    valid = (candidates >= 0) & (candidates < anchors.unsqueeze(-1)) & (candidates < seq) & keep.unsqueeze(-1)
    if seq:
        valid = valid & image_mask[rows[:, None, None], candidates.clamp(0, seq - 1)].bool()
    candidates = candidates.masked_fill(~valid, sentinel)
    # Deduplicate in rank order, then restore ascending physical addresses.
    ids, order = candidates.sort(dim=-1, stable=True)
    first = ids != sentinel
    first[..., 1:] &= ids[..., 1:] != ids[..., :-1]
    width = candidates.shape[-1]
    ranks = torch.where(first, order, width).sort(dim=-1).values[..., :top_k]
    values = candidates.gather(-1, ranks.clamp_max(max(0, width - 1))).masked_fill(ranks == width, sentinel)
    values = torch.nn.functional.pad(values, (0, top_k - values.shape[-1]), value=sentinel)
    values = values.sort(dim=-1).values
    return values.masked_fill(values == sentinel, -1)


def visual_probe_kwargs(module, batch, rows=None):
    """Pass probe fields only to a trainer that actually consumes them."""
    uses_rank = bool(getattr(module, "visual_top_k", 0))
    uses_weight = bool(getattr(module, "visual_loss_lambda", 0))
    if not (uses_rank or uses_weight):
        return {}
    fields = ["probe_positions"]
    if uses_rank:
        fields.append("visual_topk_indices")
    if uses_weight:
        fields.extend(("visual_mass", "target_entropy"))
    if any(key not in batch for key in fields):
        raise ValueError("visual routing and weighting require target features captured with capture.visual_probe")
    if uses_rank and batch["visual_topk_indices"].shape[-1] < module.visual_top_k:
        raise ValueError("visual_top_k exceeds the captured rank width; recapture with a larger probe top_k")
    return {"visual_probe": {k: batch[k] if rows is None else batch[k][rows] for k in fields}}
