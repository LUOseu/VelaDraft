"""Build the physical DFlash backbone layout from a logical batch of anchors."""

from __future__ import annotations

import torch

from .visual_routing import select_anchor_visual_indices


def _per_sample_sdpa(
    module, hidden, image, noise, ctx_pos, draft_pos, ctx_mm, draft_mm, cutoff, keep, document_ids, anchor_docs,
    kept_per_sample=None,
):
    """Keep the native dense mask within one example when flattening would enlarge it."""
    batch, count = keep.shape
    length = module.block_size
    outputs = []
    where = []
    slots = None if kept_per_sample is None else torch.arange(count, device=keep.device)
    for row in range(batch):
        selected = keep[row].nonzero(as_tuple=True)[0] if slots is None else slots[:kept_per_sample[row]]
        if not selected.numel():
            continue
        tokens = (selected[:, None] * length + torch.arange(length, device=keep.device)).flatten()
        embed = noise[row : row + 1, tokens]
        if embed.ndim == 2:
            embed = module._embed_noise(embed)
        valid = torch.ones((1, selected.numel()), device=keep.device, dtype=torch.bool)
        mask = module._make_attention_mask(
            cutoff[row : row + 1, selected],
            valid,
            hidden.size(1),
            embed,
            module.causal_in_block,
            None if document_ids is None else document_ids[row : row + 1],
            None if anchor_docs is None else anchor_docs[row : row + 1, selected],
        )
        mm = None
        if ctx_mm is not None:
            mm = torch.cat((ctx_mm[:, row : row + 1], draft_mm[:, row : row + 1, tokens]), dim=-1)
        result = module.draft_model(
            position_ids=torch.cat((ctx_pos[row : row + 1], draft_pos[row : row + 1, tokens]), dim=-1),
            multimodal_position_ids=mm,
            noise_embedding=embed,
            target_hidden=hidden[row : row + 1],
            attention_mask=mask,
            image_mask=image[row : row + 1],
        )
        outputs.append(result.reshape(-1, length, result.size(-1)))
        where.append(selected + row * count)
    packed = torch.cat(outputs)
    restored = packed.new_zeros(batch * count, length, packed.size(-1))
    return restored.index_copy(0, torch.cat(where), packed).reshape(batch, count * length, -1)


def run_anchor_backbone(
    module,
    hidden,
    image,
    noise,
    positions,
    mrope,
    anchors,
    keep,
    *,
    context_indices=None,
    visual_probe=None,
    document_ids=None,
    kept_per_sample=None,
):
    bsz, seq = hidden.shape[:2]
    n, block = anchors.size(1), module.block_size
    if image is None:
        image = torch.zeros(bsz, seq, dtype=torch.bool, device=hidden.device)
    ctx_pos, draft_pos = positions.split((seq, n * block), dim=-1)
    ctx_mm = draft_mm = None
    if mrope is not None:
        ctx_mm, draft_mm = mrope.split((seq, n * block), dim=-1)
    cutoff = anchors
    routes = None
    if module.visual_top_k:
        if visual_probe is None:
            raise ValueError("visual_top_k needs a captured single-pass visual probe")
        routes = select_anchor_visual_indices(
            anchors,
            keep,
            image,
            visual_probe["probe_positions"],
            visual_probe["visual_topk_indices"],
            top_k=module.visual_top_k,
            sink_tokens=module.visual_sink_tokens,
        )
        module.last_workload["routed_visual_rows"] = int((routes >= 0).sum())
    if context_indices is not None:
        if routes is not None or document_ids is not None:
            raise ValueError("context_indices requires an unrouted, unpacked logical context")
        if (
            context_indices.ndim != 2
            or context_indices.shape[0] != bsz
            or context_indices.dtype != torch.long
            or context_indices.device != hidden.device
            or not context_indices.shape[1]
        ):
            raise ValueError("context_indices must be a nonempty [B,C] long tensor on the input device")
        keys = context_indices.masked_fill(context_indices == -1, seq)
        if ((context_indices < -1) | (context_indices >= seq)).any() or (
            (keys[:, 1:] <= keys[:, :-1]) & (keys[:, 1:] != seq)
        ).any():
            raise ValueError("context_indices must contain increasing original positions followed by -1")
        original = context_indices.clamp_min(0)
        hidden = hidden.gather(1, original.unsqueeze(-1).expand(-1, -1, hidden.size(-1)))
        ctx_pos = ctx_pos.gather(1, original)
        image = image.gather(1, original) & (context_indices >= 0)
        if ctx_mm is not None:
            ctx_mm = ctx_mm.gather(2, original.unsqueeze(0).expand(3, -1, -1))
        cutoff = torch.searchsorted(keys.contiguous(), anchors.contiguous())
    ctx_len = hidden.size(1)
    anchor_docs = document_ids.gather(1, anchors) if document_ids is not None else None
    packed = module.anchor_layout == "compact" and 0 < module.last_workload["kept_blocks"] < bsz * n
    if packed:
        if module.draft_model.visual_conditioning_enabled:
            raise ValueError("compact anchors require per-token context features without a pooled visual adapter")
        rows = module.last_workload["kept_blocks"] * block
        module.last_workload["backbone_rows"] = rows
        if module.attention_backend == "sdpa" and rows * (bsz * ctx_len + rows) > bsz * n * block * (
            ctx_len + n * block
        ):
            return _per_sample_sdpa(
                module,
                hidden,
                image,
                noise,
                ctx_pos,
                draft_pos,
                ctx_mm,
                draft_mm,
                cutoff,
                keep,
                document_ids,
                anchor_docs,
                kept_per_sample,
            )
        if kept_per_sample is not None and keep.device.type in ("cpu", "cuda"):
            owners, slots = torch.nonzero_static(keep, size=rows // block).unbind(1)
        else:
            owners, slots = keep.nonzero(as_tuple=True)
        block_ids = owners * n + slots
        cutoff = (owners * ctx_len + cutoff[owners, slots]).unsqueeze(0)
        local_keep = torch.ones_like(cutoff, dtype=torch.bool)
        row_ids = torch.arange(bsz, device=hidden.device)[:, None]
        if document_ids is None:
            ctx_docs = row_ids.expand(bsz, ctx_len).reshape(1, -1)
            anchor_docs = owners.unsqueeze(0)
        else:
            # Packed document ids restart from zero in each logical row.
            ctx_docs = (row_ids * (seq + 1) + document_ids).reshape(1, -1)
            anchor_docs = (owners * (seq + 1) + anchor_docs[owners, slots]).unsqueeze(0)
        if routes is not None:
            local_routes = routes[owners, slots]
            routes = torch.where(local_routes >= 0, local_routes + owners[:, None] * ctx_len, -1).unsqueeze(0)
        hidden = hidden.reshape(1, bsz * ctx_len, -1)
        image = image.reshape(1, bsz * ctx_len)
        noise = module._embed_noise(noise.reshape(bsz * n, block)[block_ids].reshape(1, -1))
        draft_pos = draft_pos.reshape(bsz * n, block)[block_ids].reshape(1, -1)
        ctx_pos = ctx_pos.reshape(1, bsz * ctx_len)
        if ctx_mm is not None:
            ctx_mm = ctx_mm.reshape(3, 1, bsz * ctx_len)
            draft_mm = draft_mm.reshape(3, bsz * n, block)[:, block_ids].reshape(3, 1, -1)
    else:
        ctx_docs, local_keep = document_ids, keep
        if noise.ndim == 2:
            noise = module._embed_noise(noise)
    mask = module._make_attention_mask(
        cutoff,
        local_keep,
        hidden.size(1),
        noise,
        module.causal_in_block,
        ctx_docs,
        anchor_docs,
        image_mask=image,
        routed_visual_indices=routes,
    )
    module.last_workload["backbone_rows"] = noise.size(0) * noise.size(1)
    output = module.draft_model(
        position_ids=torch.cat((ctx_pos, draft_pos), dim=-1),
        multimodal_position_ids=torch.cat((ctx_mm, draft_mm), dim=-1) if ctx_mm is not None else None,
        noise_embedding=noise,
        target_hidden=hidden,
        attention_mask=mask,
        image_mask=image,
    )
    if packed:
        # Restore the logical hidden grid for the existing scorer. Vocabulary
        # tensors are never scattered, and chunked CE only selects supervised rows.
        restored = output.new_zeros(bsz * n, block, output.size(-1))
        return restored.index_copy(0, block_ids, output.view(-1, block, output.size(-1))).view(bsz, n * block, -1)
    return output
