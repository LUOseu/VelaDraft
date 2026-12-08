"""Exact DFlash attention over visual prefix, text prefix and own noise block.

Context rows always retain their original K/V and RoPE positions. The batch
spec partitions *indices* once, so each segment of each anchor is an interval
and all layers share the same metadata. No K/V tensor is expanded for GQA.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


GROUPED_FORWARD_TILES = ((32, 32), (32, 64), (64, 32), (64, 64), (64, 128), (128, 64), (128, 128))


@dataclass(frozen=True)
class TriAttentionSpec:
    """Half-open intervals into context_indices, or the routed list for visual rows."""

    context_indices: torch.Tensor  # [B, S], original context row at each sorted offset
    segment_bounds: torch.Tensor  # [B, A, 4], visual start/end, text start/end
    block_size: int
    causal: bool
    routed_visual_indices: torch.Tensor | None = None  # [B,A,K], filtered physical rows, -1 padded
    backward_mode: str = "atomic"
    prefix_bounds: torch.Tensor | None = None  # owner backward, [B,A,2] in original physical order
    context_docs: torch.Tensor | None = None
    anchor_docs: torch.Tensor | None = None
    context_run_ends: torch.Tensor | None = None  # [B,S], exclusive end of each sorted offset's unit-stride run
    image_mask: torch.Tensor | None = None  # [B,S], visual rows in original context order

    @property
    def batch_size(self) -> int:
        return self.context_indices.shape[0]

    @property
    def ctx_len(self) -> int:
        return self.context_indices.shape[1]

    @property
    def num_blocks(self) -> int:
        return self.segment_bounds.shape[1]

    @property
    def query_len(self) -> int:
        return self.num_blocks * self.block_size


def build_tri_attention_spec(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    image_mask: torch.Tensor,
    block_size: int,
    *,
    causal: bool = False,
    ctx_doc_id: torch.Tensor | None = None,
    anchor_doc_id: torch.Tensor | None = None,
    routed_visual_indices: torch.Tensor | None = None,
    backward_mode: str = "atomic",
    contiguous_context: bool = False,
) -> TriAttentionSpec:
    """Use physical anchor cutoffs even when packed RoPE positions reset.

    Sorted indices preserve order within each document and modality, including
    interleaved image spans. Invalid blocks have two empty context intervals
    and still attend their own noise block, matching ``create_dflash_sdpa_mask``.
    Optional routes select an approximate *visual* subset only. Duplicate,
    future, nonvisual, wrong-document and out-of-range indices are discarded.
    ``contiguous_context`` also records physical runs for the exact CUDA forward.
    """
    if anchor_positions.ndim != 2 or block_keep_mask.shape != anchor_positions.shape:
        raise ValueError("anchors and keep mask must have matching [B, A] shapes")
    if backward_mode not in ("atomic", "kv_owner"):
        raise ValueError("backward_mode must be atomic or kv_owner")
    owner = backward_mode == "kv_owner"
    if owner and block_size > 64:
        raise ValueError("kv_owner requires block size <= 64")
    if image_mask.ndim != 2 or image_mask.size(0) != anchor_positions.size(0):
        raise ValueError("image_mask must have shape [B, S] on the original context")
    if block_size <= 0 or anchor_positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected positive block_size and integer anchor positions")
    if image_mask.dtype != torch.bool or block_keep_mask.dtype != torch.bool:
        raise ValueError("image_mask and block_keep_mask must be boolean tensors")
    if (ctx_doc_id is None) != (anchor_doc_id is None):
        raise ValueError("ctx_doc_id and anchor_doc_id must be supplied together")
    if ctx_doc_id is not None:
        if ctx_doc_id.shape != image_mask.shape or anchor_doc_id.shape != anchor_positions.shape:
            raise ValueError("document ID shapes must match image_mask and anchor_positions respectively")
        if any(t.dtype not in (torch.int32, torch.int64) for t in (ctx_doc_id, anchor_doc_id)):
            raise ValueError("document IDs must be integers")
    device = anchor_positions.device
    if any(t is not None and t.device != device for t in
           (image_mask, block_keep_mask, ctx_doc_id, anchor_doc_id, routed_visual_indices)):
        raise ValueError("all attention metadata must be on one device")
    batch, seq = image_mask.shape
    cutoff = torch.where(block_keep_mask, anchor_positions.clamp(0, seq), 0).long()
    pos = torch.arange(seq, device=device).expand(batch, -1)
    first = torch.zeros_like(cutoff) if owner else None
    if ctx_doc_id is None or seq == 0:
        # Stable counting partition and two prefix endpoints in O(B*S + B*A).
        prefix = torch.zeros((batch, seq + 1), dtype=torch.long, device=device)
        prefix[:, 1:] = image_mask.cumsum(1)
        nvis = prefix[:, -1:]
        dest = torch.where(image_mask, prefix[:, 1:] - 1, nvis + pos - prefix[:, :-1])
        indices = torch.empty_like(pos, dtype=torch.int32).scatter_(1, dest, pos.int())
        vis_end = prefix.gather(1, cutoff)
        text_start = nvis.expand_as(cutoff)
        bounds = torch.stack((torch.zeros_like(cutoff), vis_end, text_start, text_start + cutoff - vis_end), -1)
    else:
        # Rank document IDs before forming lexicographic (doc, modality, row)
        # keys. This accepts signed/nonmonotone IDs and never mixes two docs.
        sorted_docs, physical_order = ctx_doc_id.sort(dim=1, stable=owner)
        doc_ranks = torch.searchsorted(sorted_docs, ctx_doc_id.contiguous())
        anchor_ranks = torch.searchsorted(sorted_docs, anchor_doc_id.contiguous())
        found_doc = (anchor_ranks < seq) & (sorted_docs.gather(1, anchor_ranks.clamp(max=seq - 1)) == anchor_doc_id)
        cutoff = torch.where(found_doc, cutoff, 0)
        if owner:
            first = torch.minimum(cutoff, physical_order.gather(1, anchor_ranks.clamp(max=seq - 1)))
        stride = seq + 1
        keys = (doc_ranks * 2 + (~image_mask).long()) * stride + pos
        sorted_keys, indices = keys.sort(1)
        vbase = anchor_ranks * (2 * stride)
        tbase = vbase + stride
        endpoints = torch.stack((vbase, vbase + cutoff, tbase, tbase + cutoff), -1)
        bounds = torch.searchsorted(sorted_keys, endpoints.flatten(1)).reshape_as(endpoints)
    routes = None
    if routed_visual_indices is not None:
        candidates = routed_visual_indices
        if (candidates.ndim != 3 or candidates.shape[:2] != cutoff.shape
                or candidates.dtype not in (torch.int64, torch.int32)):
            raise ValueError("routed_visual_indices must be integer physical positions [B, A, K]")
        width = candidates.size(-1)
        if seq and width:
            safe = candidates.flatten(1).long().clamp(0, seq - 1)
            valid = (candidates >= 0) & (candidates < cutoff[..., None])
            valid &= image_mask.gather(1, safe).reshape_as(candidates)
            if ctx_doc_id is not None:
                valid &= ctx_doc_id.gather(1, safe).reshape_as(candidates) == anchor_doc_id[..., None]
            ordered = torch.where(valid, candidates, seq).sort(-1).values
            unique = ordered != seq
            unique[..., 1:] &= ordered[..., 1:] != ordered[..., :-1]
            # Compact holes left by duplicates so a kernel visits only eligible rows.
            selected = torch.where(unique, ordered, seq).sort(-1).values
            routes = torch.where(selected < seq, selected, -1).int().contiguous()
            count = unique.sum(-1)
        else:
            routes = torch.full_like(candidates, -1, dtype=torch.int32).contiguous()
            count = torch.zeros_like(cutoff)
        start = torch.arange(cutoff.shape[1], device=device) * width
        bounds[..., 0] = start
        bounds[..., 1] = start + count
    prefix = torch.stack((first, cutoff), -1).int().contiguous() if owner else None
    indices = indices.int().contiguous()
    run_ends = None
    if contiguous_context and seq and routes is None:
        # Offset i+1 starts a new run if its physical row is not the successor of i.
        run_ends = torch.full_like(indices, seq)
        run_ends[:, :-1] = torch.where(indices[:, 1:] == indices[:, :-1] + 1, seq, pos[:, 1:].int())
        run_ends = run_ends.flip((1,)).cummin(1).values.flip((1,))
    return TriAttentionSpec(indices, bounds.int().contiguous(), block_size, causal, routes,
                            backward_mode, prefix, ctx_doc_id.contiguous() if owner and ctx_doc_id is not None else None,
                            anchor_doc_id.contiguous() if owner and anchor_doc_id is not None else None, run_ends,
                            image_mask.contiguous())


def tri_attention_backend(query: torch.Tensor) -> str:
    if query.device.type == "cpu":
        return "torch"
    if query.device.type == "cuda" and torch.version.hip is None:
        if query.dtype not in (torch.float16, torch.bfloat16, torch.float32) or query.shape[-1] > 256:
            raise ValueError("CUDA VelaAttn supports fp16, bf16 or fp32 and head dimension at most 256")
        return "triton"
    if query.device.type == "npu":
        if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("Ascend VelaAttn supports fp16, bf16 or fp32; float64 uses the torch oracle")
        if query.shape[-1] > 256:
            raise ValueError("Ascend VelaAttn supports head dimension at most 256")
        # The fused path is validated on half precision; FP32 uses the exact oracle.
        return "npu" if query.dtype in (torch.float16, torch.bfloat16) else "torch"
    raise ValueError(f"VelaAttn supports NVIDIA CUDA, Ascend NPU and the CPU oracle, got {query.device}")


def _reference(q, k, v, spec, scale):
    """Small PyTorch oracle, accumulating per-segment statistics in fp32/fp64."""
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    bsz, heads, _, dim = q.shape
    kv_heads = k.size(1)
    outputs = []
    for b in range(bsz):
        index = spec.context_indices[b].long()
        if spec.routed_visual_indices is None:
            # One shared context view in each modality's sorted order per batch row.
            ctx_k = k[b].index_select(1, index).to(dtype)
            ctx_v = v[b].index_select(1, index).to(dtype)
        blocks = []
        for a, (vl, vh, tl, th) in enumerate(spec.segment_bounds[b].tolist()):
            noise_pos = a * spec.block_size
            noise = slice(spec.ctx_len + noise_pos, spec.ctx_len + noise_pos + spec.block_size)
            query = q[b, :, noise_pos:noise_pos + spec.block_size].reshape(kv_heads, heads // kv_heads,
                                                                         spec.block_size, dim).to(dtype)
            partials, lses = [], []
            if spec.routed_visual_indices is None:
                vk, vv = ctx_k[:, vl:vh], ctx_v[:, vl:vh]
                tk, tv = ctx_k[:, tl:th], ctx_v[:, tl:th]
            else:
                visual = spec.routed_visual_indices[b, a, :vh - vl].long()
                vk, vv = (t[b].index_select(1, visual).to(dtype) for t in (k, v))
                tk, tv = (t[b].index_select(1, index[tl:th]).to(dtype) for t in (k, v))
            for key, value, causal in ((vk, vv, False), (tk, tv, False),
                                       (k[b, :, noise].to(dtype), v[b, :, noise].to(dtype), spec.causal)):
                if key.size(1) == 0:
                    continue
                logits = torch.einsum("hgld,hnd->hgln", query, key) * scale
                if causal:
                    future = torch.ones(spec.block_size, spec.block_size, device=q.device, dtype=torch.bool).triu(1)
                    logits = logits.masked_fill(future, -torch.inf)
                lse = logits.logsumexp(-1)
                weights = (logits - lse[..., None]).exp()
                partials.append(torch.einsum("hgln,hnd->hgld", weights, value))
                lses.append(lse)
            mix = torch.stack(lses).softmax(0).unsqueeze(-1)
            blocks.append((torch.stack(partials) * mix).sum(0).reshape(heads, spec.block_size, dim))
        outputs.append(torch.cat(blocks, dim=1))
    return torch.stack(outputs).to(q.dtype)


def tri_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, spec: TriAttentionSpec, *, scale: float | None = None,
    grouped_forward: bool = False, frozen_visual_kv: bool = False, forward_tile: tuple[int, int] | str | None = None,
) -> torch.Tensor:
    """Post-RoPE Q [B,Hq,Q,D], K/V [B,Hkv,S+Q,D] -> attention [B,Hq,Q,D].

    On NVIDIA CUDA, ``grouped_forward`` packs query heads with a shared K/V
    head in the forward tile. For grouped exact attention, ``forward_tile``
    can set (query rows, key rows) explicitly or select ``"auto"`` to benchmark
    candidate tiles on Ampere and newer GPUs with fp16 or bf16 inputs. The
    default tile remains available during CUDA graph capture.

    Enable ``frozen_visual_kv`` only when the visual rows of post-RoPE K/V
    come from a frozen source. This gives those rows zero gradient while
    differentiating through visual attention for Q and retaining the ordinary
    K/V gradients for text and noise rows. The default trains all K/V rows.
    """
    if query.ndim != 4 or key.ndim != 4 or value.shape != key.shape:
        raise ValueError("expected Q and matching K/V with four axes [B,H,T,D]")
    batch, heads, rows, dim = query.shape
    if (batch, rows) != (spec.batch_size, spec.query_len) or key.shape[::2] != (batch, spec.ctx_len + rows):
        raise ValueError("Q/K/V sequence lengths or batch dimensions do not match the attention spec")
    if key.size(3) != dim or min(dim, heads, key.size(1)) < 1 or heads % key.size(1):
        raise ValueError("Q and K/V must share head dimension and Hq must be divisible by Hkv")
    if query.dtype != key.dtype or query.dtype != value.dtype or not query.is_floating_point():
        raise ValueError("Q, K and V must share a floating-point dtype")
    if not (query.device == key.device == value.device == spec.context_indices.device == spec.segment_bounds.device):
        raise ValueError("Q, K, V and attention metadata must be on one device")
    if frozen_visual_kv and spec.ctx_len and spec.image_mask is None:
        raise ValueError("frozen_visual_kv requires a spec with the original image mask")
    if forward_tile is not None:
        if not grouped_forward or spec.routed_visual_indices is not None:
            raise ValueError("forward_tile requires grouped exact attention")
        if forward_tile != "auto" and forward_tile not in GROUPED_FORWARD_TILES:
            raise ValueError(f"forward_tile must be 'auto' or one of {GROUPED_FORWARD_TILES}")
    if query.numel() == 0:
        return query + (key.sum() + value.sum()) * 0
    scale = dim ** -0.5 if scale is None else float(scale)
    backend = tri_attention_backend(query)
    if backend == "torch":
        return tri_attention_reference(query, key, value, spec, scale=scale, frozen_visual_kv=frozen_visual_kv)
    if backend == "npu":
        from ._tri_attention_npu import npu_tri_attention

        return npu_tri_attention(query, key, value, spec, scale=scale, grouped_forward=grouped_forward,
                                 frozen_visual_kv=frozen_visual_kv)
    from ._tri_attention_triton import cuda_tri_attention

    return cuda_tri_attention(query, key, value, spec, scale, grouped_forward=grouped_forward,
                              frozen_visual_kv=frozen_visual_kv, forward_tile=forward_tile)


def tri_attention_reference(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                            spec: TriAttentionSpec, *, scale: float | None = None,
                            frozen_visual_kv: bool = False) -> torch.Tensor:
    """The exact floating-point oracle, usable on any device (CPU/CUDA/NPU)."""
    rows = query.size(2)
    scale = query.size(-1) ** -0.5 if scale is None else float(scale)
    if frozen_visual_kv and spec.ctx_len:
        mask = torch.nn.functional.pad(spec.image_mask, (0, rows))[:, None, :, None]
        key, value = (torch.where(mask, t.detach(), t) if t.requires_grad else t for t in (key, value))
    return _reference(query, key, value, spec, scale)
