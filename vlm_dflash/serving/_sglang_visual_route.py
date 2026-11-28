"""Route native SGLang visual pages with the verifier's last committed query."""

from dataclasses import dataclass

import torch

from .native_visual_kv import _sglang_pages, _sglang_slots


ROUTE_ENV = "VELA_SGLANG_VISUAL_ROUTE"


@dataclass(frozen=True)
class VisualRoute:
    mode: str
    stride: int
    layer: int | None = None

    @classmethod
    def parse(cls, value):
        if value is None:
            return None
        try:
            mode, stride, *layers = value.split(":")
            stride = int(stride)
            layer = int(layers[0]) if len(layers) == 1 else None
            if (mode not in ("stride", "attention") or stride < 1 or len(layers) > 1
                    or (layers and (mode != "attention" or layer < 0))):
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{ROUTE_ENV} expects stride:N or attention:N[:layer], with N > 0.") from error
        return cls(mode, stride, layer)

    def budget(self, length):
        return (length + self.stride - 1) // self.stride


def committed_query_rows(lengths, block_size):
    if block_size is None:
        return lengths.cumsum(0).long() - 1
    return torch.arange(lengths.numel(), device=lengths.device) * block_size + lengths.long() - 1


def _grouped_logits(query, keys, scale):
    groups, dim = keys.shape[1:]
    q = query.float().reshape(groups, -1, dim)
    k = keys.float().permute(1, 2, 0)
    return torch.bmm(q, k) * scale


def _rank(logits, positions, budget):
    valid = positions >= 0
    logits = logits.masked_fill(~valid, -torch.inf)
    scores = logits.softmax(dim=-1).nan_to_num_(0.).mean((0, 1)).masked_fill_(~valid, -torch.inf)
    # Stable ties favor earlier logical positions. Present chosen rows in their
    # original order and keep any missing selections padded at the end.
    order = scores.argsort(descending=True, stable=True)[:budget]
    chosen = positions[order]
    sentinel = torch.iinfo(positions.dtype).max
    ordered = chosen.masked_fill(chosen < 0, sentinel).sort().values
    return ordered.masked_fill_(ordered == sentinel, -1)


def select_visual_positions(query, keys, positions, budget, scale):
    return _rank(_grouped_logits(query, keys, scale), positions, budget)


class NativeVisualRouter:
    def __init__(self, route, layer):
        self.route = route
        self.layer = layer
        self.pending = None
        self.calls = 0

    def install(self, attention):
        self.scale = attention.attn.scaling
        self.head_dim = attention.attn.head_dim
        attention.attn.register_forward_pre_hook(self._capture)

    def _capture(self, _module, args):
        query, _, _, batch = args[:4]
        verify = batch.forward_mode.is_target_verify()
        if not verify and not batch.forward_mode.is_extend():
            return
        queries = query.reshape(query.size(0), -1, self.head_dim)
        self.pending = (verify, queries.clone() if verify else queries.index_select(
            0, committed_query_rows(batch.extend_seq_lens, None),
        ))

    def take(self, commit_lens, block_size, batch_size):
        pending, self.pending = self.pending, None
        verify = commit_lens is not None
        expected = batch_size * (block_size if verify else 1)
        if pending is None or pending[0] != verify or pending[1].size(0) != expected:
            raise RuntimeError("Missing or misaligned native verifier query for visual routing.")
        queries = pending[1]
        return queries.index_select(0, committed_query_rows(commit_lens, block_size)) if verify else queries

    def select(self, runner, batch, row, request):
        if request.route_query is None:
            raise RuntimeError("Visual route requires a committed verifier query.")
        if request.route_positions is None:
            request.route_positions = batch.seq_lens.new_tensor(request.visual_positions, dtype=torch.long)
        positions = request.route_positions
        pool = runner.token_to_kv_pool
        pages = _sglang_pages(pool.get_kv_buffer(self.layer)[0], pool.kv_cache_layout, pool.size, pool.page_size)
        slots = _sglang_slots(
            positions[None, :], runner.req_to_token_pool.req_to_token,
            batch.req_pool_indices[row:row + 1], batch.seq_lens[row:row + 1],
            page_size=pool.page_size, num_pages=pages.size(0),
        )[0]
        logits = []
        for part in slots.split(4096):
            safe = part.clamp_min(0)
            keys = pages[safe // pool.page_size, safe % pool.page_size]
            logits.append(_grouped_logits(request.route_query, keys, self.scale))
        self.calls += 1
        return _rank(torch.cat(logits, dim=-1), positions.masked_fill(slots < 0, -1),
                     self.route.budget(positions.numel()))
