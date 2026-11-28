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
        self.graph_queries = None
        self.graph_forwards = 0
        self.graph_padded_forwards = 0
        self.captured_query_rows = set()
        self._capturing_rows = None
        self._captured_query = False

    def install(self, attention, *, target_runner=None, block_size=None):
        self.scale = attention.attn.scaling
        self.head_dim = attention.attn.head_dim
        attention.attn.register_forward_pre_hook(self._capture)
        if target_runner is None:
            return
        self.num_heads = attention.attn.tp_q_head_num
        self.block_size = block_size
        target_runner.capture_head_hooks.append(self._graph_capture_head)
        target_runner.capture_tail_hooks.append(self._graph_capture_tail)
        original = target_runner.forward

        def forward(forward_batch, *args, **kwargs):
            self.pending = None
            output = original(forward_batch, *args, **kwargs)
            if forward_batch.forward_mode.is_target_verify() and output.can_run_graph:
                self._publish_graph_query(target_runner.decode_cuda_graph_runner, forward_batch.batch_size)
            return output

        target_runner.forward = forward

    def _graph_capture_head(self, runner, batch):
        if (not batch.forward_mode.is_target_verify() or runner.ragged_verify_mode
                or runner.enable_two_batch_overlap or runner.enable_pdmux
                or runner.captured_req_width != self.block_size):
            raise ValueError("Native visual routing requires dense target verification graphs on one stream.")
        if self.graph_queries is None:
            # SGLang invokes this hook during its uncaptured warm-up before the
            # first capture. Keep this pointer fixed for every physical shape.
            self.graph_queries = torch.empty(
                (runner.max_bs * self.block_size, self.num_heads, self.head_dim),
                device=runner.model_runner.device, dtype=runner.model_runner.dtype,
            )
        self._capturing_rows = batch.batch_size * self.block_size
        self._captured_query = False

    def _graph_capture_tail(self, _runner, _output, _batch, num_tokens):
        if not self._captured_query or num_tokens != self._capturing_rows:
            raise RuntimeError("The captured target graph did not write the expected verifier query rows.")
        self.captured_query_rows.add(num_tokens)
        self._capturing_rows = None

    def _publish_graph_query(self, runner, batch_size):
        active_rows = batch_size * self.block_size
        padded_rows = runner.bs * self.block_size
        if (padded_rows not in self.captured_query_rows or runner.raw_num_token != active_rows
                or not 0 < active_rows <= padded_rows):
            raise RuntimeError("Missing or misaligned captured target verifier query rows.")
        self.pending = (True, self.graph_queries[:active_rows])
        self.graph_forwards += 1
        self.graph_padded_forwards += int(active_rows != padded_rows)

    def _capture(self, _module, args):
        query, _, _, batch = args[:4]
        verify = batch.forward_mode.is_target_verify()
        if not verify and not batch.forward_mode.is_extend():
            return
        queries = query.reshape(query.size(0), -1, self.head_dim)
        if self._capturing_rows is not None:
            if (not verify or queries.size(0) != self._capturing_rows
                    or queries.size(0) > self.graph_queries.size(0)
                    or self._captured_query):
                raise RuntimeError("Invalid target verifier query capture shape.")
            self.graph_queries[:self._capturing_rows].copy_(queries)
            self._captured_query = True
            return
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
