"""Route native SGLang visual pages with the verifier's last committed query."""

from dataclasses import dataclass
from hashlib import sha256

import torch
from torch.nn import functional as F

from ..page_summary_route import PageSummaryRoute, VisualPageSelection, VisualPageSummary
from .native_visual_kv import _sglang_pages, _sglang_slots


ROUTE_ENV = "VELA_SGLANG_VISUAL_ROUTE"
BACKEND_ENV = "VELA_SGLANG_VISUAL_ROUTE_BACKEND"
FUSED_ROUTE_ENV = "VELA_SGLANG_VISUAL_ROUTE_FUSED"
STATIC_ROUTE_ENV = "VELA_SGLANG_STATIC_ROUTE"
ROUTE_TRACE_ENV = "VELA_SGLANG_ROUTE_TRACE"
_ROUTE_LOGIT_LIMIT = 8 * 1024 * 1024
_PREFILL_VISUAL_CHUNK = 4096
_COOLDOWN_MIN_ROUNDS = 8
_COOLDOWN_MAX_ROUNDS = 16
_COOLDOWN_EMA_ALPHA = 0.25


@dataclass(frozen=True)
class VisualRoute:
    mode: str
    stride: int
    layer: int | None = None
    summary: PageSummaryRoute | None = None
    refresh_on_acceptance: bool = True
    hysteretic_cooldown: bool = False

    @classmethod
    def parse(cls, value):
        if value is None:
            return None
        try:
            mode, stride, *options = value.split(":")
            stride = int(stride)
            if mode not in ("stride", "attention", "page-summary") or stride < 1:
                raise ValueError
            interval_only = mode == "page-summary" and options[-1:] == ["interval"]
            cooldown = mode == "page-summary" and options[-1:] == ["cooldown"]
            if interval_only or cooldown:
                options.pop()
            max_options = {"stride": 0, "attention": 1, "page-summary": 4}[mode]
            if len(options) > max_options:
                raise ValueError
            layer = int(options[0]) if options and (options[0] or mode != "page-summary") else None
            if layer is not None and layer < 0:
                raise ValueError
            summary = None
            if mode == "page-summary":
                summary = PageSummaryRoute(*(cast(raw) for cast, raw in zip((int, int, float), options[1:])))
                if interval_only and summary.cosine_threshold != -1:
                    raise ValueError
                if cooldown and (len(options) != max_options or summary.refresh_rounds != _COOLDOWN_MIN_ROUNDS
                                 or summary.cosine_threshold == -1):
                    raise ValueError
        except ValueError as error:
            raise ValueError(
                f"{ROUTE_ENV} expects stride:N, attention:N[:layer], or "
                "page-summary:N[:layer[:page_size[:refresh_rounds[:cosine]]]], with N > 0. "
                "Append :interval after an explicit cosine of -1 for interval-only refresh. "
                "For hysteretic refresh use page-summary:N:layer:page_size:8:cosine:cooldown with cosine > -1."
            ) from error
        return cls(mode, stride, layer, summary, refresh_on_acceptance=not (interval_only or cooldown),
                   hysteretic_cooldown=cooldown)

    @property
    def uses_query(self):
        return self.mode in ("attention", "page-summary")

    def budget(self, length):
        return (length + self.stride - 1) // self.stride


@dataclass(eq=False)
class PageRouteState:
    selection: VisualPageSelection
    selected: torch.Tensor
    reference_query: torch.Tensor | None
    rounds_since_refresh: int = 0
    entropy: float | None = None
    pending_ar_query: torch.Tensor | None = None
    ema_query: torch.Tensor | None = None
    needs_prefill_query: bool = False



def _build_page_summary(pages, slots, positions, page_size, sink_tokens):
    if pages.is_cuda and torch.version.hip is None and pages.dtype in (torch.float16, torch.bfloat16, torch.float32):
        from ._sglang_visual_route_triton import build_page_envelopes_triton

        minimum, maximum = build_page_envelopes_triton(
            pages, slots, page_size=page_size, sink_tokens=sink_tokens,
        )
        return VisualPageSummary(positions, minimum, maximum, page_size, sink_tokens)
    physical = pages.size(1)
    keys = (pages[part // physical, part % physical] for part in slots.split(_PREFILL_VISUAL_CHUNK))
    return VisualPageSummary.from_key_chunks(keys, positions, page_size=page_size, sink_tokens=sink_tokens)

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
    return _ordered_positions(scores, positions, budget)


def _ordered_positions(scores, positions, max_budget, budgets=None):
    # Stable ties favor earlier logical positions. Present chosen rows in their
    # original order and keep any missing selections padded at the end.
    order = scores.argsort(dim=-1, descending=True, stable=True)
    return _selected_positions(order, positions, max_budget, budgets)


def _selected_positions(order, positions, max_budget, budgets):
    order = order[..., :max_budget]
    chosen = positions.gather(-1, order)
    if budgets is not None:
        chosen.masked_fill_(torch.arange(order.size(-1), device=order.device) >= budgets[:, None], -1)
    sentinel = torch.iinfo(positions.dtype).max
    ordered = chosen.masked_fill(chosen < 0, sentinel).sort(dim=-1).values
    return ordered.masked_fill_(ordered == sentinel, -1)


def _ambiguous_boundary(ordered_scores, budgets):
    width = ordered_scores.size(1)
    if width < 2:
        return False
    cutoff = budgets.clamp(1, width - 1)[:, None]
    last_kept = ordered_scores.gather(1, cutoff - 1).squeeze(1)
    first_dropped = ordered_scores.gather(1, cutoff).squeeze(1)
    # Values within this float32 rounding margin use the original selector,
    # preserving its stable tie order independently of the reduction layout.
    gap = last_kept - first_dropped
    margin = 2.e-5 * last_kept + 1.e-9
    ambiguous = (first_dropped != -torch.inf) & ~(gap > margin)
    return bool((ambiguous & (budgets > 0) & (budgets < width)).any())


def select_visual_positions(query, keys, positions, budget, scale):
    return _rank(_grouped_logits(query, keys, scale), positions, budget)


def rank_visual_batch(logits, positions, budgets, max_budget):
    valid = positions >= 0
    logits = logits.masked_fill(~valid[:, None], -torch.inf)
    scores = logits.softmax(dim=-1).nan_to_num_(0.).mean(1).masked_fill_(~valid, -torch.inf)
    return _ordered_positions(scores, positions, max_budget, budgets)


def visual_probability_mass(prefix_logits, visual_logits):
    difference = visual_logits.logsumexp(-1) - prefix_logits.logsumexp(-1)
    return difference.exp().nan_to_num_(0.).mean(1).clamp_(0, 1)


def _visual_groups(lengths, max_rows):
    live = [row for row, length in enumerate(lengths) if length]
    largest = max(lengths)
    if len(live) * largest <= min(max_rows, 2 * sum(lengths)):
        return [live]
    groups = []
    for row in sorted(live, key=lengths.__getitem__, reverse=True):
        if not groups:
            groups.append([row])
            continue
        group = groups[-1]
        width = lengths[group[0]]
        if (len(group) + 1) * width > max_rows or width > 2 * lengths[row]:
            groups.append([row])
        else:
            group.append(row)
    return groups


class NativeVisualRouter:
    def __init__(self, route, layer, backend="torch", *, fused=False, measure_entropy=False, static_route=False,
                 trace_selection=False):
        if static_route and route.summary is None:
            raise ValueError(f"{STATIC_ROUTE_ENV} requires page-summary routing.")
        self.route = route
        self.layer = layer
        self.backend = backend
        self.fused = fused
        self.fused_groups = 0
        self.fused_fallback_groups = 0
        self.measure_mass = False
        self.measure_entropy = measure_entropy
        self.static_route = static_route
        self.trace_selection = trace_selection
        self._last_selected = ()
        self.batch_visual_mass = None
        self.pending = None
        self.calls = 0
        self.summary_builds = 0
        self.summary_key_rows = 0
        self.summary_pages = 0
        self.summary_refreshes = {"interval": 0, "acceptance": 0, "cosine": 0}
        self.graph_queries = None
        self._graph_queries_by_width = {}
        self.graph_forwards = 0
        self.graph_padded_forwards = 0
        self.captured_query_rows = set()
        self._graph_captured_shapes = set()
        self._capturing_rows = None
        self._captured_query = False

    def install(self, attention, *, target_runner=None, block_size=None, exact_ar_graph=False, dual_graph=False):
        self.scale = attention.attn.scaling
        self.head_dim = attention.attn.head_dim
        attention.attn.register_forward_pre_hook(self._capture)
        if target_runner is None:
            return
        self.num_heads = attention.attn.tp_q_head_num
        self.block_size = block_size
        self.exact_ar_graph = exact_ar_graph
        self.dual_graph = dual_graph
        target_runner.capture_head_hooks.append(self._graph_capture_head)
        target_runner.capture_tail_hooks.append(self._graph_capture_tail)
        original = target_runner.forward

        def forward(forward_batch, *args, **kwargs):
            self.pending = None
            output = original(forward_batch, *args, **kwargs)
            # The compact verifier publishes its packed queries itself. A
            # native replay only needs this readback when no queries arrived.
            if self.pending is None and self._uses_native_graph(forward_batch) and output.can_run_graph:
                runner = target_runner.decode_cuda_graph_runner
                if self.dual_graph and forward_batch.forward_mode.is_decode():
                    runner = runner.vela_exact_ar_runner
                self._publish_graph_query(runner, forward_batch.batch_size)
            return output

        target_runner.forward = forward

    def _uses_native_graph(self, batch):
        mode = batch.forward_mode
        if self.dual_graph:
            return mode.is_decode() or mode.is_target_verify()
        return mode.is_decode() if self.exact_ar_graph else mode.is_target_verify()

    def _graph_capture_head(self, runner, batch):
        decode = batch.forward_mode.is_decode() if self.dual_graph else self.exact_ar_graph
        width = 1 if decode else self.block_size
        if (not self._uses_native_graph(batch) or runner.ragged_verify_mode
                or runner.enable_two_batch_overlap or runner.enable_pdmux or runner.captured_req_width != width):
            raise ValueError("Native visual routing requires dense target graphs on one stream.")
        if width not in self._graph_queries_by_width:
            # SGLang invokes this hook during its uncaptured warm-up before the
            # first capture. Keep this pointer fixed for every physical shape.
            self._graph_queries_by_width[width] = torch.empty(
                (runner.max_bs * width, self.num_heads, self.head_dim),
                device=runner.model_runner.device, dtype=runner.model_runner.dtype,
            )
        self.graph_queries = self._graph_queries_by_width[width]
        self._capturing_rows = batch.batch_size * width
        self._captured_query = False

    def _graph_capture_tail(self, _runner, _output, _batch, num_tokens):
        if not self._captured_query or num_tokens != self._capturing_rows:
            raise RuntimeError("The captured target graph did not write the expected verifier query rows.")
        self.captured_query_rows.add(num_tokens)
        self._graph_captured_shapes.add((_runner.captured_req_width, num_tokens))
        self._capturing_rows = None

    def _publish_graph_query(self, runner, batch_size):
        active_rows = batch_size * runner.captured_req_width
        padded_rows = runner.bs * runner.captured_req_width
        if ((runner.captured_req_width, padded_rows) not in self._graph_captured_shapes
                or runner.raw_num_token != active_rows
                or not 0 < active_rows <= padded_rows):
            raise RuntimeError("Missing or misaligned captured target verifier query rows.")
        self.pending = (True, self._graph_queries_by_width[runner.captured_req_width][:active_rows])
        self.graph_forwards += 1
        self.graph_padded_forwards += int(active_rows != padded_rows)

    def _capture(self, _module, args):
        query, _, _, batch = args[:4]
        verify = batch.forward_mode.is_target_verify()
        # Exact AR in the borrowed worker commits one continuation row per
        # request, so its decode queries use the regular commit handoff.
        decode = getattr(batch.forward_mode, "is_decode", lambda: False)()
        if not verify and not decode and not batch.forward_mode.is_extend():
            return
        queries = query.reshape(query.size(0), -1, self.head_dim)
        if self._capturing_rows is not None:
            if (not self._uses_native_graph(batch) or queries.size(0) != self._capturing_rows
                    or queries.size(0) > self.graph_queries.size(0)
                    or self._captured_query):
                raise RuntimeError("Invalid target verifier query capture shape.")
            self.graph_queries[:self._capturing_rows].copy_(queries)
            self._captured_query = True
            return
        self.pending = (verify or decode, queries.clone() if verify or decode else queries.index_select(
            0, committed_query_rows(batch.extend_seq_lens, None),
        ))

    def take(self, commit_lens, block_size, batch_size, *, packed=None):
        pending, self.pending = self.pending, None
        verify = commit_lens is not None
        expected = packed.rows.numel() if packed is not None else batch_size * (block_size if verify else 1)
        if pending is None or pending[0] != verify or pending[1].size(0) != expected:
            raise RuntimeError("Missing or misaligned native verifier query for visual routing.")
        queries = pending[1]
        if not verify:
            return queries
        rows = packed.committed_rows(commit_lens) if packed is not None else committed_query_rows(commit_lens, block_size)
        return queries.index_select(0, rows)

    @staticmethod
    def _positions(batch, request):
        if request.route_positions is None:
            request.route_positions = batch.seq_lens.new_tensor(request.visual_positions, dtype=torch.long)
        return request.route_positions

    def _pages(self, runner):
        pool = runner.token_to_kv_pool
        return _sglang_pages(pool.get_kv_buffer(self.layer)[0], pool.kv_cache_layout, pool.size, pool.page_size)

    def _select_page_route(self, state, query, entropy_updates):
        result = state.selection.select(query, scale=self.scale, measure_entropy=self.measure_entropy)
        if not self.measure_entropy:
            state.selected = result
            return
        state.selected, entropy = result
        if entropy is not None:
            entropy_updates.append((state, entropy))

    @staticmethod
    def _store_page_entropies(updates):
        if updates:
            states, values = zip(*updates, strict=True)
            # Publish all refreshed scores together. Verification can use the
            # request's host scalar on later rounds without reading the GPU.
            for state, value in zip(states, torch.stack(values).tolist(), strict=True):
                state.entropy = value

    @torch.no_grad()
    def prefill_page_summaries(self, runner, batch, requests, queries):
        config = self.route.summary
        pages = None
        entropy_updates = []
        for row, (source, request, query) in enumerate(zip(batch.reqs, requests, queries, strict=True)):
            if not request.visual_positions or request.prefix_len < len(source.origin_input_ids):
                continue
            state = request.page_route
            if state is not None:
                if state.needs_prefill_query:
                    if query is None:
                        raise RuntimeError("A reused visual summary requires the new prompt's captured target query.")
                    state.pending_ar_query = query.clone()
                continue
            if query is None:
                raise RuntimeError("A visual page summary requires the captured target query.")
            if pages is None:
                pages = self._pages(runner)
            physical_page_size = runner.token_to_kv_pool.page_size
            positions = batch.seq_lens.new_tensor(request.visual_positions, dtype=torch.long)
            slots = _sglang_slots(
                positions[None], runner.req_to_token_pool.req_to_token,
                batch.req_pool_indices[row:row + 1], batch.seq_lens[row:row + 1],
                page_size=physical_page_size, num_pages=pages.size(0),
            )[0]
            visible = slots >= 0
            slots, positions = slots[visible], positions[visible]
            summary = _build_page_summary(pages, slots, positions, config.page_size, config.sink_tokens)
            selection = summary.prepare_selection(self.route.budget(len(request.visual_positions)))
            scored = selection.ranks.numel() > 0
            state = PageRouteState(selection, selection.fixed, query.clone() if scored else None)
            self._select_page_route(state, query, entropy_updates)
            request.page_route = state
            self.summary_builds += 1
            self.summary_key_rows += positions.numel()
            self.summary_pages += summary.minimum.size(0)
            self.calls += int(scored)
        self._store_page_entropies(entropy_updates)

    def defer_page_queries(self, requests, queries):
        # The native decode graph reuses its output buffer on the next round.
        # Keep the current query without performing any visual scoring in AR.
        cooldown = self.route.hysteretic_cooldown
        if cooldown and all(request.page_route is not None or not request.visual_positions for request in requests):
            return
        for request, query in zip(requests, queries.clone(), strict=True):
            state = request.page_route
            if state is None and request.visual_positions:
                request.route_query = query
            elif state is not None and state.reference_query is not None and not cooldown and not self.static_route:
                state.pending_ar_query = query

    @torch.no_grad()
    def commit_page_queries(self, requests, queries, counts):
        if self.static_route:
            return
        config = self.route.summary
        cooldown = self.route.hysteretic_cooldown
        refresh, compare, ema_rows = [], [], []
        for row, (request, count) in enumerate(zip(requests, counts, strict=True)):
            state = request.page_route
            if state is None or state.reference_query is None:
                continue
            state.rounds_since_refresh += 1
            if cooldown:
                if state.rounds_since_refresh >= _COOLDOWN_MAX_ROUNDS:
                    refresh.append((row, "interval"))
                else:
                    ema_rows.append(row)
                    if state.rounds_since_refresh >= config.refresh_rounds:
                        compare.append(row)
            elif self.route.refresh_on_acceptance and count == 1:
                # A commit length of one counts only the anchor/bonus position.
                refresh.append((row, "acceptance"))
            elif state.rounds_since_refresh >= config.refresh_rounds:
                refresh.append((row, "interval"))
            elif config.cosine_threshold > -1:
                compare.append(row)
        if ema_rows:
            ema = []
            for row in ema_rows:
                state = requests[row].page_route
                if state.ema_query is None:
                    state.ema_query = state.reference_query.to(dtype=torch.float32, copy=True)
                ema.append(state.ema_query)
            committed = queries if len(ema_rows) == len(requests) else queries[ema_rows]
            torch._foreach_lerp_(ema, committed.float().unbind(), _COOLDOWN_EMA_ALPHA)
        if compare:
            # Read back drift decisions once for the eligible requests, after
            # target verification has returned from eager execution or replay.
            if cooldown:
                current = torch.stack([requests[row].page_route.ema_query for row in compare]).flatten(1)
            else:
                compared = queries if len(compare) == len(requests) else queries[compare]
                current = compared.flatten(1).float()
            reference = torch.stack([requests[row].page_route.reference_query for row in compare]).flatten(1).float()
            cosine = F.cosine_similarity(current, reference, dim=1).clamp_(-1.0, 1.0)
            both_zero = current.eq(0).all(1) & reference.eq(0).all(1)
            changed = ((cosine < config.cosine_threshold) & ~both_zero).tolist()
            refresh.extend((row, "cosine") for row, moved in zip(compare, changed, strict=True) if moved)
        entropy_updates = []
        for row, reason in refresh:
            state = requests[row].page_route
            query = queries[row]
            self._select_page_route(state, query, entropy_updates)
            state.reference_query = query.clone()
            state.rounds_since_refresh = 0
            state.ema_query = None
            self.calls += 1
            self.summary_refreshes[reason] += 1
        self._store_page_entropies(entropy_updates)

    def page_summary_stats(self):
        config = self.route.summary
        stats = {
            "static_route": self.static_route,
            "summary_page_size": config.page_size,
            "summary_sink_tokens": config.sink_tokens,
            "refresh_rounds": config.refresh_rounds,
            "cosine_threshold": config.cosine_threshold,
            "refresh_on_acceptance": self.route.refresh_on_acceptance,
            "summary_builds": self.summary_builds,
            "summary_key_rows": self.summary_key_rows,
            "summary_pages": self.summary_pages,
            "refreshes": dict(self.summary_refreshes),
        }
        if self.route.hysteretic_cooldown:
            stats.update(cooldown_min_rounds=config.refresh_rounds, cooldown_max_rounds=_COOLDOWN_MAX_ROUNDS,
                         cooldown_ema_alpha=_COOLDOWN_EMA_ALPHA)
        if self.trace_selection:
            stats["selected_position_digests"] = [
                sha256(rows.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes()).hexdigest()
                for rows in self._last_selected
            ]
        return stats

    def select(self, runner, batch, row, request):
        if self.route.summary is not None:
            if not request.visual_positions:
                return batch.seq_lens.new_empty((0,), dtype=torch.long)
            if request.page_route is None:
                raise RuntimeError("Visual page routing requires the completed target prefill summary.")
            return request.page_route.selected
        if request.route_query is None:
            raise RuntimeError("Visual route requires a committed verifier query.")
        positions = self._positions(batch, request)
        pages = self._pages(runner)
        page_size = runner.token_to_kv_pool.page_size
        slots = _sglang_slots(
            positions[None, :], runner.req_to_token_pool.req_to_token,
            batch.req_pool_indices[row:row + 1], batch.seq_lens[row:row + 1],
            page_size=page_size, num_pages=pages.size(0),
        )[0]
        logits = []
        for part in slots.split(4096):
            safe = part.clamp_min(0)
            keys = pages[safe // page_size, safe % page_size]
            logits.append(_grouped_logits(request.route_query, keys, self.scale))
        self.calls += 1
        return _rank(torch.cat(logits, dim=-1), positions.masked_fill(slots < 0, -1),
                     self.route.budget(positions.numel()))

    def select_batch(self, runner, batch, requests):
        if self.route.summary is not None:
            if any(request.visual_positions and request.page_route is None for request in requests):
                self.prefill_page_summaries(runner, batch, requests, (request.route_query for request in requests))
                for request in requests:
                    if request.page_route is not None:
                        request.route_query = None
            entropy_updates = []
            for request in requests:
                state = request.page_route
                if state is None or state.pending_ar_query is None:
                    continue
                self._select_page_route(state, state.pending_ar_query, entropy_updates)
                state.reference_query = state.pending_ar_query
                state.pending_ar_query = None
                state.rounds_since_refresh = 0
                self.calls += 1
                reason = "prefix" if state.needs_prefill_query else "resume"
                state.needs_prefill_query = False
                self.summary_refreshes[reason] = self.summary_refreshes.get(reason, 0) + 1
            self._store_page_entropies(entropy_updates)
            selected = [self.select(runner, batch, row, request) for row, request in enumerate(requests)]
            if self.trace_selection:
                self._last_selected = tuple(selected)
            if not any(rows.numel() for rows in selected):
                return batch.seq_lens.new_full((len(requests), 1), -1, dtype=torch.long)
            if len(selected) == 1:
                return selected[0][None]
            return torch.nn.utils.rnn.pad_sequence(selected, batch_first=True, padding_value=-1)
        positions = [self._positions(batch, request) for request in requests]
        lengths = [rows.numel() for rows in positions]
        budgets = [self.route.budget(length) for length in lengths]
        self.batch_visual_mass = batch.seq_lens.new_zeros((len(requests),), dtype=torch.float32) if self.measure_mass else None
        if not any(budgets):
            return batch.seq_lens.new_full((len(requests), 1), -1, dtype=torch.long)
        if self.backend == "torch":
            selected = [
                self.select(runner, batch, row, request) if budgets[row] else positions[row]
                for row, request in enumerate(requests)
            ]
            return torch.nn.utils.rnn.pad_sequence(selected, batch_first=True, padding_value=-1)

        if any(request.route_query is None for request, budget in zip(requests, budgets) if budget):
            raise RuntimeError("Visual route requires a committed verifier query.")
        sample = next(request.route_query for request, budget in zip(requests, budgets) if budget)
        prefix_lengths = [req.prefix_len if length else 0 for req, length in zip(requests, lengths)] if self.measure_mass else None
        groups = _visual_groups(prefix_lengths or lengths, max(1, _ROUTE_LOGIT_LIMIT // sample.size(0)))
        pages = self._pages(runner)
        self.calls += sum(budget > 0 for budget in budgets)
        if len(groups) == 1 and len(groups[0]) == len(requests):
            return self._score_group(
                runner, pages, batch.req_pool_indices, batch.seq_lens,
                [request.route_query for request in requests], positions, budgets,
                prefix_lengths=prefix_lengths, mass_out=self.batch_visual_mass,
            )
        selected = batch.seq_lens.new_full((len(requests), max(budgets)), -1, dtype=torch.long)
        for group in groups:
            rows = selected.new_tensor(group)
            mass = None if self.batch_visual_mass is None else self.batch_visual_mass.new_empty((len(group),))
            routed = self._score_group(
                runner, pages, batch.req_pool_indices.index_select(0, rows), batch.seq_lens.index_select(0, rows),
                [requests[row].route_query for row in group], [positions[row] for row in group],
                [budgets[row] for row in group],
                prefix_lengths=None if prefix_lengths is None else [prefix_lengths[row] for row in group],
                mass_out=mass,
            )
            selected[rows, :routed.size(1)] = routed
            if mass is not None:
                self.batch_visual_mass.index_copy_(0, rows, mass)
        return selected

    def _score_group(self, runner, pages, request_rows, cutoffs, queries, positions, budgets, *,
                     prefix_lengths=None, mass_out=None):
        from ._sglang_visual_route_triton import paged_visual_logits, paged_visual_scores

        logical = torch.nn.utils.rnn.pad_sequence(positions, batch_first=True, padding_value=-1)
        table = runner.req_to_token_pool.req_to_token
        page_size = runner.token_to_kv_pool.page_size
        queries = torch.stack(queries)
        budget_tensor = logical.new_tensor(budgets)
        max_budget = max(budgets)
        if prefix_lengths is None:
            slots = _sglang_slots(logical, table, request_rows, cutoffs, page_size=page_size, num_pages=pages.size(0))
            if self.fused and 1 < slots.size(1) <= 131_072:
                scores = paged_visual_scores(queries, pages, slots, self.scale)
                ordered_scores, order = scores.sort(dim=-1, descending=True, stable=True)
                if not _ambiguous_boundary(ordered_scores, budget_tensor):
                    self.fused_groups += 1
                    return _selected_positions(order, logical.masked_fill(slots < 0, -1), max_budget, budget_tensor)
                self.fused_fallback_groups += 1
            logits = paged_visual_logits(queries, pages, slots, self.scale)
        else:
            prefix = torch.arange(max(prefix_lengths), device=logical.device).expand(logical.size(0), -1)
            full_slots = _sglang_slots(prefix, table, request_rows, cutoffs, page_size=page_size, num_pages=pages.size(0))
            full_logits = paged_visual_logits(queries, pages, full_slots, self.scale)
            safe = logical.clamp(0, full_slots.size(1) - 1)
            outside = (logical < 0) | (logical >= full_slots.size(1))
            slots = full_slots.gather(1, safe).masked_fill_(outside, -1)
            logits = full_logits.gather(2, safe[:, None].expand(-1, full_logits.size(1), -1))
            logits.masked_fill_(slots[:, None] < 0, -torch.inf)
            mass_out.copy_(visual_probability_mass(full_logits, logits))
        return rank_visual_batch(logits, logical.masked_fill(slots < 0, -1), budget_tensor, max_budget)
