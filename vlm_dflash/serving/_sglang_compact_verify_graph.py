"""Bucketed CUDA graphs for packed target queries with SGLang Triton attention."""

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace

import torch


COMPACT_GRAPH_ENV = "VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES"
MAX_GRAPHS = 8


@dataclass(frozen=True)
class CompactGraphConfig:
    batches: tuple[int, ...]

    @classmethod
    def parse(cls, raw):
        if raw is None:
            return None
        try:
            batches = tuple(sorted(map(int, raw.split(","))))
            if min(batches) < 1 or len(set(batches)) != len(batches):
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{COMPACT_GRAPH_ENV} requires unique positive physical batch sizes.") from error
        return cls(batches)

    def key(self, widths, block, page_size, *, exact_rows=False):
        return self.key_for_rows(len(widths), sum(widths), block, page_size, exact_rows=exact_rows)

    def key_for_rows(self, batch, rows, block, page_size, *, exact_rows=False, allow_full_width=False):
        if batch not in self.batches:
            return None
        step = 1 if exact_rows else min(block, page_size)
        bucket = (rows + step - 1) // step * step
        full = batch * block
        return (batch, bucket) if bucket < full or (allow_full_width and bucket == full) else None


def stage_compact_rows(captured, current, widths, offsets, page_size):
    active = sum(widths)
    bucket = captured.input_ids.numel()
    padding = bucket - active
    if not 0 <= padding < page_size or active != current.input_ids.numel():
        raise ValueError("Compact graph padding must fit the reserved sink page.")
    for name in ("input_ids", "positions", "out_cache_loc"):
        dst = getattr(captured, name)
        dst[:active].copy_(getattr(current, name))
    captured.mrope_positions[:, :active].copy_(current.mrope_positions)
    captured.req_pool_indices.copy_(current.req_pool_indices)
    captured.seq_lens.copy_(current.seq_lens)
    offsets.copy_(current.spec_info.ragged_verify_layout.qo_indptr_device)
    if padding:
        # The native page allocator reserves page zero. Use one slot per
        # dummy query, and append those queries after the live causal suffix.
        captured.input_ids[active:].zero_()
        captured.positions[active:].zero_()
        captured.mrope_positions[:, active:].zero_()
        torch.arange(padding, out=captured.out_cache_loc[active:])
        offsets[-1].fill_(bucket)


def validate_compact_triton(backend):
    if (type(backend).__name__ != "TritonAttnBackend" or (backend.sliding_window_size or 0) > 0
            or backend.enable_deterministic or backend.use_verify_shared_kv
            or (backend.use_verify_splitkv and not getattr(backend, "_vela_verify_splitkv", False))):
        raise ValueError("Compact Triton verification requires a causal backend with packed query offsets and no windows.")


@contextmanager
def _current_verify_metadata(backend, batch):
    original = backend.forward_metadata
    try:
        # DFlash may have preloaded the native full-width graph for this
        # batch. Triton's graph planner refreshes its replay buffers without
        # changing forward_metadata, which can still describe the last prefill.
        # Plan the current token-addressed prefix before splitting its queries.
        backend.init_forward_metadata(batch)
        yield backend.forward_metadata
    finally:
        backend.forward_metadata = original


@contextmanager
def _preplanned_metadata(backend, batch, metadata):
    original = backend.forward_metadata
    initialize = backend.init_forward_metadata
    instance_override = "init_forward_metadata" in vars(backend)

    def initialize_compact(candidate):
        # The eager runner takes a shallow batch view and always replans
        # TARGET_VERIFY. Its stock Triton planner only handles dense offsets.
        if candidate.spec_info is not batch.spec_info:
            raise RuntimeError("Compact Triton metadata was requested for a different verification batch.")
        backend.forward_metadata = metadata

    backend.forward_metadata = metadata
    backend.init_forward_metadata = initialize_compact
    try:
        yield
    finally:
        backend.forward_metadata = original
        if instance_override:
            backend.init_forward_metadata = initialize
        else:
            del backend.init_forward_metadata


def eager_compact_triton(forward, backend, compact, layout, *args, **kwargs):
    offsets = compact.spec_info.ragged_verify_layout.qo_indptr_device
    with _current_verify_metadata(backend, compact) as source:
        metadata = replace(source, qo_indptr=offsets, max_extend_len=max(layout.widths))
        compact.mark_forward_metadata_ready()
        with _preplanned_metadata(backend, compact, metadata):
            return forward(compact, *args, **kwargs)


class CompactTargetGraph:
    def __init__(self, runner, compact, bucket, block, decode_replay=None, *, fixed_width=None):
        self.runner = runner
        self.backend = runner.attn_backend
        self.bucket = bucket
        self.page_size = runner.token_to_kv_pool.page_size
        self.padding_capacity = 0 if decode_replay is not None or fixed_width is not None else min(block, self.page_size) - 1
        self.decode_replay = decode_replay
        self.last_widths = None
        translator = runner.kv_index_translator
        source = self.backend.forward_metadata
        input_ids = compact.input_ids.new_empty((bucket,))
        positions = compact.positions.new_empty((bucket,))
        writes = compact.out_cache_loc.new_empty((bucket,))
        request_rows = torch.empty_like(compact.req_pool_indices)
        seq_lens = torch.empty_like(compact.seq_lens)
        spec = replace(compact.spec_info, draft_token=input_ids, positions=positions,
                       ragged_verify_layout=None, kv_loc_cols=None, kv_loc_plan=None)
        self.batch = replace(
            compact, input_ids=input_ids, positions=positions, spec_info=spec,
            req_pool_indices=request_rows, seq_lens=seq_lens, mm_inputs=None,
            mrope_positions=compact.mrope_positions.new_empty((3, bucket)), seq_lens_cpu=None,
            num_token_non_padded=self._count(compact.num_token_non_padded),
            global_num_token_non_padded=self._count(compact.global_num_token_non_padded),
            global_num_token_non_padded_cpu=bucket,
        )
        plan = translator.plan(req_pool_indices=request_rows, seq_lens=seq_lens, seq_lens_cpu=None,
                               write_virtual=None, write_slots=writes)
        plan.bind(self.batch, translator)
        self.meta = replace(
            source, qo_indptr=source.qo_indptr.new_empty((compact.batch_size + 1,)),
            max_extend_len=fixed_width if fixed_width is not None else block + self.padding_capacity,
            kv_indptr=torch.empty_like(source.kv_indptr),
            kv_indices=source.kv_indices.new_empty((compact.batch_size * self.backend.max_context_len,)),
        )
        self.batch.mark_forward_metadata_ready()
        self.graph = self.output = self.query = None

    def _count(self, value):
        return None if value is None else value.new_full((), self.bucket)

    def run(self, forward, compact, layout, prefix_lengths, router, *args, **kwargs):
        source = self.backend.forward_metadata
        used_prefix = sum(prefix_lengths)
        if used_prefix > self.meta.kv_indices.numel() or used_prefix > source.kv_indices.numel():
            raise RuntimeError(
                f"Compact verify prefix needs {used_prefix} token slots, but staging has "
                f"{self.meta.kv_indices.numel()} and native metadata has {source.kv_indices.numel()}."
            )
        stage_compact_rows(self.batch, compact, layout.widths, self.meta.qo_indptr, self.page_size)
        self.meta.kv_indptr.copy_(source.kv_indptr)
        self.meta.kv_indices[:used_prefix].copy_(source.kv_indices[:used_prefix])
        self._launch(forward, router, *args, **kwargs)
        rows = layout.rows.numel()
        if self.decode_replay is not None:
            self.decode_replay.record_compact_graph(widths=layout.widths, physical_rows=self.bucket)
        if router is not None:
            router.pending = (True, self.query[:rows])
            router.graph_forwards += 1
            router.graph_padded_forwards += int(rows < self.bucket)
        fields = self.output.logits_output
        return replace(self.output, can_run_graph=True, logits_output=replace(
            fields, next_token_logits=fields.next_token_logits[:rows], hidden_states=fields.hidden_states[:rows],
        ))

    def _launch(self, forward, router, *args, **kwargs):
        timer = self.runner.device_timer
        if self.graph is None:
            # The eager timer queries CUDA events when a forward ends.
            # Keep its events and accounting outside warmup and capture.
            self.runner.device_timer = None
            try:
                with _preplanned_metadata(self.backend, self.batch, self.meta):
                    self._capture(forward, router, *args, **kwargs)
            finally:
                self.runner.device_timer = timer
        if timer is None:
            self.graph.replay()
        else:
            with timer.wrap(metadata={"category": "target_verify"}):
                self.graph.replay()

    def _capture(self, forward, router, *args, **kwargs):
        device = self.batch.input_ids.device
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        def metadata_scope():
            return (nullcontext() if self.decode_replay is None else
                    self.decode_replay.compact_graph_forward(rows=self.bucket, padding_capacity=self.padding_capacity))

        with torch.cuda.stream(stream), metadata_scope():
            forward(self.batch, *args, **kwargs)
        current.wait_stream(stream)
        if router is not None:
            router.pending = None
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream), metadata_scope():
            output = forward(self.batch, *args, **kwargs)
        if output.can_run_graph or output.logits_output.next_token_logits.size(0) != self.bucket:
            raise RuntimeError("Expected a direct full output from the captured compact target.")
        if router is not None:
            if router.pending is None or not router.pending[0] or router.pending[1].size(0) != self.bucket:
                raise RuntimeError("The compact target graph did not capture its verifier queries.")
            self.query = router.pending[1]
            router.captured_query_rows.add(self.bucket)
        self.output = output
        self.graph = graph


class CompactTargetGraphs:
    def __init__(self, config, *, exact_rows=False, allow_full_width=False, fixed_widths=None):
        self.config = config
        self.exact_rows = exact_rows
        self.allow_full_width = allow_full_width
        self.reserved_keys = None if fixed_widths is None else frozenset(
            (batch, batch * width) for batch in config.batches for width in fixed_widths
        )
        self.entries = {}
        self.pool = None
        self.captures = self.replays = self.layout_changes = self.eager_fallbacks = 0
        self.padded_rows = self.padded_replays = 0
        self.shapes = Counter()

    def clear(self):
        self.entries.clear()
        self.pool = None

    def availability(self, pool, key):
        if key is None:
            return None
        entries = self.entries if pool is self.pool else {}
        if self.reserved_keys is not None:
            # Exact shapes have dedicated slots even when earlier request
            # batches populated every other allowed graph.
            if key not in self.reserved_keys:
                return None
            return "warm" if key in entries else "cold"
        if key in entries:
            return "warm"
        return "cold" if len(entries) < MAX_GRAPHS else None

    def stats(self):
        return {"captures": self.captures, "replays": self.replays, "layout_changes": self.layout_changes,
                "eager_fallbacks": self.eager_fallbacks, "padded_rows": self.padded_rows,
                "padded_replays": self.padded_replays, "shape_replays": dict(self.shapes)}

    def key_for_rows(self, batch, rows, block, page_size, *, exact_rows=False):
        return self.config.key_for_rows(
            batch, rows, block, page_size, exact_rows=self.exact_rows or exact_rows, allow_full_width=self.allow_full_width,
        )

    def run(self, runner, forward, compact, layout, prefix_lengths, router, *args, decode_replay=None, **kwargs):
        pool = runner.token_to_kv_pool
        if pool is not self.pool:
            self.clear()
            self.pool = pool
        key = self.key_for_rows(len(layout.widths), layout.rows.numel(), layout.block,
                                pool.page_size, exact_rows=decode_replay is not None)
        if self.availability(pool, key) is None:
            self.eager_fallbacks += 1
            return eager_compact_triton(forward, runner.attn_backend, compact, layout, *args, **kwargs)
        with _current_verify_metadata(runner.attn_backend, compact):
            entry = self.entries.get(key)
            if entry is None:
                options = {} if self.reserved_keys is None else {"fixed_width": key[1] // key[0]}
                entry = CompactTargetGraph(runner, compact, key[1], layout.block, decode_replay=decode_replay, **options)
                self.entries[key] = entry
                self.captures += 1
            output = entry.run(forward, compact, layout, prefix_lengths, router, *args, **kwargs)
        self.layout_changes += int(entry.last_widths is not None and entry.last_widths != layout.widths)
        entry.last_widths = layout.widths
        padded = key[1] - layout.rows.numel()
        self.padded_rows += padded
        self.padded_replays += int(padded > 0)
        self.replays += 1
        self.shapes[f"{key[0]}:{key[1]}"] += 1
        return output
