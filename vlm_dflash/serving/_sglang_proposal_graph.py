"""Persistent CUDA Graph inputs for the SGLang borrowed DFlash backbone."""

from dataclasses import dataclass

import torch

from ._sglang_text_kv_pool import copy_text_chunks
from .native_visual_kv import NativeVisualRound


BATCHES_ENV = "VELA_SGLANG_PROPOSAL_GRAPH_BATCHES"
TEXT_ENV = "VELA_SGLANG_PROPOSAL_GRAPH_TEXT"
VISUAL_ENV = "VELA_SGLANG_PROPOSAL_GRAPH_VISUAL"
DEFAULT_CAPACITY = 2048
DEFAULT_TEXT_CAPACITY = 4096


@dataclass(frozen=True)
class ProposalGraphConfig:
    batch_sizes: tuple[int, ...]
    text_capacity: int
    visual_capacity: int

    @classmethod
    def from_environment(cls, env):
        if BATCHES_ENV not in env:
            return None
        try:
            sizes = tuple(sorted(map(int, env[BATCHES_ENV].split(","))))
            if min(sizes) < 1 or len(set(sizes)) != len(sizes):
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{BATCHES_ENV} requires unique positive batch sizes.") from error

        def capacity(name, default):
            try:
                value = int(env.get(name, default))
                if value < 1:
                    raise ValueError
            except ValueError as error:
                raise ValueError(f"{name} requires a positive token capacity.") from error
            return value

        return cls(sizes, capacity(TEXT_ENV, DEFAULT_TEXT_CAPACITY), capacity(VISUAL_ENV, DEFAULT_CAPACITY))

    def fits(self, proposal):
        return (len(proposal.requests) in self.batch_sizes and proposal.text_width <= self.text_capacity
                and proposal.borrowed.slots.size(1) <= self.visual_capacity)


def page_storage_signature(pages):
    # A graph embeds the exact pointer and strides of each borrowed view.
    return tuple((t.data_ptr(), t.shape, t.stride(), t.dtype, t.device) for pair in pages for t in pair)


def attend_packed_local(
    borrowed, layer_index, q, local, attention, *, visual_query=None, return_components=False,
):
    query_shape = (local.size(0), -1, attention.num_heads, attention.head_dim)
    query = q.reshape(query_shape).transpose(1, 2)
    if visual_query is not None:
        visual_query = visual_query.reshape(query_shape).transpose(1, 2)
    pavb = getattr(attention, "pavb", None)
    attended = borrowed.attend(
        layer_index, query, local[:, 0].transpose(1, 2), local[:, 1].transpose(1, 2), attention.scaling,
        visual_query=visual_query,
        visual_lse_bias=None if pavb is None else pavb.visual_lse_bias,
        return_components=return_components,
    )
    if return_components:
        return attended
    return attended.transpose(1, 2).reshape_as(q)


class ProposalGraph:
    """Capture one physical batch shape with caller-owned live target page views."""

    def __init__(self, config, proposal, input_embeds, positions, draft, *, text_pool=None):
        batch_size, block_size = len(proposal.requests), proposal.block_size
        attention = draft.layers[0].self_attn
        local_capacity = config.text_capacity + block_size
        self.text_pool = text_pool
        self.text_storage = None if text_pool is None else text_pool.storage
        self.local = self.text_slots = self.noise_columns = None
        if text_pool is None:
            self.local = input_embeds.new_empty(
                (len(draft.layers), batch_size, 2, local_capacity, attention.num_kv_heads, attention.head_dim)
            )
            self.noise_columns = proposal.borrowed.slots.new_empty((block_size,))
        else:
            if (self.text_storage is None or self.text_storage.device != input_embeds.device
                    or not input_embeds.is_cuda or not proposal.borrowed._slots_resolved):
                raise ValueError("Indexed proposal graphs require a resident CUDA text pool and resolved visual slots.")
            self.text_slots = proposal.borrowed.slots.new_empty((batch_size, config.text_capacity), dtype=torch.int32)
        self.visible = proposal.borrowed.local_visibility.new_empty((batch_size, local_capacity))
        self.slots = proposal.borrowed.slots.new_empty((batch_size, config.visual_capacity))
        self.widths = self.slots.new_empty((2,), dtype=torch.int32)
        self.positions = torch.empty_like(positions)
        self.embeds = torch.empty_like(input_embeds)
        self.borrowed = NativeVisualRound(
            proposal.borrowed.pages, self.slots, self.visible[:, None, :].expand(-1, block_size, -1), self.widths,
            _slots_resolved=proposal.borrowed._slots_resolved,
        )
        self.batch_size = batch_size
        self.block_size = block_size
        self.graph = None
        self.output = None

    @property
    def staging_bytes(self):
        return sum(t.numel() * t.element_size() for t in (
            self.local, self.visible, self.slots, self.widths, self.noise_columns, self.text_slots,
            self.positions, self.embeds,
        ) if t is not None)

    def stage(self, proposal, input_embeds, positions):
        text_width = proposal.text_width
        local_width = text_width + self.block_size
        visual_width = proposal.borrowed.slots.size(1)
        if self.borrowed._slots_resolved and not proposal.borrowed._slots_resolved:
            raise ValueError("Proposal graph requires positions resolved against the live target table.")
        self.embeds.copy_(input_embeds)
        self.positions.copy_(positions)
        self.slots[:, :visual_width].copy_(proposal.borrowed.slots)
        self.visible[:, :local_width].copy_(proposal.borrowed.local_visibility[:, 0])
        self.widths[0].fill_(visual_width)
        self.widths[1].fill_(local_width)
        if self.text_pool is not None:
            if self.text_pool.storage is not self.text_storage:
                raise ValueError("Indexed proposal graph must be rebuilt after replacing its text pool storage.")
            if text_width:
                rows = [
                    self.text_pool.slot_ids(request.chunks, lease_owners=getattr(request, "lease_owners", ()))
                    for request in proposal.requests
                ]
                for row, request in zip(rows, proposal.requests, strict=True):
                    if len(row) != request.text_tokens or len(row) > text_width:
                        raise ValueError("Resident text K/V leases must cover the proposal text prefix.")
                    row.extend([-1] * (text_width - len(row)))
                self.text_slots[:, :text_width].copy_(
                    torch.tensor(rows, dtype=torch.int32, device="cpu"), non_blocking=True,
                )
            return
        torch.arange(text_width, local_width, out=self.noise_columns)
        for row, request in enumerate(proposal.requests):
            copy_text_chunks(request.chunks, self.local[:, row, :, :request.text_tokens])
            self.local[:, row, :, request.text_tokens:text_width].zero_()

    def attend(self, layer_index, q, k, v, attention, *, visual_query=None, return_components=False):
        block_shape = (self.batch_size, self.block_size, attention.num_kv_heads, attention.head_dim)
        if self.text_pool is not None:
            from ._shared_visual_kv_triton import paged_forward

            query_shape = (self.batch_size, self.block_size, attention.num_heads, attention.head_dim)
            query = q.reshape(query_shape).transpose(1, 2)
            if visual_query is not None:
                visual_query = visual_query.reshape(query_shape).transpose(1, 2)
            noise_k, noise_v = (part.reshape(block_shape).transpose(1, 2) for part in (k, v))
            target_k, target_v = self.borrowed.pages[layer_index]
            out = torch.empty_like(query, memory_format=torch.contiguous_format)
            visual_out = torch.empty_like(out) if return_components else None
            pavb = getattr(attention, "pavb", None)
            paged_forward(
                query, target_k, target_v, self.slots, noise_k, noise_v, self.borrowed.local_visibility,
                None, attention.scaling, out, self.widths, 0.0, visual_query=visual_query,
                visual_lse_bias=None if pavb is None else pavb.visual_lse_bias, visual_out=visual_out,
                text_kv=self.text_storage[layer_index], text_slots=self.text_slots,
            )
            return (out, visual_out) if return_components else out.transpose(1, 2).reshape_as(q)

        local = self.local[layer_index]
        local[:, 0].index_copy_(1, self.noise_columns, k.reshape(block_shape))
        local[:, 1].index_copy_(1, self.noise_columns, v.reshape(block_shape))
        return attend_packed_local(
            self.borrowed, layer_index, q, local, attention,
            visual_query=visual_query, return_components=return_components,
        )

    def run(self, draft):
        if self.graph is None:
            self._capture(draft)
        self.graph.replay()
        return self.output

    def _capture(self, draft):
        # The pinned dense draft only uses ForwardBatch in its attention call,
        # which the Vela worker replaces with this entry's attend method.
        def forward(embeds):
            return draft(input_ids=None, positions=self.positions, forward_batch=None, input_embeds=embeds)

        current = torch.cuda.current_stream(self.embeds.device)
        capture_stream = torch.cuda.Stream(device=self.embeds.device)
        capture_stream.wait_stream(current)
        with torch.cuda.stream(capture_stream):
            # SGLang's fused residual norm can write to the embedding input.
            forward(self.embeds.clone())
        current.wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            self.output = forward(self.embeds)
        self.graph = graph
