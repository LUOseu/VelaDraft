"""Opt-in vLLM V1 worker for DFlash with a private text-only draft cache."""

from __future__ import annotations

import argparse
import json
import os
from bisect import bisect_left
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers.cache_utils import DynamicCache

from ..utils import sha256_file
from .native_visual_kv import NativeVisualRound, borrow_vllm_v1_visual_round

_MARKER = "vela_native_visual"
_PINNED_VERSION = "0.22.1"
_PINNED_WORKER = "690998ae7d9353ce42d7fc43f755fdbd72097c6e1f7a364dde435743408b00f2"
_PINNED_DFLASH = "4a8d96af7b128ad626128d96524d7e75c0057ca31a1ffdab995df19d8f26bd69"
_PINNED_BASE = "31c4ac72f9615aa4e2d1932ce57ca0d07da8728ac65034e4fe72bffa85c4a1ae"


@dataclass
class _TextState:
    visual: tuple[int, ...]
    cache: DynamicCache
    borrow_visual: bool
    prefix: int = 0

    def text_length(self, prefix: int) -> int:
        return prefix - bisect_left(self.visual, prefix)

    def truncate(self, prefix: int) -> None:
        rows = self.text_length(prefix) if self.borrow_visual else prefix
        if rows:
            self.cache.crop(rows)
        else:
            # A zero-length crop would keep the noise block's storage alive.
            self.cache = DynamicCache()
        self.prefix = prefix


class CompactTextDraft:
    """Keep only committed projected text KV for each live native request."""

    def __init__(
        self, draft, embed_tokens, compute_logits, *, image_token_id: int, visual_budget: int,
        video_token_id: int | None = None, borrow_visual: bool = True, draft_head_batch_size: int = 1,
    ):
        if visual_budget < 1:
            raise ValueError("The native visual budget must be positive.")
        if type(draft_head_batch_size) is not int or draft_head_batch_size < 1:
            raise ValueError("The draft head batch size must be a positive integer.")
        self.draft = draft
        self.embed_tokens = embed_tokens
        self.compute_logits = compute_logits
        self.visual_token_ids = {image_token_id, video_token_id} - {None}
        self.visual_budget = visual_budget
        self.borrow_visual = borrow_visual
        self.draft_head_batch_size = draft_head_batch_size
        self._states: dict[str, _TextState] = {}
        self.proposal_batches = 0
        self.proposal_requests = 0
        self.draft_head_calls = 0
        self.draft_head_max_rows_per_call = 0
        self.committed_visual_rows = 0
        self.skipped_missing_prefix = 0
        self.peak_private_text_rows = 0
        self.peak_private_visual_rows = 0

    def cache_lengths(self) -> dict[str, int]:
        return {req: state.cache.get_seq_length() for req, state in self._states.items()}

    def release(self, finished_request_ids) -> None:
        for req_id in finished_request_ids:
            self._states.pop(req_id, None)

    def cache_stats(self) -> dict:
        storages = {
            (str(tensor.device), tensor.untyped_storage().data_ptr()): tensor.untyped_storage().nbytes()
            for state in self._states.values() for layer in state.cache.layers
            for tensor in (layer.keys, layer.values) if tensor is not None
        }
        visual_rows = 0 if self.borrow_visual else sum(bisect_left(s.visual, s.prefix) for s in self._states.values())
        cfg = self.draft.config
        row_bytes = (
            2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim
            * next(self.draft.parameters()).element_size()
        )
        return {
            "representation": "borrowed" if self.borrow_visual else "projected",
            "private_visual_kv_bytes": visual_rows * row_bytes,
            "private_kv_storage_bytes": sum(storages.values()),
            "private_text_rows": {req: state.text_length(state.prefix) for req, state in self._states.items()},
            "proposal_batches": self.proposal_batches,
            "proposal_requests": self.proposal_requests,
            "draft_head_batch_size": self.draft_head_batch_size,
            "draft_head_calls": self.draft_head_calls,
            "draft_head_max_rows_per_call": self.draft_head_max_rows_per_call,
            "committed_visual_rows": self.committed_visual_rows,
            "skipped_missing_prefix": self.skipped_missing_prefix,
            "peak_private_text_rows_at_proposal_boundary": self.peak_private_text_rows,
            "peak_private_visual_rows_at_proposal_boundary": self.peak_private_visual_rows,
        }

    def _score_head(self, pending, proposals) -> None:
        hidden = pending[0][1] if len(pending) == 1 else torch.cat([rows for _, rows in pending], dim=0)
        self.draft_head_calls += 1
        self.draft_head_max_rows_per_call = max(self.draft_head_max_rows_per_call, hidden.size(0))
        logits = self.compute_logits(hidden)
        if logits is None:
            raise RuntimeError("The target vocabulary head is not available on the DFlash worker.")
        tokens = logits.argmax(-1).reshape(len(pending), self.draft.block_size - 1)
        for (row, _), proposal in zip(pending, tokens.unbind(0), strict=True):
            proposals[row] = proposal

    @torch.inference_mode()
    def propose(
        self, request_ids, prompts, next_token_ids, metadata, target_block_table,
        target_layer_caches, target_positions, target_hidden_states, *, num_rejected_tokens=None,
        skip_missing_prefix=False, visual_rows=None, mrope_deltas=None,
    ) -> torch.Tensor | list[list[int]]:
        """Propose from the accepted rows and the official native next tokens.

        Query intervals before rejection come from the target metadata. Rejected
        suffix rows are removed before any draft projection. Native inference is
        eager for the drafter, so one host read supplies the ragged boundaries.
        """
        batch = len(request_ids)
        count = metadata.num_actual_tokens
        if batch != metadata.num_reqs or len(set(request_ids)) != batch or len(next_token_ids) != batch:
            raise ValueError("Native request order and attention metadata disagree.")
        if target_positions.shape != (3, count) or target_hidden_states.shape != (count, self.draft.fc.in_features):
            raise ValueError("The native worker needs aligned MRoPE and concatenated auxiliary hidden states.")
        if batch == 0:
            return target_positions.new_empty((0, self.draft.block_size - 1))
        starts = metadata.query_start_loc_cpu[:batch + 1].tolist()
        if starts[0] != 0 or starts[-1] != count or any(a > b for a, b in zip(starts, starts[1:])):
            raise ValueError("Invalid native query partition.")
        seq_lens = metadata.seq_lens[:batch]
        if num_rejected_tokens is None:
            num_rejected_tokens = torch.zeros_like(seq_lens)
        if num_rejected_tokens.shape != seq_lens.shape:
            raise ValueError("Rejection counts must follow the native request order.")
        rejected = num_rejected_tokens.to(seq_lens)
        committed_lens = seq_lens - rejected
        limits = torch.stack((seq_lens, rejected), dim=-1).tolist()
        device = target_hidden_states.device
        block = self.draft.block_size

        self._states = {req: state for req, state in self._states.items() if req in prompts}
        position_rows = []
        rows = []
        for row, req in enumerate(request_ids):
            start, stop = starts[row:row + 2]
            total, rejected_count = limits[row]
            base = total - (stop - start)
            if base < 0 or not 0 <= rejected_count <= stop - start:
                raise ValueError("Invalid committed native prefix.")
            state = self._states.get(req)
            visual = (visual_rows[req] if visual_rows is not None else
                      tuple(i for i, token in enumerate(prompts[req]) if token in self.visual_token_ids))
            if (tuple(sorted(set(visual))) != visual
                    or visual and (visual[0] < 0 or visual[-1] >= len(prompts[req]))):
                raise ValueError("The native request's visual positions must be distinct and within the prompt.")
            if base == 0:
                state = _TextState(visual, DynamicCache(), self.borrow_visual)
                self._states[req] = state
            if (state is None or state.prefix < base
                    or state.visual[:bisect_left(state.visual, base)] != visual[:bisect_left(visual, base)]):
                if not skip_missing_prefix:
                    raise ValueError("The native worker is missing a committed text prefix. Disable prefix caching.")
                # The stock runner can skip the entire proposer near a
                # context limit. Those hidden rows cannot be reconstructed.
                self._states.pop(req, None)
                self.skipped_missing_prefix += 1
                position_rows.append([-1] * self.visual_budget)
                rows.append(None)
                continue
            state.visual = visual
            if state.prefix != base:
                state.truncate(base)
            committed = total - rejected_count
            visual_count = bisect_left(state.visual, committed)
            selected = state.visual[:min(visual_count, self.visual_budget)]
            position_rows.append(list(selected) + [-1] * (self.visual_budget - len(selected)))
            rows.append((state, start, stop - rejected_count, base, committed))

        bound = (
            borrow_vllm_v1_visual_round(
                target_layer_caches,
                SimpleNamespace(block_table=metadata.block_table_tensor, seq_lens=seq_lens),
                target_block_table,
                torch.tensor(position_rows, dtype=torch.long, device=device),
                committed_lens=committed_lens,
                anchor_positions=committed_lens,
            ) if self.borrow_visual else None
        )
        anchors = torch.as_tensor(next_token_ids, device=device, dtype=torch.long)
        offsets = torch.arange(block, device=device, dtype=torch.long)
        proposals = [None] * batch
        pending = []
        for row, request in enumerate(rows):
            if request is None or request[1] == request[2]:
                continue
            state, start, stop, base, committed = request
            visual_set = set(state.visual[bisect_left(state.visual, base):bisect_left(state.visual, committed)])
            excluded = visual_set if self.borrow_visual else set()
            text = torch.tensor([i for i in range(base, committed) if i not in excluded], device=device, dtype=torch.long)
            take = text - base + start
            context = target_hidden_states.index_select(0, take).unsqueeze(0)
            context_axes = target_positions.index_select(-1, take)
            delta = mrope_deltas[request_ids[row]] if mrope_deltas is not None else None
            if delta is None:
                query_axes = target_positions[:, stop - 1:stop] + 1 + offsets
            else:
                query_axes = (committed + delta + offsets).unsqueeze(0).expand(3, -1)
            positions = torch.cat((text, committed + offsets)).unsqueeze(0)
            axes = torch.cat((context_axes, query_axes), dim=-1).unsqueeze(1)
            noise_ids = torch.full((1, block), self.draft.mask_token_id, dtype=torch.long, device=device)
            # During a discarded prefill chunk the engine may supply a padding
            # anchor. The text part is still valid and must enter the cache.
            noise_ids[0, 0] = anchors[row].clamp_min(0)
            view = {"borrowed_visual_kv": NativeVisualRound(bound.pages, bound.slots[row:row + 1])} if bound else {}
            output = self.draft(
                position_ids=positions, multimodal_position_ids=axes,
                noise_embedding=self.embed_tokens(noise_ids), target_hidden=context,
                past_key_values=state.cache, use_cache=True,
                **view,
            )
            state.truncate(committed)
            self.committed_visual_rows += bisect_left(state.visual, committed) - bisect_left(state.visual, base)
            pending.append((row, output[0, 1:]))
            if len(pending) == self.draft_head_batch_size:
                self._score_head(pending, proposals)
                pending.clear()
        if pending:
            self._score_head(pending, proposals)
        self.proposal_batches += 1
        self.proposal_requests += sum(value is not None for value in proposals)
        text_rows = sum(state.text_length(state.prefix) for state in self._states.values())
        self.peak_private_text_rows = max(self.peak_private_text_rows, text_rows)
        if not self.borrow_visual:
            self.peak_private_visual_rows = max(
                self.peak_private_visual_rows, sum(state.prefix for state in self._states.values()) - text_rows,
            )
        if any(value is None for value in proposals):
            # vLLM's synchronous scheduler accepts ragged host proposals.
            # An empty row uses native AR until a fresh prefill restores it.
            return [value.tolist() if value is not None else [] for value in proposals]
        return torch.stack(proposals)


def _options(config):
    return (getattr(config, "dflash_config", None) or {}).get(_MARKER)


def _visual_rows_from_prompt(request) -> tuple[int, ...]:
    return tuple(sorted(
        token for feature in request.mm_features
        for start, end in feature.mm_position.extract_embeds_range()
        for token in range(start, end + 1)
    ))


class _VisualDFlashMixin:
    """Preserve the native DFlash sampler and target cache owner."""

    def __init__(self, vllm_config, device, runner=None):
        self._visual_options = _options(vllm_config.speculative_config.draft_model_config.hf_config)
        if self._visual_options is not None:
            parallel = vllm_config.parallel_config
            if (
                device.type != "cuda" or runner is None
                or (parallel.tensor_parallel_size, parallel.pipeline_parallel_size, parallel.data_parallel_size) != (1, 1, 1)
                or parallel.use_ubatching
                or vllm_config.scheduler_config.async_scheduling
                or getattr(vllm_config, "kv_transfer_config", None) is not None
                or vllm_config.cache_config.enable_prefix_caching
                or vllm_config.model_config.hf_config.model_type != "qwen3_vl"
                or vllm_config.model_config.quantization is not None
                or vllm_config.speculative_config.disable_padded_drafter_batch
            ):
                raise ValueError(
                    "Vela visual DFlash uses a single dense CUDA Qwen3-VL worker, "
                    "unquantized weights, synchronous scheduling, padded target inputs "
                    "and local uncached prefill."
                )
            # The pinned base uses the runner during initialization without retaining it.
            self._visual_runner = runner
        super().__init__(vllm_config, device, runner=runner)

    def _raise_if_mrope(self):
        if self._visual_options is None:
            return super()._raise_if_mrope()

    def load_model(self, target_model):
        if self._visual_options is None:
            return super().load_model(target_model)
        from ..dflash.factory import load_checkpoint

        options = self._visual_options
        checkpoint = Path(options["checkpoint"])
        if sha256_file(checkpoint) != options["checkpoint_sha256"]:
            raise ValueError("The native visual draft checkpoint content changed.")
        draft, payload = load_checkpoint(checkpoint)
        native_config = self.draft_model_config.hf_config
        target_config = self.vllm_config.model_config.hf_config
        target_text = target_config.text_config
        target_rope = target_text.rope_parameters
        draft_rope = draft.config.rope_parameters
        draft_spatial = draft.config.dflash_config
        if (
            payload.get("algorithm", "dflash") != "dflash"
            or draft.block_size != self.num_speculative_tokens + 1
            or tuple(draft.target_layer_ids) != tuple(native_config.dflash_config["target_layer_ids"])
            or draft.config.vocab_size != target_config.text_config.vocab_size
            or draft.fc.in_features != target_text.hidden_size * len(draft.target_layer_ids)
            or draft.config.head_dim != target_text.head_dim
            or draft.config.num_attention_heads % target_text.num_key_value_heads
            or max((*draft.target_layer_ids, *options["target_layers"])) >= target_text.num_hidden_layers
            or not draft.spatial_rope_enabled or draft.spatial_rope_mode != "replace"
            or target_rope.get("rope_type") != "default" or draft_rope.get("rope_type") != "default"
            or target_rope.get("rope_theta") != draft_rope.get("rope_theta")
            or target_rope.get("mrope_section") != draft_spatial.get("spatial_rope_sections")
            or target_rope.get("mrope_interleaved") != draft_spatial.get("spatial_rope_interleaved")
            or draft.sample_from_anchor or draft.inference_in_block_causal
            or draft.projector_type is not None or draft.visual_conditioning_enabled
        ):
            raise ValueError("The Vela native worker requires a matching bidirectional spatial DFlash checkpoint.")
        self.model = draft.to(device=self.device, dtype=self.dtype).eval()
        self.model.config._attn_implementation = "sdpa"
        language = target_model.get_language_model()
        self._visual_draft = CompactTextDraft(
            self.model, language.embed_input_ids, language.compute_logits,
            image_token_id=target_config.image_token_id, visual_budget=options["visual_budget"],
            video_token_id=getattr(target_config, "video_token_id", None),
            borrow_visual=options.get("representation", "borrowed") == "borrowed",
            draft_head_batch_size=options.get("draft_head_batch_size", 1),
        )
        self._draft_attn_layer_names = set()
        self.supports_mm_inputs = False
        layer_map = self.compilation_config.static_forward_context
        self._visual_layer_names = []
        for layer in options["target_layers"]:
            suffix = f"language_model.model.layers.{layer}.self_attn.attn"
            selected = [name for name in layer_map if name.endswith(suffix)]
            if len(selected) != 1:
                raise ValueError(f"Cannot resolve target FlashAttention layer {layer}.")
            native = layer_map[selected[0]]
            if native.get_attn_backend().get_name() != "FLASH_ATTN":
                raise ValueError("Vela visual DFlash requires the native FLASH_ATTN cache layout.")
            self._visual_layer_names.append(selected[0])

    def initialize_attn_backend(self, kv_cache_config, kernel_block_sizes=None):
        if self._visual_options is None:
            return super().initialize_attn_backend(kv_cache_config, kernel_block_sizes)
        selected = set(self._visual_layer_names)
        groups = [i for i, spec in enumerate(kv_cache_config.kv_cache_groups) if selected <= set(spec.layer_names)]
        if len(groups) != 1:
            raise ValueError("The borrowed target layers must belong to one native KV group.")
        # The runner routes the current target metadata using this group index.
        self.kv_cache_gid = groups[0]

    def dummy_run(self, num_tokens, use_cudagraphs=True, is_graph_capturing=False, slot_mappings=None):
        if self._visual_options is None:
            return super().dummy_run(num_tokens, use_cudagraphs, is_graph_capturing, slot_mappings)
        if is_graph_capturing:
            return
        cfg = self.model.config
        # The runtime allocator must leave room for the per-request text KV
        # and one expanding request's old and new buffers during a forward.
        rows = (self.max_batch_size + 2) * (self.max_model_len + self.model.block_size)
        elements = rows * 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim
        if self._visual_draft.draft_head_batch_size > 1:
            batch_size = min(self._visual_draft.draft_head_batch_size, self.max_batch_size)
            head_rows = batch_size * (self.model.block_size - 1)
            # Allow two FP32 buffers each for logits and staged/concatenated hidden rows.
            head_bytes = 2 * torch.float32.itemsize * head_rows * (cfg.vocab_size + cfg.hidden_size)
            elements += head_bytes // self.dtype.itemsize
        torch.empty(elements, dtype=self.dtype, device=self.device)

    def propose(
        self, target_token_ids, target_positions, target_hidden_states, next_token_ids,
        token_indices_to_sample, common_attn_metadata, sampling_metadata, mm_embed_inputs=None,
        num_rejected_tokens_gpu=None, slot_mappings=None,
    ):
        if self._visual_options is None:
            return super().propose(
                target_token_ids, target_positions, target_hidden_states, next_token_ids,
                token_indices_to_sample, common_attn_metadata, sampling_metadata, mm_embed_inputs,
                num_rejected_tokens_gpu, slot_mappings,
            )
        if not sampling_metadata.all_greedy:
            raise ValueError("The native visual DFlash worker currently requires greedy sampling.")
        self._last_draft_probs = None
        runner = self._visual_runner
        active = runner.input_batch.req_ids
        requests = runner.requests
        prompts = {req: state.prompt_token_ids for req, state in requests.items()}
        if any(prompts[req] is None for req in active):
            raise ValueError("The native visual worker requires prompt token IDs for the active requests.")
        layers = self.compilation_config.static_forward_context
        return self._visual_draft.propose(
            active, prompts, next_token_ids, common_attn_metadata,
            runner.input_batch.block_table[self.kv_cache_gid],
            [layers[name].kv_cache for name in self._visual_layer_names],
            target_positions, target_hidden_states, num_rejected_tokens=num_rejected_tokens_gpu,
            skip_missing_prefix=True,
            visual_rows={req: _visual_rows_from_prompt(requests[req]) for req in active},
            mrope_deltas={req: requests[req].mrope_position_delta for req in active},
        )


def register() -> None:
    """Install the pinned worker mixin via the vLLM general plugin entry point."""
    if os.environ.get("VELADRAFT_VLLM_VISUAL") != "1":
        return
    import vllm
    from vllm.v1.spec_decode import dflash, llm_base_proposer
    from vllm.v1.worker import gpu_model_runner

    if vllm.__version__ != _PINNED_VERSION:
        raise RuntimeError(f"The Vela visual worker pins vLLM {_PINNED_VERSION}.")
    bindings = (
        (gpu_model_runner, _PINNED_WORKER),
        (dflash, _PINNED_DFLASH),
        (llm_base_proposer, _PINNED_BASE),
    )
    for module, expected in bindings:
        if sha256_file(module.__file__) != expected:
            raise RuntimeError(f"vLLM source differs from the Vela worker binding: {module.__name__}")
    base = gpu_model_runner.DFlashProposer
    if issubclass(base, _VisualDFlashMixin):
        return

    class VelaVisualDFlashProposer(_VisualDFlashMixin, base):
        pass

    gpu_model_runner.DFlashProposer = VelaVisualDFlashProposer
    update_states = gpu_model_runner.GPUModelRunner._update_states

    @wraps(update_states)
    def update_with_release(runner, scheduler_output):
        core = getattr(getattr(runner, "drafter", None), "_visual_draft", None)
        if core is not None:
            core.release(scheduler_output.finished_req_ids)
            core.release(scheduler_output.preempted_req_ids or ())
            core.release(scheduler_output.scheduled_cached_reqs.resumed_req_ids)
        return update_states(runner, scheduler_output)

    gpu_model_runner.GPUModelRunner._update_states = update_with_release


class NativeVisualWorkerStats:
    """Read-only vLLM collective-RPC extension for smoke and profiling reports."""

    def vela_visual_stats(self):
        runner = self.model_runner
        core = getattr(getattr(runner, "drafter", None), "_visual_draft", None)
        cache_config = runner.kv_cache_config
        return {
            "active": core is not None,
            "draft": core.cache_stats() if core is not None else None,
            "native_kv_blocks": cache_config.num_blocks,
            "native_kv_groups": [list(group.layer_names) for group in cache_config.kv_cache_groups],
        }


def prepare(checkpoint: Path, out: Path, target_layers: list[int], visual_budget: int,
            representation="borrowed", draft_head_batch_size: int = 1) -> None:
    """Create native dispatch metadata while keeping the original draft weights."""
    if type(draft_head_batch_size) is not int or draft_head_batch_size < 1:
        raise ValueError("The draft head batch size must be a positive integer.")
    checkpoint = checkpoint.resolve()
    payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if payload.get("format") != "vlm-dflash-ckpt-v1" or payload.get("algorithm", "dflash") != "dflash":
        raise ValueError("Select a VelaDraft DFlash checkpoint.")
    config = payload["draft_config"]
    settings = config["dflash_config"]
    layers = config["num_hidden_layers"]
    if (
        len(target_layers) != layers or min(target_layers, default=-1) < 0 or visual_budget < 1
        or representation not in {"borrowed", "projected"}
        or not settings.get("spatial_rope_enabled") or settings.get("spatial_rope_mode") != "replace"
        or sorted(set(settings["target_layer_ids"])) != settings["target_layer_ids"]
    ):
        raise ValueError("Supply one target layer per draft layer and a positive visual budget for spatial DFlash.")
    config["architectures"] = ["DFlashDraftModel"]
    config["model_type"] = "qwen3"
    config["rope_parameters"]["mrope_section"] = settings["spatial_rope_sections"]
    config["rope_parameters"]["mrope_interleaved"] = settings["spatial_rope_interleaved"]
    settings[_MARKER] = {
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
        "target_layers": target_layers, "visual_budget": visual_budget, "representation": representation,
    }
    if draft_head_batch_size > 1:
        settings[_MARKER]["draft_head_batch_size"] = draft_head_batch_size
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Prepare Vela native vLLM visual DFlash dispatch metadata.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-layers", type=int, nargs="+", required=True)
    parser.add_argument("--visual-budget", type=int, default=128)
    parser.add_argument("--representation", choices=("borrowed", "projected"), default="borrowed")
    parser.add_argument("--draft-head-batch-size", type=int, default=1,
                        help="Maximum requests per draft vocabulary-head call. Defaults to %(default)s.")
    args = parser.parse_args()
    prepare(args.checkpoint, args.out, args.target_layers, args.visual_budget, args.representation,
            draft_head_batch_size=args.draft_head_batch_size)


if __name__ == "__main__":
    main()
