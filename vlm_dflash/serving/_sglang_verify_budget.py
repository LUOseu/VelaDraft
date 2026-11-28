"""Compact eager FlashInfer verification for native SGLang DFlash."""

from collections import Counter
from dataclasses import dataclass, replace

import torch


VERIFY_WIDTH_ENV = "VELA_SGLANG_VERIFY_WIDTH_BY_VISUAL"


def _compact_count(value, count):
    return None if value is None else value.new_full((), count)


@dataclass(frozen=True)
class VerificationWidths:
    visual_threshold: int
    shorter: int
    longer: int

    @classmethod
    def parse(cls, value):
        if value is None:
            return None
        try:
            fields = tuple(map(int, value.split(":")))
            if len(fields) != 3 or min(fields) < 0:
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{VERIFY_WIDTH_ENV} expects visual-threshold:short-drafts:long-drafts as nonnegative integers.") from error
        return cls(*fields)

    def widths(self, visual_lengths, block_size):
        if max(self.shorter, self.longer) >= block_size:
            raise ValueError("The draft width must fit in the configured block after its anchor.")
        return tuple(1 + (self.longer if n >= self.visual_threshold else self.shorter) for n in visual_lengths)


@dataclass(frozen=True)
class PackedRows:
    widths: tuple[int, ...]
    block: int
    rows: torch.Tensor
    start: torch.Tensor

    @classmethod
    def make(cls, widths, block, device):
        widths = tuple(widths)
        if not widths or min(widths) < 1 or max(widths) > block:
            raise ValueError("Every verification request needs at least one anchor and at most its block.")
        rows = [row * block + col for row, width in enumerate(widths) for col in range(width)]
        width_tensor = torch.tensor(widths, dtype=torch.long, device=device)
        return cls(widths, block, torch.tensor(rows, dtype=torch.long, device=device), width_tensor.cumsum(0) - width_tensor)

    def restore(self, values):
        if values.size(0) != self.rows.numel():
            raise ValueError("Compact target output has the wrong number of verification rows.")
        target = values.new_zeros((len(self.widths) * self.block, *values.shape[1:]))
        return target.index_copy_(0, self.rows, values)

    def committed_rows(self, lengths):
        return self.start + lengths.long() - 1


def accept_verified_prefix(candidates, target_top1, layout):
    dense = layout.restore(target_top1).view_as(candidates)
    offered = torch.arange(layout.block - 1, device=candidates.device) < candidates.new_tensor(layout.widths)[:, None] - 1
    follows = (dense[:, :-1] == candidates[:, 1:]) & offered
    accepted = follows.long().cumprod(1).sum(1)
    bonus = target_top1.index_select(0, layout.committed_rows(accepted + 1))
    return accepted, bonus


class NativeVerifyBudget:
    def __init__(self, policy):
        self.policy = policy
        self.clear()
        self.compacted_batches = self.mixed_batches = self.fallback_batches = 0
        self.target_rows = self.rectangular_rows = 0
        self.width_histogram = Counter()

    def clear(self):
        self.layout = self.logits = None
        self.last_widths = None

    def stats(self):
        return {
            "compacted_batches": self.compacted_batches, "mixed_batches": self.mixed_batches,
            "fallback_batches": self.fallback_batches, "target_rows": self.target_rows,
            "rectangular_rows": self.rectangular_rows,
            "draft_width_histogram": dict(self.width_histogram),
        }

    def _record(self, widths, block):
        self.last_widths = widths
        self.target_rows += sum(widths)
        self.rectangular_rows += len(widths) * block
        self.width_histogram.update(width - 1 for width in widths)

    def install(self, worker, runner):
        from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

        processor = worker._target_logits_processor
        if processor is None or not processor.defer_verify_gather:
            raise ValueError("Native compact verification requires SGLang's deferred greedy verifier interface.")
        original_forward = runner.forward
        original_is_deferred = processor.is_deferred_shard
        original_argmax = processor.deferred_argmax

        def is_deferred(logits):
            return (self.logits is not None and logits is self.logits) or original_is_deferred(logits)

        def argmax(logits):
            if self.logits is not None and logits is self.logits:
                self.logits = None
                return original_argmax(logits) if original_is_deferred(logits) else logits.argmax(-1)
            return original_argmax(logits)

        def forward(batch, *args, **kwargs):
            schedule = worker._vela_batch
            if schedule is None or not batch.forward_mode.is_target_verify():
                return original_forward(batch, *args, **kwargs)
            if type(runner.attn_backend).__name__ != "FlashInferAttnBackend":
                raise ValueError("Native compact verification requires SGLang FlashInfer attention.")
            block, count = worker.block_size, batch.batch_size
            # Native LoRA metadata is planned against the full block before the
            # target runner is called. Keep these requests on that layout.
            if (any(adapter is not None for adapter in (batch.lora_ids or ()))
                    or not worker._can_skip_verify_logits(schedule, schedule.sampling_info)):
                output = original_forward(batch, *args, **kwargs)
                self.fallback_batches += 1
                self._record((block,) * count, block)
                return output
            widths = self.policy.widths(
                [len(worker._vela_text.requests[req].visual_positions) for req in schedule.reqs], block,
            )
            if len(widths) != count or batch.input_ids.numel() != count * block:
                raise RuntimeError("Native compact verification requires a dense request-major input block.")
            if min(widths) == block:
                output = original_forward(batch, *args, **kwargs)
                self._record(widths, block)
                return output

            layout = PackedRows.make(widths, block, batch.input_ids.device)
            indices = layout.rows
            tokens, positions = batch.input_ids[indices], batch.positions[indices]
            ragged = RaggedVerifyLayout.from_verify_lens(
                verify_lens_cpu=widths, device=tokens.device, grid=(tokens.numel(),),
            )
            spec = replace(batch.spec_info, draft_token=tokens, positions=positions,
                           ragged_verify_layout=ragged, kv_loc_cols=indices)
            compact = replace(
                batch, input_ids=tokens, positions=positions, spec_info=spec,
                mrope_positions=batch.mrope_positions.index_select(-1, indices),
                forward_metadata_ready=False, can_run_decode_cuda_graph=False,
                num_token_non_padded=_compact_count(batch.num_token_non_padded, tokens.numel()),
                global_num_token_non_padded=_compact_count(batch.global_num_token_non_padded, tokens.numel()),
                global_num_token_non_padded_cpu=tokens.numel(),
            )
            batch.kv_loc_plan.bind(compact, runner.kv_index_translator, cols=indices)
            output = original_forward(compact, *args, **kwargs)
            fields = output.logits_output
            if output.can_run_graph or fields.next_token_logits.size(0) != tokens.numel():
                raise RuntimeError("Target returned an unexpected compact verifier output.")
            fields.hidden_states = layout.restore(fields.hidden_states)
            self.layout, self.logits = layout, fields.next_token_logits
            self.compacted_batches += 1
            self.mixed_batches += int(min(widths) != max(widths))
            self._record(widths, block)
            return output

        processor.is_deferred_shard = is_deferred
        processor.deferred_argmax = argmax
        runner.forward = forward
