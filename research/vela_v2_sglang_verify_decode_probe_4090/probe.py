"""Opt-in matched-operand attention replay for the pinned native Triton backend."""

from bisect import bisect_right
from dataclasses import replace
import hashlib
import json
import os

import torch


def matching_row(batch, position, token):
    if batch.positions is None or batch.positions.ndim != 1 or batch.positions.shape != batch.input_ids.shape:
        return None
    matches = ((batch.positions == position) & (batch.input_ids == token)).nonzero().flatten().tolist()
    if len(matches) > 1:
        raise ValueError("The probe token identifies more than one native query row.")
    return matches[0] if matches else None


def causal_slots(meta, batch, row, *, verify):
    kv = meta.kv_indptr.tolist()
    if verify:
        qo = meta.qo_indptr.tolist()
        request = bisect_right(qo, row) - 1
        local_row = row - qo[request]
    else:
        request = row
    prefix = meta.kv_indices[kv[request]:kv[request + 1]]
    if not verify:
        return prefix
    extra = batch.out_cache_loc[qo[request]:row + 1].to(prefix.dtype)
    if meta.custom_mask is not None:
        width = prefix.numel() + qo[request + 1] - qo[request]
        start = int(meta.mask_indptr[request]) + local_row * width
        mask = meta.custom_mask.reshape(-1)[start:start + width].bool()
        count = prefix.numel() + extra.numel()
        if len(mask) != width or not mask[:count].all() or mask[count:].any():
            raise ValueError("The live verifier row has a noncausal mask and cannot use direct decode replay.")
    return torch.cat((prefix, extra))


def tensor_sha256(tensor):
    data = tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def direct_decode(backend, layer, batch, q, slots, decode):
    current = backend.forward_metadata
    lengths = torch.tensor([slots.numel()], dtype=torch.int32, device=q.device)
    splits = torch.empty_like(lengths)
    backend.get_num_kv_splits(splits, lengths)
    shape = (1, layer.tp_q_head_num, backend.max_kv_splits)
    backend.forward_metadata = replace(
        current,
        kv_indptr=torch.tensor([0, slots.numel()], dtype=current.kv_indptr.dtype, device=q.device),
        kv_indices=slots,
        attn_logits=torch.empty((*shape, layer.v_head_dim), dtype=torch.float32, device=q.device),
        attn_lse=torch.empty(shape, dtype=torch.float32, device=q.device),
        num_kv_splits=splits,
    )
    try:
        return decode(backend, q, None, None, layer, batch, save_kv_cache=False)
    finally:
        backend.forward_metadata = current


def install():
    """Patch a research subprocess after plugin discovery, before target initialization."""
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    if getattr(TritonAttnBackend, "_vela_verify_decode_probed", False):
        return
    setting = json.loads(os.environ["VELA_VERIFY_DECODE_PROBE"])
    position, token, mode = setting["query_position"], setting["query_token"], setting["mode"]
    decode = TritonAttnBackend.forward_decode
    extend = TritonAttnBackend.forward_extend

    def observe(original, verify):
        def wrapped(backend, q, k, v, layer, batch, *args, **kwargs):
            output = original(backend, q, k, v, layer, batch, *args, **kwargs)
            if backend.is_draft_runner or (mode == "ar") == verify:
                return output
            if verify and not batch.forward_mode.is_target_verify():
                return output
            row = matching_row(batch, position, token)
            if row is None:
                return output
            if (not backend.enable_deterministic or backend.dcp_size != 1 or backend.use_mla
                    or (layer.sliding_window_size is not None and layer.sliding_window_size >= 0)):
                raise ValueError("The probe requires the pinned deterministic full-attention target setup.")
            slots = causal_slots(backend.forward_metadata, batch, row, verify=verify)
            if slots.numel() != position + 1:
                raise ValueError("The live KV indices do not describe the complete target prefix.")
            selected_q = q[row:row + 1]
            value = output[row:row + 1]
            pool = backend.token_to_kv_pool
            row_info = {
                "mode": mode, "layer": layer.layer_id, "query_position": position,
                "query_token": token, "kv_tokens": slots.numel(), "physical_batch": batch.batch_size,
                "q_sha256": tensor_sha256(selected_q),
                "k_sha256": tensor_sha256(pool.get_key_buffer(layer.layer_id).index_select(0, slots.long())),
                "v_sha256": tensor_sha256(pool.get_value_buffer(layer.layer_id).index_select(0, slots.long())),
                "attention_sha256": tensor_sha256(value),
            }
            if verify:
                replay = direct_decode(backend, layer, batch, selected_q, slots, decode).reshape_as(value)
                error = (replay.float() - value.float()).abs()
                row_info["replay"] = {
                    "sha256": tensor_sha256(replay), "max_abs": float(error.max()),
                    "non_equal": int(torch.count_nonzero(error)), "elements": value.numel(),
                }
                if mode == "replace":
                    value.copy_(replay)
            print("VELA_VERIFY_DECODE_PROBE " + json.dumps(row_info, allow_nan=False), flush=True)
            return output

        return wrapped

    TritonAttnBackend.forward_decode = observe(decode, verify=False)
    TritonAttnBackend.forward_extend = observe(extend, verify=True)
    TritonAttnBackend._vela_verify_decode_probed = True
    print(f"VELA_VERIFY_DECODE_PROBE_INSTALLED {mode}", flush=True)
