"""CUDA implementation loaded only for the Sprint 9A measurement commands."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
import inspect
import math
import os
from pathlib import Path

import torch
import triton

from scripts.velaserve_suite.a800_kernels import ATOL, DIM, KVH, PAGE, QH, attention_timing, timing
from scripts.velaserve_suite.campaign import _file_digest


DEVICE = "cuda:0"
SCALE = DIM**-0.5


def _device_tensor(shape, dtype=torch.bfloat16):
    return torch.empty(shape, device=DEVICE, dtype=dtype)


def _int_range(end, step=1):
    return torch.arange(0, end, step, device=DEVICE, dtype=torch.int32)


def _random(shape, generator):
    return _device_tensor(shape).normal_(generator=generator)


def _measure(operations, warmup, samples, *, reset_outputs=None):
    """Time single graph replays. Reverse operator order on alternating trials."""
    graphs = {}
    for name, operation in operations.items():
        try:
            for _ in range(warmup):
                operation()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                operation()
            for _ in range(warmup):
                graph.replay()
            torch.cuda.synchronize()
            graphs[name] = graph
        except Exception as exc:
            raise RuntimeError(f"{name} CUDA warmup or graph capture failed: {exc}") from exc

    events = [{name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
               for name in graphs} for _ in range(samples)]
    if reset_outputs is not None:
        reset_outputs()
    for trial, pairs in enumerate(events):
        for name in (graphs if trial % 2 == 0 else reversed(graphs)):
            start, end = pairs[name]
            start.record()
            graphs[name].replay()
            end.record()
    torch.cuda.synchronize()
    return {name: [trial[name][0].elapsed_time(trial[name][1]) * 1000 for trial in events] for name in graphs}


@dataclass
class AttentionInput:
    length: int
    batch: int
    width: int
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    qo: torch.Tensor
    seqused_k: torch.Tensor
    page_table: torch.Tensor

    @property
    def stride(self):
        return self.page_table.shape[1] * PAGE


def _attention_input(case, seed):
    length, batch, width = (case[k] for k in ("length_prefix", "batch", "width"))
    tokens = length + width
    pages = (tokens + PAGE - 1) // PAGE
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    k = _random((batch * pages, PAGE, KVH, DIM), generator)
    v = _random(k.shape, generator)
    q = _random((batch * width, QH, DIM), generator)
    return AttentionInput(
        length, batch, width, q, k, v, _int_range((batch + 1) * width, width),
        torch.full((batch,), tokens, device=DEVICE, dtype=torch.int32),
        _int_range(batch * pages).view(batch, pages),
    )


def _reference(data):
    """FP32 causal GQA. Row zero is also the one-row decode reference."""
    q, k, v = data.q, data.k.flatten(0, 1), data.v.flatten(0, 1)
    width, group = data.width, QH // KVH
    positions = _int_range(data.length + width)
    row_limits = data.length + _int_range(width * group) // group
    future = positions[None, :] > row_limits[:, None]
    refs = []
    for request in range(data.batch):
        start = request * data.stride
        stop = start + data.length + width
        keys = k[start:stop].transpose(0, 1).float()
        values = v[start:stop].transpose(0, 1).float()
        query = q[request * width:(request + 1) * width].float()
        query = query.view(width, KVH, group, DIM).permute(1, 0, 2, 3).reshape(KVH, width * group, DIM)
        logits = (query @ keys.transpose(1, 2)).mul_(SCALE).masked_fill_(future, -math.inf)
        out = logits.softmax(dim=-1) @ values
        refs.append(out.view(KVH, width, group, DIM).transpose(0, 1).reshape(width, QH, DIM))
    return torch.cat(refs)


@dataclass
class AttentionOperator:
    launch: Callable[[], None]
    out: torch.Tensor
    width: int
    details: dict


def _sglang_operations(ops, data, sm_count, max_ar_splits):
    q, k, v, qo = data.q, data.k.flatten(0, 1), data.v.flatten(0, 1), data.qo
    length, batch, width = data.length, data.batch, data.width
    offsets = _int_range(batch)[:, None] * data.stride
    prefix = _int_range((batch + 1) * length, length)
    prefix_indices = (offsets + _int_range(length)).flatten()
    suffix = (offsets + length + _int_range(width)).flatten()
    k_extend, v_extend = k.index_select(0, suffix), v.index_select(0, suffix)

    config = ops["choose_launch"](batch, KVH, length + width, sm_count, QH // KVH, width)
    scratch = ops["VerifyScratch"]()
    verify_output = torch.empty_like(q)

    def verify():
        ops["verify"](q, k, v, verify_output, qo, prefix, prefix_indices, max_width=width,
                      max_kv_len=length + width, page_size=PAGE, kv_layout="nhd", k_extend=k_extend,
                      v_extend=v_extend, config=config, scratch=scratch)

    decode_width = 1
    decode_length = length + decode_width
    decode_q = q[::width].contiguous()
    decode_output = torch.empty_like(decode_q)
    decode_ptr = _int_range((batch + 1) * decode_length, decode_length)
    decode_indices = (offsets + _int_range(decode_length)).flatten()
    splits = torch.full((batch,), max_ar_splits, dtype=torch.int32, device=DEVICE)
    ops["kv_splits"][(1,)](splits, torch.full_like(splits, decode_length), batch, 1, QH, KVH,
                          max_ar_splits, sm_count, MAX_NUM_SEQ=256)
    logits = _device_tensor((batch, QH, max_ar_splits, DIM), torch.float32)
    lse = _device_tensor((batch, QH, max_ar_splits), torch.float32)

    def decode():
        ops["decode"](decode_q, k, v, decode_output, decode_ptr, decode_indices, logits, lse, splits,
                      max_ar_splits, SCALE, 1.0, 1.0)

    extend_output = torch.empty_like(q)

    def extend():
        ops["extend"](q, k_extend, v_extend, extend_output, k, v, qo, prefix, prefix_indices,
                      None, True, None, width, 1.0, 1.0, SCALE)

    prefill_output = torch.empty_like(q)
    workspace = _device_tensor((128 * 1024**2,), torch.uint8)
    pages = data.page_table.shape[1]
    page_ptr = _int_range((batch + 1) * pages, pages)
    last = torch.full_like(data.seqused_k, (length + width - 1) % PAGE + 1)
    try:
        flashinfer = ops["flashinfer"](workspace, "NHD", backend="fa2")
        flashinfer.plan(qo, page_ptr, data.page_table.flatten(), last, QH, KVH, DIM, PAGE,
                        causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, sm_scale=SCALE)
    except Exception as exc:
        raise RuntimeError(f"flashinfer_prefill_fa2 planning failed: {exc}") from exc

    def prefill():
        flashinfer.run(q, (data.k, data.v), out=prefill_output)

    return {
        "velaverify": AttentionOperator(verify, verify_output, width,
                                       {**asdict(config), "bm": config.bm or max(16, triton.next_power_of_2(width * QH // KVH))}),
        "sglang_triton_decode": AttentionOperator(decode, decode_output, decode_width,
                                                  {"kv_splits": splits.tolist(), "max_kv_splits": max_ar_splits}),
        "sglang_triton_extend": AttentionOperator(extend, extend_output, width, {}),
        "flashinfer_prefill_fa2": AttentionOperator(prefill, prefill_output, width, {"backend": "fa2"}),
    }


def _vllm_operations(ops, data):
    output = torch.empty_like(data.q)

    def launch():
        ops["fa2"](data.q, data.k, data.v, max_seqlen_q=data.width, cu_seqlens_q=data.qo,
                   max_seqlen_k=data.length + data.width, seqused_k=data.seqused_k,
                   block_table=data.page_table, causal=True, softmax_scale=SCALE, fa_version=2, out=output)

    return {"vllm_fa2_paged_varlen": AttentionOperator(launch, output, data.width, {"fa_version": 2})}


def _attention_precision(output, expected):
    actual = output.float()
    max_error = (actual - expected).abs().max().item()
    rounded_error = (actual - expected.to(torch.bfloat16).float()).abs().max().item()
    return {
        "max_abs_error": max_error if math.isfinite(max_error) else None,
        "max_abs_error_vs_bf16_round": rounded_error if math.isfinite(rounded_error) else None,
        "precision_pass": math.isfinite(max_error) and math.isfinite(rounded_error) and max_error < ATOL,
    }


def _attention_case(case, plan, ops, sm_count):
    data = _attention_input(case, plan["seed"])
    expected = _reference(data)
    if plan["kind"] == "sglang":
        operations = _sglang_operations(ops, data, sm_count, plan["ar_max_kv_splits"])
    else:
        operations = _vllm_operations(ops, data)
    def reset_outputs():
        # Validate that timed replays write every output, even when warmup wrote correctly.
        for op in operations.values():
            op.out.fill_(math.nan)

    samples = _measure({name: op.launch for name, op in operations.items()}, plan["warmup"], plan["samples"],
                       reset_outputs=reset_outputs)
    kernels = {}
    for name, op in operations.items():
        reference = expected if op.width == data.width else expected[::data.width]
        kernels[name] = {
            **attention_timing(samples[name], length=data.length, batch=data.batch, width=op.width,
                               bandwidth=plan["bandwidth_gb_s"]),
            **_attention_precision(op.out, reference), "width": op.width, **op.details,
        }
    failed = [name for name, stats in kernels.items() if not stats["precision_pass"]]
    if failed:
        return {"kernels": kernels, "status": "error",
                "error": f"FP32 reference comparison failed for {', '.join(failed)} at max abs error < {ATOL:g}."}
    result = {"kernels": kernels}
    if plan["kind"] == "sglang":
        verify = kernels["velaverify"]["median_us"]
        result["velaverify_latency_ratio"] = {
            name: verify / stats["median_us"] for name, stats in kernels.items() if name != "velaverify"
        }
    return result


def _envelope_case(case, plan, ops):
    layout, physical, logical, count = (case[k] for k in ("layout", "physical_page_size", "logical_page_size", "rows"))
    size = (count + physical - 1) // physical * physical
    generator = torch.Generator(device=DEVICE).manual_seed(plan["seed"])
    storage = _random((size + physical, KVH, DIM), generator)
    if layout == "hnd":
        storage = storage.unflatten(0, (-1, physical)).transpose(1, 2).contiguous()
    pages = ops["pages"](storage, layout, size, physical)
    slots = torch.randperm(size, device=DEVICE, generator=generator)[:count] + physical
    chunks = slots.split(plan["gather_chunk_rows"])
    positions = torch.arange(count, device=DEVICE, dtype=torch.long)
    sink_tokens = plan["sink_tokens"]

    def reference():
        keys = (pages[part // physical, part % physical] for part in chunks)
        return ops["summary"].from_key_chunks(keys, positions, page_size=logical, sink_tokens=sink_tokens)

    def fused():
        return ops["envelopes"](pages, slots, page_size=logical, sink_tokens=sink_tokens)

    expected, (low, high) = reference(), fused()
    exact = torch.equal(low, expected.minimum) and torch.equal(high, expected.maximum)
    errors = ((low.float() - expected.minimum.float()).abs().max().item(),
              (high.float() - expected.maximum.float()).abs().max().item())
    precision = {"max_abs_error": max(errors) if all(map(math.isfinite, errors)) else None, "precision_pass": exact}
    if not exact:
        return {**precision, "status": "error", "error": "Fused and gathered BF16 min/max envelopes differ."}

    samples = _measure({"reference": reference, "fused": fused}, plan["warmup"], plan["samples"])
    timings = {name: timing(points) for name, points in samples.items()}
    ref_us, fused_us = (timings[name]["median_us"] for name in ("reference", "fused"))
    payload = (count - sink_tokens) * KVH * DIM * 2
    return {**precision, "reference_us": ref_us, "fused_us": fused_us, "speedup": ref_us / fused_us,
            "reference_cuda_us": timings["reference"]["cuda_us"], "fused_cuda_us": timings["fused"]["cuda_us"],
            "resident_key_payload_bytes": payload, "hbm_floor_us": payload / (plan["bandwidth_gb_s"] * 1000),
            "reference_effective_gb_s": payload / (ref_us * 1000), "fused_effective_gb_s": payload / (fused_us * 1000)}


def _load_operators(kind):
    if kind == "sglang":
        from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
        from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
        from sglang.kernels.ops.attention.metadata import get_num_kv_splits_triton
        from vlm_dflash.serving._sglang_splitkv_verify import VerifyScratch
        from vlm_dflash.serving._sglang_vela_verify_triton import choose_launch, verify_attention

        return {"verify": verify_attention, "choose_launch": choose_launch, "VerifyScratch": VerifyScratch,
                "decode": decode_attention_fwd, "extend": extend_attention_fwd, "kv_splits": get_num_kv_splits_triton,
                "flashinfer": BatchPrefillWithPagedKVCacheWrapper}
    if kind == "vllm":
        from vllm.vllm_flash_attn import fa_version_unsupported_reason, flash_attn_varlen_func, is_fa_version_supported

        if not is_fa_version_supported(2):
            raise RuntimeError(f"vLLM's CUDA FA2 extension is unavailable: {fa_version_unsupported_reason(2)}")
        return {"fa2": flash_attn_varlen_func}

    from vlm_dflash.page_summary_route import VisualPageSummary
    from vlm_dflash.serving._sglang_visual_route_triton import build_page_envelopes_triton
    from vlm_dflash.serving.native_visual_kv import _sglang_pages

    return {"summary": VisualPageSummary, "envelopes": build_page_envelopes_triton, "pages": _sglang_pages}


def load_benchmark(plan):
    """Resolve the requested live backend and record the exact execution context."""
    kind = plan["kind"]
    packages = {}
    for package, expected in plan["required_packages"].items():
        try:
            installed = version(package)
        except PackageNotFoundError as exc:
            raise RuntimeError(f"Run {kind} with the dedicated {package} {expected} environment.") from exc
        if installed != expected:
            raise RuntimeError(f"Run {kind} with {package} {expected}. Found {installed}.")
        packages[package] = installed
    if kind == "sglang":
        packages["flashinfer_python"] = version("flashinfer-python")
    if torch.version.cuda is None or torch.cuda.device_count() != 1:
        raise RuntimeError("Use CUDA_VISIBLE_DEVICES to select one leased NVIDIA A800 with a CUDA torch build.")
    gpu = torch.cuda.get_device_properties(0)
    if "A800" not in gpu.name or [gpu.major, gpu.minor] != plan["compute_capability"]:
        raise RuntimeError(f"Expected an NVIDIA A800 SM80. Found {gpu.name} SM{gpu.major}{gpu.minor}.")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        raise RuntimeError("Unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE for the FP32 reference.")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False

    try:
        ops = _load_operators(kind)
    except ImportError as exc:
        raise RuntimeError(f"Cannot load the required {kind} operators in this environment: {exc}") from exc
    source_paths = {name: Path(inspect.getfile(op.fn if isinstance(op, triton.runtime.JITFunction) else op))
                    for name, op in ops.items()}
    source_paths.update(cli=Path(__file__).with_name("a800_kernels.py"), runtime=Path(__file__))
    runtime = {
        "gpu": gpu.name, "gpu_uuid": str(gpu.uuid), "total_memory_bytes": gpu.total_memory,
        "sm_count": gpu.multi_processor_count, "torch": str(torch.__version__), "triton": triton.__version__,
        "cuda": torch.version.cuda, "packages": packages,
        "sources_sha256": {name: _file_digest(path) for name, path in source_paths.items()},
        "architecture_settings": {key: os.environ.get(key) for key in (
            "TORCH_CUDA_ARCH_LIST", "FLASHINFER_CUDA_ARCH_LIST", "TRITON_OVERRIDE_ARCH")},
    }

    @torch.inference_mode()
    def evaluate(case):
        if kind == "envelope":
            return _envelope_case(case, plan, ops)
        return _attention_case(case, plan, ops, gpu.multi_processor_count)

    return runtime, evaluate
