"""Collect one untimed native audit arm per process on a frozen image panel."""

from __future__ import annotations

import hashlib
import importlib
import os
from copy import deepcopy
from importlib import metadata
from importlib.util import find_spec
from io import BytesIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from vlm_dflash.eval.native_forensics import (
    ARM_FORMAT,
    MODE_ENGINE,
    input_panel,
    runtime_error,
    sampler_for,
)
from vlm_dflash.eval.native_runtime import (
    metric_delta,
    metrics,
    serialize_generated_logprobs,
)
from vlm_dflash.utils import sha256_file, write_json

_TARGET_PREFIX = "language_model.model.layers."
_DRAFT_PREFIX = "model.layers."
_WORKER = "vlm_dflash.eval.native_forensic_runtime.VerifierAuditWorker"
_TOKENIZER_FILES = ("config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
                    "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt", "chat_template.jinja",
                    "model.safetensors.index.json")


def model_fingerprints(path, *, target=False):
    if not path.is_dir() or not (path / "config.json").is_file():
        raise ValueError(f"Local model directory with config.json required: {path}")
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise ValueError(f"No local safetensors weights in {path}")
    weights = {file.name: sha256_file(file) for file in files}
    if not target:
        return weights
    return {**weights, **{name: sha256_file(path / name) for name in _TOKENIZER_FILES if (path / name).is_file()}}


def vllm_options(value, target, draft, *, mode):
    """Keep the archived P0 request controls; FP32 needs a different attention backend."""
    fp32 = mode == "vllm-fp32"
    backend = "FLEX_ATTENTION" if fp32 else "FLASH_ATTN"
    common = {
        "model": str(target), "dtype": "float32" if fp32 else "bfloat16", "tensor_parallel_size": 1,
        "max_model_len": value["max_model_len"], "max_num_seqs": 1, "enforce_eager": True,
        "enable_prefix_caching": False, "generation_config": "vllm", "disable_log_stats": False,
        "gpu_memory_utilization": value["gpu_memory_utilization"],
        "limit_mm_per_prompt": {"image": value["max_images"], "video": 0}, "mm_processor_cache_gb": 0,
        "mm_processor_kwargs": value["pixels"], "async_scheduling": False,
        "attention_config": {"backend": backend}, "block_size": 16, "worker_extension_cls": _WORKER,
    }
    if fp32:
        # The frozen requests fit the short audit context. Profiling a
        # maximum-resolution synthetic image in FP32 dominates their runtime.
        common["skip_mm_profiling"] = True
    if draft is not None:
        common["speculative_config"] = {
            "model": str(draft), "method": "dflash", "num_speculative_tokens": value["block_size"] - 1,
            "draft_tensor_parallel_size": 1, "attention_backend": backend,
        }
    return common


def _dtype(value):
    return str(value).removeprefix("torch.")


def _regular_attention(context, prefix):
    return {
        name: layer for name, layer in context.items()
        if name.startswith(prefix) and hasattr(layer, "impl") and hasattr(layer, "kv_cache")
    }


def _kv_fingerprints(layers, slots, block_size):
    """Observe selected target KV rows after forward, indexed by absolute cache slots."""
    import torch

    rows = {}
    if not slots or any(slot < 0 for slot in slots):
        return rows
    for name, layer in layers.items():
        cache = layer.kv_cache
        if not isinstance(cache, torch.Tensor) or cache.ndim != 5 or cache.shape[0] != 2 or cache.shape[2] != block_size:
            continue
        indices = torch.tensor(slots, dtype=torch.long, device=cache.device)
        block_ids = indices // block_size
        offsets = indices % block_size
        gathered = cache[:, block_ids, offsets].detach().cpu().contiguous()
        rows[name] = {
            "key_sha256": hashlib.sha256(gathered[0].view(torch.uint8).numpy().tobytes()).hexdigest(),
            "value_sha256": hashlib.sha256(gathered[1].view(torch.uint8).numpy().tobytes()).hexdigest(),
            "dtype": _dtype(cache.dtype),
        }
    return rows


class VerifierAuditWorker:
    """Read-only vLLM worker diagnostics, except for selecting strict FP32 precision."""

    def verifier_audit_runtime(self, fp32):
        import torch
        from vllm import envs

        if fp32:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
        runner = self.model_runner
        config = self.vllm_config
        target_layers = _regular_attention(config.compilation_config.static_forward_context, _TARGET_PREFIX)
        spec = config.speculative_config
        draft_layers = {}
        if spec is not None:
            draft = runner.drafter
            draft_context = draft._create_draft_vllm_config().compilation_config.static_forward_context
            draft_layers = _regular_attention(draft_context, _DRAFT_PREFIX)
        return {
            "target_dtype": _dtype(runner.dtype), "kv_cache_dtype": _dtype(runner.kv_cache_dtype),
            "draft_dtype": _dtype(spec.draft_model_config.dtype) if spec is not None else None,
            "target_attention": sorted({type(layer.impl).__name__ for layer in target_layers.values()}),
            "draft_attention": sorted({type(layer.impl).__name__ for layer in draft_layers.values()}),
            "speculative_tokens": spec.num_speculative_tokens if spec is not None else None,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "batch_invariant": envs.VLLM_BATCH_INVARIANT,
        }

    def verifier_audit_state_start(self, prediction_position):
        from vllm.forward_context import get_forward_context

        runner = self.model_runner
        context = self.vllm_config.compilation_config.static_forward_context
        layers = _regular_attention(context, _TARGET_PREFIX)
        names = sorted(layers, key=lambda name: int(name[len(_TARGET_PREFIX):].split(".")[0]))
        if not names:
            raise RuntimeError("Native target attention layers are unavailable for the state trace.")
        watched = {name: layers[name] for name in dict.fromkeys((names[0], names[-1]))}
        block_size = int(runner.cache_config.block_size)
        forwards = []

        def capture(_module, _args, kwargs, _output):
            attn = get_forward_context().attn_metadata
            entry = attn.get(names[0]) if isinstance(attn, dict) else None
            positions = kwargs.get("positions")
            if entry is None or positions is None or positions.ndim != 2 or len(positions) != 3:
                return
            query_rows = int(entry.query_start_loc[1] - entry.query_start_loc[0])
            sequence_len = int(entry.seq_lens[0])
            logical_start = sequence_len - query_rows
            if not logical_start <= prediction_position < sequence_len:
                return
            block_count = (sequence_len + block_size - 1) // block_size
            block_table = entry.block_table[0, :block_count].tolist()
            slot_mapping = entry.slot_mapping[:query_rows].tolist()
            first_history = max(0, logical_start - block_size)
            history = list(range(first_history, logical_start))
            history_slots = [block_table[idx // block_size] * block_size + idx % block_size for idx in history]
            input_ids = kwargs.get("input_ids")
            if input_ids is None:
                input_ids = runner.input_ids.gpu[:query_rows]
            request = runner.requests.get(runner.input_batch.req_ids[0])
            request_state = {
                "computed_tokens": int(request.num_computed_tokens),
                "committed_output_tokens": len(request.output_token_ids),
                "mrope_position_delta": request.mrope_position_delta,
            } if request is not None else None
            forwards.append({
                "logical_start": logical_start, "mrope_positions": positions[:, :query_rows].tolist(),
                "input_token_ids": input_ids[:query_rows].tolist(),
                "request_before_sampling": request_state,
                "target_kv": {"sequence_len": sequence_len, "block_size": block_size,
                              "block_table": block_table, "write_slots": slot_mapping},
                "cache_contents": {"sampled_history_positions": history, "sampled_history_slots": history_slots,
                                   "sampled_write_slots": slot_mapping,
                                   "first_last_layer_post_forward": _kv_fingerprints(
                                       watched, history_slots + slot_mapping, block_size)},
            })

        self._verifier_audit_forwards = forwards
        self._verifier_audit_hook = runner.model.register_forward_hook(capture, with_kwargs=True)

    def verifier_audit_state_end(self):
        self._verifier_audit_hook.remove()
        return self._verifier_audit_forwards


def _image_inputs(item, images_dir):
    from PIL import Image

    images = []
    for image in item["images"]:
        path = Path(image["path"])
        if images_dir is not None:
            path = images_dir / path.name
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != image["sha256"]:
            raise ValueError(f"Frozen image bytes differ for {item['id']}: {path}")
        with Image.open(BytesIO(contents)) as original:
            images.append(original.convert("RGB"))
    return images


def _health(tokenizer, tokens):
    unknown = getattr(tokenizer, "unk_token_id", None)
    return {
        "unknown_token_id": unknown,
        "unknown_token_offsets": [offset for offset, token in enumerate(tokens) if token == unknown],
        "literal_unk_count": tokenizer.decode(tokens, skip_special_tokens=False).count("<unk>"),
    }


def _import_engine(engine):
    """Import an inference engine with an actionable failure for blocked lanes."""
    try:
        return importlib.import_module(engine)
    except ImportError as error:
        raise RuntimeError(
            f"The {engine} engine cannot be imported ({type(error).__name__}: {error}). "
            "Native audit lanes require a working SGLang/vLLM deployment; on Ascend NPU these engines are "
            "BLOCKED/PENDING under the evaluation protocol, so record the lane as blocked rather than "
            "falling back to another backend."
        ) from error


def _vllm_rows(args, value, items, target, draft, report):
    vllm = _import_engine("vllm")
    LLM, SamplingParams = vllm.LLM, vllm.SamplingParams

    fp32 = args.mode == "vllm-fp32"
    options = vllm_options(value, target, draft, mode=args.mode)
    report["configuration"] = options
    report["common_configuration"] = {key: setting for key, setting in options.items() if key != "speculative_config"}
    engine = LLM(**deepcopy(options))
    runtime, = engine.collective_rpc("verifier_audit_runtime", timeout=90, args=(fp32,))
    report["runtime"] = runtime
    width = value["block_size"] - 1 if draft is not None else None
    if error := runtime_error(args.mode, runtime, width):
        raise RuntimeError(error)
    tokenizer = engine.get_tokenizer()
    sampler = report["sampler"]
    settings = SamplingParams(**sampler)
    score_settings = SamplingParams(**sampler, logprobs=args.trace_top_k) if args.trace_top_k else None

    def generate(prompt, params, with_scores=False):
        output, = engine.generate([prompt], params, use_tqdm=False)
        completion, = output.outputs
        row = {"prompt_ids": list(output.prompt_token_ids), "tokens": list(completion.token_ids),
               "finish_reason": completion.finish_reason, "stop_reason": completion.stop_reason}
        if with_scores:
            row.update(score_kind="native_raw_logprob",
                       scores=serialize_generated_logprobs(row["tokens"], completion.logprobs))
        return row

    for item in items:
        key = item["id"]
        images = _image_inputs(item, args.images_dir)
        try:
            prompt = {"prompt": item["prompt"], "multi_modal_data": {"image": images}}
            before = metrics(engine) if draft is not None else None
            row = generate(prompt, settings)
            native = metric_delta(before, metrics(engine)) if draft is not None else {}
            row.update(id=key, rounds=int(native["rounds"]) if native.get("status") == "complete" else None,
                       native_metrics=native, output_health=_health(tokenizer, row["tokens"]))
            report["samples"].append(row)
            if args.trace_top_k and (not args.trace_id or key in args.trace_id):
                try:
                    if str(engine.llm_engine.model_config.logprobs_mode) != "raw_logprobs":
                        raise RuntimeError("The vLLM trace must expose raw native log probabilities.")
                    row["trace"] = generate(prompt, score_settings, with_scores=True)
                except RuntimeError as error:
                    row["trace_error"] = str(error)
            if key in args.state_at:
                position = len(item["expected_prompt_ids"]) + args.state_at[key] - 1
                try:
                    engine.collective_rpc("verifier_audit_state_start", timeout=90, args=(position,))
                    try:
                        state = generate(prompt, settings)
                    finally:
                        forwards, = engine.collective_rpc("verifier_audit_state_end", timeout=90)
                    row["native_trace"] = {**state, "forwards": forwards}
                except RuntimeError as error:
                    row["native_trace_error"] = str(error)
        finally:
            for image in images:
                image.close()


def _sglang_rows(args, value, items, target, draft, report):
    sglang = _import_engine("sglang")
    GenerateReqInput = _import_engine("sglang.srt.managers.io_struct").GenerateReqInput

    options = {
        "model_path": str(target), "dtype": "bfloat16", "tp_size": 1, "max_running_requests": 1,
        "context_length": value["max_model_len"], "mem_fraction_static": value["gpu_memory_utilization"],
        "disable_radix_cache": True, "disable_overlap_schedule": True, "disable_decode_cuda_graph": True,
        "disable_prefill_cuda_graph": True, "sampling_defaults": "openai", "allow_auto_truncate": False,
        "mm_preprocess_cache_size_mb": 0, "enable_mm_global_cache": False, "enable_prefix_mm_cache": False,
        "limit_mm_data_per_request": {"image": value["max_images"], "video": 0},
        "mm_process_config": {"image": value["pixels"]}, "attention_backend": "triton",
        "enable_deterministic_inference": True, "sampling_backend": "pytorch", "page_size": 16,
        "chunked_prefill_size": -1,
    }
    report["common_configuration"] = options.copy()
    if draft is not None:
        options.update(speculative_algorithm="DFLASH", speculative_draft_model_path=str(draft),
                       speculative_dflash_block_size=value["block_size"])
    report["configuration"] = options
    params = {"temperature": 0, "max_new_tokens": value["max_new_tokens"],
              "stop_token_ids": value["stop_token_ids"], "no_stop_trim": True, "skip_special_tokens": False}
    report["engine_sampler"] = params
    engine = sglang.Engine(**options)
    try:
        info = engine.get_server_info()
        draft_width = info.get("speculative_num_draft_tokens")
        report["runtime"] = {
            "target_dtype": info.get("dtype"), "kv_cache_dtype": info.get("dtype") if info.get("kv_cache_dtype") == "auto"
            else info.get("kv_cache_dtype"),
            "speculative_tokens": draft_width - 1 if type(draft_width) is int else None,
            "enable_deterministic_inference": info.get("enable_deterministic_inference"),
            "attention_backend": info.get("attention_backend"), "sampling_backend": info.get("sampling_backend"),
        }
        width = value["block_size"] - 1 if draft is not None else None
        if error := runtime_error(args.mode, report["runtime"], width):
            raise RuntimeError(error)
        tokenizer = engine.tokenizer_manager.tokenizer

        async def generate(item, images, with_scores=False):
            score_options = {"return_logprob": True, "top_logprobs_num": args.trace_top_k} if with_scores else {}
            request = GenerateReqInput(text=item["prompt"], image_data=images[0] if len(images) == 1 else images,
                                       sampling_params=params, return_prompt_token_ids=True, **score_options)
            stream = engine.tokenizer_manager.generate_request(request, None)
            try:
                output = await anext(stream)
            finally:
                await stream.aclose()
            meta = output["meta_info"]
            prompt_ids = output["prompt_token_ids"]
            if len(prompt_ids) != meta["prompt_tokens"]:
                raise RuntimeError("SGLang did not return the complete expanded prompt IDs.")
            finish = meta["finish_reason"]
            row = {"prompt_ids": prompt_ids, "tokens": output["output_ids"],
                   "finish_reason": finish["type"], "stop_reason": finish.get("matched")}
            if with_scores:
                row.update(score_kind="native_raw_logprob", scores=[
                    [{"token_id": token, "logprob": score if isfinite(score) else None} for score, token, _ in entries]
                    for entries in meta.get("output_top_logprobs", [])
                ])
            return row, meta

        for item in items:
            key = item["id"]
            images = _image_inputs(item, args.images_dir)
            try:
                row, meta = engine.loop.run_until_complete(generate(item, images))
                row.update(id=key, rounds=meta.get("spec_verify_ct"), output_health=_health(tokenizer, row["tokens"]),
                           native_metrics={key: meta[key] for key in (
                               "spec_verify_ct", "spec_num_proposed_drafts", "spec_num_correct_drafts") if key in meta})
                report["samples"].append(row)
                if args.trace_top_k and (not args.trace_id or key in args.trace_id):
                    try:
                        row["trace"], _ = engine.loop.run_until_complete(generate(item, images, with_scores=True))
                    except (RuntimeError, TypeError, ValueError) as error:
                        row["trace_error"] = str(error)
            finally:
                for image in images:
                    image.close()
    finally:
        engine.shutdown()


def _environment(args):
    if args.mode == "sglang-deterministic":
        plugin = "velaserve" if args.draft is not None else ""
        return {
            "SGLANG_PLUGINS": plugin, "SGLANG_SIMULATE_ACC_LEN": "-1",
            "VELA_SGLANG_CAPTURE_ONLY": "1" if plugin and not args.visual_target_layers else "",
            "VELA_SGLANG_TARGET_LAYERS": args.visual_target_layers,
        }
    settings = {
        "VLLM_PLUGINS": "", "VELADRAFT_VLLM_VISUAL": "0", "VLLM_BATCH_INVARIANT": "0",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }
    if args.mode == "vllm-fp32":
        settings.update(VLLM_FLOAT32_MATMUL_PRECISION="highest", NVIDIA_TF32_OVERRIDE="0", TRITON_F32_DEFAULT="ieee")
    return settings


def _engine_sources(engine):
    if engine == "vllm":
        paths = ["v1/worker/gpu_model_runner.py", "model_executor/models/qwen3_vl.py", "v1/spec_decode/dflash.py",
                 "v1/attention/backends/flex_attention.py", "v1/attention/backends/flash_attn.py"]
    else:
        paths = ["srt/entrypoints/engine.py", "srt/managers/tokenizer_manager.py", "srt/speculative/dflash_worker_v2.py"]
    package = find_spec(engine)
    if package is None or package.origin is None:
        raise RuntimeError(
            f"The {engine} engine sources are unavailable, so its native audit lane cannot be audited. "
            "Install the engine or record this lane as BLOCKED (SGLang/vLLM Ascend lanes are PENDING)."
        )
    root = Path(package.origin).parent
    return {name: sha256_file(root / name) for name in paths}


def _sglang_draft(value, draft, target, directory):
    from scripts.p0_competitor_native import engine_draft_config
    from vlm_dflash.utils import read_json

    output = Path(directory)
    config = engine_draft_config(read_json(draft / "config.json"), "vllm", "sglang",
                                 target=str(target), block=value["block_size"])
    write_json(output / "config.json", config)
    for source in (*draft.glob("*.safetensors"), *draft.glob("*.safetensors.index.json")):
        (output / source.name).symlink_to(source)
    return output


def collect(args, value, report):
    engine, pin = MODE_ENGINE[args.mode]
    target = (args.target or Path(value["target"])).resolve()
    draft = args.draft.resolve() if args.draft is not None else None
    items = [item for item in value["items"] if not args.sample_id or item["id"] in args.sample_id]
    keys = {item["id"] for item in items}
    if (set(args.sample_id) | set(args.trace_id) | set(args.state_at)) - keys:
        raise ValueError("A selected request ID is outside this panel or smoke subset.")
    if any(offset >= value["max_new_tokens"] for offset in args.state_at.values()):
        raise ValueError("State trace output offsets must fit the frozen generation budget.")
    environment = _environment(args)
    if engine == "sglang":
        for name in list(os.environ):
            if name.startswith("VELA_SGLANG_"):
                del os.environ[name]
    for key, setting in environment.items():
        if setting is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = setting

    import torch

    report.update(format=ARM_FORMAT, mode=args.mode, engine=engine, arm=args.arm, status="running",
                  panel_sha256=input_panel(value), sampler=sampler_for(value), environment=environment,
                  engine_version=metadata.version(engine), framework={"torch": str(torch.__version__),
                  "cuda": torch.version.cuda}, samples=[])
    if report["engine_version"].split("+", 1)[0] != pin:
        raise ValueError(f"Native audit pins {engine}=={pin}, found {report['engine_version']}.")
    report.update(package_version=report["engine_version"], engine_version=pin)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for native audit collection.")
    report["device"] = {"name": torch.cuda.get_device_name(0), "compute_capability": list(torch.cuda.get_device_capability(0))}
    report["engine_sources"] = _engine_sources(engine)
    report["target_identity"] = model_fingerprints(target, target=True)
    report["draft_weights"] = model_fingerprints(draft) if draft is not None else None
    report["draft_config_sha256"] = sha256_file(draft / "config.json") if draft is not None else None
    if engine == "vllm":
        _vllm_rows(args, value, items, target, draft, report)
    elif draft is not None and args.draft_format == "vllm":
        with TemporaryDirectory(prefix="vela-strict-sglang-") as directory:
            native_draft = _sglang_draft(value, draft, target, directory)
            report["engine_draft_config_sha256"] = sha256_file(native_draft / "config.json")
            _sglang_rows(args, value, items, target, native_draft, report)
    else:
        _sglang_rows(args, value, items, target, draft, report)
    report["status"] = "complete"
