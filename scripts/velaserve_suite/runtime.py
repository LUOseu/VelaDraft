"""Adapters for the pinned native SGLang and vLLM benchmark protocols."""

from __future__ import annotations

import asyncio
from contextlib import aclosing, contextmanager, nullcontext
from functools import partial
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from scripts import benchmark_native_visual_sglang as sgl
from scripts import benchmark_native_visual_vllm_load as vload
from vlm_dflash.eval.native import target_stop_token_ids
from vlm_dflash.eval.native_video import audit_video_tokenization, expected_video_geometry
from vlm_dflash.target.prompts import render_conversation

from scripts.velaserve_suite.native_timing import PREFILL_ENV, TIMING_ENV, read_receipt
from scripts.velaserve_suite.workloads import (
    ANALYTICAL_QUESTIONS, ANALYTICAL_TABLE, RADIX_TABLES, VIDEO_PROMPT, analytical_history, messages, qa_turns,
)


HEIGHT = 256
WIDTH = 512
MIN_PIXELS = 576 * 576
MAX_PIXELS = 1536 * 1024
VISION_IDS = {"image": "<|image_pad|>", "video": "<|video_pad|>"}
ROUTE = "page-summary:32:33:64:8:0.8:cooldown"
GRAPH_SIZES = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)


def prepare_requests(case, assets, processor, *, dialogue_history=()):
    """Return native requests and evidence about the exact admitted prompt."""
    payloads, evidence = [], []
    for idx in range(case.requests):
        if case.modality == "image":
            asset = assets[idx]
            identifier = asset["id"]
            media, media_hash = asset["media"], asset["media_sha256"]
            questions, history, answer, details = [asset["question"]], [], None, {}
        else:
            clip = case.clip_ids[idx % len(case.clip_ids)]
            rows = assets[clip]
            asset = rows[0]
            identifier = f"{clip}:{case.turn or idx + 1}"
            media, media_hash = str(asset["video_path"]), asset["video_sha256"]
            details = {"clip_id": clip, "visual_tokens_expected": case.visual_tokens, "frames": case.frames}
            if case.table == ANALYTICAL_TABLE:
                if case.turn is None:
                    questions, history = [ANALYTICAL_QUESTIONS[idx]], ()
                else:
                    questions, history = ANALYTICAL_QUESTIONS[:case.turn], dialogue_history
                answer = None
            elif case.scenario in ("dialogue", "warm_burst"):
                turns = qa_turns(rows)
                if case.turn is not None:
                    branch = turns[:case.turn]
                    questions = [row["question"] for row in branch]
                    history = [row["answer"] for row in branch[:-1]]
                    selected = branch[-1]
                else:
                    selected = turns[idx]
                    questions, history = [selected["question"]], []
                answer = selected["answer"]
                details["annotation_id"] = selected["annotation_id"]
            else:
                questions, history, answer = [VIDEO_PROMPT], [], None
        chat = render_conversation(processor, messages(case.modality, questions, history), add_generation_prompt=True)
        sentinel = VISION_IDS[case.modality]
        if chat.count(sentinel) != 1:
            raise ValueError(f"Expected exactly one native {case.modality} placeholder in {identifier}.")
        profile = (case.frames, HEIGHT, WIDTH) if case.modality == "video" else (MIN_PIXELS, MAX_PIXELS)
        identity = hashlib.sha256(json.dumps([media_hash, profile], separators=(",", ":")).encode()).hexdigest()
        payloads.append((identifier, {"prompt": chat, "multi_modal_data": {case.modality: media}}))
        history_policy = ("fixed_triton_analytical" if case.table == ANALYTICAL_TABLE else "fixed_official") if history else "none"
        evidence.append({
            "id": identifier, "media_sha256": media_hash, "media_identity": identity, "format": case.modality,
            "prompt_sha256": hashlib.sha256(chat.encode()).hexdigest(),
            "media_prefix_sha256": hashlib.sha256(chat.split(sentinel, 1)[0].encode()).hexdigest(),
            "media": media, "answer": answer, "history_policy": history_policy,
            **details,
        })
    return payloads, evidence


def dimensions(case):
    context = {8192: 12288, 16384: 20480, 32768: 40960, 65536: 81920}
    return context[case.visual_tokens] if case.modality == "video" else 4096


def backend_settings(case, arm, target, checkpoint, projected, maximum, *, roofline_config=None):
    """Resolve native options without instantiating a model or initializing CUDA."""
    apc = case.table in RADIX_TABLES
    graph_sizes = [size for size in GRAPH_SIZES if size <= maximum]
    if arm == "vllm-ar":
        settings = {
            "model": str(target), "dtype": "bfloat16", "tensor_parallel_size": 1,
            "max_model_len": dimensions(case), "max_num_seqs": maximum, "max_num_batched_tokens": 4096,
            "gpu_memory_utilization": 0.72, "enable_prefix_caching": apc,
            "mm_processor_cache_gb": 0, "limit_mm_per_prompt": {"image": int(case.modality == "image"),
                                                                 "video": int(case.modality == "video")},
            "generation_config": "vllm", "enforce_eager": False, "disable_log_stats": False,
            "stream_interval": 1, "enable_log_requests": False,
            "mm_processor_kwargs": {"do_resize": False, "do_sample_frames": False}
            if case.modality == "video" else {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
        }
        if case.modality == "video":
            # vLLM 0.22.1 sizes its encoder cache from the batch-token
            # budget and rejects an indivisible item larger than that cache.
            settings.update(max_num_batched_tokens=max(4096, case.visual_tokens),
                            long_prefill_token_threshold=4096)
        return settings, {}
    arm_name = "borrowed" if arm.startswith("vela-") else "projected" if arm == "projected" else "ar"
    borrowed = arm_name == "borrowed"
    attention = "flashinfer" if arm in ("flashinfer-ar", "vela-flashinfer") else "triton"
    compact = [b for b in graph_sizes if b in (1, 4, 8, 12, 16, 32, 64)]
    controller = borrowed and arm != "vela-no-schedule"
    args = SimpleNamespace(
        target=target, draft=checkpoint if borrowed else projected if arm_name == "projected" else None,
        engine_options=None, arm=arm_name, seed=42, max_model_len=dimensions(case), max_num_seqs=maximum,
        gpu_memory_utilization=0.72, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
        video_mme=True if case.modality == "video" else None,
        video_frames=case.frames, video_height=HEIGHT, video_width=WIDTH,
        target_graph=True, visual_target_layers=None, speculative_tokens=7 if arm_name != "ar" else None,
        verify_calibrated_policy=None, verify_roofline_2d=controller, verify_roofline_2d_config=roofline_config,
        compact_target_graph_batches=compact if controller and attention == "triton" else None,
        visual_route=ROUTE if borrowed and arm != "vela-no-route" else None,
        proposal_graph_batches=graph_sizes if borrowed else None,
        proposal_graph_text=8192 if case.visual_tokens == 65536 else 4096,
        proposal_graph_visual=case.visual_tokens if arm == "vela-no-route" else 2304,
        text_kv_pool_tokens=(16384 if case.visual_tokens == 65536 else 8192) if borrowed else None,
    )
    settings, environment = sgl.engine_configuration(args)
    settings.update(
        attention_backend=attention, page_size=16, disable_radix_cache=not apc,
        disable_prefill_cuda_graph=True, sampling_backend="pytorch",
        cuda_graph_config={"decode": {"backend": "full", "max_bs": maximum, "bs": graph_sizes},
                           "prefill": {"backend": "disabled"}},
    )
    environment.update({
        "VELA_SGLANG_VERIFY_SPLITKV": "0" if arm == "vela-no-verify" else None,
        "VELA_SGLANG_STATIC_ROUTE": "1" if arm == "vela-static" else None,
        "VELA_SGLANG_TEXT_ONLY_PREFILL": "0" if arm == "vela-no-text-prefill" else None,
        "VELA_SGLANG_PREFIX_CACHE_ENTRIES": "16" if apc and borrowed else None,
        "VELA_SGLANG_PREFIX_CACHE_BYTES": "268435456" if apc and borrowed else None,
        "VELA_SGLANG_ROUTE_TRACE": "1" if apc and borrowed else None,
    })
    return settings, environment


@contextmanager
def scope_environment(overrides):
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        for key, value in overrides.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def video_alignment(enabled):
    if not enabled:
        yield
        return
    from sglang.srt.multimodal.processors import qwen_vl
    from sglang.srt.utils import video_decoder

    with patch.object(qwen_vl, "preprocess_video", partial(qwen_vl.preprocess_video, image_factor=32)), \
         patch.object(video_decoder, "_BACKEND", "decord"):
        yield


def read_video(path, frames):
    """Read the same uniform source-frame indices as pinned SGLang's raw loader."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video {path}.")
        size = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0 or size < frames:
            raise ValueError(f"{path} needs at least {frames} timestamped source frames.")
        picked = np.linspace(0, size - 1, num=frames, dtype=np.int64)
        pixels = np.empty((frames, HEIGHT, WIDTH, 3), dtype=np.uint8)
        cursor = -1
        for row, index in enumerate(picked):
            while cursor < index:
                if not cap.grab():
                    raise ValueError(f"{path} ended at frame {cursor}, before selected frame {index}.")
                cursor += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Could not decode selected frame {index} from {path}.")
            resized = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            pixels[row] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return pixels, {
        "fps": fps, "duration": size / fps, "total_num_frames": size, "frames_indices": picked.tolist(),
        "video_backend": "opencv", "do_sample_frames": False,
    }


def prompt_audit(token_ids, vision_id):
    ids = list(token_ids)
    return {"prompt_token_count": len(ids), "native_visual_tokens": ids.count(vision_id),
            "native_prompt_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()}


class AuditedSGLang:
    def __init__(self, engine, geometry, apc):
        self.engine, self.apc = engine, apc
        self.tokenizer_manager = engine.tokenizer_manager
        self.geometry = geometry
        self.media = {}

    async def async_generate(self, *args, **kwargs):
        if self.apc:
            identity = self.media[kwargs["video_data"]]
            # The pinned Qwen-VL processor applies mm_content_hashes to
            # images only. Keep native video hashing and isolate the prefix.
            kwargs["cache_salt"] = identity
        return await self.engine.async_generate(*args, **kwargs)

    async def snapshot(self):
        # Engine.get_server_info drives this same frontend loop synchronously.
        # Query its native scheduler communicator from the active loop instead.
        try:
            states = await self.tokenizer_manager.get_internal_state()
            info = self.engine._scheduler_init_result.scheduler_infos[0]
            return sgl.snapshot_from_server_info({**info, "internal_states": states,
                                                  "startup_time": self.tokenizer_manager.startup_time})
        except Exception as error:
            return {"status": "unavailable", "error": vload.describe_error(error)}

    async def measure(self, sampling, requests, case, timeout):
        self.media = {item["media"]: item["media_identity"] for item in requests[1]}
        audit = audit_video_tokenization(self.tokenizer_manager) if self.geometry is not None else nullcontext({})
        with audit as observed:
            result = await sgl.measure_case(self, sampling, requests[0], case.id, timeout, concurrency=case.concurrency)
        for row in result["requests"]:
            if self.geometry is not None:
                native = observed.pop(row["id"], {})
                row["native_video"] = native
                row["native_visual_tokens"] = native.get("video_tokens")
                row["video_geometry_matches"] = all(native.get(key) == value for key, value in self.geometry.items())
        return result


class AuditedVLLM:
    def __init__(self, engine, materials, case, apc, tokenizer, submissions):
        self.engine, self.case, self.apc = engine, case, apc
        self.materials = materials
        self.media, self.observed, self.submissions = {}, {}, submissions
        self.vision_id = tokenizer.convert_tokens_to_ids(VISION_IDS[case.modality])

    async def generate(self, request, params, request_id):
        prompt = dict(request)
        (modality, media), = prompt["multi_modal_data"].items()
        if modality == "video":
            # Keep native frontend video decoding in the measured request scope.
            rendered = await asyncio.to_thread(read_video, media, self.case.frames)
        else:
            rendered = self.materials[media]
        prompt["multi_modal_data"] = {modality: rendered}
        if self.apc:
            identity = self.media[media]
            prompt.update(multi_modal_uuids={modality: [identity]}, cache_salt=identity)
        async with aclosing(self.engine.generate(prompt, params, request_id)) as stream:
            async for output in stream:
                evidence = self.observed.setdefault(request_id, {})
                if output.prompt_token_ids is not None and "native_prompt_ids_sha256" not in evidence:
                    evidence.update(prompt_audit(output.prompt_token_ids, self.vision_id))
                metrics = getattr(output, "metrics", None)
                if metrics is not None and any(item.token_ids for item in output.outputs):
                    # Copy the mutable RequestStateStats at a token-bearing
                    # output so a later empty finish cannot extend decode.
                    evidence["native_engine_timing"] = {
                        "clock": "vllm_engine_core_monotonic",
                        "scheduled_s": metrics.scheduled_ts,
                        "first_token_s": metrics.first_token_ts,
                        "last_token_s": metrics.last_token_ts,
                    }
                yield output

    async def abort(self, request_id):
        await self.engine.abort(request_id)

    async def snapshot(self):
        cache = self.engine.vllm_config.cache_config
        blocks, block = cache.num_gpu_blocks, cache.block_size
        return {"status": "available", "gpu_kv_blocks": blocks, "kv_page_tokens": block,
                "max_total_num_tokens": blocks * block if blocks is not None else None}

    async def measure(self, sampling, requests, case, timeout):
        self.case = case
        self.media = {item["media"]: item["media_identity"] for item in requests[1]}
        result = await vload.measure_case(self, sampling, requests[0], case.id, timeout,
                                          concurrency=case.concurrency, submissions=self.submissions)
        for row in result["requests"]:
            audit = self.observed.pop(row["id"], {})
            row.update(audit)
            if case.modality == "video":
                row["video_geometry_matches"] = audit.get("native_visual_tokens") == case.visual_tokens
        return result


def finalize_case(result, case, evidence, tokenizer, stop_ids):
    references = {entry["id"]: entry for entry in evidence}
    special = set(tokenizer.all_special_ids)
    tokens, intended, post_stop, cache_hits, quality = [], 0, 0, 0, []
    for row in result["requests"]:
        asset = references[row["session_id"]]
        visible = [token for token in row["tokens"] if token not in special]
        first_stop = next((i for i, token in enumerate(row["tokens"]) if token in stop_ids), None)
        suffix = 0 if first_stop is None else len(row["tokens"]) - first_stop - 1
        text = tokenizer.decode(visible, skip_special_tokens=True)
        prompt_tokens = row.get("prompt_token_count")
        cached = row.get("num_cached_tokens")
        fraction = cached / prompt_tokens if isinstance(cached, int) and prompt_tokens else None
        choice = re.match(r"^\s*(?:[\[(]|\*{1,2})?([A-D])(?=$|[\s.:,\])*-])", text)
        row.update(answer_text=text, content_tokens=len(visible), special_tokens=len(row["tokens"]) - len(visible),
                   post_stop_tokens=suffix, cache_hit_fraction=fraction, workload_evidence=asset)
        if asset["answer"] is not None:
            row["answer_correct"] = bool(choice and choice[1] == asset["answer"])
            quality.append(int(row["answer_correct"]))
        if row["status"] != "completed":
            continue
        tokens.append(len(visible))
        post_stop += suffix
        if case.scenario == "long_response":
            intended += int(96 <= len(visible) <= 128)
        if fraction is not None:
            cache_hits += int(fraction >= .99)
    result.update(workload=case.to_dict())
    result["audit"] = {
        "natural_eos_policy": True, "completed_content_tokens": sum(tokens), "post_stop_tokens": post_stop,
        "terminal_stop_count": sum(row["finish_reason"] == "stop" for row in result["requests"]),
        "terminal_length_count": sum(row["finish_reason"] == "length" for row in result["requests"]),
        "content_token_distribution": vload.latency_stats(tokens),
        "expected_content_tokens": [96, 128] if case.scenario == "long_response" else None,
        "expected_length_count": intended if case.scenario == "long_response" else None,
        "video_geometry_mismatches": sum(row.get("video_geometry_matches") is not True for row in result["requests"]
                                         if case.modality == "video"),
        "cache_target_99pct_count": cache_hits if case.table in RADIX_TABLES else None,
        "official_answers": len(quality), "official_correct": sum(quality),
    }
    return result


def stage_summary(path, rids):
    if path is None or not path.is_file():
        return None, None
    observed = {}
    waiting = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if not set(row["ids"]) & rids:
            continue
        if isinstance(row.get("waiting_requests"), int):
            waiting.append(row["waiting_requests"])
        for phase, milliseconds in row["cuda_event_ms"].items():
            observed.setdefault(phase, []).append(milliseconds)
        observed.setdefault("residual", []).append(row["residual_ms"])
    stages = {key: sum(series) / len(series) for key, series in observed.items()} if observed else None
    return stages, max(waiting, default=None)


def sglang_scheduler(rows, waiting):
    retractions = [row["native_meta"].get("num_retractions") for row in rows]
    return {
        "preemption_events": sum(retractions)
        if retractions and all(type(value) is int and value >= 0 for value in retractions) else None,
        "preemption_source": "sglang_native_request_num_retractions",
        "max_reported_waiting_requests": waiting,
        "waiting_scope": "observed_scheduler_decode_steps" if waiting is not None else "unobserved",
    }


@contextmanager
def vram_probe():
    import pynvml

    pynvml.nvmlInit()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    handle = pynvml.nvmlDeviceGetHandleByIndex(int(visible)) if visible.isdigit() else pynvml.nvmlDeviceGetHandleByUUID(visible)
    event = threading.Event()
    observations = []

    def sample():
        while not event.is_set():
            observations.append(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
            event.wait(0.02)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield observations
    finally:
        event.set()
        thread.join()
        pynvml.nvmlShutdown()


async def measure_cases(adapter, cases, args, processor, assets, report, profile, output, *, trace_context=nullcontext):
    stop = target_stop_token_ids(args.target)
    sampling = profile["sampling"]
    for case in cases:
        if report.get("external_gpu_processes"):
            raise RuntimeError("The benchmark GPU became shared during this profile.")
        history = ()
        if case.table == ANALYTICAL_TABLE:
            reference = args.analytical_cases if args.analytical_reference is not None else report["cases"]
            history = analytical_history(case, reference)
        inputs = prepare_requests(case, assets, processor, dialogue_history=history)
        if isinstance(adapter, AuditedSGLang) and case.modality == "image":
            from PIL import Image

            def image(path):
                if path not in profile["images"]:
                    with Image.open(path) as handle:
                        profile["images"][path] = handle.convert("RGB")
                return profile["images"][path]

            inputs = ([(ident, {**request, "multi_modal_data": {"image": image(request["multi_modal_data"]["image"])}})
                       for ident, request in inputs[0]], inputs[1])
        if not profile["warmed"] and case.table not in RADIX_TABLES:
            warm_case = type(case)("untimed-warmup", case.table, case.modality, case.scenario, 1, 1, case.max_new_tokens,
                                   case.visual_tokens, case.clip_ids, case.turn, case.aperture)
            warmup = await adapter.measure(sampling, (inputs[0][:1], inputs[1][:1]), warm_case, args.timeout)
            if warmup["summary"]["completed"] != 1:
                report["warmup_failure"] = warmup
                raise RuntimeError("Native warmup did not complete. See warmup_failure.")
            profile["warmed"] = True
        before = await adapter.snapshot()
        with vram_probe() as peaks, trace_context() as trace:
            result = await adapter.measure(sampling, inputs, case, args.timeout)
        after = await adapter.snapshot()
        read_receipt(profile.get("native_timing_path"), result["requests"])
        result.update(server_info_before=before, server_info_after=after,
                      kv_pool_slots=after.get("max_total_num_tokens"), peak_vram_bytes=max(peaks, default=None))
        stages, waiting = stage_summary(profile.get("stage_path"), {row["id"] for row in result["requests"]})
        if trace is not None:
            result["scheduler"] = trace.summary()
            queue = [
                (row["engine"]["scheduled_ts"] - row["engine"]["queued_ts"]) * 1000
                for row in result["requests"] if row.get("engine") and row["engine"].get("scheduled_ts")
                and row["engine"].get("queued_ts")
            ]
        else:
            queue = [row["native_meta"].get("queue_time") for row in result["requests"]]
            queue = [q * 1000 for q in queue if isinstance(q, (int, float))]
            result["scheduler"] = sglang_scheduler(result["requests"], waiting)
        result["scheduler"]["queue_time_ms"] = vload.latency_stats(queue)
        result["stage_ms"] = stages
        result["sampling"] = {"temperature": 0.0, "ignore_eos": False, "max_new_tokens": case.max_new_tokens,
                              "stop_token_ids": stop}
        finalize_case(result, case, inputs[1], processor.tokenizer, stop)
        check = result["audit"]
        result["status"] = "complete" if (
            result["summary"]["completed"] == case.requests and not check["video_geometry_mismatches"]
            and not check["post_stop_tokens"]
        ) else "failed"
        report["cases"].append(result)
        sgl.save(output, report)
        if any("abort_error" in row for row in result["requests"]):
            raise RuntimeError("Native abort did not drain. See raw request diagnostics.")


def run_sglang(args, cases, assets, processor, report, output, maximum):
    if version("sglang").split("+")[0] != sgl.SGLANG_VERSION:
        raise RuntimeError(f"The suite requires SGLang {sgl.SGLANG_VERSION}.")
    import sglang

    case = cases[0]
    settings, environment = backend_settings(case, args.arm, args.target, args.checkpoint, args.projected, maximum,
                                             roofline_config=args.roofline_config)
    stage = output.with_name(output.stem + f"-stages-{case.frames or 'image'}.jsonl")
    environment["VELA_PHASE2_STAGE_PATH"] = str(stage) if args.stage_timing else None
    native_timing = stage.with_name(stage.stem + "-native.jsonl") if args.stage_timing else None
    environment[TIMING_ENV] = str(native_timing) if native_timing is not None else None
    environment[PREFILL_ENV] = "1" if native_timing is not None and case.modality == "video" else None
    report["configurations"].append({"frames": case.frames, "engine": settings, "environment": environment})
    mode = case.frames is not None
    with scope_environment(environment), video_alignment(mode):
        engine = sglang.Engine(**settings)
        try:
            adapter = AuditedSGLang(engine, expected_video_geometry(args.target, case.frames, HEIGHT, WIDTH)
                                    if mode else None, case.table in RADIX_TABLES)
            profile = {"sampling": {
                "temperature": 0.0, "top_k": 1, "max_new_tokens": case.max_new_tokens, "ignore_eos": False,
                "stop_token_ids": target_stop_token_ids(args.target), "sampling_seed": 42,
            }, "warmed": False, "images": {}, "stage_path": stage if args.stage_timing else None,
                "native_timing_path": native_timing}
            engine.loop.run_until_complete(measure_cases(adapter, cases, args, processor, assets, report, profile, output))
        finally:
            engine.shutdown()


async def run_vllm(args, cases, assets, processor, report, output, maximum):
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.loggers import StatLoggerBase
    from PIL import Image

    if vllm.__version__ != "0.22.1":
        raise RuntimeError("The suite requires vLLM 0.22.1.")
    case = cases[0]
    settings, environment = backend_settings(case, args.arm, args.target, None, None, maximum)
    report["configurations"].append({"frames": case.frames, "engine": settings, "environment": environment})
    submissions, trace = {}, None

    class ObservedAsyncLLM(AsyncLLM):
        async def add_request(self, request_id, *args, **kwargs):
            collector = await super().add_request(request_id, *args, **kwargs)
            submissions[request_id] = time.perf_counter()
            return collector

    class SchedulerLogger(StatLoggerBase):
        def __init__(self, vllm_config, engine_index=0):
            pass

        def log_engine_initialized(self):
            pass

        def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
            if trace is not None:
                trace.record(scheduler_stats, iteration_stats)

    @contextmanager
    def collect_trace():
        nonlocal trace
        trace = vload.SchedulerTrace()
        try:
            yield trace
        finally:
            trace = None

    materials = {}
    if case.modality == "image":
        for asset in assets:
            with Image.open(asset["media"]) as handle:
                materials[asset["media"]] = handle.convert("RGB")
    engine = ObservedAsyncLLM.from_engine_args(AsyncEngineArgs(**settings), usage_context=UsageContext.LLM_CLASS,
                                                stat_loggers=[SchedulerLogger])
    try:
        await asyncio.wait_for(engine.get_supported_tasks(), timeout=args.timeout)
        adapter = AuditedVLLM(engine, materials, case, case.table in RADIX_TABLES, processor.tokenizer, submissions)
        profile = {"sampling": SamplingParams(
            temperature=0.0, max_tokens=case.max_new_tokens, seed=42,
            ignore_eos=False, stop_token_ids=target_stop_token_ids(args.target), output_kind=RequestOutputKind.DELTA,
        ), "warmed": False}
        await measure_cases(adapter, cases, args, processor, assets, report, profile, output, trace_context=collect_trace)
    finally:
        engine.shutdown(timeout=30)
