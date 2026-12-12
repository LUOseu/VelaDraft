#!/usr/bin/env python3
"""Measure one native SGLang 0.5.23 arm on concurrent image or Video-MME requests."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import sys
import time
from contextlib import ExitStack, aclosing, contextmanager
from copy import deepcopy
from functools import partial
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import benchmark_native_visual_vllm_load as common
from vlm_dflash.eval.native import digest, load_sessions, save, target_stop_token_ids
from vlm_dflash.eval.native_runtime import prepare_visual_requests
from vlm_dflash.eval.native_video import (
    audit_video_tokenization, expected_video_geometry, grade_video_case, prepare_video_requests,
)
from vlm_dflash.eval.video_mme import load_video_mme
from vlm_dflash.serving._sglang_proposal_graph import (
    BATCHES_ENV, DEFAULT_CAPACITY, DEFAULT_TEXT_CAPACITY, TEXT_ENV, VISUAL_ENV,
)
from vlm_dflash.serving._sglang_compact_verify_graph import COMPACT_GRAPH_ENV
from vlm_dflash.serving._sglang_decode_replay import DECODE_REPLAY_ENV
from vlm_dflash.serving._sglang_text_kv_pool import TEXT_KV_POOL_ENV
from vlm_dflash.serving._sglang_verify_budget import (
    VERIFY_CALIBRATION_ENV, VERIFY_ROOFLINE_2D_CONFIG_ENV, VERIFY_ROOFLINE_2D_ENV,
    VERIFY_ROOFLINE_AR_ENV, VERIFY_ROOFLINE_ENTROPY_ENV, VERIFY_ROOFLINE_ENV,
    VERIFY_ROOFLINE_MIXED_EMA_ENV, VERIFY_WIDTH_ENV, VerificationWidths,
)
from vlm_dflash.serving._sglang_visual_route import BACKEND_ENV, ROUTE_ENV, VisualRoute

FORMAT = "veladraft-native-visual-sglang-load-v1"
VIDEO_FORMAT = "veladraft-native-video-sglang-load-v1"
SGLANG_VERSION = "0.5.23"
LAYER_ENV = "VELA_SGLANG_TARGET_LAYERS"
CAPTURE_ENV = "VELA_SGLANG_CAPTURE_ONLY"
ARM_NAMES = {"ar": "native_ar", "projected": "vela_native_projected", "borrowed": "vela_native_borrowed"}
SGLANG_SOURCES = (
    "srt/entrypoints/engine.py", "srt/managers/tokenizer_manager.py",
    "srt/managers/scheduler_components/internal_state.py", "srt/managers/scheduler_components/output_streamer.py",
    "srt/multimodal/processors/qwen_vl.py", "srt/server_args.py", "srt/speculative/dflash_worker_v2.py",
)
META_FIELDS = ("prompt_tokens", "cached_tokens", "completion_tokens", "queue_time", "forward_entry_time")
SPEC_FIELDS = {
    "rounds": "spec_verify_ct", "proposed": "spec_num_proposed_drafts", "accepted": "spec_num_correct_drafts",
}
SERVER_METRICS = (
    "avg_spec_accept_length", "effective_max_running_requests_per_dp", "last_gen_throughput", "memory_usage", "velaserve",
)
workload_cases = common.workload_cases

DEFINITIONS = {
    **common.DEFINITIONS,
    "timing": "Case-relative frontend monotonic seconds. Prompt construction, engine startup and warmup are excluded. Native video preprocessing is included.",
    "submit_s": "Frontend time immediately before awaiting Engine.async_generate. Native multimodal processing and queueing follow.",
    "ttft_ms": "Submit to the first SGLang incremental chunk containing at least one native output ID.",
    "e2e_ms": "Submit to the chunk with a native finish reason, even when that chunk has zero output IDs.",
    "tpot_ms": "(E2E minus TTFT) divided by emitted output IDs minus one for completed requests with at least two IDs.",
    "tokens": "Reconciled native output_ids deltas through SGLang's stop boundary. Chunk token counts partition this array. An abort may replay its last ID, which is preserved in replayed_output_ids when the native cumulative count confirms it.",
    "timeouts": "The request deadline is the benchmark terminal time for timeouts. A chunk received at or after the deadline is retained as post_deadline_chunk.",
    "throughput": "Completed requests or tokens divided by elapsed time through the last benchmark terminal time. Post-deadline abort cleanup is outside this interval.",
    "frontend_enqueued_s": "Unobserved in case-relative clock. Native dispatch-finish timestamps are retained in native_meta when present.",
    "engine_admission": "SGLang forward_entry_time is a native realtime first-forward timestamp. Queue duration is in native_meta.",
    "scheduler": "Native server-info snapshots at case boundaries. Instantaneous snapshots do not describe peak scheduler load.",
    "worker": "The native server-info internal state includes memory usage and aggregate acceptance when available.",
    "speculative": "Sum of native terminal metadata counters for completed requests with all three counters available.",
}


def engine_configuration(args):
    if not args.target.is_dir():
        raise ValueError("--target must be a local model directory")
    options = {
        "model_path": str(args.target.resolve()), "dtype": "bfloat16", "tp_size": 1, "dp_size": 1, "pp_size": 1,
        "context_length": args.max_model_len, "max_running_requests": args.max_num_seqs,
        "mem_fraction_static": args.gpu_memory_utilization, "random_seed": args.seed,
        "disable_radix_cache": True, "disable_overlap_schedule": True,
        "disable_decode_cuda_graph": not args.target_graph, "disable_prefill_cuda_graph": not args.target_graph,
        "enable_metrics": True, "log_level": "info", "log_requests": False, "sampling_defaults": "openai",
        "preferred_sampling_params": None, "incremental_streaming_output": True, "stream_interval": 1,
        "allow_auto_truncate": False, "enable_mm_global_cache": False, "enable_prefix_mm_cache": False,
        "mm_preprocess_cache_size_mb": 0, "limit_mm_data_per_request": {"image": 1, "video": 0, "audio": 0},
        "mm_process_config": {"image": {"min_pixels": args.min_pixels, "max_pixels": args.max_pixels}},
    }
    if args.video_mme is not None:
        profile = getattr(args, "video_frame_profile", None)
        frames = ({"nframes": args.video_frames} if profile is None
                  else {key: profile[key] for key in ("fps", "min_frames", "max_frames")})
        options.update(
            limit_mm_data_per_request={"image": 0, "video": 1, "audio": 0},
            tokenizer_worker_num=1,
            mm_process_config={"video": {
                **frames, "resized_height": args.video_height, "resized_width": args.video_width,
                "do_resize": False,
            }},
        )
    layers = None
    if args.draft is not None:
        config = json.loads((args.draft / "config.json").read_text())
        block = config.get("block_size", config.get("dflash_config", {}).get("block_size"))
        if args.speculative_tokens is not None:
            block = args.speculative_tokens + 1
        if type(block) is not int or block < 2:
            raise ValueError("DFLASH needs a block size with an anchor and at least one proposal")
        options.update(speculative_algorithm="DFLASH", speculative_draft_model_path=str(args.draft.resolve()),
                       speculative_dflash_block_size=block)
        if args.arm == "borrowed":
            mapped = config.get("vela_serve", {}).get("visual_target_layer_ids")
            requested = args.visual_target_layers or os.environ.get(LAYER_ENV)
            try:
                selected = [int(value) for value in requested.split(",")] if requested else mapped
                if not selected or any(type(value) is not int or value < 0 for value in selected):
                    raise ValueError
            except ValueError as error:
                raise ValueError(f"Set {LAYER_ENV} or --visual-target-layers to comma-separated nonnegative IDs") from error
            if mapped is not None and selected != mapped:
                raise ValueError("Borrowed target layers differ from the local draft config")
            layers = ",".join(map(str, selected))
    visual_route = getattr(args, "visual_route", None)
    roofline_2d = getattr(args, "verify_roofline_2d", False)
    roofline_2d_config = getattr(args, "verify_roofline_2d_config", None)
    if (getattr(args, "verify_roofline_ar_fallback", False) or getattr(args, "verify_roofline_mixed_ema", False)
            or roofline_2d
            or (visual_route is not None and VisualRoute.parse(visual_route).uses_query)):
        options["disable_prefill_cuda_graph"] = True
    if args.engine_options is not None:
        overrides = json.loads(args.engine_options.read_text())
        if not isinstance(overrides, dict):
            raise ValueError("--engine-options must contain a JSON object of SGLang Engine options")
        fixed = (options.keys() - {"log_level"}) | {
            "speculative_algorithm", "speculative_draft_model_path", "speculative_num_draft_tokens",
        }
        conflicts = sorted(key for key in overrides.keys() & fixed if overrides[key] != options.get(key))
        if conflicts:
            raise ValueError(f"Use the benchmark flags for controlled options: {', '.join(conflicts)}")
        options.update(overrides)
    capture = os.environ.get(CAPTURE_ENV, "1") if args.arm == "projected" else None
    graph_batches = getattr(args, "proposal_graph_batches", None)
    text_pool = getattr(args, "text_kv_pool_tokens", None)
    ridge = getattr(args, "verify_roofline_ridge_rows", None)
    return options, {
        "SGLANG_PLUGINS": "velaserve", LAYER_ENV: layers, CAPTURE_ENV: capture, "SGLANG_SIMULATE_ACC_LEN": "-1",
        BATCHES_ENV: ",".join(map(str, graph_batches)) if graph_batches else None,
        TEXT_ENV: str(args.proposal_graph_text or DEFAULT_TEXT_CAPACITY) if graph_batches else None,
        VISUAL_ENV: str(args.proposal_graph_visual or DEFAULT_CAPACITY) if graph_batches else None,
        TEXT_KV_POOL_ENV: str(text_pool) if text_pool is not None else None,
        ROUTE_ENV: visual_route,
        BACKEND_ENV: getattr(args, "visual_route_backend", None),
        VERIFY_WIDTH_ENV: getattr(args, "verify_width_by_visual", None),
        VERIFY_CALIBRATION_ENV: str(args.verify_calibrated_policy.resolve()) if getattr(args, "verify_calibrated_policy", None) else None,
        VERIFY_ROOFLINE_ENV: str(ridge) if ridge is not None else None,
        VERIFY_ROOFLINE_2D_ENV: "1" if roofline_2d else None,
        VERIFY_ROOFLINE_2D_CONFIG_ENV: str(roofline_2d_config.resolve()) if roofline_2d_config else None,
        VERIFY_ROOFLINE_AR_ENV: "1" if getattr(args, "verify_roofline_ar_fallback", False) else None,
        VERIFY_ROOFLINE_ENTROPY_ENV: "1" if getattr(args, "verify_roofline_visual_entropy", False) else None,
        VERIFY_ROOFLINE_MIXED_EMA_ENV: "1" if getattr(args, "verify_roofline_mixed_ema", False) else None,
        DECODE_REPLAY_ENV: "1" if getattr(args, "verify_decode_replay", False) else None,
        COMPACT_GRAPH_ENV: ",".join(map(str, args.compact_target_graph_batches))
        if getattr(args, "compact_target_graph_batches", None) else None,
    }


@contextmanager
def video_decoder_context(args, report):
    if args.video_mme is None:
        yield
        return
    from sglang.srt.utils import video_decoder

    backend = video_decoder._BACKEND if args.video_decoder == "auto" else args.video_decoder
    info = {"backend": backend, "version": metadata.version(backend)}
    with ExitStack() as stack:
        stack.enter_context(patch.object(video_decoder, "_BACKEND", backend))
        if backend == "torchcodec" and hasattr(video_decoder, "_cuda_backend_enabled"):
            # TorchCodec's multi-threaded CUDA decode allocates on TokenizerManager's default
            # CUDA allocator outside SGLang's temporary processor pool, retaining tens of GiB
            # alongside the scheduler on long videos. Keep TorchCodec decoding on CPU.
            stack.enter_context(patch.object(video_decoder, "_cuda_backend_enabled", False))
            info["device"] = "cpu"
        if getattr(args, "video_resize_alignment_32", False):
            from sglang.srt.multimodal.processors import qwen_vl

            stack.enter_context(patch.object(
                qwen_vl, "preprocess_video", partial(qwen_vl.preprocess_video, image_factor=32),
            ))
            info["raw_resize_alignment"] = 32
        report["video_decoder"] = info
        yield


def record_chunk(row, chunk, received_s):
    meta = chunk.get("meta_info")
    if not isinstance(meta, dict) or meta.get("id") != row["id"]:
        raise RuntimeError("Native stream request identity changed or was absent")
    row["native_meta"].update(meta)
    visible_text = chunk.get("text")
    if "native_text_parts" in row and isinstance(visible_text, str):
        row["native_text_parts"].append(visible_text)
    ids = chunk.get("output_ids")
    reason = meta.get("finish_reason")
    count = meta.get("completion_tokens")
    event = {"received_s": received_s, "token_count": 0, "native_completion_tokens": count}
    if "output_top_logprobs" in meta:
        event["diagnostic_top_logprobs"] = {
            "output_token_count": meta.get("output_token_logprobs_length", count),
            "values": deepcopy(meta["output_top_logprobs"]),
        }
    row["chunks"].append(event)
    if reason is not None:
        event["native_finish_reason"] = reason
        row["terminal_s"] = received_s
        if not isinstance(reason, dict) or not isinstance(reason.get("type"), str):
            event["unreconciled_output_ids"] = ids
            raise RuntimeError("Native finish_reason must identify a terminal type")
        row.update(finish_reason=reason["type"], stop_reason=reason.get("matched"))
    if not isinstance(ids, list) or any(type(token) is not int for token in ids):
        event["unreconciled_output_ids"] = ids
        raise RuntimeError("Native stream did not supply output_ids as a list of integers")

    accumulated = len(row["tokens"]) + len(ids)
    # The tokenizer abort echo can append the latest ID again, including when
    # it coalesces with still-pending incremental outputs in the same chunk.
    if reason is not None and reason["type"] == "abort" and type(count) is int and count == accumulated - 1 and ids:
        previous_id = ids[-2:-1] if len(ids) > 1 else row["tokens"][-1:]
        if ids[-1:] == previous_id:
            event["replayed_output_ids"] = ids[-1:]
            ids = ids[:-1]
            accumulated -= 1
    if count is not None and (type(count) is not int or count != accumulated):
        event["unreconciled_output_ids"] = ids
        raise RuntimeError("SGLang completion_tokens did not match the incremental output_ids total")
    event["token_count"] = len(ids)
    row["tokens"].extend(ids)


async def drain_abort(engine, request_id):
    # The pinned manager sends AbortReq without waiting for its final response.
    manager = getattr(engine, "tokenizer_manager", None)
    if manager is None or request_id not in manager.rid_to_state:
        return
    manager.abort_request(request_id)
    deadline = time.perf_counter() + 5
    while request_id in manager.rid_to_state:
        if time.perf_counter() >= deadline:
            raise TimeoutError("Native tokenizer still tracks the request after abort")
        await asyncio.sleep(0.01)


async def measure_request(engine, sampling, session, request_id, offered_s, origin, timeout, clock):
    session_id, request = session
    row = {
        "id": request_id, "session_id": session_id, "offered_s": offered_s,
        "submit_s": clock() - origin, "terminal_s": None, "status": None,
        "frontend_enqueued_s": None, "engine": None, "prompt_token_count": None,
        "num_cached_tokens": None, "tokens": [], "chunks": [], "native_meta": {},
        "finish_reason": None, "stop_reason": None,
    }
    deadline = row["submit_s"] + timeout

    async def consume():
        (kind, media), = request["multi_modal_data"].items()
        if kind not in ("image", "video"):
            raise ValueError("Native measurement expects a single image or video payload.")
        if kind == "video":
            row["native_text_parts"] = []
        top_logprobs = request.get("diagnostic_top_logprobs", 0)
        stream = await engine.async_generate(
            prompt=request["prompt"], **{f"{kind}_data": media},
            sampling_params=sampling, rid=request_id, stream=True,
            **({"return_logprob": True, "top_logprobs_num": top_logprobs} if top_logprobs else {}),
        )
        async with aclosing(stream) as outputs:
            async for chunk in outputs:
                received_s = clock() - origin
                if received_s >= deadline:
                    row["post_deadline_chunk"] = {"received_s": received_s, "output": chunk}
                    return
                record_chunk(row, chunk, received_s)
        if row["terminal_s"] is None:
            raise RuntimeError("Native stream ended before a finished output")

    consumer = asyncio.create_task(consume())
    try:
        done, _ = await asyncio.wait({consumer}, timeout=timeout)
        if not done or "post_deadline_chunk" in row:
            row.update(status="timed_out", terminal_s=deadline)
            if not done:
                consumer.cancel()
            outcome, = await asyncio.gather(consumer, return_exceptions=True)
            if isinstance(outcome, Exception):
                row["abort_error"] = common.describe_error(outcome)
        else:
            consumer.result()
            if row["finish_reason"] in common.SUCCESS_REASONS:
                row["status"] = "completed"
            else:
                reason = row["native_meta"]["finish_reason"]
                code = reason.get("status_code")
                rejected = reason["type"] == "abort" and isinstance(code, int) and 400 <= code < 500
                row["status"] = "rejected" if rejected else "failed"
                row["error"] = {"type": "NativeFinishReason", "message": reason.get("message") or str(reason)}
    except Exception as error:  # noqa: BLE001 - Keep backend failures in the raw request trace.
        row["status"] = "rejected" if isinstance(error, ValueError) and not row["chunks"] else "failed"
        row["error"] = common.describe_error(error)
    finally:
        if not consumer.done():
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)
        if row["terminal_s"] is None:
            row["terminal_s"] = clock() - origin
        if row["status"] != "completed":
            try:
                await drain_abort(engine, request_id)
            except Exception as error:  # noqa: BLE001 - Preserve native cancellation diagnostics.
                row["abort_error"] = common.describe_error(error)

    meta = row["native_meta"]
    row.update(prompt_token_count=meta.get("prompt_tokens"), num_cached_tokens=meta.get("cached_tokens"),
               engine={"scheduled_ts": meta.get("forward_entry_time")} if meta.get("forward_entry_time") else None,
               missing_native_meta=[key for key in META_FIELDS if meta.get(key) is None],
               duration_s=row["terminal_s"] - row["submit_s"])
    return row


def summarize(rows):
    result = common.summarize(rows)
    observed = [row["native_meta"] for row in rows if row["status"] == "completed"
                and all(type(row["native_meta"].get(field)) is int for field in SPEC_FIELDS.values())]
    missing = result["completed"] - len(observed)
    speculative = {"status": "unavailable", "observed_requests": len(observed), "missing_requests": missing}
    if observed:
        totals = {name: sum(meta[field] for meta in observed) for name, field in SPEC_FIELDS.items()}
        speculative.update(totals, status="partial" if missing else "complete")
        speculative["acceptance_rate"] = totals["accepted"] / totals["proposed"] if totals["proposed"] else None
    result["speculative"] = speculative
    return result


async def measure_case(engine, sampling, sessions, case_id, timeout, *, concurrency=None, offsets_s=None,
                       clock=time.perf_counter):
    if (concurrency is None) == (offsets_s is None) or not sessions:
        raise ValueError("Supply requests and exactly one closed-loop or open-loop load plan")
    if offsets_s is not None and len(offsets_s) != len(sessions):
        raise ValueError("An open-loop load plan needs an offset for every request")

    origin = clock()
    pending, rows = set(), []
    try:
        for index, session in enumerate(sessions):
            if concurrency is not None and len(pending) == concurrency:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                rows.extend(task.result() for task in done)
            offered_s = clock() - origin if offsets_s is None else offsets_s[index]
            if offsets_s is not None and (delay := origin + offered_s - clock()) > 0:
                await asyncio.sleep(delay)
            pending.add(asyncio.create_task(measure_request(
                engine, sampling, session, f"{case_id}-{index:06d}", offered_s, origin, timeout, clock,
            )))
        rows.extend(await asyncio.gather(*pending))
    finally:
        unfinished = [task for task in pending if not task.done()]
        for task in unfinished:
            task.cancel()
        if unfinished:
            await asyncio.gather(*unfinished, return_exceptions=True)
    rows.sort(key=lambda row: row["id"])
    return {"requests": rows, "summary": summarize(rows)}


def snapshot_from_server_info(info):
    states = [{key: state[key] for key in SERVER_METRICS if key in state} for state in info["internal_states"]]
    snapshot = {key: info.get(key) for key in ("max_total_num_tokens", "max_req_input_len", "startup_time")}
    return {"status": "available", "scheduler_states": states, **snapshot}


def server_snapshot(engine):
    try:
        info = engine.get_server_info()
        return snapshot_from_server_info(info), info
    except Exception as error:  # noqa: BLE001 - Native server info is optional telemetry.
        return {"status": "unavailable", "error": common.describe_error(error)}, {}


def run_sweep(args, report, sessions):
    distribution = metadata.distribution("sglang")
    if distribution.version.split("+", 1)[0] != SGLANG_VERSION:
        raise ValueError(f"This native benchmark pins SGLang {SGLANG_VERSION}")
    plugin_active = args.arm == "borrowed" or report["environment"][CAPTURE_ENV] == "1"
    if plugin_active and not metadata.entry_points(group="sglang.srt.plugins", name="velaserve"):
        raise RuntimeError("Install vlm-dflash in the native SGLang environment to register the VelaServe plugin")
    import sglang
    import torch

    is_video = args.video_mme is not None
    sources = (*SGLANG_SOURCES, "srt/utils/video_decoder.py") if is_video else SGLANG_SOURCES
    if getattr(args, "text_kv_pool_tokens", None) is not None:
        sources = (*sources, "srt/managers/scheduler.py", "srt/mem_cache/kv_cache_configurator.py",
                   "srt/model_executor/model_runner.py", "srt/model_executor/pool_configurator.py")
    report["sglang"] = distribution.version
    report["sglang_source_sha256"] = {
        name: digest(Path(sglang.__file__).parent / name) for name in sources
    }
    description = getattr(args, "video_description", False)
    inputs = (prepare_video_requests(args.target, sessions, description=description)
              if is_video else prepare_visual_requests(args.target, sessions))
    top_logprobs = getattr(args, "diagnostic_top_logprobs", 0)
    if top_logprobs:
        for request in inputs:
            request["diagnostic_top_logprobs"] = top_logprobs
    report["session_prompts_sha256"] = {
        session["id"]: hashlib.sha256(request["prompt"].encode()).hexdigest()
        for session, request in zip(sessions, inputs, strict=True)
    }
    order = list(zip((session["id"] for session in sessions), inputs, strict=True))
    random.Random(args.seed).shuffle(order)
    measured_inputs = [order[index % len(order)] for index in range(args.requests)]
    engine = sglang.Engine(**deepcopy(report["configuration"]))
    with ExitStack() as stack:
        stack.callback(engine.shutdown)
        if is_video:
            observed = stack.enter_context(audit_video_tokenization(engine.tokenizer_manager))
            answers = None if description else {session["id"]: session["answer"] for session in sessions}
        device = torch.cuda.get_device_properties(0)
        report["device"] = {"name": device.name, "uuid": str(device.uuid), "total_memory_bytes": device.total_memory}
        report["torch"] = torch.__version__
        report["cuda"] = torch.version.cuda
        before, info = server_snapshot(engine)
        effective_keys = report["configuration"].keys() | {
            "attention_backend", "prefill_attention_backend", "decode_attention_backend", "page_size",
            "kv_cache_dtype", "chunked_prefill_size", "max_prefill_tokens", "cuda_graph_config",
            "speculative_num_draft_tokens", "speculative_draft_attention_backend",
        }
        report["effective_configuration"] = {key: info[key] for key in sorted(effective_keys) if key in info}
        report["startup_server_info"] = before

        def measure(requests, case_id, *, concurrency=None, offsets_s=None):
            result = engine.loop.run_until_complete(measure_case(
                engine, report["sampling"], requests, case_id, args.timeout,
                concurrency=concurrency, offsets_s=offsets_s,
            ))
            if is_video:
                grade_video_case(result, answers, engine.tokenizer_manager.tokenizer, observed,
                                 report.get("expected_native_video"),
                                 geometry_by_session=report.get("expected_native_video_by_session"))
            return result

        if args.warmup:
            warmup_inputs = [order[index % len(order)] for index in range(args.warmup)]
            warmup = measure(warmup_inputs, "warmup", concurrency=min(args.max_num_seqs, args.warmup))
            report["warmup"] = warmup
            save(args.output, report)
            before, _ = server_snapshot(engine)
            warmup["server_info_after"] = before
            if warmup["summary"]["completed"] != args.warmup:
                raise RuntimeError("Native warmup failed. See the recorded outcomes in the warmup report.")

        for repeat in range(args.repeats):
            for case in report["workloads"]:
                result = measure(measured_inputs, f"{case['id']}-r{repeat}",
                                 concurrency=case.get("concurrency"), offsets_s=case.get("offsets_s"))
                result.update(workload=case, repeat=repeat, server_info_before=before)
                report["cases"].append(result)
                save(args.output, report)
                before, _ = server_snapshot(engine)
                result["server_info_after"] = before
                save(args.output, report)
                if any("abort_error" in row for row in result["requests"]):
                    raise RuntimeError("Native abort cleanup failed during the recorded case")


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    options, environment = engine_configuration(args)
    is_video = args.video_mme is not None
    description = getattr(args, "video_description", False)
    expected_by_session = None
    if is_video:
        source = args.video_mme
        sessions = load_video_mme(source, args.videos_dir, args.video_id, limit=None if description else args.limit)
        if description:
            clips = {}
            for session in sessions:
                video_id = session["video_id"]
                clips.setdefault(video_id, {**session, "id": f"{video_id}-description"})
            sessions = list(clips.values())[:args.limit]
        profile = getattr(args, "video_frame_profile", None)
        if profile is None:
            expected = expected_video_geometry(args.target, args.video_frames, args.video_height, args.video_width)
            max_visual = expected["video_tokens"]
        else:
            per_video = profile["frames_by_video"]
            missing = {s["video_id"] for s in sessions} - per_video.keys()
            if missing:
                raise ValueError(f"Video frame profile is missing {', '.join(sorted(missing))}.")
            expected_by_session = {
                s["id"]: expected_video_geometry(args.target, per_video[s["video_id"]],
                                                 args.video_height, args.video_width)
                for s in sessions
            }
            max_visual = max((r["video_tokens"] for r in expected_by_session.values()), default=0)
        if max_visual + args.new_tokens >= args.max_model_len:
            raise ValueError("--max-model-len must hold the video tokens, text prompt and generation budget.")
    else:
        source = args.source
        sessions = load_sessions(source, args.images_dir, args.limit)
    if not sessions:
        raise ValueError("No input questions or sessions selected.")
    ignore_eos = getattr(args, "ignore_eos", False)
    stop_ids = [] if ignore_eos else target_stop_token_ids(args.target)
    sampling = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "max_new_tokens": args.new_tokens,
                "stop_token_ids": stop_ids, "ignore_eos": ignore_eos, "sampling_seed": args.seed}
    draft = args.draft
    draft_weights = draft / "model.safetensors" if draft is not None else None
    target_metadata = ("preprocessor_config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json",
                       "chat_template.jinja")
    report = {
        "format": VIDEO_FORMAT if is_video else FORMAT, "status": "running",
        "definitions": DEFINITIONS, "arm": ARM_NAMES[args.arm],
        "configuration": options, "environment": environment, "sampling": sampling,
        "workload_seed": args.seed, "timeout_seconds": args.timeout, "repeats": args.repeats,
        "requests_per_case": args.requests, "warmup_requests": args.warmup, "workloads": list(workload_cases(args)),
        "harness_sha256": digest(Path(__file__)), "shared_load_harness_sha256": digest(common.__file__),
        "source_sha256": digest(source), "target_config_sha256": digest(args.target / "config.json"),
        "target_generation_config_sha256": digest(args.target / "generation_config.json"),
        "target_processor_files_sha256": {
            name: digest(args.target / name) for name in target_metadata if (args.target / name).is_file()
        },
        "draft_config_sha256": digest(draft / "config.json") if draft is not None else None,
        "draft_checkpoint_sha256": digest(draft_weights) if draft_weights is not None and draft_weights.is_file() else None,
        "engine_options_sha256": digest(args.engine_options) if args.engine_options is not None else None,
        "cases": [],
    }
    if getattr(args, "diagnostic_top_logprobs", 0):
        report["diagnostic_top_logprobs"] = args.diagnostic_top_logprobs
    if is_video:
        if expected_by_session is None:
            report["expected_native_video"] = expected
        else:
            report["video_frame_profile"] = args.video_frame_profile
            report["expected_native_video_by_session"] = expected_by_session
        if description:
            report["video_workload"] = "description"
            report["video_assets"] = {
                session["id"]: {key: session[key] for key in ("video_id", "video_sha256", "duration")} for session in sessions
            }
        else:
            report["video_mme_questions"] = {
                session["id"]: {key: session[key] for key in ("video_id", "video_sha256", "duration", "task_type", "answer")}
                for session in sessions
            }
    else:
        report["session_images"] = {session["id"]: session["image_sha256"] for session in sessions}
    if args.arm == "borrowed" or environment[CAPTURE_ENV] == "1":
        worker = Path(__file__).resolve().parents[1] / "vlm_dflash/serving/sglang_worker.py"
        report["plugin_source_sha256"] = digest(worker)
        if args.arm == "borrowed":
            report["borrowed_runtime_sources_sha256"] = {
                name: digest(worker.with_name(name)) for name in (
                    "_sglang_proposal_graph.py", "_sglang_visual_route.py", "_sglang_visual_route_triton.py",
                    "_sglang_verify_budget.py", "_sglang_dual_verify_graph.py", "_sglang_text_kv_pool.py",
                    "native_visual_kv.py",
                    "_sglang_compact_verify_graph.py",
                    "_sglang_pavb.py", "_sglang_pavb_model.py",
                    "shared_visual_kv.py", "_shared_visual_kv_triton.py",
                    "_sglang_splitkv_verify.py", "_sglang_vela_verify_triton.py",
                )
            }
            report["borrowed_runtime_sources_sha256"]["post_attention_value_bridge.py"] = digest(
                worker.parent.parent / "dflash" / "post_attention_value_bridge.py"
            )
            route = VisualRoute.parse(environment[ROUTE_ENV])
            if route is not None and route.summary is not None:
                report["borrowed_runtime_sources_sha256"]["page_summary_route.py"] = digest(
                    worker.parent.parent / "page_summary_route.py"
                )
            if getattr(args, "verify_decode_replay", False):
                report["borrowed_runtime_sources_sha256"].update({
                    name: digest(worker.with_name(name)) for name in
                    ("_sglang_decode_replay.py", "_sglang_decode_replay_triton.py")
                })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")

    saved_environment = {key: os.environ.get(key) for key in environment}
    try:
        for key, value in environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        with video_decoder_context(args, report):
            run_sweep(args, report, sessions)
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error=common.describe_error(error))
        save(args.output, report)
        raise
    finally:
        for key, value in saved_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    report["status"] = "complete"
    save(args.output, report)


def read_video_frame_profile(path):
    try:
        profile = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"Cannot read video frame profile {path}: {error}") from error
    if not isinstance(profile, dict) or set(profile) != {"fps", "min_frames", "max_frames", "frames_by_video"}:
        raise argparse.ArgumentTypeError("Video frame profile requires fps, min_frames, max_frames and frames_by_video.")
    fps = profile["fps"]
    minimum, maximum = (profile[key] for key in ("min_frames", "max_frames"))
    frames = profile["frames_by_video"]
    if (type(fps) not in (float, int) or not math.isfinite(fps) or fps <= 0
            or any(type(count) is not int or count < 2 or count % 2 for count in (minimum, maximum))
            or minimum > maximum or not isinstance(frames, dict) or not frames
            or any(not key or type(count) is not int or count % 2 or not minimum <= count <= maximum
                   for key, count in frames.items())):
        raise argparse.ArgumentTypeError("Video frame profile needs a positive fps and even frame counts within its limits.")
    return profile


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("target", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path, help="Prepared image session JSONL.")
    source.add_argument("--video-mme", type=Path, help="Official Video-MME v1 annotation parquet.")
    parser.add_argument("--images-dir", type=Path)
    parser.add_argument("--videos-dir", type=Path)
    parser.add_argument("--video-id", action="append", help="Official numbered video ID. May be repeated.")
    parser.add_argument("--video-description", action="store_true",
                        help="Generate one freeform description per selected video using the configured output cap.")
    video_sampling = parser.add_mutually_exclusive_group()
    video_sampling.add_argument("--video-frames", type=int, default=None)
    video_sampling.add_argument("--video-frame-profile", type=read_video_frame_profile,
                                help="Video FPS and limits with expected frame count by Video-MME clip.")
    parser.add_argument("--video-height", type=int, default=448)
    parser.add_argument("--video-width", type=int, default=672)
    parser.add_argument("--video-decoder", choices=("auto", "decord"), default="auto")
    parser.add_argument("--video-resize-alignment-32", action="store_true",
                        help="Align native raw Qwen3-VL resizing to its 32-pixel merged patch geometry.")
    parser.add_argument("--arm", choices=tuple(ARM_NAMES), help="Inference arm. Omit for AR with no draft.")
    parser.add_argument("--draft", type=Path, help="Local SGLang DFlash checkpoint directory.")
    parser.add_argument("--visual-target-layers", help="Borrowed visual target layers in draft-layer order.")
    parser.add_argument("--visual-route", help=(
        "Borrowed rows selected by stride:N, attention:N[:layer] or "
        "page-summary:N[:layer[:page_size[:refresh_rounds[:cosine]]]]. "
        "Use -1:interval as the final fields for purely periodic refresh."
    ))
    parser.add_argument("--visual-route-backend", choices=("torch", "triton"),
                        help="Query scoring backend. Defaults to torch. Triton requires attention routing.")
    verify = parser.add_mutually_exclusive_group()
    verify.add_argument("--verify-width-by-visual", help="Compact verification: visual-threshold:short-drafts:long-drafts.")
    verify.add_argument("--verify-calibrated-policy", type=Path, help="Native compact verification calibration and measured profiles.")
    verify.add_argument("--verify-roofline-ridge-rows", type=int,
                        help="Measured target verifier row ridge for full/short verification buckets.")
    verify.add_argument("--verify-roofline-2d", action="store_true",
                        help="Choose verification width from context bandwidth and online acceptance.")
    parser.add_argument("--verify-roofline-2d-config", type=Path,
                        help="JSON calibration overrides for the 2D Roofline controller.")
    parser.add_argument("--verify-roofline-ar-fallback", action="store_true",
                        help="Use native one-token AR when the shortest speculative bucket exceeds the row ridge.")
    parser.add_argument("--verify-roofline-mixed-ema", action="store_true",
                        help="Allocate zero, three or five draft slots per request above the row ridge using online acceptance.")
    parser.add_argument("--verify-roofline-visual-entropy", action="store_true",
                        help="Assign spare Roofline rows by page-score entropy with page-summary routing.")
    parser.add_argument("--verify-decode-replay", action="store_true",
                        help="Replay causal verifier rows with the deterministic native Triton decode kernel.")
    parser.add_argument("--compact-target-graph-batches", type=int, nargs="+",
                        help="Physical batch sizes eligible for compact Triton target graphs.")
    parser.add_argument("--engine-options", type=Path, help="Local JSON file with additional SGLang Engine options.")
    parser.add_argument("--limit", type=int, help="Number of prepared sessions to cycle through. Images default to 16.")
    parser.add_argument("--requests", type=int, default=128, help="Number of offered requests per workload.")
    parser.add_argument("--concurrency", type=int, nargs="*", default=[1, 8, 16, 32, 64],
                        help="Closed-loop client counts. Pass without values to skip closed-loop cases.")
    parser.add_argument("--poisson-rps", type=float, nargs="*", default=[], help="Open-loop request rates.")
    parser.add_argument("--burst-size", type=int, default=0, help="Simultaneous arrivals per burst. Zero skips bursts.")
    parser.add_argument("--burst-interval", type=float, default=1.0, help="Seconds between bursts.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout from submission in seconds.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=8, help="Number of untimed requests for the whole arm.")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--ignore-eos", action="store_true", help="Keep generating to the configured token cap.")
    parser.add_argument("--diagnostic-top-logprobs", type=int, default=0,
                        help="Retain native top log probabilities per output token. Zero keeps the normal serving path.")
    parser.add_argument("--speculative-tokens", type=int, help="Proposal width excluding the anchor. Defaults to the draft width.")
    parser.add_argument("--max-model-len", type=int, help="Context length. Defaults to 2048 for images and 40960 for video.")
    parser.add_argument("--max-num-seqs", type=int, default=64, help="Native scheduler limit held fixed across cases.")
    parser.add_argument("--min-pixels", type=int, default=3136)
    parser.add_argument("--max-pixels", type=int, default=501760)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6, help="SGLang static memory fraction.")
    parser.add_argument("--target-graph", action="store_true", help="Allow native CUDA graphs. Defaults to eager.")
    parser.add_argument("--proposal-graph-batches", type=int, nargs="+",
                        help="Exact borrowed draft batch sizes to capture, independent of target graphs.")
    parser.add_argument("--proposal-graph-text", type=int, help=f"Text token capacity per row. Default {DEFAULT_TEXT_CAPACITY}.")
    parser.add_argument("--proposal-graph-visual", type=int, help=f"Visual slot capacity per row. Default {DEFAULT_CAPACITY}.")
    parser.add_argument("--text-kv-pool-tokens", type=int,
                        help="Total resident draft text K/V rows for the borrowed arm, with host spill.")
    args = parser.parse_args(argv)
    if args.video_frames is None:
        args.video_frames = 128
    if args.diagnostic_top_logprobs < 0:
        parser.error("--diagnostic-top-logprobs must be nonnegative.")
    if args.source is not None:
        if args.images_dir is None or args.videos_dir is not None or args.video_id is not None:
            parser.error("--source uses --images-dir.")
        if args.limit is None:
            args.limit = 16
        if args.video_frame_profile is not None:
            parser.error("--video-frame-profile requires --video-mme.")
        if args.video_description:
            parser.error("--video-description requires --video-mme.")
        if args.video_resize_alignment_32:
            parser.error("--video-resize-alignment-32 requires --video-mme.")
    else:
        if args.videos_dir is None or args.images_dir is not None:
            parser.error("--video-mme uses --videos-dir.")
        # The pinned raw-video loader rounds to 28; Qwen3-VL patches merge on 32.
        spatial_unit = math.lcm(28, 32)
        if args.video_resize_alignment_32:
            spatial_unit = 32
        if (args.video_frames < 2 or args.video_frames % 2 or min(args.video_height, args.video_width) < spatial_unit
                or args.video_height % spatial_unit or args.video_width % spatial_unit):
            if args.video_resize_alignment_32:
                parser.error("Use a positive even video frame count and dimensions aligned to 32.")
            parser.error("Use a positive even video frame count and dimensions aligned to both 28 and 32.")
    if args.max_model_len is None:
        args.max_model_len = 40960 if args.video_mme is not None else 2048
    if args.arm is None:
        args.arm = "ar" if args.draft is None else "projected"
        if args.draft is not None and (args.visual_target_layers or os.environ.get(LAYER_ENV)):
            args.arm = "borrowed"
    if (args.arm == "ar") != (args.draft is None):
        parser.error("AR uses no draft. Projected and borrowed arms require --draft.")
    if args.visual_target_layers and args.arm != "borrowed":
        parser.error("--visual-target-layers requires the borrowed arm")
    route = None
    if args.visual_route is not None:
        try:
            route = VisualRoute.parse(args.visual_route)
        except ValueError as error:
            parser.error(str(error))
        if args.arm != "borrowed":
            parser.error("--visual-route requires the borrowed arm")
    if args.visual_route_backend is not None and (
        route is None or not route.uses_query or (args.visual_route_backend == "triton" and route.mode != "attention")
    ):
        parser.error("--visual-route-backend requires query routing. Triton requires attention routing.")
    if args.verify_width_by_visual is not None:
        try:
            VerificationWidths.parse(args.verify_width_by_visual)
        except ValueError as error:
            parser.error(str(error))
        if args.arm != "borrowed" or args.target_graph:
            parser.error("--verify-width-by-visual requires borrowed DFlash with SGLang target graphs disabled")
    if args.verify_roofline_ridge_rows is not None and (
        args.verify_roofline_ridge_rows < 1 or args.arm != "borrowed"
        or (args.target_graph and not (args.verify_roofline_ar_fallback or args.verify_roofline_mixed_ema))
    ):
        parser.error("--verify-roofline-ridge-rows requires a positive row count and borrowed DFlash. "
                     "Built-in target graphs require --verify-roofline-ar-fallback or --verify-roofline-mixed-ema.")
    if args.verify_roofline_ar_fallback and args.verify_roofline_ridge_rows is None:
        parser.error("--verify-roofline-ar-fallback requires --verify-roofline-ridge-rows")
    if args.verify_roofline_mixed_ema and args.verify_roofline_ridge_rows is None:
        parser.error("--verify-roofline-mixed-ema requires --verify-roofline-ridge-rows")
    if args.verify_roofline_2d and (args.arm != "borrowed" or not args.target_graph):
        parser.error("--verify-roofline-2d requires borrowed DFlash with native target graphs")
    if args.verify_roofline_2d_config is not None and not args.verify_roofline_2d:
        parser.error("--verify-roofline-2d-config requires --verify-roofline-2d")
    if args.verify_roofline_visual_entropy and (
        args.verify_roofline_ridge_rows is None or route is None or route.summary is None
    ):
        parser.error("--verify-roofline-visual-entropy requires --verify-roofline-ridge-rows and page-summary routing")
    if args.compact_target_graph_batches and (
        (not args.verify_roofline_2d and all(setting is None for setting in (
            args.verify_width_by_visual, args.verify_calibrated_policy, args.verify_roofline_ridge_rows,
        )))
        or len(set(args.compact_target_graph_batches)) != len(args.compact_target_graph_batches)
        or any(n < 1 or n > args.max_num_seqs for n in args.compact_target_graph_batches)
    ):
        parser.error("--compact-target-graph-batches requires a width policy and unique sizes within --max-num-seqs")
    if args.verify_calibrated_policy is not None:
        if (args.arm != "borrowed" or args.target_graph or args.visual_route is None
                or route.mode != "attention" or args.visual_route_backend != "triton"):
            parser.error("--verify-calibrated-policy requires borrowed DFlash, disabled built-in graphs and live Triton routing")
    if args.verify_decode_replay and (args.arm != "borrowed" or args.target_graph):
        parser.error("--verify-decode-replay requires borrowed DFlash with SGLang target graphs disabled")
    if args.text_kv_pool_tokens is not None and (args.text_kv_pool_tokens < 1 or args.arm != "borrowed"):
        parser.error("--text-kv-pool-tokens requires a positive capacity and borrowed DFlash")
    capacities = (args.proposal_graph_text, args.proposal_graph_visual)
    if any(value is not None and value < 1 for value in capacities):
        parser.error("Proposal graph token capacities must be positive")
    if not args.proposal_graph_batches and any(value is not None for value in capacities):
        parser.error("Proposal graph token capacities require --proposal-graph-batches")
    if args.proposal_graph_batches and (
        args.arm != "borrowed" or len(set(args.proposal_graph_batches)) != len(args.proposal_graph_batches)
        or any(value < 1 or value > args.max_num_seqs for value in args.proposal_graph_batches)
    ):
        parser.error("Proposal graphs require the borrowed arm and unique batch sizes within --max-num-seqs")
    if min(args.limit if args.limit is not None else 1, args.requests, args.repeats, args.new_tokens,
           args.max_model_len, args.max_num_seqs,
           args.min_pixels) < 1 or not 0 < args.gpu_memory_utilization <= 1:
        parser.error("Request, model, worker and image sizes must be positive, with GPU utilization in (0, 1].")
    if args.speculative_tokens is not None and args.speculative_tokens < 1:
        parser.error("--speculative-tokens must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must fit SGLang's unsigned 32-bit engine seed")
    if args.warmup < 0 or args.burst_size < 0 or args.max_pixels < args.min_pixels:
        parser.error("Warmup and burst sizes must be nonnegative and the image pixel range must be ordered.")
    if args.new_tokens >= args.max_model_len:
        parser.error("--max-model-len must exceed --new-tokens")
    if any(value < 1 or value > args.requests for value in args.concurrency):
        parser.error("Each closed-loop concurrency must fit within --requests.")
    if not all(math.isfinite(value) and value > 0 for value in (*args.poisson_rps, args.timeout, args.burst_interval)):
        parser.error("Rates, timeouts and burst intervals must be finite and positive.")
    if not (args.concurrency or args.poisson_rps or args.burst_size):
        parser.error("Select at least one workload.")
    if len(set(args.concurrency)) != len(args.concurrency) or len(set(args.poisson_rps)) != len(args.poisson_rps):
        parser.error("Workload values must be unique.")
    return args


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
