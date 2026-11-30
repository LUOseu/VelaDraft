#!/usr/bin/env python3
"""Measure one native vLLM V1 arm under concurrent and open-loop image workloads."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
import sys
import time
from contextlib import aclosing
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vlm_dflash.eval.native import digest, load_sessions, save, target_stop_token_ids
from vlm_dflash.eval.native_runtime import (
    configure_visual_vllm, metric_delta, prepare_visual_requests, serialize_generated_logprobs, visual_vllm_options,
)

FORMAT = "veladraft-native-visual-vllm-load-v1"
SUCCESS_REASONS = {"stop", "length", "repetition"}
DEFINITIONS = {
    "timing": "Case-relative frontend monotonic seconds. Image decode, chat templating, engine startup, and warmup are outside measured cases.",
    "offered_s": "Planned arrival for open-loop cases, or the time a closed-loop client slot was assigned.",
    "submit_s": "Frontend time immediately before consuming AsyncLLM.generate(). Includes native input processing and queueing in subsequent latency.",
    "ttft_ms": "Submit to the first DELTA chunk containing at least one token ID.",
    "e2e_ms": "Submit to the finished DELTA chunk, even if it contains no token IDs.",
    "tpot_ms": "(E2E minus TTFT) divided by visible output tokens minus one, for completed requests with at least two tokens. DELTA chunks may carry multiple tokens.",
    "latency_percentiles": "Completed requests only. Linear interpolation at (n - 1) times the quantile. Offered latencies include arrival-to-submit delay.",
    "throughput": "Completed requests or their visible output tokens divided by elapsed time from case start through the last terminal outcome, including arrival pacing and drain.",
    "frontend_enqueued_s": "AsyncLLM.add_request returned after sending the request to core IPC.",
    "engine_admission": "Native QUEUED and first SCHEDULED timestamps from RequestOutput.metrics, in the engine core monotonic clock. Missing events are unobserved.",
    "scheduler": "Peaks over native SchedulerStats received from case start through the post-case worker RPC. Waiting includes both waiting queues. KV usage is the native fraction.",
    "worker": "Collective RPC snapshots immediately before and after the case. Worker proposal counters and boundary row peaks are cumulative for the engine lifetime.",
    "report_status": "A complete report contains every workload case. Each request has its own completion, failure, rejection, or timeout status.",
}


def poisson_offsets(count, *, rate, seed):
    rng = random.Random(seed)
    offset = 0.0
    offsets = []
    for _ in range(count):
        offset -= math.log1p(-rng.random()) / rate
        offsets.append(offset)
    return offsets


def burst_offsets(count, *, size, interval):
    return [index // size * interval for index in range(count)]


class SchedulerTrace:
    """Reduce the scheduler snapshots already delivered to the vLLM frontend."""

    def __init__(self):
        self.samples = self.iterations = self.preemptions = 0
        self.running = self.waiting = 0
        self.kv_usage = 0.0
        self.speculative = None

    def record(self, scheduler, iteration):
        if iteration is not None:
            self.iterations += 1
            self.preemptions += iteration.num_preempted_reqs
        if scheduler is None:
            return
        self.samples += 1
        self.running = max(self.running, scheduler.num_running_reqs)
        self.waiting = max(self.waiting, scheduler.num_waiting_reqs + scheduler.num_skipped_waiting_reqs)
        self.kv_usage = max(self.kv_usage, scheduler.kv_cache_usage)
        if spec := scheduler.spec_decoding_stats:
            if self.speculative is None:
                self.speculative = {"rounds": 0, "proposed": 0, "accepted": 0}
            self.speculative["rounds"] += spec.num_drafts
            self.speculative["proposed"] += spec.num_draft_tokens
            self.speculative["accepted"] += spec.num_accepted_tokens

    def summary(self):
        return {
            "scheduler_samples": self.samples,
            "max_reported_running_requests": self.running if self.samples else None,
            "max_reported_waiting_requests": self.waiting if self.samples else None,
            "max_reported_kv_cache_usage_fraction": self.kv_usage if self.samples else None,
            "preemption_events": self.preemptions if self.iterations else None,
            "speculative": metric_delta({"rounds": 0, "proposed": 0, "accepted": 0}, self.speculative),
        }


def engine_timing(metrics):
    if metrics is None:
        return None
    # The pinned vLLM output processor exposes a mutable RequestStateStats.
    return {
        "queued_ts": metrics.queued_ts or None,
        "scheduled_ts": metrics.scheduled_ts or None,
        "first_token_ts": metrics.first_token_ts or None,
        "last_token_ts": metrics.last_token_ts or None,
        "num_generation_tokens": metrics.num_generation_tokens,
    }


def describe_error(error):
    return {"type": type(error).__name__, "message": str(error)}


async def measure_request(engine, params, session, request_id, offered_s, origin, timeout, submissions, clock):
    session_id, prompt = session
    row = {
        "id": request_id, "session_id": session_id, "offered_s": offered_s,
        "submit_s": clock() - origin, "terminal_s": None, "status": None,
        "frontend_enqueued_s": None, "engine": None, "prompt_token_count": None,
        "num_cached_tokens": None, "tokens": [], "chunks": [],
        "finish_reason": None, "stop_reason": None,
    }
    trace_logprobs = getattr(params, "logprobs", None) is not None
    if trace_logprobs:
        row["logprobs"] = []
    deadline = row["submit_s"] + timeout
    late_s = None

    async def consume():
        nonlocal late_s
        async with aclosing(engine.generate(prompt, params, request_id)) as outputs:
            async for output in outputs:
                received_s = clock() - origin
                if received_s >= deadline:
                    late_s = received_s
                    return
                if output.request_id != request_id or len(output.outputs) != 1 or output.outputs[0].index != 0:
                    raise RuntimeError("Native stream request or completion identity changed")
                completion = output.outputs[0]
                if trace_logprobs and completion.token_ids:
                    row["logprobs"].extend(serialize_generated_logprobs(completion.token_ids, completion.logprobs))
                row["chunks"].append({"received_s": received_s, "token_count": len(completion.token_ids)})
                row["tokens"].extend(completion.token_ids)
                if output.prompt_token_ids is not None:
                    row["prompt_token_count"] = len(output.prompt_token_ids)
                    if trace_logprobs and "prompt_token_ids" not in row:
                        row["prompt_token_ids"] = list(output.prompt_token_ids)
                row["num_cached_tokens"] = output.num_cached_tokens
                if output.metrics is not None:
                    row["engine"] = engine_timing(output.metrics)
                if output.finished:
                    row["terminal_s"] = received_s
                    row["finish_reason"] = completion.finish_reason
                    row["stop_reason"] = completion.stop_reason
        if row["terminal_s"] is None:
            raise RuntimeError("Native stream ended before a finished output")

    consumer = asyncio.create_task(consume())
    try:
        done, _ = await asyncio.wait({consumer}, timeout=timeout)
        if done and late_s is None:
            consumer.result()
            reason = row["finish_reason"]
            row["status"] = "completed" if reason in SUCCESS_REASONS else "failed"
            if row["status"] == "failed":
                row["error"] = {"type": "NativeFinishReason", "message": str(reason)}
        else:
            row["terminal_s"] = late_s if late_s is not None else clock() - origin
            row["status"] = "timed_out"
            if not done:
                consumer.cancel()
            outcome, = await asyncio.gather(consumer, return_exceptions=True)
            if isinstance(outcome, Exception):
                row["abort_error"] = describe_error(outcome)
            # generate() aborts a known collector on cancellation. Abort by the
            # external ID as well, which covers cancellation during add_request().
            try:
                await asyncio.wait_for(engine.abort(request_id), timeout=5)
            except Exception as error:
                row["abort_error"] = describe_error(error)
    except Exception as error:
        row["status"] = "rejected" if isinstance(error, ValueError) and request_id not in submissions else "failed"
        row["error"] = describe_error(error)
    finally:
        if not consumer.done():
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)

    if row["terminal_s"] is None:
        row["terminal_s"] = clock() - origin
    if (enqueued := submissions.pop(request_id, None)) is not None:
        row["frontend_enqueued_s"] = enqueued - origin
    return row


def latency_stats(samples):
    values = sorted(samples)
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None}

    def percentile(quantile):
        position = (len(values) - 1) * quantile
        lower = int(position)
        return values[lower] + (values[math.ceil(position)] - values[lower]) * (position - lower)

    return {"n": len(values), "mean": statistics.mean(values),
            "p50": percentile(0.5), "p95": percentile(0.95), "p99": percentile(0.99)}


def summarize(rows):
    completed = [row for row in rows if row["status"] == "completed"]
    submit_delays = [(row["submit_s"] - row["offered_s"]) * 1000 for row in rows]
    ttft, e2e, tpot, offered_ttft, offered_e2e = [], [], [], [], []
    for row in completed:
        elapsed = (row["terminal_s"] - row["submit_s"]) * 1000
        e2e.append(elapsed)
        offered_e2e.append((row["terminal_s"] - row["offered_s"]) * 1000)
        first = next((chunk["received_s"] for chunk in row["chunks"] if chunk["token_count"]), None)
        if first is not None:
            ttft.append((first - row["submit_s"]) * 1000)
            offered_ttft.append((first - row["offered_s"]) * 1000)
            if (tokens := len(row["tokens"])) > 1:
                tpot.append((row["terminal_s"] - first) * 1000 / (tokens - 1))

    events = []
    for row in rows:
        if row["terminal_s"] > row["submit_s"]:
            events.extend(((row["submit_s"], 1), (row["terminal_s"], -1)))
    live = peak = 0
    for _, change in sorted(events):
        live += change
        peak = max(peak, live)

    seconds = max(row["terminal_s"] for row in rows)
    tokens = sum(len(row["tokens"]) for row in completed)
    scheduled = sum(bool((row["engine"] or {}).get("scheduled_ts")) for row in rows)
    return {
        "offered": len(rows), "completed": len(completed),
        "rejected": sum(row["status"] == "rejected" for row in rows),
        "failed": sum(row["status"] == "failed" for row in rows),
        "timed_out": sum(row["status"] == "timed_out" for row in rows),
        "frontend_enqueued": sum(row["frontend_enqueued_s"] is not None for row in rows),
        "engine_queued_observed": sum(bool((row["engine"] or {}).get("queued_ts")) for row in rows),
        "engine_scheduled_observed": scheduled, "engine_schedule_unobserved": len(rows) - scheduled,
        "peak_client_in_flight": peak, "seconds": seconds,
        "observed_output_tokens": sum(len(row["tokens"]) for row in rows),
        "completed_output_tokens": tokens,
        "completed_requests_per_second": len(completed) / seconds if seconds else None,
        "output_tokens_per_second": tokens / seconds if seconds else None,
        "submit_delay_ms": latency_stats(submit_delays),
        "ttft_ms": latency_stats(ttft), "e2e_ms": latency_stats(e2e), "tpot_ms": latency_stats(tpot),
        "offered_ttft_ms": latency_stats(offered_ttft), "offered_e2e_ms": latency_stats(offered_e2e),
    }


async def measure_case(engine, params, sessions, case_id, timeout, *, concurrency=None, offsets_s=None,
                       submissions, clock=time.perf_counter, params_by_session=None):
    if (concurrency is None) == (offsets_s is None) or not sessions:
        raise ValueError("Supply requests and exactly one closed-loop or open-loop load plan")
    if offsets_s is not None and len(offsets_s) != len(sessions):
        raise ValueError("An open-loop load plan needs an offset for every request")

    origin = clock()
    params_by_session = params_by_session or {}
    pending = set()
    rows = []
    try:
        for index, session in enumerate(sessions):
            if concurrency is not None and len(pending) == concurrency:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                rows.extend(task.result() for task in done)
            if offsets_s is None:
                offered_s = clock() - origin
            else:
                offered_s = offsets_s[index]
                delay = origin + offered_s - clock()
                if delay > 0:
                    await asyncio.sleep(delay)
            pending.add(asyncio.create_task(measure_request(
                engine, params_by_session.get(session[0], params), session, f"{case_id}-{index:06d}",
                offered_s, origin, timeout, submissions, clock,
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


def workload_cases(args):
    for concurrency in args.concurrency:
        yield {"id": f"concurrency-{concurrency}", "mode": "closed", "concurrency": concurrency}
    for rate in args.poisson_rps:
        yield {"id": f"poisson-{rate}", "mode": "poisson", "rate": rate,
               "offsets_s": poisson_offsets(args.requests, rate=rate, seed=args.seed)}
    if args.burst_size:
        yield {"id": f"burst-{args.burst_size}", "mode": "burst", "size": args.burst_size,
               "interval_s": args.burst_interval,
               "offsets_s": burst_offsets(args.requests, size=args.burst_size, interval=args.burst_interval)}


def verify_worker(telemetry, expected_arm):
    if len(telemetry) != 1:
        raise RuntimeError("Single-replica benchmark expected exactly one native worker")
    worker = telemetry[0]
    actual = f"vela_native_{worker['draft']['representation']}" if worker["active"] else "native_ar"
    if actual != expected_arm:
        raise RuntimeError(f"Expected worker {expected_arm}, found {actual}")
    return worker


async def run_sweep(args, report, sessions, stop_ids):
    import torch
    import vllm
    from vllm import SamplingParams, outputs
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine import async_llm, output_processor
    from vllm.v1.metrics import loggers, stats

    if vllm.__version__ != "0.22.1":
        raise ValueError("This native benchmark pins vLLM 0.22.1.")
    report["vllm"] = vllm.__version__
    report["vllm_source_sha256"] = {
        module.__name__: digest(module.__file__) for module in (async_llm, output_processor, outputs, loggers, stats)
    }
    inputs = prepare_visual_requests(args.target, sessions)
    order = list(zip((session["id"] for session in sessions), inputs, strict=True))
    random.Random(args.seed).shuffle(order)
    measured_inputs = [order[index % len(order)] for index in range(args.requests)]
    submissions = {}
    trace = None

    class ObservedAsyncLLM(async_llm.AsyncLLM):
        async def add_request(self, request_id, *positional, **keywords):
            collector = await super().add_request(request_id, *positional, **keywords)
            submissions[request_id] = time.perf_counter()
            return collector

    class SchedulerLogger(loggers.StatLoggerBase):
        def __init__(self, vllm_config, engine_index=0):
            pass

        def log_engine_initialized(self):
            pass

        def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
            if trace is not None:
                trace.record(scheduler_stats, iteration_stats)

    engine = ObservedAsyncLLM.from_engine_args(
        AsyncEngineArgs(**deepcopy(report["configuration"])), usage_context=UsageContext.LLM_CLASS,
        stat_loggers=[SchedulerLogger],
    )
    try:
        device = torch.cuda.get_device_properties(0)
        report["device"] = {"name": device.name, "uuid": str(device.uuid), "total_memory_bytes": device.total_memory}
        report["torch"] = torch.__version__
        report["cuda"] = torch.version.cuda
        scheduler = engine.vllm_config.scheduler_config
        report["scheduler_configuration"] = {
            key: getattr(scheduler, key) for key in
            ("max_num_seqs", "max_num_batched_tokens", "enable_chunked_prefill", "async_scheduling", "stream_interval")
        }
        sampling = dict(
            temperature=0.0, max_tokens=args.new_tokens, seed=args.seed,
            stop_token_ids=stop_ids, output_kind=RequestOutputKind.DELTA,
        )
        params = SamplingParams(**sampling)
        params_by_session = {}
        if diagnostic := report.get("logprob_trace"):
            diagnostic["logprobs_mode"] = engine.vllm_config.model_config.logprobs_mode
            trace_params = SamplingParams(**sampling, logprobs=diagnostic["requested_top_k"])
            params_by_session = dict.fromkeys(diagnostic["session_ids"], trace_params)

        async def worker_stats():
            telemetry = await asyncio.wait_for(engine.collective_rpc("vela_visual_stats", timeout=60), timeout=65)
            return verify_worker(telemetry, report["arm"])

        await asyncio.wait_for(engine.get_supported_tasks(), timeout=args.timeout)
        before = await worker_stats()
        if args.warmup:
            warmup_inputs = [order[index % len(order)] for index in range(args.warmup)]
            warmup = await measure_case(
                engine, params, warmup_inputs, "warmup", args.timeout,
                concurrency=min(args.max_num_seqs, args.warmup), submissions=submissions,
            )
            report["warmup"] = warmup
            if warmup["summary"]["completed"] != args.warmup:
                raise RuntimeError("Native warmup failed. See the recorded request outcomes.")
            before = await worker_stats()

        for repeat in range(args.repeats):
            for case in report["workloads"]:
                trace = SchedulerTrace()
                case_id = f"{case['id']}-r{repeat}"
                result = await measure_case(
                    engine, params, measured_inputs, case_id, args.timeout, submissions=submissions,
                    concurrency=case.get("concurrency"), offsets_s=case.get("offsets_s"),
                    params_by_session=params_by_session,
                )
                result.update({"workload": case, "repeat": repeat, "worker_before": before})
                report["cases"].append(result)
                try:
                    before = await worker_stats()
                    result["worker_after"] = before
                finally:
                    result["scheduler"] = trace.summary()
                    trace = None
                save(args.output, report)
                if any("abort_error" in row for row in result["requests"]):
                    raise RuntimeError("Native abort cleanup failed. Subsequent cases may share pending work.")
    finally:
        engine.shutdown(timeout=30)


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    sessions = load_sessions(args.source, args.images_dir, args.limit)
    stop_ids = target_stop_token_ids(args.target)
    draft = args.draft / "config.json" if args.draft is not None else None
    visual = json.loads(draft.read_text())["dflash_config"]["vela_native_visual"] if draft is not None else None
    if visual is not None and visual["representation"] not in {"projected", "borrowed"}:
        raise ValueError("Visual dispatch must select the projected or borrowed worker")
    options = visual_vllm_options(args, args.max_num_seqs)
    options.update(stream_interval=1, enable_log_requests=False)
    report = {
        "format": FORMAT, "status": "running", "definitions": DEFINITIONS,
        "arm": f"vela_native_{visual['representation']}" if visual is not None else "native_ar",
        "configuration": options, "sampling": {"temperature": 0.0, "max_tokens": args.new_tokens,
                                                   "stop_token_ids": stop_ids, "seed": args.seed, "kind": "DELTA"},
        "workload_seed": args.seed, "timeout_seconds": args.timeout, "repeats": args.repeats,
        "requests_per_case": args.requests, "warmup_requests": args.warmup,
        "workloads": list(workload_cases(args)),
        "harness_sha256": digest(Path(__file__)),
        "source_sha256": digest(args.source),
        "target_config_sha256": digest(args.target / "config.json"),
        "target_generation_config_sha256": digest(args.target / "generation_config.json"),
        "draft_config_sha256": digest(draft) if draft is not None else None,
        "draft_checkpoint_sha256": visual["checkpoint_sha256"] if visual is not None else None,
        "session_images": {session["id"]: session["image_sha256"] for session in sessions},
        "cases": [],
    }
    if args.trace_logprobs is not None:
        known = set(report["session_images"])
        traced = set(args.trace_session_id) or known
        if unknown := traced - known:
            raise ValueError(f"Trace session IDs outside the selected panel: {sorted(unknown)}")
        report["logprob_trace"] = {
            "requested_top_k": args.trace_logprobs, "session_ids": sorted(traced),
            "timing_scope": "instrumented diagnostic with logprob collection, separate from performance comparisons",
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    configure_visual_vllm(args.draft)
    try:
        asyncio.run(run_sweep(args, report, sessions, stop_ids))
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error=describe_error(error))
        save(args.output, report)
        raise
    report["status"] = "complete"
    save(args.output, report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("target", "source", "images-dir", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--draft", type=Path, help="projected or borrowed dispatch directory. Omit for AR.")
    parser.add_argument("--limit", type=int, default=16, help="number of prepared sessions to cycle through")
    parser.add_argument("--requests", type=int, default=128, help="number of offered requests per workload")
    parser.add_argument("--concurrency", type=int, nargs="*", default=[1, 8, 16, 32, 64],
                        help="closed-loop client counts. Pass without numbers to skip these cases.")
    parser.add_argument("--poisson-rps", type=float, nargs="*", default=[8.0],
                        help="open-loop request rates. Pass without numbers to skip Poisson cases.")
    parser.add_argument("--burst-size", type=int, default=32, help="simultaneous arrivals per burst. Zero skips bursts.")
    parser.add_argument("--burst-interval", type=float, default=1.0, help="seconds between bursts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=180.0, help="per-request timeout in seconds, starting at submit")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=8, help="number of untimed requests for the whole arm")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--speculative-tokens", type=int, default=7)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=64, help="native scheduler limit held fixed across cases")
    parser.add_argument("--min-pixels", type=int, default=3136)
    parser.add_argument("--max-pixels", type=int, default=501760)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--target-graph", action="store_true")
    parser.add_argument("--trace-logprobs", type=int, help="Record native scores in a diagnostic stream.")
    parser.add_argument("--trace-session-id", action="append", default=[],
                        help="Limit logprob collection to this session ID. Repeat to select multiple sessions.")
    args = parser.parse_args(argv)
    if min(args.limit, args.requests, args.repeats, args.new_tokens, args.speculative_tokens,
           args.max_model_len, args.max_num_seqs, args.min_pixels) < 1 or not 0 < args.gpu_memory_utilization <= 1:
        parser.error("request, model, worker and image sizes must be positive, with GPU utilization in (0, 1]")
    if args.warmup < 0 or args.burst_size < 0 or args.max_pixels < args.min_pixels:
        parser.error("warmup and burst sizes must be nonnegative and the image pixel range must be ordered")
    if any(value < 1 or value > args.requests for value in args.concurrency):
        parser.error("each closed-loop concurrency must fit within --requests")
    if not all(math.isfinite(value) and value > 0 for value in (*args.poisson_rps, args.timeout, args.burst_interval)):
        parser.error("rates, timeouts and burst intervals must be finite and positive")
    if not (args.concurrency or args.poisson_rps or args.burst_size):
        parser.error("select at least one workload")
    if len(set(args.concurrency)) != len(args.concurrency) or len(set(args.poisson_rps)) != len(args.poisson_rps):
        parser.error("workload values must be unique")
    if args.trace_logprobs is not None and args.trace_logprobs < 2:
        parser.error("--trace-logprobs must be at least two")
    if args.trace_session_id and args.trace_logprobs is None:
        parser.error("--trace-session-id requires --trace-logprobs")
    run(args)


if __name__ == "__main__":
    main()
