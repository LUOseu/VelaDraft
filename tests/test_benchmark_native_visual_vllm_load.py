import asyncio
import json
import random
import sys
from types import SimpleNamespace

import pytest
import torch


def delta(request_id, tokens, *, finished=False, reason=None, stats=None):
    return SimpleNamespace(
        request_id=request_id, prompt_token_ids=[80, 81], num_cached_tokens=0,
        outputs=[SimpleNamespace(index=0, token_ids=tokens, finish_reason=reason, stop_reason=None)],
        finished=finished, metrics=stats,
    )


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


def test_native_report_preserves_options_when_engine_mutates_speculative_config(monkeypatch, tmp_path):
    from scripts import benchmark_native_visual_vllm as bench

    class LLM:
        def __init__(self, **options):
            options["speculative_config"]["draft_model_config"] = object()

        def generate(self, inputs, params, use_tqdm=False):
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7, 9])])]

        def collective_rpc(self, *args, **kwargs):
            return [{"active": True, "draft": {"representation": "projected"}}]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(
        __version__="0.22.1", LLM=LLM, SamplingParams=SimpleNamespace,
    ))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test GPU")
    monkeypatch.setattr(bench, "load_sessions", lambda *args: [{"id": "request", "image_sha256": "image"}])
    monkeypatch.setattr(bench, "visual_vllm_options", lambda *args: {"speculative_config": {"method": "dflash"}})
    monkeypatch.setattr(bench, "target_stop_token_ids", lambda *args: [])
    monkeypatch.setattr(bench, "prepare_visual_requests", lambda *args: [{}])
    monkeypatch.setattr(bench, "digest", lambda *args: "sha256")
    args = SimpleNamespace(output=tmp_path / "out.json", draft=tmp_path, target=tmp_path, source=tmp_path,
                           images_dir=tmp_path, limit=1, batch=1, new_tokens=2, warmup=0, repeats=1)
    bench.run(args)
    result = json.loads(args.output.read_text())
    assert result["configuration"] == {"speculative_config": {"method": "dflash"}}
    assert result["measurements"][0]["tokens"] == {"request": [7, 9]}


def test_native_logprob_replays_keep_timing_and_worker_readout_separate(monkeypatch, tmp_path):
    from scripts import benchmark_native_visual_vllm as bench

    calls = []

    class LLM:
        def __init__(self, **options):
            pass

        def generate(self, inputs, params, use_tqdm=False):
            width = getattr(params, "logprobs", None)
            calls.append((list(inputs), width))
            return [SimpleNamespace(
                prompt_token_ids=[1, value], outputs=[SimpleNamespace(
                    token_ids=[7], finish_reason="length",
                    logprobs=[{9: SimpleNamespace(rank=2, logprob=-1.5),
                               7: SimpleNamespace(rank=1, logprob=-0.3)}] if width else None,
                )],
            ) for value in inputs]

        def collective_rpc(self, *args, **kwargs):
            calls.append("worker")
            return [{"active": False}]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(
        __version__="0.22.1", LLM=LLM, SamplingParams=SimpleNamespace,
    ))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test GPU")
    monkeypatch.setattr(bench, "load_sessions", lambda *args: [
        {"id": "first", "image_sha256": "image-a"}, {"id": "second", "image_sha256": "image-b"},
    ])
    monkeypatch.setattr(bench, "visual_vllm_options", lambda *args: {})
    monkeypatch.setattr(bench, "target_stop_token_ids", lambda *args: [])
    monkeypatch.setattr(bench, "prepare_visual_requests", lambda *args: [21, 22])
    monkeypatch.setattr(bench, "digest", lambda *args: "sha256")
    args = SimpleNamespace(output=tmp_path / "out.json", draft=None, target=tmp_path, source=tmp_path,
                           images_dir=tmp_path, limit=2, batch=2, new_tokens=1, warmup=0, repeats=1,
                           trace_logprobs=5)
    bench.run(args)
    result = json.loads(args.output.read_text())

    assert calls == [([21, 22], None), "worker", ([21, 22], 5), ([21], 5), ([22], 5)]
    trace = result["logprob_replay"]
    assert trace["batched"]["second"]["prompt_token_ids"] == [1, 22]
    assert trace["single_request"]["first"]["tokens"] == [7]
    assert trace["batched"]["first"]["logprobs"][0] == [
        {"token_id": 7, "rank": 1, "logprob": -0.3},
        {"token_id": 9, "rank": 2, "logprob": -1.5},
    ]


def test_stream_metrics_use_visible_deltas_and_native_admission():
    from scripts import benchmark_native_visual_vllm_load as bench

    clock = Clock()
    submissions = {}

    class Engine:
        async def generate(self, prompt, params, request_id):
            submissions[request_id] = 100.010
            stats = SimpleNamespace(
                queued_ts=85.0, scheduled_ts=85.015, first_token_ts=85.030,
                last_token_ts=85.030, num_generation_tokens=1,
            )
            clock.now = 100.040
            yield delta(request_id, [9], stats=stats)
            await asyncio.sleep(0)
            clock.now = 100.070
            stats.last_token_ts = 85.060
            stats.num_generation_tokens = 4
            yield delta(request_id, [9, 11, 13], stats=stats)
            clock.now = 100.090
            yield delta(request_id, [], finished=True, reason="stop", stats=stats)

    case = asyncio.run(bench.measure_case(
        Engine(), None, [("prepared-session", {})], "concurrency-1", 1.0,
        concurrency=1, submissions=submissions, clock=clock,
    ))
    row, = case["requests"]
    assert row["tokens"] == [9, 9, 11, 13]
    assert [event["token_count"] for event in row["chunks"]] == [1, 3, 0]
    assert row["prompt_token_count"] == 2
    assert row["status"] == "completed"
    assert row["frontend_enqueued_s"] == pytest.approx(0.010)
    assert row["engine"]["scheduled_ts"] == pytest.approx(85.015)
    assert not submissions
    assert case["summary"]["engine_scheduled_observed"] == 1
    assert case["summary"]["ttft_ms"]["p99"] == pytest.approx(40)
    assert case["summary"]["e2e_ms"]["p99"] == pytest.approx(90)
    assert case["summary"]["tpot_ms"]["p99"] == pytest.approx((90 - 40) / 3)
    assert case["summary"]["output_tokens_per_second"] == pytest.approx(4 / 0.09)


def test_selected_logprob_trace_follows_delta_tokens_without_empty_chunk_duplication():
    from scripts import benchmark_native_visual_vllm_load as bench

    ordinary = SimpleNamespace(logprobs=None)
    traced = SimpleNamespace(logprobs=2)
    seen = {}

    class Engine:
        async def generate(self, prompt, params, request_id):
            seen[prompt] = params
            logprobs = [{token: SimpleNamespace(rank=1, logprob=-0.25)} for token in (7, 8)]
            chunk = delta(request_id, [7, 8])
            chunk.outputs[0].logprobs = logprobs if params is traced else None
            yield chunk
            terminal = delta(request_id, [], finished=True, reason="length")
            terminal.outputs[0].logprobs = logprobs if params is traced else None
            yield terminal

    case = asyncio.run(bench.measure_case(
        Engine(), ordinary, [("selected", "first"), ("ordinary", "second")], "trace", 1,
        concurrency=2, submissions={}, params_by_session={"selected": traced},
    ))
    first, second = case["requests"]
    assert seen == {"first": traced, "second": ordinary}
    assert case["summary"]["completed"] == 2
    assert first["prompt_token_ids"] == [80, 81] and first["tokens"] == [7, 8]
    assert first["logprobs"] == [[{"token_id": x, "rank": 1, "logprob": -0.25}] for x in (7, 8)]
    assert "logprobs" not in second and "prompt_token_ids" not in second


def test_case_with_burst_arrivals_submits_readied_requests_without_waiting_for_prior_outputs():
    from scripts import benchmark_native_visual_vllm_load as bench

    async def burst():
        entered = []
        all_started = asyncio.Event()

        class Engine:
            async def generate(self, prompt, params, request_id):
                entered.append(request_id)
                if len(entered) == 4:
                    all_started.set()
                await all_started.wait()
                yield delta(request_id, [7], finished=True, reason="length")

        return await bench.measure_case(
            Engine(), None, [(str(i), {}) for i in range(4)], "burst-4", 0.5,
            offsets_s=[0, 0, 0, 0], submissions={},
        )

    case = asyncio.run(burst())
    assert [row["offered_s"] for row in case["requests"]] == [0, 0, 0, 0]
    assert case["summary"]["peak_client_in_flight"] == 4
    assert case["summary"]["completed"] == 4
    assert case["summary"]["tpot_ms"] == {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None}


def test_closed_load_refills_one_free_slot_without_waiting_for_a_batch_barrier():
    from scripts import benchmark_native_visual_vllm_load as bench

    async def closed():
        entered = []
        third_started = asyncio.Event()
        second_started = asyncio.Event()

        class Engine:
            async def generate(self, prompt, params, request_id):
                entered.append(prompt)
                if prompt == 0:
                    await second_started.wait()
                elif prompt == 1:
                    second_started.set()
                    await third_started.wait()
                else:
                    third_started.set()
                yield delta(request_id, [11], finished=True, reason="length")

        case = await bench.measure_case(
            Engine(), None, [(str(i), i) for i in range(3)], "concurrency-2", 0.5,
            concurrency=2, submissions={},
        )
        return entered, case

    entered, case = asyncio.run(closed())
    assert entered == [0, 1, 2]
    assert case["summary"]["completed"] == 3
    assert case["summary"]["peak_client_in_flight"] == 2
    assert case["requests"][2]["offered_s"] >= case["requests"][0]["terminal_s"]


def test_partial_timeout_validation_failure_and_engine_failure_are_kept():
    from scripts import benchmark_native_visual_vllm_load as bench

    submissions = {}
    cancelled = []
    aborts = []

    class Engine:
        async def generate(self, prompt, params, request_id):
            if prompt == "invalid":
                raise ValueError("invalid visual prompt")
            submissions[request_id] = 100
            if prompt == "error":
                yield delta(request_id, [], finished=True, reason="error")
                return
            if prompt == "partial":
                stats = SimpleNamespace(
                    queued_ts=85.0, scheduled_ts=85.015, first_token_ts=85.030,
                    last_token_ts=85.030, num_generation_tokens=1,
                )
                yield delta(request_id, [13], stats=stats)
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(request_id)

        async def abort(self, request_id):
            aborts.append(request_id)

    rows = [(name, name) for name in ("invalid", "error", "partial", "queued")]
    case = asyncio.run(bench.measure_case(
        Engine(), None, rows, "burst-4", 0.1,
        offsets_s=[0, 0, 0, 0], submissions=submissions,
    ))
    rejected, failed, partial, no_output = case["requests"]
    assert [row["status"] for row in case["requests"]] == ["rejected", "failed", "timed_out", "timed_out"]
    assert rejected["error"]["type"] == "ValueError"
    assert failed["finish_reason"] == "error"
    assert partial["tokens"] == [13]
    assert partial["engine"]["scheduled_ts"] == pytest.approx(85.015)
    assert no_output["engine"] is None
    assert no_output["frontend_enqueued_s"] is not None
    assert sorted(cancelled) == sorted(aborts) == [partial["id"], no_output["id"]]
    assert case["summary"]["engine_scheduled_observed"] == 1
    assert case["summary"]["engine_schedule_unobserved"] == 3
    assert case["summary"]["observed_output_tokens"] == 1
    assert case["summary"]["completed_output_tokens"] == 0
    assert case["summary"]["ttft_ms"]["p99"] is None


def test_delta_received_after_deadline_counts_as_timeout_even_when_engine_finishes():
    from scripts import benchmark_native_visual_vllm_load as bench

    clock = Clock()
    aborted = []

    class Engine:
        async def generate(self, prompt, params, request_id):
            clock.now = 100.001
            yield delta(request_id, [1])
            # A blocked frontend can resume after the deadline but before the
            # asyncio timer gets a turn to fire.
            clock.now = 100.050
            yield delta(request_id, [2], finished=True, reason="length")

        async def abort(self, request_id):
            aborted.append(request_id)

    case = asyncio.run(bench.measure_case(
        Engine(), None, [("session", {})], "deadline", 0.01,
        concurrency=1, submissions={}, clock=clock,
    ))
    row, = case["requests"]
    assert row["status"] == "timed_out"
    assert row["tokens"] == [1]
    assert row["terminal_s"] == pytest.approx(0.050)
    assert aborted == [row["id"]]


def test_seeded_poisson_plan_and_periodic_bursts_are_reproducible():
    from scripts import benchmark_native_visual_vllm_load as bench

    offsets = bench.poisson_offsets(4, rate=2.0, seed=19)
    generator = random.Random(19)
    expected = [generator.expovariate(2.0) for _ in range(4)]
    assert offsets == pytest.approx([sum(expected[:i]) for i in range(1, 5)])
    assert offsets == bench.poisson_offsets(4, rate=2.0, seed=19)
    assert offsets != bench.poisson_offsets(4, rate=2.0, seed=20)
    assert bench.burst_offsets(7, size=3, interval=1.25) == [0, 0, 0, 1.25, 1.25, 1.25, 2.5]


def test_scheduler_telemetry_peaks_describe_received_native_snapshots():
    from scripts import benchmark_native_visual_vllm_load as bench

    trace = bench.SchedulerTrace()
    assert trace.summary()["max_reported_kv_cache_usage_fraction"] is None
    trace.record(None, SimpleNamespace(num_preempted_reqs=1))
    trace.record(SimpleNamespace(
        num_running_reqs=2, num_waiting_reqs=3, num_skipped_waiting_reqs=4, kv_cache_usage=0.6,
        spec_decoding_stats=SimpleNamespace(num_drafts=8, num_draft_tokens=20, num_accepted_tokens=4),
    ), None)
    trace.record(SimpleNamespace(
        num_running_reqs=5, num_waiting_reqs=2, num_skipped_waiting_reqs=0, kv_cache_usage=0.4,
        spec_decoding_stats=SimpleNamespace(num_drafts=2, num_draft_tokens=5, num_accepted_tokens=1),
    ), None)
    observed = trace.summary()
    assert observed["scheduler_samples"] == 2
    assert observed["max_reported_running_requests"] == 5
    assert observed["max_reported_waiting_requests"] == 7
    assert observed["max_reported_kv_cache_usage_fraction"] == 0.6
    assert observed["preemption_events"] == 1
    assert observed["speculative"]["rounds"] == 10
    assert observed["speculative"]["accepted_draft_fraction"] == 0.2


def test_cli_preserves_workload_provenance_and_partial_cases_after_failure(tmp_path, monkeypatch):
    from scripts import benchmark_native_visual_vllm_load as bench

    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text("{}")
    (target / "generation_config.json").write_text('{"eos_token_id": [151645, 151643]}')
    (tmp_path / "image.png").write_bytes(b"fixture")
    source = tmp_path / "prepared.jsonl"
    source.write_text(json.dumps({
        "id": "prepared", "images": ["image.png"],
        "conversations": [{"from": "human", "value": "<image> Which shape?"}],
    }))
    output = tmp_path / "native-ar.json"
    monkeypatch.setattr(bench, "configure_visual_vllm", lambda _: None)

    async def fail_after_case(args, report, sessions, stop_ids):
        assert sessions[0]["questions"] == ["Which shape?"]
        assert stop_ids == [151645, 151643]
        report["cases"].append({"workload": report["workloads"][0], "requests": []})
        raise RuntimeError("simulated worker fault")

    monkeypatch.setattr(bench, "run_sweep", fail_after_case)
    args = ["--target", str(target), "--source", str(source), "--images-dir", str(tmp_path),
            "--output", str(output), "--limit", "1", "--warmup", "3"]
    with pytest.raises(RuntimeError, match="simulated worker fault"):
        bench.main(args)

    report = json.loads(output.read_text())
    assert report["status"] == "failed"
    assert report["arm"] == "native_ar"
    assert report["error"]["message"] == "simulated worker fault"
    assert report["warmup_requests"] == 3
    assert [case["concurrency"] for case in report["workloads"] if case["mode"] == "closed"] == [1, 8, 16, 32, 64]
    assert {case["mode"] for case in report["workloads"]} == {"closed", "poisson", "burst"}
    assert report["cases"][0]["workload"] == report["workloads"][0]
    assert report["session_images"]["prepared"] == bench.digest(tmp_path / "image.png")
    with pytest.raises(FileExistsError):
        bench.main(args)
