from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
from PIL import Image

from scripts.velaserve_suite import run_suite, runtime, workloads


def test_native_video_profiles_use_fresh_processes_and_keep_receipts(tmp_path, monkeypatch):
    cases = workloads.table_cases(2, "triton-ar")
    frames = (256, 512, 1024)
    profiles = [[c for c in cases if c.frames == frame] for frame in frames]
    calls = []

    def subprocess_run(command, *, check):
        assert not check
        directory = Path(command[-3])
        frame = int(command[-1])
        assert command[-2] == "--profile-frames"
        calls.append(frame)
        if frame == 512:
            return subprocess.CompletedProcess(command, 1)
        workloads = [c.to_dict() for c in cases if c.frames == frame]
        directory.mkdir(parents=True)
        (directory / "table2-triton-ar.json").write_text(json.dumps({
            "table": 2, "arm": "triton-ar", "status": "complete", "workloads": workloads,
            "device": {"uuid": "test-gpu"}, "cases": [{"workload": row} for row in workloads],
        }))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run_suite.subprocess, "run", subprocess_run)
    report = {"table": 2, "arm": "triton-ar", "cases": [], "configurations": []}
    output = tmp_path / "table2-triton-ar.json"
    run_suite.run_isolated_profiles(["--table", "2", "--arm", "triton-ar"], profiles, report, output,
                                    lambda path, data: path.write_text(json.dumps(data)))
    assert calls == list(frames)
    assert len(report["cases"]) == 4 and len(report["profiles"]) == 3
    assert report["profile_failures"][0]["workload_ids"] == ["video-32768-c1"]
    assert json.loads(output.read_text())["device"] == {"uuid": "test-gpu"}
    calls.clear()
    report = {"table": 2, "arm": "triton-ar", "cases": [], "configurations": []}
    run_suite.run_isolated_profiles([], profiles, report, output,
                                    lambda path, data: path.write_text(json.dumps(data)))
    assert calls == [512]
    assert [p["reused"] for p in report["profiles"]] == [True, False, True]


def test_native_profile_rechecks_the_physical_gpu_before_engine_start(monkeypatch):
    seen = []

    def query(gpu, field, *, gpu_query):
        seen.append((gpu, field, gpu_query))
        return "15" if gpu_query else "31990"

    monkeypatch.setenv("VELA_SUITE_PHYSICAL_GPU", "3")
    monkeypatch.setattr(run_suite, "_device_query", lambda device, field, *, gpu: query(device, field, gpu_query=gpu))
    with pytest.raises(run_suite.PhysicalGPUOccupied, match="physical GPU 3"):
        run_suite.require_idle_profile_gpu()
    assert seen == [(3, "memory.used", True), (3, "pid", False)]


def test_contaminated_profile_remains_a_raw_receipt_but_adds_no_comparison_case(tmp_path, monkeypatch):
    case = workloads.table_cases(2, "triton-ar")[0]
    output = tmp_path / "table2-triton-ar.json"

    def run(command, *, check):
        directory = Path(command[-3])
        directory.mkdir(parents=True)
        (directory / output.name).write_text(json.dumps({"table": 2, "arm": "triton-ar",
            "workloads": [case.to_dict()], "status": "contaminated", "cases": [{"status": "complete"}]}))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run_suite.subprocess, "run", run)
    report = {"table": 2, "arm": "triton-ar", "cases": [], "configurations": []}
    run_suite.run_isolated_profiles([], [[case]], report, output, lambda path, data: None)
    assert not report["cases"]
    assert report["profiles"][0]["status"] == "contaminated"


def test_external_residency_survives_native_process_crash(tmp_path, monkeypatch):
    case = workloads.table_cases(2, "triton-ar")[0]
    output = tmp_path / "table2-triton-ar.json"

    def run(command, *, check):
        directory = Path(command[-3])
        directory.mkdir(parents=True)
        (directory / output.with_suffix(".occupancy.jsonl").name).write_text('{"pid": 29, "uid": 1022}\n')
        return subprocess.CompletedProcess(command, -9)

    monkeypatch.setattr(run_suite.subprocess, "run", run)
    report = {"table": 2, "arm": "triton-ar", "cases": [], "configurations": []}
    run_suite.run_isolated_profiles([], [[case]], report, output, lambda path, data: None)
    assert report["profiles"][0]["status"] == "contaminated"
    assert report["profiles"][0]["external_gpu_processes"] == [{"pid": 29, "uid": 1022}]


def test_video_bursts_have_time_to_finish_cpu_media_processing():
    assert run_suite.request_timeout(3) == 3600
    assert run_suite.request_timeout(4) == 3600
    assert run_suite.request_timeout(2) == 900
    assert run_suite.request_timeout(3, 275) == 275


def test_external_gpu_occupancy_aborts_before_preparing_the_next_case(monkeypatch, native_paths):
    import asyncio
    from types import SimpleNamespace

    monkeypatch.setattr(runtime, "target_stop_token_ids", lambda _target: [])
    report = {"external_gpu_processes": [{"gpu": 1, "pid": 555}]}
    with pytest.raises(RuntimeError, match="GPU became shared"):
        asyncio.run(runtime.measure_cases(None, [None], SimpleNamespace(target=native_paths[0]),
                                          None, None, report, {"sampling": {}}, None))


def test_manifest_runs_every_requested_arm_and_case():
    plan = workloads.manifest()
    assert plan["format"] == "velaserve-suite-manifest-v1"
    runs = {(row["table"], row["arm"]): row["workloads"] for row in plan["runs"]}
    assert len(runs) == 22
    assert {row["concurrency"] for row in runs[(1, "vllm-ar")]} == {1, 4, 8, 16, 32, 64}
    assert {(row["visual_tokens"], row["concurrency"]) for row in runs[(2, "vela-flashinfer")]} == {
        (16384, 1), (32768, 1), (65536, 1), (16384, 2), (16384, 4),
    }
    assert {row["visual_tokens"] for row in runs[(2, "vllm-ar")]} == {16384, 32768}
    assert Counter(row["scenario"] for row in runs[(3, "vela-static")]) == {"dialogue": 16, "warm_burst": 4}
    assert {row["concurrency"] for row in runs[(4, "projected")]} == {4, 8, 12}
    assert all(len({row["id"] for row in cases}) == len(cases) for cases in runs.values())
    args = [sys.executable, str(Path(runtime.__file__).with_name("run_suite.py")), "--manifest"]
    assert json.loads(subprocess.check_output(args, text=True)) == plan


def make_images(root):
    for ds, qty in (("allava", 34), ("chartqa", 18), ("ocrbench", 18)):
        data = root / ds / "data"
        (data / "media").mkdir(parents=True)
        with (data / "val.jsonl").open("w") as file:
            for i in range(qty):
                image = Image.new("RGB", (96 + i, 128 + i), (i, len(ds), qty))
                path = f"{i}.png"
                image.save(data / "media" / path)
                file.write(json.dumps({
                    "id": str(i), "images": [path],
                    "conversations": [{"from": "human", "value":
                                       "<image>\nWhat is shown?\nAnswer the question using a single word or phrase."}],
                }) + "\n")


def test_image_panel_admits_distinct_real_paths_and_natural_length_prompts(tmp_path):
    make_images(tmp_path)
    rows = workloads.image_assets(tmp_path, count=64)
    assert rows == workloads.image_assets(tmp_path, count=64)
    assert len(rows) == len({row["media_sha256"] for row in rows}) == 64
    assert Counter(row["dataset"] for row in rows) == {"allava": 32, "chartqa": 16, "ocrbench": 16}
    for row in rows:
        assert Path(row["media"]).is_file()
        assert row["question"].endswith("What is shown?")
        assert "single word" not in row["question"]
        assert "90–110 words" in row["question"]
        assert row["question_sha256"] == hashlib.sha256(row["question"].encode()).hexdigest()
    with pytest.raises(ValueError):
        workloads.image_assets(tmp_path, count=63)


class Processor:
    @staticmethod
    def apply_chat_template(messages, tokenize, add_generation_prompt, **kwargs):
        text = []
        for msg in messages:
            text.append(f"<{msg['role']}>")
            for part in msg["content"]:
                text.append(runtime.VISION_IDS[part["type"]] if part["type"] in runtime.VISION_IDS else part["text"])
        if add_generation_prompt:
            text.append("<assistant>")
        return "".join(text)


def official_assets():
    return {clip: [
        {"id": f"{clip}-{i}", "video_id": clip, "video_path": f"/videos/{clip}.mp4",
         "question": f"Question {i}?", "answer": "B", "options": ["A. Yes", "B. No", "C. No", "D. Maybe"],
         "video_sha256": "8" * 64}
        for i in range(3)
    ] for clip in workloads.RADIX_IDS}


def test_dialogue_and_burst_payloads_have_one_shared_video_and_distinct_questions():
    cases = workloads.table_cases(3, "vela-static")
    assets = official_assets()
    turns = [runtime.prepare_requests(case, assets, Processor()) for case in cases[:5]]
    assert [case.turn for case in cases[:5]] == [1, 2, 3, 4, None]
    assert len({entry[1][0]["media_identity"] for entry in turns}) == 1
    assert len({entry[1][0]["media_prefix_sha256"] for entry in turns}) == 1
    assert len({entry[1][0]["prompt_sha256"] for entry in turns[:4]}) == 4
    for payloads, evidence in turns:
        assert len(payloads) == len(evidence)
        for _, body in payloads:
            assert body["prompt"].count("<|video_pad|>") == 1
            assert body["multi_modal_data"] == {"video": "/videos/316.mp4"}
    assert "<assistant>B" in turns[1][0][0][1]["prompt"]
    assert len({entry["prompt_sha256"] for entry in turns[4][1]}) == 4


def test_analytical_dialogue_replays_natural_replies_and_preserves_burst_geometry():
    cases = workloads.table_cases(workloads.ANALYTICAL_TABLE, "triton-ar")
    assert len(cases) == 20
    assert len(workloads.manifest(analytical=True)["runs"]) == len(workloads.manifest()["runs"]) + 4
    assert all(case.max_new_tokens == 128 for case in cases)
    anchors = [f"The footage supports the interpretation for turn {i}. " * 12 for i in range(1, 5)]
    previous = [{"workload": case.to_dict(), "status": "complete", "requests": [
        {"status": "completed", "answer_text": reply},
    ]} for case, reply in zip(cases[:4], anchors, strict=True)]
    follow_up = cases[2]
    history = workloads.analytical_history(follow_up, previous)
    assert history == tuple(anchors[:2])
    payloads, evidence = runtime.prepare_requests(follow_up, official_assets(), Processor(), dialogue_history=history)
    prompt = payloads[0][1]["prompt"]
    assert prompt.count("<|video_pad|>") == 1
    assert all(reply in prompt for reply in anchors[:2])
    assert "<assistant>B<" not in prompt
    assert evidence[0]["answer"] is None and evidence[0]["history_policy"] == "fixed_triton_analytical"
    burst, burst_evidence = runtime.prepare_requests(cases[4], official_assets(), Processor())
    assert len(burst) == cases[4].concurrency == 4
    assert len({row["prompt_sha256"] for row in burst_evidence}) == 4
    assert {row["media_identity"] for row in burst_evidence} == {evidence[0]["media_identity"]}
    with pytest.raises(ValueError, match="Missing complete analytical history"):
        workloads.analytical_history(follow_up, previous[:1])


def test_analytical_reference_validates_receipt_and_records_input_digest(tmp_path):
    cases = workloads.table_cases(workloads.ANALYTICAL_TABLE, "triton-ar")[:5]
    expected = {"assets": official_assets(), "sampling": {"ignore_eos": False}, "target_config_sha256": "target",
                "workloads": [case.to_dict() for case in cases]}
    receipt = {**expected, "format": "velaserve-suite-v1", "table": 5, "arm": "triton-ar", "status": "complete",
               "cases": [{"workload": case.to_dict(), "status": "complete"} for case in cases]}
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(receipt))
    assert run_suite.load_analytical_reference(path, expected) == tuple(receipt["cases"])
    assert expected["analytical_baseline_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_text(json.dumps({**receipt, "arm": "vllm-ar"}))
    with pytest.raises(ValueError, match="complete Triton AR"):
        run_suite.load_analytical_reference(path, expected)


@pytest.fixture()
def native_paths(tmp_path):
    target, draft, projected = [tmp_path / name for name in ("target", "draft", "projected")]
    for path in (target, draft, projected):
        path.mkdir()
    config = '{"block_size": 8, "vela_serve": {"visual_target_layer_ids": [24, 28, 33]}}'
    for path in (draft, projected):
        (path / "config.json").write_text(config)
    return target, draft, projected


@pytest.mark.parametrize(
    "arm,flag,value",
    [("vela-no-verify", "VELA_SGLANG_VERIFY_SPLITKV", "0"),
     ("vela-no-route", "VELA_SGLANG_VISUAL_ROUTE", None),
     ("vela-no-schedule", "VELA_SGLANG_VERIFY_ROOFLINE_2D", None),
     ("vela-no-text-prefill", "VELA_SGLANG_TEXT_ONLY_PREFILL", "0")],
)
def test_capacity_ablations_keep_memory_and_native_dflash_controls(arm, flag, value, native_paths):
    case = workloads.table_cases(4, arm)[0]
    plan, env = runtime.backend_settings(case, arm, *native_paths, 12)
    assert env[flag] == value
    assert plan["mem_fraction_static"] == .72
    assert plan["speculative_dflash_block_size"] == 8
    assert plan["disable_radix_cache"] is True
    assert plan["max_running_requests"] == 12
    assert env["VELA_SGLANG_PROPOSAL_GRAPH_BATCHES"]
    if arm == "vela-no-route":
        assert int(env["VELA_SGLANG_PROPOSAL_GRAPH_VISUAL"]) == case.visual_tokens


def test_native_apc_pins_metadata_and_uses_supported_vllm_metrics_options(native_paths):
    case = workloads.table_cases(3, "vllm-ar")[0]
    opts, _ = runtime.backend_settings(case, "vllm-ar", *native_paths, 4)
    assert opts["enable_prefix_caching"] and not opts["disable_log_stats"]
    assert opts["mm_processor_kwargs"] == {"do_resize": False, "do_sample_frames": False}
    opts, env = runtime.backend_settings(case, "vela-static", *native_paths, 4)
    assert not opts["disable_radix_cache"]
    assert env["VELA_SGLANG_STATIC_ROUTE"] == "1" and env["VELA_SGLANG_PREFIX_CACHE_ENTRIES"] == "16"
    assert env["VELA_SGLANG_ROUTE_TRACE"] == "1"


def test_vllm_video_encoder_budget_covers_the_complete_encoded_item(native_paths):
    for table in (2, 3):
        for case in workloads.table_cases(table, "vllm-ar"):
            opts, _ = runtime.backend_settings(case, "vllm-ar", *native_paths, case.concurrency)
            assert opts["max_num_batched_tokens"] >= case.visual_tokens
            assert opts["long_prefill_token_threshold"] == 4096
    image = workloads.table_cases(1, "vllm-ar")[0]
    opts, _ = runtime.backend_settings(image, "vllm-ar", *native_paths, 1)
    assert opts["max_num_batched_tokens"] == 4096


@pytest.mark.parametrize("arm", ["triton-ar", "flashinfer-ar", "projected", "vela-triton"])
def test_sglang_image_arms_keep_the_image_admission_profile(arm, native_paths):
    case = workloads.table_cases(1, arm)[0]
    plan, _ = runtime.backend_settings(case, arm, *native_paths, 64)
    assert plan["limit_mm_data_per_request"] == {"image": 1, "video": 0, "audio": 0}
    assert set(plan["mm_process_config"]) == {"image"}


def test_roofline_calibration_reaches_the_native_worker(tmp_path, native_paths):
    calibration = tmp_path / "draft-cost.json"
    calibration.write_text('{"draft_ms": 5.70825, "draft_ms_per_request": 0.48517}')
    case = workloads.table_cases(1, "vela-triton")[3]
    _, env = runtime.backend_settings(case, "vela-triton", *native_paths, 64, roofline_config=calibration)
    assert env["VELA_SGLANG_VERIFY_ROOFLINE_2D"] == "1"
    assert env["VELA_SGLANG_VERIFY_ROOFLINE_2D_CONFIG"] == str(calibration.resolve())


def test_output_audit_catches_post_eos_and_reports_grounded_qa_results():
    class Tokenizer:
        all_special_ids = [1, 2]

        @staticmethod
        def decode(ids, skip_special_tokens):
            assert set(ids).isdisjoint({1, 2})
            return "B. Supported by the video."

    row = {"session_id": "test", "status": "completed", "tokens": [8, 2, 1, 7], "finish_reason": "stop",
           "prompt_token_count": 16400, "num_cached_tokens": 16384, "video_geometry_matches": True}
    result = runtime.finalize_case({"requests": [row]}, workloads.table_cases(3, "vllm-ar")[0],
                                   [{"id": "test", "answer": "B"}], Tokenizer(), [2])
    assert result["audit"]["post_stop_tokens"] == 2
    assert result["audit"]["completed_content_tokens"] == 2
    assert result["audit"]["cache_target_99pct_count"] == result["audit"]["official_correct"] == 1


def test_prompt_audit_binds_native_token_geometry():
    assert runtime.prompt_audit([5, 8, 8, 0], 8)["native_visual_tokens"] == 2
    assert runtime.prompt_audit([5, 8, 8, 0], 8)["native_prompt_ids_sha256"] != runtime.prompt_audit(
        [5, 0, 8, 8], 8
    )["native_prompt_ids_sha256"]


def test_video_adapter_uses_native_uniform_source_indices(monkeypatch):
    import numpy as np
    from types import SimpleNamespace

    frames = []

    class Capture:
        def __init__(self, path):
            assert path == "clip.mp4"
            self.cursor = -1

        def isOpened(self):
            return True

        def get(self, field):
            return {0: 6, 1: 24}[field]

        def grab(self):
            self.cursor += 1
            return self.cursor < 6

        def retrieve(self):
            frames.append(self.cursor)
            return True, np.full((runtime.HEIGHT, runtime.WIDTH, 3), self.cursor, dtype=np.uint8)

        def release(self):
            frames.append("closed")

    cv = SimpleNamespace(VideoCapture=Capture, CAP_PROP_FRAME_COUNT=0, CAP_PROP_FPS=1,
                         resize=lambda frame, size, **kwargs: frame,
                         cvtColor=lambda frame, mode: frame, COLOR_BGR2RGB=0, INTER_AREA=0)
    monkeypatch.setitem(sys.modules, "cv2", cv)
    pixels, metadata = runtime.read_video("clip.mp4", 4)
    assert frames == [0, 1, 3, 5, "closed"]
    assert list(pixels[:, 0, 0, 0]) == metadata["frames_indices"]
    assert metadata["total_num_frames"] == 6 and metadata["fps"] == 24
    assert metadata["do_sample_frames"] is False


def test_vllm_adapter_keeps_video_metadata_and_namespace_in_native_prompt(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    case = workloads.table_cases(3, "vllm-ar")[1]
    seen = {}
    payload = (object(), {"fps": 24, "frames_indices": [0, 3], "total_num_frames": 4})
    monkeypatch.setattr(runtime, "read_video", lambda media, frames: payload)

    class Engine:
        async def generate(self, prompt, params, request_id):
            seen.update(prompt)
            yield SimpleNamespace(prompt_token_ids=[1, 7, 7, 2])

    tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda _: 7)
    adapter = runtime.AuditedVLLM(Engine(), {}, case, True, tokenizer, {})
    adapter.media = {"/videos/316.mp4": "identity"}
    req = {"prompt": "video prompt", "multi_modal_data": {"video": "/videos/316.mp4"}}

    async def run():
        return [item async for item in adapter.generate(req, object(), "request")]

    out = asyncio.run(run())
    assert len(out) == 1 and seen["multi_modal_data"]["video"] == payload
    assert seen["cache_salt"] == "identity"
    assert seen["multi_modal_uuids"] == {"video": ["identity"]}
    assert adapter.observed["request"]["native_visual_tokens"] == 2


def test_sglang_video_apc_uses_distinct_namespace_without_image_hashes():
    import asyncio
    from types import SimpleNamespace

    seen = {}

    class Engine:
        tokenizer_manager = SimpleNamespace()

        async def async_generate(self, *args, **kwargs):
            seen.update(kwargs)
            return "result"

    adapter = runtime.AuditedSGLang(Engine(), {}, True)
    adapter.media = {"/videos/316.mp4": "media-digest"}
    assert asyncio.run(adapter.async_generate(video_data="/videos/316.mp4")) == "result"
    assert seen["cache_salt"] == "media-digest"
    assert "mm_content_hashes" not in seen
    assert "mm_hashes" not in seen


def test_sglang_snapshot_awaits_scheduler_inside_the_running_frontend_loop():
    import asyncio
    from types import SimpleNamespace

    class Manager:
        startup_time = {"scheduler_e2e": 0.125}

        async def get_internal_state(self):
            return [{"velaserve": {"draft_visual_kv_bytes": 0}, "unrelated": True}]

    class Engine:
        tokenizer_manager = Manager()
        _scheduler_init_result = SimpleNamespace(scheduler_infos=[{"max_total_num_tokens": 114064}])

        def get_server_info(self):
            raise RuntimeError("this event loop is already running.")

    adapter = runtime.AuditedSGLang(Engine(), None, False)
    snapshot = asyncio.run(adapter.snapshot())
    assert snapshot["max_total_num_tokens"] == 114064
    assert snapshot["scheduler_states"] == [{"velaserve": {"draft_visual_kv_bytes": 0}}]


def test_sglang_native_retractions_and_optional_waiting_preserve_unknown(tmp_path):
    path = tmp_path / "stages.jsonl"
    rows = [
        {"ids": ["a", "x"], "waiting_requests": 5, "cuda_event_ms": {"target": 2.0}, "residual_ms": 1.0},
        {"ids": ["a"], "waiting_requests": 4, "cuda_event_ms": {"target": 4.0}, "residual_ms": 2.0},
        {"ids": ["warmup"], "waiting_requests": 99, "cuda_event_ms": {"target": 90.0}, "residual_ms": 80.0},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    stages, waiting = runtime.stage_summary(path, {"a", "b"})
    assert stages == {"target": 3.0, "residual": 1.5}
    assert waiting == 5
    receipt = runtime.sglang_scheduler([{"native_meta": {"num_retractions": 1}},
                                        {"native_meta": {"num_retractions": 0}}], waiting)
    assert receipt["preemption_events"] == 1 and receipt["max_reported_waiting_requests"] == 5
    assert runtime.sglang_scheduler([{"native_meta": {}}], None)["preemption_events"] is None


def test_native_prefill_receipt_sums_singleton_chunks_and_declines_shared_batches(tmp_path):
    from scripts.velaserve_suite.native_timing import read_receipt

    path = tmp_path / "timing.jsonl"
    native = {"clock": "sglang_scheduler_monotonic", "scheduled_s": 1200.0,
              "first_token_s": 1200.1, "last_token_s": 1200.2}
    samples = [
        {"kind": "prefill", "ids": ["cold"], "cuda_ms": 3.0},
        {"kind": "prefill", "ids": ["cold"], "cuda_ms": 3.25},
        {"kind": "prefill", "ids": ["hot"], "cuda_ms": 2.0},
        {"kind": "prefill", "ids": ["hot", "other"], "cuda_ms": 8.0},
        {"kind": "completion", "id": "cold", "native_engine_timing": native, "prefill_batches": 2},
        {"kind": "completion", "id": "other", "native_engine_timing": native, "prefill_batches": 1},
        {"kind": "prefill", "ids": ["pending"], "cuda_ms": 4.0},
        {"kind": "completion", "id": "pending", "native_engine_timing": native, "prefill_batches": 2},
    ]
    path.write_text("\n".join(json.dumps(row) for row in samples) + "\n")
    rows = [{"id": "cold"}, {"id": "hot"}, {"id": "other"}, {"id": "missing"}, {"id": "pending"}]
    read_receipt(path, rows)
    assert rows == [
        {"id": "cold", "native_engine_timing": native, "gpu_prefill_ms": 6.25},
        {"id": "hot"}, {"id": "other", "native_engine_timing": native}, {"id": "missing"},
        {"id": "pending", "native_engine_timing": native},
    ]


def test_vllm_native_clock_is_copied_before_empty_terminal_chunk(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    case = workloads.table_cases(3, "vllm-ar")[0]
    monkeypatch.setattr(runtime, "read_video", lambda path, frames: ("video", {}))
    shared = SimpleNamespace(scheduled_ts=11.0, first_token_ts=11.2, last_token_ts=11.2)

    class Engine:
        async def generate(self, prompt, sampling, request_id):
            for last, tokens in [(11.2, [1]), (11.3, [2]), (99.0, [])]:
                shared.last_token_ts = last
                yield SimpleNamespace(prompt_token_ids=[6], outputs=[SimpleNamespace(token_ids=tokens)], metrics=shared)

    adapter = runtime.AuditedVLLM(Engine(), {}, case, False, SimpleNamespace(convert_tokens_to_ids=lambda _: 6), {})

    async def run():
        async for _ in adapter.generate({"prompt": "video", "multi_modal_data": {"video": "a.mp4"}}, {}, "raw"):
            pass

    asyncio.run(run())
    assert adapter.observed["raw"]["native_engine_timing"] == {
        "clock": "vllm_engine_core_monotonic", "scheduled_s": 11.0, "first_token_s": 11.2, "last_token_s": 11.3,
    }
