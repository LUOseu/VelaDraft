import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

from scripts import benchmark_native_visual_sglang as bench


def required_args(tmp_path):
    return [
        "--target", str(tmp_path / "target"), "--source", str(tmp_path / "rows.jsonl"),
        "--images-dir", str(tmp_path / "images"), "--output", str(tmp_path / "out.json"),
    ]


def test_parser_builds_matching_load_plans_and_rejects_missing_draft(tmp_path):
    required = required_args(tmp_path)
    args = bench.parse_args(required)
    assert args.arm == "ar"
    assert args.max_model_len == 2048
    assert [case["concurrency"] for case in bench.workload_cases(args)] == [1, 8, 16, 32, 64]
    args = bench.parse_args(required + [
        "--requests", "4", "--concurrency", "1", "4", "--poisson-rps", "9",
        "--burst-size", "2", "--burst-interval", "0.25",
    ])
    cases = list(bench.workload_cases(args))
    assert [case["mode"] for case in cases] == ["closed", "closed", "poisson", "burst"]
    assert cases[-1]["offsets_s"] == [0.0, 0.0, 0.25, 0.25]
    assert sorted(cases[-2]["offsets_s"]) == cases[-2]["offsets_s"]
    with pytest.raises(SystemExit):
        bench.parse_args(required + ["--arm", "projected"])
    with pytest.raises(SystemExit):
        bench.parse_args(required + ["--seed", "-1"])


def test_native_logprob_diagnostic_is_opt_in_and_preserves_chunk_positions(tmp_path):
    required = required_args(tmp_path)
    args = bench.parse_args([*required, "--diagnostic-top-logprobs", "2"])
    assert args.diagnostic_top_logprobs == 2
    assert bench.parse_args(required).diagnostic_top_logprobs == 0
    with pytest.raises(SystemExit):
        bench.parse_args([*required, "--diagnostic-top-logprobs", "-1"])
    row = {"id": "request", "tokens": [], "chunks": [], "native_meta": {}}
    bench.record_chunk(row, {
        "output_ids": [10, 11],
        "meta_info": {"id": "request", "completion_tokens": 2, "output_token_logprobs_length": 2,
                      "output_top_logprobs": [[[-0.8, 10, None]], [[-0.3, 11, None]]]},
    }, 0.5)
    assert row["tokens"] == [10, 11]
    assert row["chunks"][0]["diagnostic_top_logprobs"] == {
        "output_token_count": 2, "values": [[[-0.8, 10, None]], [[-0.3, 11, None]]],
    }


@pytest.mark.parametrize("visual_route", ["attention:32:33", "page-summary:32:33:64"])
def test_draft_proposal_graph_is_independent_of_native_target_graph(tmp_path, visual_route):
    required = required_args(tmp_path)
    target, draft = tmp_path / "target", tmp_path / "draft"
    target.mkdir()
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({"block_size": 8, "vela_serve": {"visual_target_layer_ids": [1]}}))
    flags = ["--proposal-graph-batches", "1", "2", "--proposal-graph-text", "32", "--proposal-graph-visual", "1024"]
    with pytest.raises(SystemExit):
        bench.parse_args(required + flags)
    args = bench.parse_args(required + ["--arm", "borrowed", "--draft", str(draft), *flags])
    options, env = bench.engine_configuration(args)
    assert options["disable_decode_cuda_graph"]
    assert env["VELA_SGLANG_PROPOSAL_GRAPH_BATCHES"] == "1,2"
    assert env["VELA_SGLANG_PROPOSAL_GRAPH_TEXT"] == "32"
    assert env["VELA_SGLANG_PROPOSAL_GRAPH_VISUAL"] == "1024"
    routed = bench.parse_args(required + [
        "--arm", "borrowed", "--draft", str(draft), "--visual-route", visual_route, "--target-graph",
    ])
    options, env = bench.engine_configuration(routed)
    assert options["disable_prefill_cuda_graph"] and not options["disable_decode_cuda_graph"]
    assert env["VELA_SGLANG_VISUAL_ROUTE"] == visual_route


def test_decode_replay_requires_borrowed_mode_and_supports_plugin_target_graphs(tmp_path):
    required = required_args(tmp_path)
    target, draft = tmp_path / "target", tmp_path / "draft"
    target.mkdir()
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({"block_size": 8, "vela_serve": {"visual_target_layer_ids": [1]}}))
    flags = [*required, "--arm", "borrowed", "--draft", str(draft)]
    args = bench.parse_args([*flags, "--verify-decode-replay"])
    assert bench.engine_configuration(args)[1]["VELA_SGLANG_VERIFY_DECODE_REPLAY"] == "1"
    assert bench.engine_configuration(bench.parse_args(flags))[1]["VELA_SGLANG_VERIFY_DECODE_REPLAY"] is None
    static = [*flags, "--verify-decode-replay", "--verify-width-by-visual", "8192:1:2"]
    env = bench.engine_configuration(bench.parse_args(static))[1]
    assert env["VELA_SGLANG_VERIFY_DECODE_REPLAY"] == "1"
    assert env["VELA_SGLANG_VERIFY_WIDTH_BY_VISUAL"] == "8192:1:2"
    graph_env = bench.engine_configuration(bench.parse_args([*static, "--compact-target-graph-batches", "2"]))[1]
    assert graph_env["VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES"] == "2"
    for invalid in ([*required, "--verify-decode-replay"],
                    [*flags, "--verify-decode-replay", "--target-graph"],
                    [*flags, "--verify-decode-replay", "--verify-calibrated-policy", str(tmp_path / "policy.json")]):
        with pytest.raises(SystemExit):
            bench.parse_args(invalid)


def test_benchmark_records_text_pool_and_measured_roofline_flags(tmp_path):
    required = required_args(tmp_path)
    target, draft = tmp_path / "target", tmp_path / "draft"
    target.mkdir()
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({"block_size": 8, "vela_serve": {"visual_target_layer_ids": [1]}}))
    borrowed = [*required, "--arm", "borrowed", "--draft", str(draft)]
    pool = ["--text-kv-pool-tokens", "16384"]
    roofline = ["--verify-roofline-ridge-rows", "153"]
    graph = ["--compact-target-graph-batches", "32", "64"]
    _, env = bench.engine_configuration(bench.parse_args([*borrowed, *pool, *roofline, *graph]))
    assert env["VELA_SGLANG_TEXT_KV_POOL_TOKENS"] == "16384"
    assert env["VELA_SGLANG_VERIFY_ROOFLINE_RIDGE_ROWS"] == "153"
    assert env["VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES"] == "32,64"
    entropy = ["--verify-roofline-visual-entropy", "--visual-route", "page-summary:32:33:64"]
    _, env = bench.engine_configuration(bench.parse_args([*borrowed, *roofline, *entropy]))
    assert env["VELA_SGLANG_VERIFY_ROOFLINE_VISUAL_ENTROPY"] == "1"
    _, off = bench.engine_configuration(bench.parse_args(borrowed))
    assert off["VELA_SGLANG_TEXT_KV_POOL_TOKENS"] is off["VELA_SGLANG_VERIFY_ROOFLINE_RIDGE_ROWS"] is None
    for invalid in ([*required, *pool], [*required, *roofline],
                    [*borrowed, "--text-kv-pool-tokens", "0"],
                    [*borrowed, "--verify-roofline-ridge-rows", "0"],
                    [*borrowed, *entropy],
                    [*borrowed, *roofline, "--verify-roofline-visual-entropy", "--visual-route", "attention:32:33"],
                    [*borrowed, *roofline, "--target-graph"],
                    [*borrowed, *roofline, "--verify-width-by-visual", "128:4:3"]):
        with pytest.raises(SystemExit):
            bench.parse_args(invalid)


def test_benchmark_opts_into_roofline_ar_fallback(tmp_path):
    target, draft = tmp_path / "target", tmp_path / "draft"
    target.mkdir()
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({"block_size": 8, "vela_serve": {"visual_target_layer_ids": [1]}}))
    borrowed = [*required_args(tmp_path), "--arm", "borrowed", "--draft", str(draft)]
    ridge = ["--verify-roofline-ridge-rows", "30"]
    fallback = "--verify-roofline-ar-fallback"
    cfg, env = bench.engine_configuration(bench.parse_args([*borrowed, *ridge, fallback, "--target-graph"]))
    assert env["VELA_SGLANG_VERIFY_ROOFLINE_AR_FALLBACK"] == "1"
    assert not cfg["disable_decode_cuda_graph"] and cfg["disable_prefill_cuda_graph"]
    with pytest.raises(SystemExit):
        bench.parse_args([*borrowed, *ridge, "--target-graph"])
    _, env = bench.engine_configuration(bench.parse_args([*borrowed, *ridge]))
    assert env["VELA_SGLANG_VERIFY_ROOFLINE_AR_FALLBACK"] is None
    with pytest.raises(SystemExit):
        bench.parse_args([*borrowed, fallback])


def test_benchmark_opts_into_mixed_roofline_acceptance_ema(tmp_path):
    target, draft = tmp_path / "target", tmp_path / "draft"
    target.mkdir()
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({"block_size": 8, "vela_serve": {"visual_target_layer_ids": [1]}}))
    borrowed = [*required_args(tmp_path), "--arm", "borrowed", "--draft", str(draft)]
    ridge = ["--verify-roofline-ridge-rows", "32"]
    mode = "--verify-roofline-mixed-ema"
    cfg, env = bench.engine_configuration(bench.parse_args([*borrowed, *ridge, mode, "--target-graph"]))
    assert env["VELA_SGLANG_VERIFY_ROOFLINE_MIXED_EMA"] == "1"
    assert not cfg["disable_decode_cuda_graph"] and cfg["disable_prefill_cuda_graph"]
    _, env = bench.engine_configuration(bench.parse_args([*borrowed, *ridge]))
    assert env["VELA_SGLANG_VERIFY_ROOFLINE_MIXED_EMA"] is None
    with pytest.raises(SystemExit):
        bench.parse_args([*borrowed, mode])


def test_benchmark_configures_context_roofline_with_native_decode_and_eager_prefill(tmp_path):
    target, draft = tmp_path / "target", tmp_path / "draft"
    target.mkdir()
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({"block_size": 8, "vela_serve": {"visual_target_layer_ids": [1]}}))
    calibration = tmp_path / "phase4-calibration.json"
    calibration.write_text('{"hbm_bandwidth_gbps": 768}')
    required = required_args(tmp_path)
    borrowed = [*required, "--arm", "borrowed", "--draft", str(draft)]
    mode = "--verify-roofline-2d"
    cfg, env = bench.engine_configuration(bench.parse_args([
        *borrowed, mode, "--target-graph", "--verify-roofline-2d-config", str(calibration),
        "--compact-target-graph-batches", "1", "4", "16",
    ]))
    assert not cfg["disable_decode_cuda_graph"] and cfg["disable_prefill_cuda_graph"]
    assert env["VELA_SGLANG_VERIFY_ROOFLINE_2D"] == "1"
    assert env["VELA_SGLANG_VERIFY_ROOFLINE_2D_CONFIG"] == str(calibration)
    assert env["VELA_SGLANG_COMPACT_TARGET_GRAPH_BATCHES"] == "1,4,16"
    for args in ([*required, mode, "--target-graph"], [*borrowed, mode],
                 [*borrowed, mode, "--target-graph", "--verify-decode-replay"],
                 [*borrowed, "--verify-roofline-2d-config", str(calibration)]):
        with pytest.raises(SystemExit):
            bench.parse_args(args)


def test_native_video_config_preserves_geometry_and_one_media_input(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    options = [
        "--target", str(target), "--video-mme", str(tmp_path / "official.parquet"),
        "--videos-dir", str(tmp_path / "videos"), "--video-id", "625",
        "--video-frames", "256", "--video-height", "448", "--video-width", "672",
        "--video-decoder", "decord", "--output", str(tmp_path / "run.json"),
    ]
    args = bench.parse_args(options)
    assert args.max_model_len == 40960
    config, _ = bench.engine_configuration(args)
    assert config["limit_mm_data_per_request"] == {"image": 0, "video": 1, "audio": 0}
    assert config["mm_process_config"] == {
        "video": {"nframes": 256, "resized_height": 448, "resized_width": 672, "do_resize": False}
    }
    assert args.video_id == ["625"]
    with pytest.raises(SystemExit):
        bench.parse_args([*options, "--video-frames", "255"])
    with pytest.raises(SystemExit):
        bench.parse_args([*options, "--source", str(tmp_path / "images.jsonl")])


def test_native_video_description_uses_one_session_per_clip(tmp_path, monkeypatch):
    from contextlib import nullcontext

    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text(json.dumps({
        "vision_config": {"patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2}
    }))
    (target / "generation_config.json").write_text(json.dumps({"eos_token_id": 1}))
    annotations = tmp_path / "annotations.parquet"
    annotations.write_bytes(b"frozen annotations")
    media = tmp_path / "625.mp4"
    sessions = [
        {"id": f"625-{index}", "video_id": "625", "video_path": media, "video_sha256": "a" * 64,
         "duration": "long", "task_type": "qa", "answer": "A"}
        for index in (1, 2, 3)
    ]
    monkeypatch.setattr(bench, "load_video_mme", lambda *args, **kwargs: sessions)
    monkeypatch.setattr(bench, "video_decoder_context", lambda *args: nullcontext())
    seen = {}

    def run_sweep(args, report, current):
        seen.update(report=report, sessions=current)

    monkeypatch.setattr(bench, "run_sweep", run_sweep)
    args = bench.parse_args(["--target", str(target), "--output", str(tmp_path / "result.json"),
                             "--video-mme", str(annotations), "--videos-dir", str(tmp_path),
                             "--video-id", "625", "--video-description", "--video-frames", "256",
                             "--new-tokens", "128"])
    bench.run(args)
    assert [session["id"] for session in seen["sessions"]] == ["625-description"]
    report = seen["report"]
    assert report["video_workload"] == "description"
    assert report["expected_native_video"]["video_tokens"] == 37_632
    assert report["sampling"]["max_new_tokens"] == 128
    assert "video_mme_questions" not in report


def test_video_description_keeps_audited_geometry_and_skips_multiple_choice_scoring():
    from vlm_dflash.eval.native_video import grade_video_case

    geom = {"video_tokens": 4, "video_grid_thw": [[1, 4, 4]]}
    request = {"id": "r", "session_id": "description", "tokens": [1], "status": "completed",
               "prompt_token_count": 10, "native_meta": {"video_tokens": 4}, "native_text_parts": ["A cat moves."]}
    result = {"requests": [request], "summary": {}}
    observation = {"r": {**geom, "prompt_tokens": 10, "spans": [[2, 5]]}}
    grade_video_case(result, None, None, observation, geom)
    assert request["answer_text"] == "A cat moves."
    assert request["video_geometry_matches"]
    assert "answer_choice" not in request
    assert result["summary"]["video_geometry"]["matching_native_video_geometry"] == 1
    assert "video_mme" not in result["summary"]


def test_native_mixed_frame_profile_controls_sampling_and_rejects_fixed_frames(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"fps": 0.25, "min_frames": 128, "max_frames": 256,
                                   "frames_by_video": {"355": 128, "625": 256}}))
    flags = ["--target", str(target), "--video-mme", str(tmp_path / "annotations.parquet"),
             "--videos-dir", str(tmp_path / "videos"), "--output", str(tmp_path / "result.json"),
             "--video-frame-profile", str(profile)]
    args = bench.parse_args(flags)
    config, _ = bench.engine_configuration(args)
    assert config["mm_process_config"]["video"] == {
        "fps": 0.25, "min_frames": 128, "max_frames": 256, "resized_height": 448,
        "resized_width": 672, "do_resize": False,
    }
    with pytest.raises(SystemExit):
        bench.parse_args([*flags, "--video-frames", "128"])
    profile.write_text(json.dumps({"fps": 0.25, "min_frames": 128, "max_frames": 256,
                                   "frames_by_video": {"355": 127}}))
    with pytest.raises(SystemExit):
        bench.parse_args(flags)


def test_video_geometry_is_audited_per_session_in_a_mixed_case():
    from vlm_dflash.eval.native_video import grade_video_case

    short = {"video_tokens": 4, "video_grid_thw": [[1, 4, 4]]}
    long = {"video_tokens": 8, "video_grid_thw": [[2, 4, 4]]}
    expected = {"short": short, "long": long}
    rows = [{"id": name, "session_id": name, "tokens": [1], "status": "completed",
             "prompt_token_count": 15, "native_meta": {"video_tokens": geom["video_tokens"]}}
            for name, geom in expected.items()]
    spans = [[2, 5], [8, 11]]
    observed = {
        "short": {**short, "prompt_tokens": 15, "spans": spans[:1]},
        "long": {**long, "prompt_tokens": 15, "spans": spans},
    }
    result = {"requests": rows, "summary": {}}
    grade_video_case(result, {"short": "A", "long": "A"}, SimpleNamespace(decode=lambda *a, **k: "A"),
                     observed, None, geometry_by_session=expected)
    assert [row["video_geometry_matches"] for row in rows] == [True, True]


def test_video_tokenized_request_records_native_offsets_and_grid():
    from vlm_dflash.eval.native_video import observe_tokenized_video

    item = SimpleNamespace(is_video=lambda: True, offsets=[(2, 5), (8, 11)], video_grid_thw=[[2, 4, 4]])
    tokenized = SimpleNamespace(
        input_ids=[0, 1, 99, 99, 99, 99, 6, 7, 99, 99, 99, 99, 12, 13, 14],
        mm_inputs=SimpleNamespace(mm_items=[item], video_token_id=99),
    )
    result = observe_tokenized_video(tokenized, 0.125)
    assert result["video_tokens"] == 8
    assert result["prompt_tokens"] == 15
    assert result["video_grid_thw"] == [[2, 4, 4]]
    assert result["spans"] == [[2, 5], [8, 11]]
    assert result["tokenization_seconds"] == 0.125
    item.offsets = [(2, 5), (5, 8)]
    with pytest.raises(ValueError, match="overlap"):
        observe_tokenized_video(tokenized, 0.125)
    item.offsets = [(2, 5), (8, 11)]
    tokenized.input_ids[2] = 17
    tokenized.input_ids[6] = 99
    with pytest.raises(ValueError, match="placeholder"):
        observe_tokenized_video(tokenized, 0.125)


def test_video_case_keeps_offered_and_official_answered_denominators_separate():
    from vlm_dflash.eval.native_video import grade_video_case

    geometry = {"video_tokens": 8, "video_grid_thw": [[2, 4, 4]]}
    rows = [
        {"id": "r1", "session_id": "v-1", "tokens": [1], "status": "completed", "prompt_token_count": 15},
        {"id": "r2", "session_id": "v-2", "tokens": [2], "status": "completed", "prompt_token_count": 15},
        {"id": "r3", "session_id": "v-3", "tokens": [3], "status": "failed", "prompt_token_count": 15},
    ]
    spans = [[2, 5], [8, 11]]
    for row in rows:
        row["native_meta"] = {"video_tokens": 8}
    rows[0]["native_text_parts"] = ["D", ""]
    observation = {
        "r1": {**geometry, "prompt_tokens": 15, "spans": spans},
        "r2": {**geometry, "prompt_tokens": 15, "spans": [[2, 9]]},
    }
    tokenizer = SimpleNamespace(decode=lambda ids, **_: {1: "A", 2: "unknown", 3: "B"}[ids[0]])
    result = {"requests": rows, "summary": {}}
    grade_video_case(result, {"v-1": "D", "v-2": "A", "v-3": "B"}, tokenizer, observation, geometry)
    assert not observation
    assert [r["answer_choice"] for r in rows] == ["D", "", ""]
    assert rows[0]["answer_text_source"] == "native_stream"
    assert [r["video_geometry_matches"] for r in rows] == [True, False, False]
    assert result["summary"]["video_mme"] == {
        "offered": 3, "unique_questions": 3, "official_answered": 1, "correct": 1,
        "official_answered_only_accuracy": 1.0, "offered_accuracy": pytest.approx(1 / 3),
        "matching_native_video_geometry": 1,
    }


def test_local_arms_pin_stream_mode_and_use_same_native_draft(tmp_path, monkeypatch):
    required = required_args(tmp_path)
    (tmp_path / "target").mkdir()
    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({
        "block_size": 8, "vela_serve": {"visual_target_layer_ids": [1, 17, 33]},
    }))
    options_path = tmp_path / "engine-options.json"
    options_path.write_text('{"attention_backend": "flashinfer", "page_size": 16}')
    extra = ["--draft", str(draft), "--engine-options", str(options_path)]
    monkeypatch.setenv("VELA_SGLANG_TARGET_LAYERS", "1,17,33")
    monkeypatch.setenv("VELA_SGLANG_CAPTURE_ONLY", "1")
    ar = bench.parse_args(required)
    projected = bench.parse_args(required + extra + ["--arm", "projected"])
    borrowed = bench.parse_args(required + extra + ["--arm", "borrowed"])
    ar_options, ar_environment = bench.engine_configuration(ar)
    projected_options, projected_environment = bench.engine_configuration(projected)
    borrowed_options, borrowed_environment = bench.engine_configuration(borrowed)

    assert "speculative_algorithm" not in ar_options
    assert ar_environment["VELA_SGLANG_TARGET_LAYERS"] is None
    assert projected_environment["VELA_SGLANG_TARGET_LAYERS"] is None
    assert borrowed_environment["VELA_SGLANG_TARGET_LAYERS"] == "1,17,33"
    assert ar_environment["VELA_SGLANG_CAPTURE_ONLY"] is None
    assert projected_environment["VELA_SGLANG_CAPTURE_ONLY"] == "1"
    assert borrowed_environment["VELA_SGLANG_CAPTURE_ONLY"] is None
    assert projected_options == borrowed_options
    assert projected_options["incremental_streaming_output"] is True
    assert projected_options["stream_interval"] == 1
    assert projected_options["disable_decode_cuda_graph"] is True
    assert projected_options["disable_prefill_cuda_graph"] is True
    assert projected_options["speculative_algorithm"] == "DFLASH"
    assert projected_options["speculative_dflash_block_size"] == 8
    assert projected_options["speculative_draft_model_path"] == str(draft)
    assert projected_options["attention_backend"] == "flashinfer"
    assert projected_options["page_size"] == 16

    monkeypatch.delenv("VELA_SGLANG_CAPTURE_ONLY")
    assert bench.engine_configuration(projected)[1]["VELA_SGLANG_CAPTURE_ONLY"] == "1"
    monkeypatch.setenv("VELA_SGLANG_CAPTURE_ONLY", "0")
    assert bench.engine_configuration(projected)[1]["VELA_SGLANG_CAPTURE_ONLY"] == "0"

    options_path.write_text('{"incremental_streaming_output": false}')
    with pytest.raises(ValueError, match="incremental_streaming_output"):
        bench.engine_configuration(projected)


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


def output(rid, ids, completion_tokens, *, finish=None, **meta):
    return {"output_ids": ids, "meta_info": {
        "id": rid, "finish_reason": finish, "completion_tokens": completion_tokens, **meta,
    }}


def test_native_incremental_tokens_and_metrics_use_frontend_reception_times():
    clock = Clock()
    image = object()
    sampling = {"temperature": 0.0, "max_new_tokens": 4, "stop_token_ids": [13]}

    class Engine:
        async def async_generate(self, **kwargs):
            assert kwargs == {
                "prompt": "prompt", "image_data": image, "sampling_params": sampling,
                "rid": "closed-000000", "stream": True,
            }
            rid = kwargs["rid"]

            async def stream():
                clock.now = 100.01
                yield output(rid, [], 0, prompt_tokens=80, cached_tokens=0)
                clock.now = 100.04
                yield output(rid, [9], 1, forward_entry_time=250.0)
                clock.now = 100.07
                yield output(rid, [9, 11, 13], 4)
                clock.now = 100.09
                yield output(rid, [], 4, finish={"type": "stop", "matched": 13},
                             spec_verify_ct=1, spec_num_proposed_drafts=3,
                             spec_num_correct_drafts=2, e2e_latency=0.081)

            return stream()

    session = ("prepared-session", {"prompt": "prompt", "multi_modal_data": {"image": image}})
    case = asyncio.run(bench.measure_case(
        Engine(), sampling, [session], "closed", 1.0, concurrency=1, clock=clock,
    ))
    row, = case["requests"]
    assert row["tokens"] == [9, 9, 11, 13]
    assert [chunk["token_count"] for chunk in row["chunks"]] == [0, 1, 3, 0]
    assert row["finish_reason"] == "stop" and row["stop_reason"] == 13
    assert row["prompt_token_count"] == 80 and row["num_cached_tokens"] == 0
    assert row["native_meta"]["e2e_latency"] == 0.081
    assert row["status"] == "completed"
    assert case["summary"]["engine_scheduled_observed"] == 1
    assert case["summary"]["engine_queued_observed"] == 0
    assert case["summary"]["ttft_ms"]["p99"] == pytest.approx(40)
    assert case["summary"]["e2e_ms"]["p99"] == pytest.approx(90)
    assert case["summary"]["tpot_ms"]["p99"] == pytest.approx((90 - 40) / 3)
    assert case["summary"]["output_tokens_per_second"] == pytest.approx(4 / 0.09)
    assert case["summary"]["speculative"]["accepted"] == 2


def test_native_stream_routes_a_video_through_engine_video_data():
    class Engine:
        async def async_generate(self, **kwargs):
            assert kwargs["video_data"] == "/videos/625.mp4"
            assert "image_data" not in kwargs
            async def stream():
                yield output(kwargs["rid"], [32], 1, finish={"type": "length"})
            return stream()

    request = ("625-1", {"prompt": "question", "multi_modal_data": {"video": "/videos/625.mp4"}})
    result = asyncio.run(bench.measure_case(Engine(), {}, [request], "closed", 1.0, concurrency=1))
    assert result["requests"][0]["status"] == "completed"
    assert result["requests"][0]["tokens"] == [32]


def test_native_failures_keep_partial_tokens_and_flag_counter_mismatch():
    class Engine:
        async def async_generate(self, *, rid, prompt, **kwargs):
            if prompt == "bad-input":
                raise ValueError("invalid input")

            async def stream():
                yield output(rid, [2], 1)
                if prompt == "cumulative":
                    yield output(rid, [2, 3], 2, finish={"type": "length", "length": 2})
                elif prompt == "abort":
                    yield output(rid, [], 1, finish={"type": "abort", "status_code": 500})

            return stream()

    def session(prompt):
        return prompt, {"prompt": prompt, "multi_modal_data": {"image": None}}

    case = asyncio.run(bench.measure_case(
        Engine(), {}, [session(value) for value in ("missing", "cumulative", "bad-input", "abort")],
        "burst", 1, offsets_s=[0] * 4,
    ))
    missing, cumulative, rejected, aborted = case["requests"]
    assert missing["status"] == "failed" and missing["tokens"] == [2]
    assert "finished" in missing["error"]["message"]
    assert cumulative["status"] == "failed" and cumulative["tokens"] == [2]
    assert "completion_tokens" in cumulative["error"]["message"]
    assert rejected["status"] == "rejected" and "prompt_tokens" in rejected["missing_native_meta"]
    assert aborted["status"] == "failed" and aborted["finish_reason"] == "abort"
    assert case["summary"]["completed"] == 0 and case["summary"]["observed_output_tokens"] == 3


@pytest.mark.parametrize(("prior", "raw_ids", "completion_tokens", "accepted"), [
    ([5, 9], [9], 2, [5, 9]),
    ([5, 9], [9, 11, 11], 4, [5, 9, 9, 11]),
    ([], [11, 11], 1, [11]),
])
def test_native_abort_replay_keeps_only_reconciled_tokens(prior, raw_ids, completion_tokens, accepted):
    reason = {"type": "abort", "status_code": 503, "message": "native abort"}

    class Engine:
        async def async_generate(self, *, rid, **kwargs):
            async def stream():
                if prior:
                    yield output(rid, prior, len(prior))
                yield output(rid, raw_ids, completion_tokens, finish=reason)

            return stream()

    session = ("abort", {"prompt": "prompt", "multi_modal_data": {"image": None}})
    case = asyncio.run(bench.measure_case(Engine(), {}, [session], "case", 1, concurrency=1))
    row, = case["requests"]
    assert row["tokens"] == accepted
    assert row["status"] == "failed" and row["finish_reason"] == "abort"
    assert row["error"] == {"type": "NativeFinishReason", "message": "native abort"}
    assert row["native_meta"]["finish_reason"] == reason
    assert row["chunks"][-1]["replayed_output_ids"] == [raw_ids[-1]]
    assert row["chunks"][-1]["token_count"] == len(raw_ids) - 1
    assert row["terminal_s"] == row["chunks"][-1]["received_s"]
    assert case["summary"]["observed_output_tokens"] == len(accepted)
    assert case["summary"]["completed_output_tokens"] == 0


@pytest.mark.parametrize(("raw_ids", "completion_tokens", "reason"), [
    ([9], 1, {"type": "length", "length": 1}),
    ([10], 1, {"type": "abort"}),
    ([9, 9], 1, {"type": "abort"}),
    (None, 1, {"type": "abort"}),
])
def test_invalid_native_terminal_retains_raw_reason_and_receipt_time(raw_ids, completion_tokens, reason):
    clock = Clock()

    class Engine:
        async def async_generate(self, *, rid, **kwargs):
            async def stream():
                clock.now = 100.01
                yield output(rid, [9], 1)
                try:
                    clock.now = 100.04
                    yield output(rid, raw_ids, completion_tokens, finish=reason)
                finally:
                    clock.now = 100.08

            return stream()

    session = ("invalid", {"prompt": "prompt", "multi_modal_data": {"image": None}})
    case = asyncio.run(bench.measure_case(Engine(), {}, [session], "case", 1, concurrency=1, clock=clock))
    row, = case["requests"]
    assert row["tokens"] == [9]
    assert row["status"] == "failed" and row["finish_reason"] == reason["type"]
    assert row["error"]["type"] == "RuntimeError"
    assert row["native_meta"]["finish_reason"] == reason
    assert row["chunks"][-1]["unreconciled_output_ids"] == raw_ids
    assert row["chunks"][-1]["token_count"] == 0
    assert row["terminal_s"] == pytest.approx(0.04)
    assert case["summary"]["observed_output_tokens"] == 1


def test_post_deadline_terminal_is_archived_outside_benchmark_timing():
    clock = Clock()
    reason = {"type": "stop", "matched": 13}

    class Engine:
        async def async_generate(self, *, rid, **kwargs):
            async def stream():
                clock.now = 100.04
                yield output(rid, [5], 1)
                clock.now = 100.18
                yield output(rid, [13], 2, finish=reason)

            return stream()

    session = ("late", {"prompt": "prompt", "multi_modal_data": {"image": None}})
    case = asyncio.run(bench.measure_case(Engine(), {}, [session], "case", 0.1, concurrency=1, clock=clock))
    row, = case["requests"]
    assert row["status"] == "timed_out" and row["finish_reason"] is None
    assert row["tokens"] == [5] and len(row["chunks"]) == 1
    assert row["post_deadline_chunk"] == {
        "received_s": pytest.approx(0.18), "output": output(row["id"], [13], 2, finish=reason),
    }
    assert row["terminal_s"] == pytest.approx(0.1)
    assert "abort_error" not in row
    assert case["summary"]["seconds"] == pytest.approx(0.1)
    assert case["summary"]["ttft_ms"]["n"] == case["summary"]["e2e_ms"]["n"] == 0


def test_exception_drains_tracked_request_before_reusing_client_slot():
    events = []

    class Engine:
        def __init__(self):
            self.tokenizer_manager = SimpleNamespace(rid_to_state={}, abort_request=self.abort)

        def abort(self, rid):
            events.append("abort")

            def complete_abort():
                events.append("drained")
                del self.tokenizer_manager.rid_to_state[rid]

            asyncio.get_running_loop().call_soon(complete_abort)

        async def async_generate(self, *, rid, prompt, **kwargs):
            async def stream():
                events.append(prompt)
                if prompt == "first":
                    self.tokenizer_manager.rid_to_state[rid] = object()
                    yield output(rid, [5], 1)
                    raise RuntimeError("native stream failed")
                yield output(rid, [7], 1, finish={"type": "length", "length": 1})

            return stream()

    engine = Engine()
    sessions = [(value, {"prompt": value, "multi_modal_data": {"image": None}}) for value in ("first", "second")]
    case = asyncio.run(bench.measure_case(engine, {}, sessions, "case", 1, concurrency=1))
    failed, completed = case["requests"]
    assert [failed["status"], completed["status"]] == ["failed", "completed"]
    assert failed["tokens"] == [5] and failed["error"]["message"] == "native stream failed"
    assert events == ["first", "abort", "drained", "second"]
    assert not engine.tokenizer_manager.rid_to_state


def test_timeout_cancels_stream_and_drains_native_request():
    closed = []

    class Engine:
        def __init__(self):
            self.tokenizer_manager = SimpleNamespace(rid_to_state={}, abort_request=self.abort)

        def abort(self, rid):
            del self.tokenizer_manager.rid_to_state[rid]

        async def async_generate(self, *, rid, **kwargs):
            async def stream():
                self.tokenizer_manager.rid_to_state[rid] = object()
                try:
                    yield output(rid, [5], 1)
                    await asyncio.Event().wait()
                finally:
                    closed.append(rid)

            return stream()

    engine = Engine()
    session = ("timed", {"prompt": "prompt", "multi_modal_data": {"image": None}})
    case = asyncio.run(bench.measure_case(engine, {}, [session], "case", 0.01, concurrency=1))
    row, = case["requests"]
    assert row["status"] == "timed_out" and row["tokens"] == [5]
    assert row["id"] in closed and not engine.tokenizer_manager.rid_to_state
    assert "abort_error" not in row
    assert case["summary"]["timed_out"] == 1 and case["summary"]["completed_output_tokens"] == 0


def test_cli_archives_warmup_native_evidence_and_case_boundaries(tmp_path, monkeypatch):
    target = tmp_path / "target"
    target.mkdir()
    (target / "config.json").write_text("{}")
    (target / "generation_config.json").write_text('{"eos_token_id": [13]}')
    (tmp_path / "rows.jsonl").write_text("{}\n")
    draft = tmp_path / "draft"
    draft.mkdir()
    (draft / "config.json").write_text('{"block_size": 8, "vela_serve": {"visual_target_layer_ids": [5]}}')
    (draft / "model.safetensors").write_bytes(b"fake draft")
    sglang_dir = tmp_path / "sglang"
    for name in bench.SGLANG_SOURCES:
        file = sglang_dir / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name)
    monkeypatch.setattr(bench.metadata, "distribution", lambda _: SimpleNamespace(version="0.5.23"))
    monkeypatch.setattr(bench.metadata, "entry_points", lambda **kwargs: ["test plugin"])
    monkeypatch.setattr(bench, "load_sessions", lambda *args: [{"id": "panel-1", "image_sha256": "image-sha"}])
    monkeypatch.setattr(bench, "prepare_visual_requests", lambda *args: [
        {"prompt": "ready", "multi_modal_data": {"image": "decoded"}},
    ])
    device = SimpleNamespace(name="fake GPU", uuid="GPU-01", total_memory=8_000_000)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        __version__="test-torch", cuda=SimpleNamespace(get_device_properties=lambda _: device),
        version=SimpleNamespace(cuda="test-cuda"),
    ))
    calls = []

    class Engine:
        def __init__(self, **options):
            self.loop = asyncio.new_event_loop()
            self.options = options

        def get_server_info(self):
            return {**self.options, "page_size": 16, "max_total_num_tokens": 1024, "internal_states": [
                {"velaserve": {"proposal_calls": len(calls)}, "effective_max_running_requests_per_dp": 1},
            ]}

        async def async_generate(self, *, prompt, image_data, sampling_params, rid, stream):
            calls.append((rid, prompt, image_data, sampling_params["stop_token_ids"], stream))

            async def stream_output():
                yield output(rid, [13], 1, finish={"type": "stop", "matched": 13})

            return stream_output()

        def shutdown(self):
            self.loop.close()

    monkeypatch.setitem(sys.modules, "sglang", SimpleNamespace(__file__=str(sglang_dir / "__init__.py"), Engine=Engine))
    monkeypatch.delenv("VELA_SGLANG_TARGET_LAYERS", raising=False)
    bench.main(required_args(tmp_path) + [
        "--arm", "borrowed", "--draft", str(draft), "--limit", "1", "--requests", "1",
        "--concurrency", "1", "--warmup", "1", "--new-tokens", "2",
    ])
    report = json.loads((tmp_path / "out.json").read_text())
    assert report["status"] == "complete" and report["arm"] == "vela_native_borrowed"
    assert report["effective_configuration"]["page_size"] == 16
    assert report["environment"]["VELA_SGLANG_TARGET_LAYERS"] == "5"
    assert report["warmup"]["requests"][0]["tokens"] == [13]
    measured, = report["cases"]
    assert measured["server_info_before"]["scheduler_states"][0]["velaserve"]["proposal_calls"] == 1
    assert measured["server_info_after"]["scheduler_states"][0]["velaserve"]["proposal_calls"] == 2
    assert calls == [(rid, "ready", "decoded", [13], True) for rid in ("warmup-000000", "concurrency-1-r0-000000")]


def test_video_decoder_context_forces_cpu_for_torchcodec_and_preserves_decord(monkeypatch, tmp_path):
    fake_video_decoder = SimpleNamespace(_BACKEND="torchcodec", _cuda_backend_enabled=None)
    fake_utils = SimpleNamespace(video_decoder=fake_video_decoder)
    fake_srt = SimpleNamespace(utils=fake_utils)
    fake_sglang = SimpleNamespace(srt=fake_srt)
    monkeypatch.setitem(sys.modules, "sglang", fake_sglang)
    monkeypatch.setitem(sys.modules, "sglang.srt", fake_srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils.video_decoder", fake_video_decoder)
    monkeypatch.setattr(bench.metadata, "version", lambda pkg: {"torchcodec": "0.17.0", "decord": "0.6.0"}[pkg])

    image_report = {}
    with bench.video_decoder_context(SimpleNamespace(video_mme=None, video_decoder="auto"), image_report):
        assert fake_video_decoder._BACKEND == "torchcodec"
        assert fake_video_decoder._cuda_backend_enabled is None
    assert image_report == {}

    tc_report = {}
    with bench.video_decoder_context(
        SimpleNamespace(video_mme=tmp_path / "ann.parquet", video_decoder="auto"), tc_report
    ):
        assert fake_video_decoder._BACKEND == "torchcodec"
        assert fake_video_decoder._cuda_backend_enabled is False
    assert fake_video_decoder._cuda_backend_enabled is None
    assert tc_report["video_decoder"] == {"backend": "torchcodec", "version": "0.17.0", "device": "cpu"}

    decord_report = {}
    with bench.video_decoder_context(
        SimpleNamespace(video_mme=tmp_path / "ann.parquet", video_decoder="decord"), decord_report
    ):
        assert fake_video_decoder._BACKEND == "decord"
        assert fake_video_decoder._cuda_backend_enabled is None
    assert fake_video_decoder._BACKEND == "torchcodec"
    assert decord_report["video_decoder"] == {"backend": "decord", "version": "0.6.0"}
