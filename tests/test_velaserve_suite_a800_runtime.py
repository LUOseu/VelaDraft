from pathlib import Path
import json

import pytest

from scripts.velaserve_suite import run_suite, workloads


@pytest.fixture
def paths(tmp_path):
    target, draft, projected = (tmp_path / name for name in ("target", "checkpoint", "projected"))
    for path in (target, draft, projected):
        path.mkdir()
    (target / "config.json").write_text(json.dumps({
        "vision_config": {"patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2},
        "text_config": {"max_position_embeddings": 262144, "num_hidden_layers": 36,
                        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128},
    }))
    (target / "generation_config.json").write_text('{"eos_token_id": [151643, 151645]}')
    for path in (draft, projected):
        (path / "config.json").write_text('{"block_size": 8, "vela_serve": {"visual_target_layer_ids": [24, 28, 33]}}')
    return target, draft, projected


def test_a800_analytical_plan_can_precede_real_reference(paths, tmp_path, monkeypatch):
    target, draft, _ = paths
    inv = tmp_path / "inventory.json"
    inv.write_text(json.dumps({clip: {"frames": 1024} for clip in workloads.RADIX_IDS}))
    monkeypatch.setattr(run_suite, "video_assets", lambda *args, clip_ids: {
        clip: [{"video_path": Path(f"{clip}.mp4"), "video_sha256": clip}] for clip in clip_ids
    })
    monkeypatch.setattr(run_suite, "require_idle_profile_gpu", lambda: pytest.fail("CPU plan touched GPU admission"))
    args = ["--hardware", "a800", "--mem-fraction", "0.72", "--video-inventory", str(inv), "--table", "5",
            "--arm", "vela-triton", "--target", str(target), "--checkpoint", str(draft), "--output-dir", str(tmp_path)]
    with pytest.raises(SystemExit) as error:
        run_suite.main(args)
    assert error.value.code == 2
    run_suite.main([*args, "--plan-only", "--analytical-reference", str(tmp_path / "pending-baseline.json")])
    result = json.loads((tmp_path / "table5-vela-triton-plan.json").read_text())
    assert result["status"] == "planned"
    assert result["hardware"] == "a800" and result["mem_fraction"] == .72
    assert result["analytical_reference_required"] is True
    assert {plan["frames"] for plan in result["configurations"]} == {256, 512, 1024}
    assert all(plan["engine"]["mem_fraction_static"] == .72 for plan in result["configurations"])


def test_a800_long_video_budgets_and_kv_demand(paths):
    from scripts.velaserve_suite import runtime

    target, _, _ = paths
    inv = {"801": {"frames": 2048}}
    case, = workloads.a800_cases(2, "vllm-ar", inv)
    for arm in ("vllm-ar", "triton-ar", "vela-triton"):
        settings, env = runtime.backend_settings(case, arm, *paths, 1, hardware="a800")
        admission = runtime.a800_video_admission(case, target, settings, env, 1)
        assert settings.get("gpu_memory_utilization", settings.get("mem_fraction_static")) == .80
        assert admission["target_context_tokens"] > case.visual_tokens + case.max_new_tokens
        assert admission["source_frames_per_request"] == 2048
        assert admission["expected_video_tokens"] == 131072
        assert admission["kv_page_tokens"] == 16
        assert admission["target_bf16_kv_bytes_per_token"] == 147456
        if arm == "vllm-ar":
            assert settings["max_num_batched_tokens"] >= case.visual_tokens
            assert settings["mm_processor_kwargs"]["max_frames"] == 2048
        else:
            assert settings["chunked_prefill_size"] == 4096
            assert settings["max_prefill_tokens"] >= 4096
            assert settings["mm_process_config"]["video"]["nframes"] == 2048
        if arm == "vela-triton":
            assert admission["draft_text_kv_pool_tokens"] >= admission["proposal_graph_text_tokens"]
            assert admission["proposal_graph_eager_fallback"] is True

    config = json.loads((target / "config.json").read_text())
    config["text_config"]["max_position_embeddings"] = 131072
    (target / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="max_position_embeddings"):
        runtime.a800_video_admission(case, target, settings, env, 1)


def test_resuming_a800_profile_reuses_complete_cases_and_signs_new_cases(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import asyncio

    from scripts.velaserve_suite import runtime

    cases = [c for c in workloads.a800_cases(5, "triton-ar", {"316": {"frames": 512}, "555": {"frames": 512}})
             if c.frames == 256]
    completed = cases[:5] + cases[5:7]
    receipts = [{"workload": c.to_dict(), "status": "complete", "requests": [
        {"status": "completed", "answer_text": f"original {c.id}"},
    ]} for c in completed]
    requested = {"hardware": "a800", "table": 5, "arm": "triton-ar", "workloads": [c.to_dict() for c in cases]}
    old = {**requested, "status": "running", "cases": receipts, "case_ledger": [
        {"id": c.id, "status": "complete", "attempt": 0, "sha256": workloads.receipt_sha256(row)}
        for c, row in zip(completed, receipts, strict=True)
    ]}
    output = tmp_path / "receipt.json"
    output.write_text(json.dumps(old))
    report = {**requested, "cases": [], "configurations": []}
    assert run_suite.resume_a800_receipt(output, report, restore_results=True) is False
    seen = []
    resets = []

    class Adapter:
        async def snapshot(self):
            return {}

        async def reset_dialogue_cache(self):
            resets.append(len(seen))

        async def measure(self, sampling, inputs, case, timeout):
            seen.append((case.id, inputs))
            return {"summary": {"completed": case.requests}, "requests": [
                {"status": "completed", "answer_text": f"new {case.id}", "native_meta": {},
                 "video_geometry_matches": True, "id": f"{case.id}-{index}", "native_engine_timing": {
                    "clock": "sglang_scheduler_monotonic", "scheduled_s": 1, "first_token_s": 2, "last_token_s": 3,
                 }} for index in range(case.requests)
            ]}

    monkeypatch.setattr(runtime, "target_stop_token_ids", lambda target: [])
    monkeypatch.setattr(runtime, "vram_probe", lambda: nullcontext([]))
    monkeypatch.setattr(runtime, "finalize_case", lambda result, case, *args: result.update(
        workload=case.to_dict(), audit={"video_geometry_mismatches": 0, "post_stop_tokens": 0},
    ))
    args = SimpleNamespace(target=tmp_path, hardware="a800", analytical_reference=None, timeout=1)
    # The request preparation returns the history as evidence for this synthetic adapter.
    processor = SimpleNamespace(tokenizer=None)
    monkeypatch.setattr(runtime, "prepare_requests", lambda case, assets, processor, dialogue_history: ([], dialogue_history))
    asyncio.run(runtime.measure_cases(Adapter(), cases, args, processor, None, report,
                                      {"sampling": {}, "warmed": False}, output))
    assert resets == [0] and report["dialogue_cache_resets"][0]["clip_id"] == "555"
    assert [ident for ident, _ in seen] == [
        f"untimed-cache-restore-{cases[5].id}", f"untimed-cache-restore-{cases[6].id}",
        *[c.id for c in cases[7:]],
    ]
    assert seen[2][1][1] == (f"original {cases[5].id}", f"original {cases[6].id}")
    assert report["cases"][:len(receipts)] == receipts
    journal = json.loads(output.read_text())
    assert [entry["sha256"] for entry in journal["case_ledger"]] == [
        workloads.receipt_sha256(row) for row in journal["cases"]
    ]


def test_a800_long_video_processing_has_a_separate_default_deadline():
    assert run_suite.request_timeout(2, hardware="a800") == 3600
    assert run_suite.request_timeout(2) == 900


def test_a800_video_case_requires_a_native_timing_row(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import asyncio

    from scripts.velaserve_suite import runtime

    case, = workloads.a800_cases(2, "triton-ar", {"801": {"frames": 2048}})

    class UntimedAdapter:
        async def snapshot(self):
            return {}

        async def measure(self, sampling, inputs, case, timeout):
            return {"summary": {"completed": 1}, "requests": [
                {"status": "completed", "id": case.id, "native_meta": {}},
            ]}

    monkeypatch.setattr(runtime, "target_stop_token_ids", lambda target: [])
    monkeypatch.setattr(runtime, "prepare_requests", lambda *args, **kwargs: ([], []))
    monkeypatch.setattr(runtime, "vram_probe", lambda: nullcontext([]))
    monkeypatch.setattr(runtime, "finalize_case", lambda result, case, *args: result.update(
        workload=case.to_dict(), audit={"video_geometry_mismatches": 0, "post_stop_tokens": 0},
    ))
    args = SimpleNamespace(target=tmp_path, hardware="a800", timeout=1)
    report = {"cases": []}
    processor = SimpleNamespace(tokenizer=None)
    asyncio.run(runtime.measure_cases(UntimedAdapter(), [case], args, processor, None, report,
                                      {"sampling": {}, "warmed": False}, tmp_path / "receipt.json"))
    assert report["cases"][0]["status"] == "failed"
    assert report["cases"][0]["failure_reason"] == "missing_or_invalid_native_engine_timing"


def test_a800_plan_resolves_long_official_clip_by_its_annotated_filename(paths, tmp_path):
    from hashlib import sha256
    from pyarrow import Table
    from pyarrow.parquet import write_table

    target, _, _ = paths
    videos = tmp_path / "videos"
    videos.mkdir()
    media = videos / "official-youtube-id.mp4"
    media.write_bytes(b"CPU-only file identity fixture")
    checksum = sha256(media.read_bytes()).hexdigest()
    inv = tmp_path / "inventory.json"
    inv.write_text(json.dumps({"801": {"frames": 2048, "sha256": checksum}}))
    annotations = tmp_path / "annotations.parquet"
    write_table(Table.from_pylist([{"video_id": "801", "videoID": media.stem, "question_id": "801-1",
                                   "duration": "long", "task_type": "capture", "question": "What happened?",
                                   "options": ["A. First", "B. Second"], "answer": "A"}]), annotations)
    run_suite.main(["--plan-only", "--hardware", "a800", "--table", "2", "--arm", "vllm-ar",
                    "--target", str(target), "--videos", str(videos), "--video-annotations", str(annotations),
                    "--video-inventory", str(inv), "--output-dir", str(tmp_path)])
    plan = json.loads((tmp_path / "table2-vllm-ar-plan.json").read_text())
    assert [case["clip_ids"] for case in plan["workloads"]] == [["801"]]
    assert plan["assets"]["801"][0]["video_path"] == str(media)
    assert plan["video_source_frames"] == {"801": 2048}
