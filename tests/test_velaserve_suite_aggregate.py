import hashlib
import json

import pytest

from scripts.velaserve_suite.aggregate import aggregate, write_outputs


def _request(tokens, *, first=0.1, end=0.3, status="completed", cached=0):
    return {
        "status": status, "tokens": tokens, "submit_s": 0.0, "offered_s": 0.0, "terminal_s": end,
        "prompt_token_count": 100, "num_cached_tokens": cached,
        "chunks": [{"received_s": first, "token_count": len(tokens)}],
    }


def _write(root, arm, workload, requests, *, summary=None, **extra):
    payload = {
        "format": "velaserve-suite-v1", "table": workload.get("table", 1),
        "arm": arm, "status": "complete", "sampling": {"ignore_eos": False, "stop_token_ids": [9]},
        "cases": [{"workload": workload, "requests": requests, "summary": summary or {},
                   "peak_vram_bytes": 1024, **extra}],
    }
    path = root / f"{arm}.json"
    path.write_text(json.dumps(payload))
    return path


def test_aggregates_p99_throughput_and_slo_from_valid_requests(tmp_path):
    case = {"id": "images-c4", "modality": "image", "concurrency": 4}
    baseline = _write(tmp_path, "triton-ar", case, [_request([1, 2, 3]), _request([1, 2, 3], end=0.5)])
    _write(tmp_path, "vela-triton", case, [_request([1, 2, 3], end=0.25), _request([1, 2, 3], end=0.25)],
           summary={"speculative": {"rounds": 3, "accepted": 3}},
           server_info_after={"max_total_num_tokens": 115664}, stage_ms={"target": 11, "draft": 2})
    result = aggregate(tmp_path, ttft_slo_ms=100, tpot_slo_ms=125)
    rows = {r["arm"]: r for r in result["rows"]}
    assert rows["triton-ar"]["output_tok_s"] == 12
    assert rows["triton-ar"]["tpot_p99_ms"] == pytest.approx(199)
    assert rows["triton-ar"]["goodput_req_s"] == 2
    assert rows["vela-triton"]["speedup_vs_triton_ar"] == 2
    assert rows["vela-triton"]["kv_pool_slots"] == 115664
    assert rows["vela-triton"]["al"] == 2
    assert rows["vela-triton"]["stage_ms"]["target"] == 11
    assert result["sources"][0]["sha256"] == hashlib.sha256(baseline.read_bytes()).hexdigest()


def test_audit_flags_post_stop_failed_and_missing_workloads(tmp_path):
    case = {"id": "radix-turn2", "modality": "video", "table": 3, "turn": 2, "concurrency": 1}
    _write(tmp_path, "triton-ar", case, [_request([1, 9, 2], cached=90)])
    _write(tmp_path, "vela-triton", case, [_request([], status="timed_out")])
    manifest = {"runs": [
        {"table": 3, "arm": "triton-ar", "workloads": [case]},
        {"table": 3, "arm": "vllm-ar", "workloads": [case]},
    ]}
    result = aggregate(tmp_path, manifest=manifest)
    rows = {row["arm"]: row for row in result["rows"]}
    assert rows["triton-ar"]["observed_prefix_fraction"] == 0.9
    assert rows["triton-ar"]["post_stop_requests"] == 1
    assert rows["triton-ar"]["valid_output_tok_s"] is None
    assert rows["vela-triton"]["status"] == "incomplete"
    assert rows["vela-triton"]["speedup_vs_triton_ar"] is None
    assert result["coverage"]["missing"] == [[3, "vllm-ar", "radix-turn2"]]
    assert result["coverage"]["unexpected"] == [[3, "vela-triton", "radix-turn2"]]


def test_matched_upgrade_and_deterministic_artifacts(tmp_path):
    root, upgraded, out = (tmp_path / name for name in ("raw", "trained", "report"))
    root.mkdir()
    upgraded.mkdir()
    case = {"id": "images-c1", "modality": "image", "concurrency": 1}
    _write(root, "triton-ar", case, [_request([1, 2, 3], end=0.5)])
    _write(upgraded, "vela-triton", case, [_request([1, 2, 3], end=0.25)])
    result = aggregate(root, upgraded=upgraded)
    candidate = next(row for row in result["rows"] if row["variant"] == "unified")
    assert candidate["speedup_vs_triton_ar"] == 2
    write_outputs(result, out, plots=False)
    first = (out / "audit.json").read_bytes()
    write_outputs(aggregate(root, upgraded=upgraded), out, plots=False)
    assert (out / "audit.json").read_bytes() == first
    text = (out / "tables.md").read_text()
    assert all(f"## Table {table}" in text for table in range(1, 5))
    assert "unified" in text


def test_duplicate_cases_and_malformed_inputs_are_visible(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    path = _write(root, "triton-ar", {"id": "c1", "concurrency": 1}, [_request([1, 2])])
    (root / "duplicate.json").write_bytes(path.read_bytes())
    (root / "invalid.json").write_text("{")
    data = aggregate(root)
    assert len(data["rows"]) == 1
    assert any(issue["kind"] == "duplicate_case" for issue in data["issues"])
    assert any(issue["kind"] == "invalid_json" for issue in data["issues"])


def test_paired_prompt_fingerprint_prevents_unmatched_speedup_and_retains_quality(tmp_path):
    case = {"id": "radix-clip-turn2", "modality": "video", "table": 3, "turn": 2, "concurrency": 1}
    first = _request([1, 2, 3], cached=80)
    second = _request([1, 2, 3], cached=90)
    first["workload_evidence"] = {"prompt_sha256": "prompt-a", "media_identity": "clip"}
    second["workload_evidence"] = {"prompt_sha256": "prompt-b", "media_identity": "clip"}
    _write(tmp_path, "triton-ar", case, [first])
    _write(tmp_path, "vela-static", case, [second],
           audit={"official_answers": 1, "official_correct": 0, "cache_target_99pct_count": 0})
    result = aggregate(tmp_path)
    ablation = next(r for r in result["rows"] if r["arm"] == "vela-static")
    assert ablation["official_answer_accuracy"] == 0
    assert ablation["speedup_vs_triton_ar"] is None
    assert ablation["comparison_verified"] is False
    assert result["issues"][-1]["kind"] == "input_mismatch"


def test_table3_timing_keeps_client_scheduler_and_gpu_domains_separate(tmp_path):
    case = {"id": "hot-turn2", "table": 3, "modality": "video", "concurrency": 1, "turn": 2}
    sglang = _request([1, 2, 3], first=0.4, end=1.0)
    sglang.update(
        native_engine_timing={"clock": "sglang_scheduler_monotonic", "scheduled_s": 1200.0,
                              "first_token_s": 1200.125, "last_token_s": 1200.625},
        gpu_prefill_ms=3.25,
        native_meta={"forward_entry_time": 1700342514, "request_finished_ts": 1700342515},
    )
    vllm = _request([1, 2, 3], first=0.3, end=0.75)
    vllm.update(
        native_engine_timing={"clock": "vllm_engine_core_monotonic", "scheduled_s": 7280.0,
                              "first_token_s": 7280.25, "last_token_s": 7280.5},
        native_meta={"prefill_time": 0.25},  # Wall interval is not device timing.
    )
    for request in (sglang, vllm):
        request["workload_evidence"] = {"prompt_sha256": "same-prompt", "media_identity": "same-video"}
    _write(tmp_path, "triton-ar", case, [sglang])
    _write(tmp_path, "vllm-ar", case, [vllm])
    result = aggregate(tmp_path)
    rows = {row["arm"]: row for row in result["rows"]}
    assert rows["triton-ar"]["client_e2e_ms"] == 1000
    assert rows["triton-ar"]["engine_service_ms"] == 625
    assert rows["triton-ar"]["engine_prefill_ms"] == 125
    assert rows["triton-ar"]["gpu_prefill_ms"] == 3.25
    assert rows["triton-ar"]["decode_tok_s"] == 4
    assert rows["vllm-ar"]["client_e2e_ms"] == 750
    assert rows["vllm-ar"]["engine_service_ms"] == 500
    assert rows["vllm-ar"]["engine_prefill_ms"] == 250
    assert rows["vllm-ar"]["engine_service_speedup_vs_triton_ar"] == 1.25
    assert rows["vllm-ar"]["gpu_prefill_ms"] is None
    assert rows["vllm-ar"]["decode_tok_s"] == 8
    write_outputs(result, tmp_path / "report", plots=False)
    markdown = (tmp_path / "report" / "tables.md").read_text()
    assert "| Engine prefill p50 ms | GPU prefill p50 ms | Engine service speedup |" in markdown
    assert "| Native decode p50 tok/s |" in markdown
    columns = (tmp_path / "report" / "tables.csv").read_text().splitlines()[0].split(",")
    assert set(("client_e2e_ms", "engine_service_ms", "engine_prefill_ms", "gpu_prefill_ms", "decode_tok_s")) <= set(columns)


def test_video_decode_uses_scheduler_timestamps_when_client_delivery_is_coalesced(tmp_path):
    case = {"id": "video-16k-c4", "table": 2, "modality": "video", "concurrency": 4}
    row = _request([1, 2, 3], first=3.999, end=4.0)
    row["native_engine_timing"] = {"clock": "sglang_scheduler_monotonic", "scheduled_s": 100.0,
                                  "first_token_s": 101.0, "last_token_s": 103.0}
    _write(tmp_path, "flashinfer-ar", case, [row])
    actual, = aggregate(tmp_path)["rows"]
    assert actual["decode_tok_s"] == 1.0
    assert actual["native_decode_samples"] == 1
    assert actual["tpot_p50_ms"] == pytest.approx(0.5)


@pytest.mark.parametrize("raw", [
    {"clock": "realtime_and_monotonic", "scheduled_s": 1.2, "first_token_s": 1.3, "last_token_s": 1.5},
    {"clock": "sglang_scheduler_monotonic", "scheduled_s": 1.3, "first_token_s": 1.2, "last_token_s": 1.5},
    {"clock": "vllm_engine_core_monotonic", "scheduled_s": 0, "first_token_s": 1.2, "last_token_s": 1.5},
    {},
])
def test_table3_unavailable_or_reversed_native_clock_stays_null(tmp_path, raw):
    case = {"id": "cold-turn1", "table": 3, "modality": "video", "concurrency": 1, "turn": 1}
    row = _request([1, 2], end=0.3)
    row.update(native_engine_timing=raw, gpu_prefill_ms=-1000,
               native_meta={"forward_entry_time": 1700342514, "request_finished_ts": 1700342515,
                            "prefill_finished_time": 1700342514.25})
    _write(tmp_path, "triton-ar", case, [row])
    actual, = aggregate(tmp_path)["rows"]
    assert actual["client_e2e_ms"] == 300
    assert actual["engine_service_ms"] is actual["gpu_prefill_ms"] is actual["decode_tok_s"] is None
    assert actual["engine_prefill_ms"] is actual["engine_service_speedup_vs_triton_ar"] is None


def test_unified_primary_manifest_coverage_tracks_controls_and_new_vela_weights(tmp_path):
    controls, unified = tmp_path / "controls", tmp_path / "unified"
    controls.mkdir()
    unified.mkdir()
    case = {"id": "shared-burst", "modality": "video", "table": 3, "concurrency": 4}
    _write(controls, "triton-ar", case, [_request([1, 2])])
    _write(unified, "vela-triton", case, [_request([1, 2])])
    # A stale pre-upgrade ablation cannot satisfy the unified-primary campaign.
    _write(controls, "vela-static", case, [_request([1, 2])])
    manifest = {"runs": [{"table": 3, "arm": name, "workloads": [case]}
                         for name in ("triton-ar", "vela-triton", "vela-static")]}
    normal = aggregate(controls, upgraded=unified, manifest=manifest)
    assert normal["coverage"]["scope"] == "baseline"
    assert normal["coverage"]["missing"] == [[3, "vela-triton", "shared-burst"]]
    primary = aggregate(controls, upgraded=unified, manifest=manifest, unified_primary=True)
    assert primary["coverage"]["scope"] == "controls_and_unified_vela"
    assert primary["coverage"]["missing"] == [[3, "vela-static", "shared-burst"]]
    _write(unified, "vela-static", case, [_request([1, 2])])
    full = aggregate(controls, upgraded=unified, manifest=manifest, unified_primary=True)
    assert full["coverage"]["observed_workloads"] == 3
    assert not full["coverage"]["missing"]


def _overlay_manifest(*entries):
    runs = {}
    for arm, work in entries:
        runs.setdefault((work["table"], arm), []).append(work)
    return {"runs": [{"table": number, "arm": arm, "workloads": workloads}
                     for (number, arm), workloads in runs.items()]}


def _matched(*, prompt="p", media="m", end=.3):
    row = _request([1, 2, 3], end=end)
    row["workload_evidence"] = {"prompt_sha256": prompt, "media_identity": media}
    return row


def test_sprint8_case_overlay_retains_exact_64k_and_tombstones_missing_fresh_cases(tmp_path):
    old, fresh, jobs = (tmp_path / name for name in ("old", "fresh", "jobs"))
    for path in (old, fresh, jobs):
        path.mkdir()
    low = {"id": "video-16384-c1", "table": 2, "visual_tokens": 16384, "concurrency": 1}
    high = {"id": "video-65536-c1", "table": 2, "visual_tokens": 65536, "concurrency": 1}
    old_path = _write(old, "triton-ar", low, [_matched(end=.5)])
    old_payload = json.loads(old_path.read_text())
    old_payload["cases"].append({**old_payload["cases"][0], "workload": high})
    old_path.write_text(json.dumps(old_payload))
    manifest = _overlay_manifest(("triton-ar", low), ("triton-ar", high))
    fresh_manifest = _overlay_manifest(("triton-ar", low))
    pending = aggregate(old, manifest=manifest, fresh=fresh, fresh_manifest=fresh_manifest, fresh_jobs=jobs)
    rows = {r["workload"]["id"]: r for r in pending["rows"]}
    assert rows[low["id"]]["status"] == "unavailable"
    assert rows[low["id"]]["resolution"] == "pending"
    assert rows[low["id"]]["valid_output_tok_s"] is None
    assert rows[high["id"]]["source"] == {
        "phase": "phase6", "file": old_path.name, "sha256": hashlib.sha256(old_path.read_bytes()).hexdigest(),
    }
    (jobs / "table2-triton-ar.json").write_text(json.dumps({"table": 2, "arm": "triton-ar", "status": "failed"}))
    terminal = aggregate(old, manifest=manifest, fresh=fresh, fresh_manifest=fresh_manifest, fresh_jobs=jobs)
    assert terminal["coverage"]["terminal_without_case"] == [[2, "triton-ar", low["id"]]]
    assert terminal["coverage"]["pending"] == []
    new_path = _write(fresh, "triton-ar", low, [_matched(end=.3)])
    (jobs / "table2-triton-ar.json").write_text(json.dumps({
        "table": 2, "arm": "triton-ar", "status": "complete",
        "receipt_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
    }))
    confirmed = aggregate(old, manifest=manifest, fresh=fresh, fresh_manifest=fresh_manifest, fresh_jobs=jobs)
    rows = {r["workload"]["id"]: r for r in confirmed["rows"]}
    assert rows[low["id"]]["source"]["phase"] == "phase8"
    assert rows[low["id"]]["replaces"] == rows[high["id"]]["source"]
    assert rows[low["id"]]["valid_output_tok_s"] > rows[high["id"]]["valid_output_tok_s"]
    assert not confirmed["coverage"]["missing"]
    (jobs / "table2-triton-ar.json").write_text(json.dumps({
        "table": 2, "arm": "triton-ar", "status": "failed", "reason": "shared_gpu_activity",
        "receipt_sha256": hashlib.sha256(new_path.read_bytes()).hexdigest(),
    }))
    failed = aggregate(old, manifest=manifest, fresh=fresh, fresh_manifest=fresh_manifest, fresh_jobs=jobs)
    row = next(r for r in failed["rows"] if r["workload"]["id"] == low["id"])
    assert row["status"] == "invalid"
    assert failed["issues"][0]["kind"] == "fresh_job_failed"


def test_sprint8_changed_inputs_cannot_replace_a_measured_case_as_valid(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    work = {"id": "image-c1", "table": 1, "concurrency": 1}
    _write(old, "vela-triton", work, [_matched()])
    _write(new, "vela-triton", work, [_matched(prompt="changed")])
    plan = _overlay_manifest(("vela-triton", work))
    audit = aggregate(old, manifest=plan, fresh=new, fresh_manifest=plan)
    row, = audit["rows"]
    assert row["source"]["phase"] == "phase8" and row["status"] == "invalid"
    assert row["comparison_verified"] is False
    assert audit["issues"][0]["kind"] == "fresh_input_mismatch"


def test_analytical_history_is_bound_to_fresh_control_receipt_and_route_is_retained(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    work = {"id": "analytical-16384-316-turn2", "table": 5, "visual_tokens": 16384, "turn": 2}
    row = _matched()
    row["native_engine_timing"] = {"clock": "sglang_scheduler_monotonic", "scheduled_s": 1,
                                   "first_token_s": 1.0625, "last_token_s": 1.125}
    control = _write(new, "triton-ar", work, [row])
    velo = _write(new, "vela-static", work, [row], server_info_after={"scheduler_states": [
        {"velaserve": {"prefix_cache_hits": 1, "visual_route": {
            "static_route": True, "refreshes": {"interval": 1}, "selected_position_digests": ["a", "b"]
        }}}
    ]})
    payload = json.loads(velo.read_text())
    payload["analytical_baseline_sha256"] = hashlib.sha256(control.read_bytes()).hexdigest()
    velo.write_text(json.dumps(payload))
    manifest = _overlay_manifest(("triton-ar", work), ("vela-static", work))
    result = aggregate(old, fresh=new, fresh_manifest=manifest)
    static = next(row for row in result["rows"] if row["arm"] == "vela-static")
    assert static["engine_prefill_ms"] == 62.5
    assert static["native_decode_samples"] == 1
    assert static["route_evidence"]["after"]["selected_position_digests"] == ["a", "b"]
    assert static["engine_service_speedup_vs_triton_ar"] == 1
    payload["analytical_baseline_sha256"] = "stale"
    velo.write_text(json.dumps(payload))
    assert any(i["kind"] == "analytical_history_mismatch"
               for i in aggregate(old, fresh=new, fresh_manifest=manifest)["issues"])
    write_outputs(result, tmp_path / "report", plots=False)
    assert "## Table 3B" in (tmp_path / "report" / "tables.md").read_text()
