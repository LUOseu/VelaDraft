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
