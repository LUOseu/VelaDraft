"""Build reproducible benchmark tables, audit data, and publication figures."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


FORMAT = "velaserve-suite-v1"
TITLE = {
    1: "Natural-EOS image concurrency",
    2: "Long-context video",
    3: "Shared-prefix dialogue and burst",
    5: "Analytical shared-prefix dialogue and burst",
    4: "KV capacity and ablations",
}
DIALOGUE_TABLES = (3, 5)

STOP_KEYS = ("stop_token_ids", "eos_token_ids")


def _number(value):
    return value if type(value) in (float, int) and math.isfinite(value) else None


def _ratio(value, base):
    return value / base if value is not None and base is not None and base > 0 else None


def _percentile(samples, fraction):
    values = sorted(value for value in samples if value is not None)
    if not values:
        return None
    position = (len(values) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (position - low) * (values[high] - values[low])


def _request_times(request):
    submit = _number(request.get("submit_s"))
    end = _number(request.get("terminal_s"))
    first = next((_number(chunk.get("received_s")) for chunk in request.get("chunks", [])
                  if chunk.get("token_count", 0) > 0), None)
    length = len(request.get("tokens", []))
    if submit is None or first is None or end is None or not submit <= first <= end:
        return _number(request.get("ttft_ms")), _number(request.get("tpot_ms")), _number(request.get("e2e_ms"))
    return (first - submit) * 1000, _ratio((end - first) * 1000, length - 1), (end - submit) * 1000


def _table3_times(request):
    submit, end = (_number(request.get(key)) for key in ("submit_s", "terminal_s"))
    client = (end - submit) * 1000 if submit is not None and end is not None and end > submit else None
    measured = request.get("native_engine_timing") or {}
    service = prefill = decode = None
    if measured.get("clock") in ("sglang_scheduler_monotonic", "vllm_engine_core_monotonic"):
        scheduled, first, last = (_number(measured.get(key)) for key in ("scheduled_s", "first_token_s", "last_token_s"))
        if scheduled is not None and first is not None and last is not None and 0 < scheduled <= first <= last:
            service = (last - scheduled) * 1000 if last > scheduled else None
            prefill = (first - scheduled) * 1000 if first > scheduled else None
            length = len(request.get("tokens", []))
            if length > 1 and last > first:
                decode = (length - 1) / (last - first)
    gpu = _number(request.get("gpu_prefill_ms"))
    return dict(client_e2e_ms=client, engine_service_ms=service, engine_prefill_ms=prefill,
                gpu_prefill_ms=gpu if gpu is not None and gpu > 0 else None,
                decode_tok_s=decode)


TABLE3_TIMING_COLUMNS = (
    ("Client E2E p50 ms", "client_e2e_ms"), ("Engine service p50 ms", "engine_service_ms"),
    ("Engine prefill p50 ms", "engine_prefill_ms"),
    ("GPU prefill p50 ms", "gpu_prefill_ms"),
)
TABLE3_COLUMNS = (*TABLE3_TIMING_COLUMNS, ("Engine service speedup", "engine_service_speedup_vs_triton_ar"))


def _first_number(*values):
    return next((number for value in values if (number := _number(value)) is not None), None)


def _queue_ms(request):
    engine = request.get("engine") or {}
    meta = request.get("native_meta") or {}
    queued, scheduled = _number(engine.get("queued_ts")), _number(engine.get("scheduled_ts"))
    if queued is not None and scheduled is not None and scheduled >= queued:
        return 1000 * (scheduled - queued)
    native = _number(meta.get("queue_time"))
    return _first_number(request.get("queue_ms"), meta.get("queue_ms"), 1000 * native if native is not None else None)


def _latency(summary, samples, metric, percentile):
    value = _percentile(samples, percentile / 100)
    return value if value is not None else _number((summary.get(metric) or {}).get(f"p{percentile}"))


def _input_fingerprint(requests):
    pairs = []
    for request in requests:
        evidence = request.get("workload_evidence") or {}
        prompt, media = evidence.get("prompt_sha256"), evidence.get("media_identity")
        if not isinstance(prompt, str) or not isinstance(media, str):
            return None
        pairs.append((prompt, media))
    if not pairs:
        return None
    return hashlib.sha256(json.dumps(sorted(pairs), separators=(",", ":")).encode()).hexdigest()


def _vela_snapshot(case, boundary):
    state = case.get(f"server_info_{boundary}") or {}
    return next((item["velaserve"] for item in state.get("scheduler_states", []) if "velaserve" in item), {})


def _route_evidence(case):
    result = {}
    for boundary in ("before", "after"):
        vela = _vela_snapshot(case, boundary)
        if not vela:
            continue
        route = vela.get("visual_route") or {}
        values = {key: vela[key] for key in ("draft_visual_kv_bytes", "prefix_cache_hits", "prefix_cache_misses",
                                                   "prefix_cache_unverified_media", "prefix_cache_entries",
                                                   "prefix_cache_bytes") if key in vela}
        values.update({key: route[key] for key in
                       ("static_route", "summary_builds", "refreshes", "scored_requests", "selected_position_digests")
                       if key in route})
        result[boundary] = values
    return result or None


def _status_payload(payload, case, variant, slo, *, primary_overlay=False):
    table, arm = payload["table"], payload["arm"]
    workload, requests = case["workload"], case.get("requests", [])
    completed = [request for request in requests if request["status"] == "completed"]
    sampling = {**(payload.get("sampling") or {}), **(case.get("sampling") or {})}
    stop = {token for key in STOP_KEYS for token in (sampling.get(key) or [])}
    summary = case.get("summary") or {}
    scheduler = case.get("scheduler") or {}
    audit = case.get("audit") or {}
    times, prefix, valid_count, eligible, good = [], [], 0, 0, 0
    post_stop = 0
    for request in completed:
        tokens = request.get("tokens", [])
        first_stop = next((i for i, token in enumerate(tokens) if token in stop), None)
        if first_stop is not None and first_stop < len(tokens) - 1:
            post_stop += 1
        valid_count += len(tokens) if first_stop is None else first_stop
        ttft, tpot, e2e = _request_times(request)
        times.append((ttft, tpot, e2e))
        cached = _ratio(_number(request.get("num_cached_tokens")), _number(request.get("prompt_token_count")))
        if cached is not None:
            prefix.append(cached)
        if ttft is not None and tpot is not None:
            eligible += 1
            if ttft <= slo["ttft_ms"] and tpot <= slo["tpot_ms"] and (first_stop is None or first_stop == len(tokens) - 1):
                good += 1

    elapsed = _number(summary.get("seconds"))
    if elapsed is None and requests:
        terminals = [_number(request.get("terminal_s")) for request in requests]
        offered = [_number(request.get("offered_s")) for request in requests]
        if all(value is not None for value in [*terminals, *offered]):
            elapsed = max(terminals) - min(offered)
    timed = list(zip(*times)) if times else [(), (), ()]
    snapshot = case.get("server_info_after") or {}
    vela = next((state["velaserve"] for state in snapshot.get("scheduler_states", [])
                 if "velaserve" in state), {})
    speculative = summary.get("speculative") or scheduler.get("speculative") or {}
    rounds = _number(speculative.get("rounds"))
    count = sum(len(request.get("tokens", [])) for request in completed)
    audited_tokens = _number(audit.get("completed_content_tokens"))
    if audited_tokens is not None and 0 <= audited_tokens <= count:
        valid_count = audited_tokens
    status = "complete" if requests and len(completed) == len(requests) else "incomplete"
    if case.get("status") in ("failed", "invalid", "unavailable"):
        status = case["status"]
    invalid_tokens = sampling.get("ignore_eos") is True or post_stop > 0 or bool(audit.get("post_stop_tokens"))
    stages = case.get("stage_ms") or case.get("stage_breakdown") or {}
    if isinstance(stages, dict) and "cuda_event_ms" in stages:
        stages = stages["cuda_event_ms"]
    qms = [_queue_ms(request) for request in completed]
    timing = [_table3_times(request) for request in completed]
    native_decode = [row["decode_tok_s"] for row in timing if row["decode_tok_s"] is not None]
    extended_timing = table in DIALOGUE_TABLES or (primary_overlay and table == 2)
    table3_timing = timing if extended_timing else []
    table3 = {key: _percentile([row[key] for row in table3_timing], .5) for _, key in TABLE3_TIMING_COLUMNS}
    return {
        **table3,
        "decode_tok_s": _percentile(native_decode, .5), "native_decode_samples": len(native_decode),
        "table3_timing_samples": {key: sum(row[key] is not None for row in table3_timing)
                                  for key in (*table3, "decode_tok_s")}
        if extended_timing else None,
        **({
            "queue_p50_ms": _percentile(qms, .5) if any(value is not None for value in qms)
            else _number((scheduler.get("queue_time_ms") or {}).get("p50")),
            "route_evidence": _route_evidence(case) if table in DIALOGUE_TABLES else None,
            "analytical_baseline_sha256": payload.get("analytical_baseline_sha256") if table == 5 else None,
        } if primary_overlay else {}),
        "variant": variant, "table": table, "arm": arm, "workload": workload,
        "input_fingerprint": _input_fingerprint(requests),
        "status": status, "offered": len(requests), "completed": len(completed),
        "output_tokens_p50": _percentile([len(row.get("tokens", [])) for row in completed], 0.5),
        "prompt_tokens_p50": _percentile([_number(row.get("prompt_token_count")) for row in completed], 0.5),
        "output_tokens": count, "output_tok_s": _ratio(count, elapsed),
        "valid_output_tok_s": _ratio(valid_count, elapsed) if completed and not invalid_tokens else None,
        "post_stop_requests": post_stop, "ignore_eos": sampling.get("ignore_eos"),
        "eos_audit_status": "invalid" if invalid_tokens else ("checked" if stop else "stop_ids_unavailable"),
        "ttft_p50_ms": _latency(summary, timed[0], "ttft_ms", 50),
        "ttft_p99_ms": _latency(summary, timed[0], "ttft_ms", 99),
        "tpot_p50_ms": _latency(summary, timed[1], "tpot_ms", 50),
        "tpot_p99_ms": _latency(summary, timed[1], "tpot_ms", 99),
        "e2e_p99_ms": _latency(summary, timed[2], "e2e_ms", 99),
        "queue_p99_ms": _percentile(qms, 0.99) if any(value is not None for value in qms)
        else _number((scheduler.get("queue_time_ms") or {}).get("p99")),
        "goodput_req_s": _ratio(good, elapsed) if eligible and not invalid_tokens else None,
        "goodput_evaluable_requests": eligible,
        "observed_prefix_fraction": statistics.mean(prefix) if prefix else None,
        "cache_target_99pct_count": _number(audit.get("cache_target_99pct_count")),
        "official_scored": _number(audit.get("official_answers")),
        "official_answer_accuracy": _ratio(_number(audit.get("official_correct")), _number(audit.get("official_answers"))),
        "intended_image_length_count": _number(audit.get("expected_length_count")),
        "video_geometry_mismatches": _number(audit.get("video_geometry_mismatches")),
        "prefix_samples": len(prefix), "al": _ratio(count, rounds),
        "kv_pool_slots": _first_number(case.get("kv_pool_slots"), snapshot.get("max_total_num_tokens"),
                                       scheduler.get("kv_pool_slots")),
        "draft_visual_kv_bytes": _first_number(case.get("draft_visual_kv_bytes"), vela.get("draft_visual_kv_bytes")),
        "peak_vram_bytes": _first_number(case.get("peak_vram_bytes"), case.get("nvml_sampled_peak_bytes")),
        "preemptions": _first_number(scheduler.get("preemption_events"), case.get("preemptions")),
        "queued_requests_peak": _first_number(scheduler.get("max_reported_waiting_requests")),
        "stage_ms": {key: value for key, value in stages.items() if _number(value) is not None}
        if isinstance(stages, dict) else {},
        "speedup_vs_triton_ar": None,
        "engine_service_speedup_vs_triton_ar": None,
        "comparison_verified": None,
    }


def _sources(root, variant, slo, issues, *, phase=None):
    rows, receipts = [], []
    seen = set()
    for path in sorted(root.glob("*.json")):
        try:
            blob = path.read_bytes()
            payload = json.loads(blob)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            issues.append({"kind": "invalid_json", "file": path.name, "detail": str(error)})
            continue
        if not isinstance(payload, dict) or payload.get("format") != FORMAT:
            continue
        receipt = {"variant": variant, "path": path.name, "sha256": hashlib.sha256(blob).hexdigest(),
                   "status": payload.get("status"), "table": payload.get("table"), "arm": payload.get("arm")}
        if phase is not None:
            receipt["phase"] = phase
        receipts.append(receipt)
        if payload.get("status") == "contaminated":
            issues.append({"kind": "external_gpu_occupancy", "file": path.name, "variant": variant})
            continue
        for case in payload.get("cases", []):
            try:
                row = _status_payload(payload, case, variant, slo, primary_overlay=phase is not None)
                if phase is not None:
                    row["source"] = {"phase": phase, "file": path.name, "sha256": receipt["sha256"]}
                key = (row["table"], row["arm"], row["workload"]["id"])
                if row["table"] not in TITLE or not isinstance(key[2], str) or not key[2]:
                    raise ValueError("Unrecognized table or missing workload ID.")
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                issues.append({"kind": "invalid_case", "file": path.name, "detail": str(error)})
                continue
            if key in seen:
                issues.append({"kind": "duplicate_case", "file": path.name, "case": list(key)})
                continue
            seen.add(key)
            rows.append(row)
    return rows, receipts


def _workload_key(row):
    return row["table"], row["arm"], row["workload"]["id"]


def _manifest_workloads(manifest):
    workloads = {}
    for run in (manifest or {}).get("runs", []):
        for work in run["workloads"]:
            key = run["table"], run["arm"], work["id"]
            if key in workloads:
                raise ValueError(f"Duplicate manifest workload {key}.")
            workloads[key] = work
    return workloads


def _sprint8_replacement(key, work):
    table, arm, _ = key
    return ((table == 1 and arm == "vela-triton")
            or (table == 2 and work.get("visual_tokens") in (16384, 32768))
            or (table == 3 and arm in ("vela-triton", "vela-static"))
            or table == 5)


def _shape(work):
    return tuple(work.get(key) for key in (
        "modality", "scenario", "concurrency", "requests", "max_new_tokens", "visual_tokens", "clip_ids", "turn",
        "aperture",
    ))


def _invalidate(row, issues, kind, detail):
    row["status"] = "invalid"
    row["comparison_verified"] = False
    row["validation_error"] = detail
    table, arm, workload = _workload_key(row)
    issues.append({"kind": kind, "table": table, "arm": arm, "workload": workload,
                   "variant": row["variant"], "detail": detail})


def _jobs(directory):
    if directory is None:
        return {}
    jobs = {}
    for path in sorted(Path(directory).glob("table*-*.json")):
        data = json.loads(path.read_text())
        arm, table = data.get("arm"), data.get("table")
        if type(table) is not int or not isinstance(arm, str) or data.get("status") not in {"complete", "failed"}:
            continue
        if (table, arm) in jobs:
            raise ValueError(f"Duplicate terminal job for Table {table} and arm {arm}.")
        jobs[table, arm] = data
    return jobs


def _merge_fresh(frozen, frozen_manifest, fresh_dir, fresh_manifest, fresh_jobs, slo, issues):
    if fresh_manifest is None:
        raise ValueError("A Sprint 8 overlay requires a fresh campaign manifest.")
    old_plan, plan = _manifest_workloads(frozen_manifest), _manifest_workloads(fresh_manifest)
    archived = {_workload_key(row): row for row in frozen if row["variant"] == "baseline"}
    planned_old = {**{key: row["workload"] for key, row in archived.items()}, **old_plan}
    required = {key for key, work in planned_old.items() if _sprint8_replacement(key, work)}
    if required.difference(plan):
        raise ValueError(f"Fresh manifest omitted scheduled replacement {min(required.difference(plan))}.")
    if any(not _sprint8_replacement(key, work) for key, work in plan.items()):
        raise ValueError("Fresh manifest requested a replacement outside the Sprint 8 work or a retained 64K case.")
    jobs = _jobs(fresh_jobs)
    rows, receipts = _sources(Path(fresh_dir), "baseline", slo, issues, phase="phase8")
    receipt_index = {(item["table"], item["arm"]): item for item in receipts}
    seen = {}
    for row in rows:
        key = _workload_key(row)
        if key not in plan:
            issues.append({"kind": "unexpected_fresh_case", "case": list(key)})
            continue
        seen[key] = row
    for key, work in plan.items():
        row = seen.get(key)
        terminal = jobs.get(key[:2])
        prior = archived.get(key)
        if row is None:
            table, arm, _ = key
            at = receipt_index.get((table, arm))
            status = "unavailable"
            row = _status_payload({"table": table, "arm": arm}, {"workload": work, "status": status},
                                  "baseline", slo, primary_overlay=True)
            row["source"] = {"phase": "phase8", "file": at and at["path"], "sha256": at and at["sha256"]}
            row["resolution"] = "terminal_without_case" if terminal and terminal["status"] == "failed" else "pending"
            seen[key] = row
        else:
            row["resolution"] = "observed"
        if terminal is not None:
            row["terminal_job"] = {name: terminal.get(name) for name in ("status", "returncode", "reason", "log")}
        if row["resolution"] == "observed" and fresh_jobs is not None and (
            terminal is None or terminal.get("receipt_sha256") != row["source"]["sha256"]
        ):
            _invalidate(row, issues, "fresh_receipt_mismatch", "Fresh case does not match a terminal job receipt.")
        if row["status"] == "complete" and terminal is not None and terminal["status"] == "failed":
            _invalidate(row, issues, "fresh_job_failed", "A failed job cannot contribute a complete serving measurement.")
        if row["resolution"] == "observed" and _shape(work) != _shape(row["workload"]):
            _invalidate(row, issues, "fresh_shape_mismatch", "Fresh case shape differs from its manifest.")
        if prior is not None:
            row["replaces"] = prior["source"]
            row["retained_input_fingerprint"] = prior["input_fingerprint"]
            row["archived_metrics"] = {key: prior[key] for key in (
                "status", "offered", "completed", "valid_output_tok_s", "ttft_p50_ms", "ttft_p99_ms",
                "tpot_p50_ms", "tpot_p99_ms", "e2e_p99_ms", "queue_p99_ms", "al", "kv_pool_slots",
                "peak_vram_bytes", "client_e2e_ms", "engine_service_ms", "engine_prefill_ms",
                "gpu_prefill_ms", "decode_tok_s",
            )}
            old_hash, new_hash = prior["input_fingerprint"], row["input_fingerprint"]
            if row["status"] == "complete" and (old_hash is None or old_hash != new_hash):
                _invalidate(row, issues, "fresh_input_mismatch", "Fresh and retained prompt/media fingerprints differ.")
        if row["status"] == "complete" and not row["input_fingerprint"]:
            _invalidate(row, issues, "fresh_input_unverified", "Fresh case lacks exact prompt/media fingerprints.")
        if key[0] == 5 and key[1] != "triton-ar" and row["status"] == "complete":
            control = receipt_index.get((5, "triton-ar"))
            if control is None or row["analytical_baseline_sha256"] != control["sha256"]:
                _invalidate(row, issues, "analytical_history_mismatch", "Analytical case does not cite its frozen Triton history.")
    retained = [row for row in frozen if _workload_key(row) not in plan or row["variant"] != "baseline"]
    return [*retained, *seen.values()], receipts, {**old_plan, **plan}


def aggregate(raw, *, upgraded=None, manifest=None, ttft_slo_ms=30000, tpot_slo_ms=100, unified_primary=False,
              fresh=None, fresh_manifest=None, fresh_jobs=None):
    if fresh is None and (fresh_manifest is not None or fresh_jobs is not None):
        raise ValueError("A fresh manifest or terminal job directory requires the fresh overlay.")
    if unified_primary and upgraded is None:
        raise ValueError("Unified-primary coverage requires an upgraded receipt directory.")
    slo = {"ttft_ms": ttft_slo_ms, "tpot_ms": tpot_slo_ms}
    if any(_number(value) is None or value <= 0 for value in slo.values()):
        raise ValueError("Goodput SLOs must be finite positive milliseconds.")
    issues = []
    rows, sources = _sources(Path(raw), "baseline", slo, issues, phase="phase6" if fresh is not None else None)
    if upgraded is not None:
        trained, training_sources = _sources(Path(upgraded), "unified", slo, issues)
        rows.extend(trained)
        sources.extend(training_sources)
    if fresh is not None:
        rows, stage8_sources, overlay_plan = _merge_fresh(rows, manifest, fresh, fresh_manifest, fresh_jobs, slo, issues)
        sources.extend(stage8_sources)
    rows.sort(key=lambda row: (row["table"], row["workload"]["id"], row["variant"], row["arm"]))
    baseline = {
        (row["table"], row["workload"]["id"]): row
        for row in rows if row["variant"] == "baseline" and row["arm"] == "triton-ar" and row["status"] == "complete"
    }
    for row in rows:
        control = baseline.get((row["table"], row["workload"]["id"]))
        if row["status"] == "complete" and control is not None:
            if row["input_fingerprint"] and control["input_fingerprint"]:
                row["comparison_verified"] = row["input_fingerprint"] == control["input_fingerprint"]
                if not row["comparison_verified"]:
                    issues.append({"kind": "input_mismatch", "table": row["table"], "arm": row["arm"],
                                   "workload": row["workload"]["id"], "variant": row["variant"]})
            if (row["comparison_verified"] is not False and not row["video_geometry_mismatches"]
                    and not control["video_geometry_mismatches"]):
                row["speedup_vs_triton_ar"] = _ratio(row["valid_output_tok_s"], control["valid_output_tok_s"])
                if row["table"] in DIALOGUE_TABLES and row["comparison_verified"] and row["speedup_vs_triton_ar"] is not None:
                    row["engine_service_speedup_vs_triton_ar"] = _ratio(control["engine_service_ms"], row["engine_service_ms"])
        if row["eos_audit_status"] == "invalid":
            issues.append({"kind": "invalid_eos", "table": row["table"], "arm": row["arm"],
                           "workload": row["workload"]["id"], "variant": row["variant"]})
    expected = set(overlay_plan if fresh is not None else _manifest_workloads(manifest))
    if unified_primary:
        eligible = [
            row for row in rows
            if row["variant"] == ("unified" if row["arm"].startswith("vela-") else "baseline")
        ]
    else:
        eligible = [row for row in rows if row["variant"] == "baseline"]
    actual = {_workload_key(row) for row in eligible if row.get("resolution", "observed") == "observed"}
    coverage = {
        "scope": "phase6_with_phase8_replacements" if fresh is not None else (
            "controls_and_unified_vela" if unified_primary else "baseline"
        ),
        "expected_workloads": len(expected) if manifest is not None or fresh is not None else None,
        "observed_workloads": len(actual),
        "missing": [list(key) for key in sorted(expected - actual)],
        "unexpected": [list(key) for key in sorted(actual - expected)] if manifest is not None or fresh is not None else [],
    }
    if fresh is not None:
        for status in ("pending", "terminal_without_case"):
            coverage[status] = [list(_workload_key(row)) for row in eligible if row.get("resolution") == status]
    return {"format": "velaserve-suite-audit-v1", "goodput_slo": slo, "coverage": coverage,
            "rows": rows, "issues": issues, "sources": sources}


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    if isinstance(value, int):
        return f"{value:,}"
    return str(value).replace("|", "\\|").replace("\n", " ")


COLUMNS = (
    ("Workload", "workload_id"), ("Arm", "arm"), ("Weights", "variant"), ("Status", "status"),
    ("Complete", "completed"), ("Offered", "offered"), ("Output tok/s", "valid_output_tok_s"),
    ("Native decode p50 tok/s", "decode_tok_s"),
    ("Output tokens p50", "output_tokens_p50"),
    ("Speedup", "speedup_vs_triton_ar"), ("TTFT p50 ms", "ttft_p50_ms"), ("TTFT p99 ms", "ttft_p99_ms"),
    ("TPOT p99 ms", "tpot_p99_ms"), ("E2E p99 ms", "e2e_p99_ms"), ("Queue p99 ms", "queue_p99_ms"),
    ("AL", "al"), ("Prefix hit fraction", "observed_prefix_fraction"), ("KV slots", "kv_pool_slots"),
    ("Official QA accuracy", "official_answer_accuracy"), ("Scored QA", "official_scored"),
    ("Draft visual KV B", "draft_visual_kv_bytes"),
    ("Preemptions", "preemptions"), ("Peak queued", "queued_requests_peak"),
    ("Goodput req/s", "goodput_req_s"), ("Peak MiB", "peak_vram_mib"),
)


def table_label(table, *, analytical=False):
    return {3: "3A", 5: "3B"}.get(table, str(table)) if analytical else str(table)


def write_outputs(result, out, *, plots=True):
    out.mkdir(parents=True, exist_ok=True)
    overlay = result.get("coverage", {}).get("scope") == "phase6_with_phase8_replacements"
    analytical = overlay or any(row["table"] == 5 for row in result["rows"])
    rows = [
        dict(row, workload_id=row["workload"]["id"], peak_vram_mib=_ratio(row["peak_vram_bytes"], 2**20),
             table_label=table_label(row["table"], analytical=analytical), source_phase=(row.get("source") or {}).get("phase"))
        for row in result["rows"]
    ]
    evidence = (("Queue p50 ms", "queue_p50_ms"), ("Source phase", "source_phase")) if overlay else ()
    csv_fields = ["table", *(key for _, key in (*COLUMNS, *TABLE3_COLUMNS, *evidence))]
    if analytical:
        csv_fields.insert(1, "table_label")
    with (out / "tables.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    slo = result["goodput_slo"]
    lines = [
        "# VelaServe flagship benchmark tables", "",
        f"Goodput counts completed requests with measurable TTFT and TPOT within "
        f"{_fmt(slo['ttft_ms'])} ms and {_fmt(slo['tpot_ms'])} ms, divided by wall time.",
        "Speedups use matched complete Triton AR workloads. A dash denotes unavailable telemetry. "
        "TPOT uses client delivery. Native decode uses scheduler timestamps.", "",
    ]
    for table, title in TITLE.items():
        if table == 5 and not analytical:
            continue
        name = table_label(table, analytical=analytical)
        lines.extend([f"## Table {name} — {title}", ""])
        subset = [row for row in rows if row["table"] == table]
        if not subset:
            lines.extend(["No completed receipt is available for this table.", ""])
            continue
        with_native_timing = table in DIALOGUE_TABLES or (overlay and table == 2)
        columns = (*COLUMNS, *TABLE3_COLUMNS, *evidence) if with_native_timing else (*COLUMNS, *evidence)
        if with_native_timing:
            lines.extend([
                "Client E2E uses the request frontend’s monotonic submit-to-terminal clock. Engine service "
                "uses forward entry in SGLang or scheduling in vLLM through the final token in one native clock. "
                "Engine prefill uses the same start through the first token. Decode rate counts "
                "tokens after the first over the first-to-final token interval in that same clock.", "",
                "GPU prefill is the sum of CUDA-event target prefill stream spans recorded for singleton batches. "
                "Shared prefill and missing native observations are reported as unavailable.", "",
            ])
        lines.append("| " + " | ".join(label for label, _ in columns) + " |")
        lines.append("| " + " | ".join("---" for _ in columns) + " |")
        for row in subset:
            lines.append("| " + " | ".join(_fmt(row.get(key)) for _, key in columns) + " |")
        lines.append("")
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    if plots:
        try:
            if __package__:
                from .plots import render
            else:
                from plots import render
            result["figures"] = render(result["rows"], out / "figures")
        except ImportError as error:
            if error.name != "matplotlib":
                raise
            result["plot_status"] = "matplotlib unavailable"
    (out / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--upgraded", type=Path)
    parser.add_argument("--fresh", type=Path, help="Sprint 8 primary receipt directory for case-level replacement.")
    parser.add_argument("--fresh-manifest", type=Path)
    parser.add_argument("--fresh-jobs", type=Path, help="Verify fresh serving receipts against hashed terminal jobs.")
    parser.add_argument("--unified-primary", action="store_true",
                        help="Count baseline controls and upgraded Vela arms together in manifest coverage.")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--ttft-slo-ms", type=float, default=30000)
    parser.add_argument("--tpot-slo-ms", type=float, default=100)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if not args.raw.is_dir():
        parser.error("Raw result directory does not exist.")
    manifest = json.loads(args.manifest.read_text()) if args.manifest else None
    fresh_manifest = json.loads(args.fresh_manifest.read_text()) if args.fresh_manifest else None
    if args.fresh and not args.fresh.is_dir():
        parser.error("Fresh result directory does not exist.")
    if args.fresh_jobs and not args.fresh_jobs.is_dir():
        parser.error("Fresh terminal job directory does not exist.")
    if args.unified_primary and args.upgraded is None:
        parser.error("--unified-primary requires --upgraded.")
    result = aggregate(args.raw, upgraded=args.upgraded, manifest=manifest, unified_primary=args.unified_primary,
                       fresh=args.fresh, fresh_manifest=fresh_manifest, fresh_jobs=args.fresh_jobs,
                       ttft_slo_ms=args.ttft_slo_ms, tpot_slo_ms=args.tpot_slo_ms)
    write_outputs(result, args.out, plots=not args.no_plots)


if __name__ == "__main__":
    main()
