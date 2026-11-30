"""Compare the native verifier's exact sample paths and first disagreements."""

from __future__ import annotations

import gzip
import json
from copy import deepcopy
from math import isfinite
from pathlib import Path

from vlm_dflash.utils import sha256_json, sha256_text

ARM_FORMAT = "vela-native-verifier-arm-v1"
AUDIT_FORMAT = "vela-native-verifier-audit-v1"
MARGIN_THRESHOLD = 0.375
PANEL_SETTINGS = (
    "dtype", "block_size", "max_images", "pixels", "max_new_tokens",
    "gpu_memory_utilization", "max_model_len", "stop_token_ids",
)
MODE_ENGINE = {
    "vllm-bf16": ("vllm", "0.22.1"),
    "vllm-fp32": ("vllm", "0.22.1"),
    "sglang-deterministic": ("sglang", "0.5.23"),
}
STRICT_MODES = ("vllm-fp32", "sglang-deterministic")


def read_artifact(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _valid_tokens(tokens):
    return isinstance(tokens, list) and all(type(token) is int and token >= 0 for token in tokens)


def input_panel(value):
    """Identify the ordered source data and original protocol, independent of path relocation."""
    settings = {key: value[key] for key in PANEL_SETTINGS}
    if settings["dtype"] not in ("bfloat16", "bf16"):
        raise ValueError("The frozen input panel must carry the original BF16 protocol.")
    for key in ("block_size", "max_images", "max_new_tokens", "max_model_len"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"Invalid original protocol field: {key}.")
    if settings["block_size"] < 2 or not _valid_tokens(settings["stop_token_ids"]):
        raise ValueError("The frozen protocol needs a proposal and valid stop token IDs.")
    if not 0 < settings["gpu_memory_utilization"] <= 1:
        raise ValueError("Invalid frozen GPU memory fraction.")
    pixels = settings["pixels"]
    if not 0 < pixels["min_pixels"] <= pixels["max_pixels"]:
        raise ValueError("Invalid frozen pixel limits.")

    rows = []
    for item in value["items"]:
        ids = item["expected_prompt_ids"]
        if not _valid_tokens(ids) or not ids or not isinstance(item["prompt"], str) or not item["prompt"]:
            raise ValueError(f"Missing frozen prompt for {item.get('id')!r}.")
        if len(ids) + settings["max_new_tokens"] + settings["block_size"] > settings["max_model_len"]:
            raise ValueError(f"Frozen context is too short for {item['id']!r}.")
        images = [image["sha256"] for image in item["images"]]
        if (not 0 < len(images) <= settings["max_images"]
                or any(len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest) for digest in images)):
            raise ValueError(f"Missing physical image fingerprints for {item['id']!r}.")
        if not isinstance(item["id"], str) or not item["id"]:
            raise ValueError("Frozen requests must have string IDs.")
        rows.append({"id": item["id"], "prompt_sha256": sha256_text(item["prompt"]),
                     "prompt_ids": ids, "images": images})
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Frozen panel must contain unique request IDs.")
    return sha256_json({"settings": settings, "rows": rows})


def sampler_for(value):
    return {"temperature": 0, "max_tokens": value["max_new_tokens"],
            "stop_token_ids": value["stop_token_ids"], "detokenize": False}


def first_difference(ar, spec):
    offset = next((i for i, (left, right) in enumerate(zip(ar, spec)) if left != right),
                  min(len(ar), len(spec)))
    if offset == len(ar) == len(spec):
        return None
    has_ar, has_spec = offset < len(ar), offset < len(spec)
    return {
        "output_offset": offset,
        "matched_prefix_tokens": offset,
        "partial_match": offset / len(ar) if ar else None,
        "kind": "token_id" if has_ar and has_spec else "continuation_length",
        "ar_token_id": ar[offset] if has_ar else None,
        "spec_token_id": spec[offset] if has_spec else None,
    }


def runtime_error(mode, runtime, width):
    """Admit a lane only when the effective runtime supports its claimed mode."""
    dtype = "float32" if mode == "vllm-fp32" else "bfloat16"
    if (runtime.get("target_dtype") != dtype or runtime.get("kv_cache_dtype") != dtype
            or runtime.get("speculative_tokens") != width):
        return "effective dtype, target KV dtype or proposal width differs"
    if mode == "sglang-deterministic":
        if (runtime.get("enable_deterministic_inference") is not True
                or runtime.get("attention_backend") != "triton"
                or runtime.get("sampling_backend") != "pytorch"):
            return "SGLang deterministic Triton attention and PyTorch sampling are required"
        return None
    backend = "FlexAttentionImpl" if mode == "vllm-fp32" else "FlashAttentionImpl"
    if runtime.get("target_attention") != [backend] or runtime.get("batch_invariant") is not False:
        return "effective vLLM target attention or invariance differs"
    if width is not None and (runtime.get("draft_dtype") != dtype or runtime.get("draft_attention") != [backend]):
        return "effective vLLM DFlash dtype or attention differs"
    if mode == "vllm-fp32" and (
        runtime.get("float32_matmul_precision") != "highest"
        or runtime.get("cuda_matmul_allow_tf32") is not False or runtime.get("cudnn_allow_tf32") is not False
    ):
        return "effective vLLM FP32 matmul or cuDNN precision allows TF32"
    return None


def _transcript(value, report, arm, strict, panel_sha256):
    if report is None:
        return {}, "missing native receipt"
    if report.get("format") == ARM_FORMAT:
        if report.get("status") != "complete":
            return {}, report.get("error", "native collection incomplete")
        mode = report.get("mode")
        valid_modes = STRICT_MODES if strict else ("vllm-bf16",)
        if (mode not in valid_modes or report.get("arm") != arm
                or (report.get("engine"), report.get("engine_version")) != MODE_ENGINE[mode]):
            return {}, "unexpected native arm, mode or engine version"
        width = None if arm == "ar" else value["block_size"] - 1
        if error := runtime_error(mode, report.get("runtime", {}), width):
            return {}, error
        if (report.get("panel_sha256") != panel_sha256 or report.get("sampler") != sampler_for(value)
                or not report.get("target_identity") or (arm != "ar" and not report.get("draft_weights"))):
            return {}, "panel, sampler or model provenance differs or is absent"
        rows = report.get("samples", [])
        ids = [row.get("id") for row in rows]
        allowed = {item["id"] for item in value["items"]}
        if len(ids) != len(set(ids)) or set(ids) - allowed:
            return {}, "duplicate or unexpected native sample IDs"
        return dict(zip(ids, rows, strict=True)), None
    if strict or (report.get("engine"), report.get("engine_version")) != MODE_ENGINE["vllm-bf16"]:
        return {}, "native mode or provenance is unavailable"
    rows = report.get("samples", [])
    if len(rows) != len(value["items"]):
        return {}, "archived transcript does not span the complete ordered panel"
    return {item["id"]: row for item, row in zip(value["items"], rows, strict=True)}, None


def _same_trace(row, trace):
    return (
        trace.get("prompt_ids") == row["prompt_ids"]
        and trace.get("tokens") == row["tokens"]
        and trace.get("finish_reason") == row.get("finish_reason")
        and trace.get("stop_reason") == row.get("stop_reason")
    )


def attach_replay(value, original, replay, arm, *, strict=False):
    """Attach scores to archived tokens only after exact native transcript replay."""
    if original is None or replay is None:
        return original
    original = deepcopy(original)
    panel = input_panel(value)
    base_rows, base_error = _transcript(value, original, arm, strict, panel)
    live_rows, live_error = _transcript(value, replay, arm, strict, panel)
    identities_match = all(key not in original or original[key] == replay.get(key) for key in (
        "mode", "target_identity", "draft_weights", "draft_config_sha256", "device", "engine_sources",
        "common_configuration",
    ))
    if base_error or live_error or not identities_match:
        for row in base_rows.values():
            row["trace_error"] = f"Replay not admitted: {live_error or 'runtime identity differs'}"
        return original
    for key, live in live_rows.items():
        if key not in base_rows:
            continue
        base = base_rows[key]
        if any(base.get(field) != live.get(field) for field in ("prompt_ids", "tokens")):
            base["trace_error"] = "Native replay continuation or prompt differs from the stored transcript."
            continue
        if "finish_reason" not in base:
            base["finish_reason"] = live.get("finish_reason")
            base["stop_reason"] = live.get("stop_reason")
        if not _same_trace(base, live):
            base["trace_error"] = "Native replay terminal reason differs from the stored transcript."
            continue
        replay_fields = ("trace", "trace_error", "native_trace", "native_trace_error", "output_health")
        base.update({field: live[field] for field in replay_fields if field in live})
    return original


def _margin(row, offset, other_token):
    trace = row.get("trace")
    if not trace:
        return {"status": "unavailable", **({"reason": row["trace_error"]} if row.get("trace_error") else {})}
    if not _same_trace(row, trace):
        return {"status": "trace_transcript_differs"}
    if (trace.get("score_kind") != "native_raw_logprob" or offset >= len(row["tokens"])
            or len(trace.get("scores", [])) != len(row["tokens"])):
        return {"status": "unavailable_at_offset"}
    candidates = [entry for entry in trace["scores"][offset]
                  if type(entry.get("logprob")) in (float, int) and isfinite(entry["logprob"])]
    if len({entry["token_id"] for entry in candidates}) < 2:
        return {"status": "fewer_than_two_finite_native_scores"}
    by_id = {entry["token_id"]: entry["logprob"] for entry in candidates}
    top, runner_up = sorted(by_id.values(), reverse=True)[:2]
    if by_id.get(row["tokens"][offset]) != top:
        return {"status": "emitted_token_is_not_a_native_top_candidate", "candidates": candidates}
    return {
        "status": "observed", "score_kind": trace["score_kind"],
        "top1_top2": top - runner_up, "within_margin_threshold": top - runner_up <= MARGIN_THRESHOLD,
        "ar_minus_spec_token": top - by_id[other_token] if other_token in by_id else None,
        "candidates": candidates,
    }


def _state(row, absolute_offset):
    trace = row.get("native_trace")
    if not trace:
        reason = row.get("native_trace_error")
        return {"status": "unavailable", **({"reason": reason} if reason else {})}
    if not _same_trace(row, trace):
        return {"status": "trace_transcript_differs"}
    forwards = []
    for index, event in enumerate(trace.get("forwards", [])):
        positions = event.get("mrope_positions", [])
        offset = absolute_offset - event["logical_start"]
        if len(positions) == 3 and all(0 <= offset < len(axis) for axis in positions):
            forwards.append({
                "forward_index": index, "query_row": offset, "logical_start": event["logical_start"],
                "mrope_positions": [axis[offset] for axis in positions],
                "input_token_id": event.get("input_token_ids", [None] * len(positions[0]))[offset],
                "request_before_sampling": event.get("request_before_sampling"),
                "target_kv": event.get("target_kv"), "cache_contents": event.get("cache_contents"),
            })
    return {"status": "observed" if forwards else "not_recorded_at_offset", "forwards": forwards}


def repetition_signal(tokens):
    """Flag at least eight contiguous repeats of a period of one to 16 IDs."""
    best = None
    for period in range(1, 17):
        span = 0
        for index in range(period, len(tokens)):
            span = span + 1 if tokens[index] == tokens[index - period] else 0
            repeats = 1 + span // period
            if repeats >= 8 and (best is None or repeats > best["repetitions"]):
                best = {"period": period, "repetitions": repeats, "last_output_offset": index}
    return best


def _output_health(row):
    if not _valid_tokens(row.get("tokens")):
        return None
    return {**(row.get("output_health") or {}), "repetition_signal": repetition_signal(row["tokens"])}


def _pair(value, ar_report, spec_report, arm, strict, panel_sha256):
    ar_rows, ar_error = _transcript(value, ar_report, "ar", strict, panel_sha256)
    spec_rows, spec_error = _transcript(value, spec_report, arm, strict, panel_sha256)
    if ar_error or spec_error:
        return {"status": "unavailable", "ar_error": ar_error, "spec_error": spec_error, "cases": []}
    if (ar_report.get("engine") != spec_report.get("engine")
            or ar_report.get("engine_version") != spec_report.get("engine_version")):
        return {"status": "unavailable", "spec_error": "paired engine/build differs", "cases": []}
    identity = ("mode", "package_version", "target_identity", "framework", "device", "engine_sources",
                "common_configuration")
    if ar_report.get("format") == spec_report.get("format") == ARM_FORMAT and any(
        ar_report.get(key) != spec_report.get(key) for key in identity
    ):
        return {"status": "unavailable", "spec_error": "paired runtime or target differs", "cases": []}
    cases = []
    for item in value["items"]:
        key = item["id"]
        ar, spec = ar_rows.get(key, {}), spec_rows.get(key, {})
        prompts_ok = ar.get("prompt_ids") == spec.get("prompt_ids") == item["expected_prompt_ids"]
        ar_tokens, spec_tokens = ar.get("tokens"), spec.get("tokens")
        outputs_ok = all(_valid_tokens(tokens) and 0 < len(tokens) <= value["max_new_tokens"]
                         for tokens in (ar_tokens, spec_tokens))
        rounds = spec.get("rounds")
        spec_ran = outputs_ok and type(rounds) is int and 0 < rounds <= len(spec_tokens)
        terminal = all(
            receipt.get("format") != ARM_FORMAT or row.get("finish_reason") in ("stop", "length")
            for receipt, row in ((ar_report, ar), (spec_report, spec))
        )
        diff = first_difference(ar_tokens, spec_tokens) if prompts_ok and outputs_ok and terminal else None
        if diff is not None:
            offset = diff["output_offset"]
            predicting_position = len(item["expected_prompt_ids"]) + offset - 1
            diff.update(
                input_position_predicting_token=predicting_position,
                reference_margin=_margin(ar, offset, diff["spec_token_id"]),
                spec_margin=_margin(spec, offset, diff["ar_token_id"]),
                ar_state=_state(ar, predicting_position),
                spec_state=_state(spec, predicting_position),
            )
            diff["spec_margin"]["spec_minus_ar_token"] = diff["spec_margin"].pop("ar_minus_spec_token", None)
        valid = prompts_ok and outputs_ok and spec_ran and terminal
        cases.append({
            "id": key, "image_sha256": [image["sha256"] for image in item["images"]],
            "expected_prompt_ids": item["expected_prompt_ids"], "prompt_ids_exact": prompts_ok,
            "ar_prompt_ids": ar.get("prompt_ids"), "spec_prompt_ids": spec.get("prompt_ids"),
            "ar_tokens": ar_tokens, "spec_tokens": spec_tokens, "native_verify_rounds": rounds,
            "ar_finish_reason": ar.get("finish_reason"), "spec_finish_reason": spec.get("finish_reason"),
            "ar_stop_reason": ar.get("stop_reason"), "spec_stop_reason": spec.get("stop_reason"),
            "ar_output_health": _output_health(ar), "spec_output_health": _output_health(spec),
            "valid": valid, "token_exact": diff is None if valid else None, "first_difference": diff,
        })
    invalid = sum(not case["valid"] for case in cases)
    mismatches = [case for case in cases if case["valid"] and case["first_difference"] is not None]
    margins = [case["first_difference"]["reference_margin"] for case in mismatches]
    observed = [margin for margin in margins if margin["status"] == "observed"]
    health_checked = [case for case in mismatches if all(
        "unknown_token_offsets" in case[key] for key in ("ar_output_health", "spec_output_health")
    )]
    flagged = [case["id"] for case in mismatches
               if any(health.get("unknown_token_offsets") or health.get("literal_unk_count") or health["repetition_signal"]
                      for health in (case["ar_output_health"], case["spec_output_health"]))]
    narrow = sum(margin["within_margin_threshold"] for margin in observed)
    summary = {
        "expected": len(value["items"]), "paired": len(cases) - invalid, "invalid_pairs": invalid,
        "exact": len(cases) - invalid - len(mismatches), "disagreements": len(mismatches),
        "reference_margins_observed": len(observed),
        "narrow_reference_margins": narrow,
        "repetition_screened_disagreements": len(mismatches),
        "mismatches_with_both_output_health_checks": len(health_checked),
        "unknown_or_repetition_signal_ids": flagged,
        "partial_match_mean_disagreements": (
            sum(case["first_difference"]["partial_match"] for case in mismatches) / len(mismatches)
            if mismatches else None
        ),
    }
    result = {"status": "mismatch" if mismatches else ("incomplete" if invalid else "exact"),
              "engine": ar_report["engine"], "engine_version": ar_report["engine_version"],
              "mode": ar_report.get("mode", "archived_vllm_bf16"), "summary": summary, "cases": cases}
    if not strict:
        result["forensics"] = (
            "needs_investigation" if flagged or narrow != len(observed) else
            "incomplete" if invalid or len(observed) != len(mismatches) or len(health_checked) != len(mismatches) else
            "narrow_reference_margins_observed" if mismatches else "no_disagreements"
        )
    return result


def audit(value, ar, specs, *, strict_ar=None, strict_specs=None, expected_rows=32):
    if len(value["items"]) != expected_rows or expected_rows < 1:
        raise ValueError(f"Expected {expected_rows} frozen panel rows, received {len(value['items'])}.")
    if not specs:
        raise ValueError("Specify at least one speculative arm.")
    panel_sha256 = input_panel(value)
    observations = {arm: _pair(value, ar, result, arm, False, panel_sha256) for arm, result in specs.items()}
    signatures = {
        arm: [(case["id"], case["first_difference"]["output_offset"])
              for case in pair["cases"] if case["valid"] and case["first_difference"] is not None]
        for arm, pair in observations.items()
        if pair.get("summary", {}).get("paired") == expected_rows
    }
    strict_specs = strict_specs or {}
    strict = {arm: _pair(value, strict_ar, strict_specs.get(arm), arm, True, panel_sha256)
              for arm in dict.fromkeys((*specs, *strict_specs))}
    source_identity = {}
    for arm, pair in strict.items():
        source_identity[arm] = "unavailable"
        bf16_arm, strict_arm = specs.get(arm) or {}, strict_specs.get(arm) or {}
        keys = ("draft_weights", "draft_config_sha256")
        if all(bf16_arm.get(key) and strict_arm.get(key) for key in keys):
            if any(bf16_arm[key] != strict_arm[key] for key in keys):
                pair.update(status="unavailable", spec_error="BF16 and strict source draft identities differ")
                source_identity[arm] = "different"
            else:
                source_identity[arm] = "matched"
    ar_identity = (ar or {}).get("target_identity")
    if ar_identity and (strict_ar or {}).get("target_identity") not in (ar_identity, None):
        for pair in strict.values():
            pair.update(status="unavailable", ar_error="BF16 and strict target identities differ")
    mode = (strict_ar or {}).get("mode")
    strict_status = (
        "unavailable" if not strict_ar and not strict_specs else
        "mismatch" if any(pair["status"] == "mismatch" for pair in strict.values()) else
        "pass" if all(pair["status"] == "exact" for pair in strict.values()) else "incomplete"
    )
    same_engine = bool(ar and strict_ar and ar.get("engine") == strict_ar.get("engine"))
    if strict_status == "mismatch":
        finding = "strict_disagreement_persists"
    elif strict_status == "pass" and any(signatures.values()):
        if not same_engine:
            finding = "different_engine_strict_parity"
        elif ar_identity and all(identity == "matched" for identity in source_identity.values()):
            finding = "precision_or_backend_sensitive"
        else:
            finding = "strict_panel_parity_with_historical_disagreements"
    else:
        finding = "unresolved"
    return {
        "format": AUDIT_FORMAT, "panel_sha256": panel_sha256, "panel_rows": expected_rows,
        "frozen_protocol": {key: value[key] for key in PANEL_SETTINGS},
        "definitions": {
            "positions": "Zero-based continuation offsets; the input row at prompt length + offset - 1 predicts that token.",
            "partial_match": "Common prefix length divided by the full AR continuation length.",
            "margin": "Difference between the top two native raw log probabilities after an identical trace replay.",
            "scope": "Greedy token ID parity over the specified panel and observed runtime. Audit-only execution.",
        },
        "bf16": {"margin_threshold": MARGIN_THRESHOLD, "arms": observations, "disagreement_signatures": signatures,
                 "shared_disagreement_sites": len(signatures) > 1 and len({tuple(s) for s in signatures.values()}) == 1},
        "strict": {"status": strict_status, "mode": mode, "same_engine_as_bf16": same_engine, "arms": strict,
                   "device": (strict_ar or {}).get("device"), "cross_mode_source_draft_identity": source_identity},
        "attribution": {"finding": finding, "root_cause": "unresolved",
                        "candidate_causes": ["numerical width effects", "M-RoPE alignment", "KV rollback",
                                             "speculative acceptance or scheduling"]},
    }
