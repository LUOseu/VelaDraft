"""Additional live checks for the Sprint 5b serving gate."""


def _vela_stats(case):
    state = case.get("server_info_after", {})
    vela = next((row["velaserve"] for row in state.get("scheduler_states", [])
                 if isinstance(row.get("velaserve"), dict)), {})
    return state, vela


def _decode_speed(case):
    tpot = (case["summary"].get("tpot_ms") or {}).get("p50")
    return 1000 / tpot if isinstance(tpot, (float, int)) and tpot > 0 else None


def triton_video(case, *, visual=16384, ar_case=None):
    state, vela = _vela_stats(case)
    speed = _decode_speed(case)
    slots = state.get("max_total_num_tokens")
    ar_speed = _decode_speed(ar_case) if ar_case is not None else None
    speedup = speed / ar_speed if speed is not None and ar_speed is not None else None
    floor = 40 if visual == 32768 else 45
    checks = {
        "vela_verify": vela.get("verify_splitkv") is True and (vela.get("verify_splitkv_planned_layers") or 0) > 0,
        f"decode_min_{floor}_tok_s": speed is not None and speed >= floor,
        "kv_min_114000_slots": isinstance(slots, int) and slots >= 114000,
    }
    if visual == 32768:
        checks["decode_min_1_45x_triton_ar"] = speedup is not None and speedup >= 1.45
    return {
        "decode_tok_s": speed, "triton_ar_decode_tok_s": ar_speed,
        "decode_speedup_vs_triton_ar": speedup, "kv_slots": slots, "checks": checks,
    }


def radix_dialogue(cases, *, borrowed):
    fractions, digests, visual_kv, latency = [], [], [], []
    for case in cases:
        request = case["requests"][0]
        prompt, cached = request.get("prompt_token_count"), request.get("num_cached_tokens")
        fractions.append(cached / prompt if isinstance(prompt, int) and prompt > 0
                         and isinstance(cached, int) else None)
        _, vela = _vela_stats(case)
        digests.append(tuple((vela.get("visual_route") or {}).get("selected_position_digests", ())))
        visual_kv.append(vela.get("draft_visual_kv_bytes"))
        latency.append(case["summary"].get("e2e_ms", {}).get("p50"))
    checks = {"warm_prefix_approx_99_percent": all(x is not None and x >= 0.985 for x in fractions[1:])}
    if borrowed:
        checks.update(dynamic_route=all(digests) and len(set(digests)) > 1,
                      zero_draft_visual_kv=all(value == 0 for value in visual_kv))
    return {"prefix_fractions": fractions, "selection_digests": digests,
            "draft_visual_kv_bytes": visual_kv, "e2e_ms": latency, "checks": checks}
