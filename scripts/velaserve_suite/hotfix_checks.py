"""Additional live checks for the Sprint 5b serving gate."""


def _vela_stats(case):
    state = case.get("server_info_after", {})
    vela = next((row["velaserve"] for row in state.get("scheduler_states", [])
                 if isinstance(row.get("velaserve"), dict)), {})
    return state, vela


def triton_video(case):
    state, vela = _vela_stats(case)
    tpot = (case["summary"].get("tpot_ms") or {}).get("p50")
    speed = 1000 / tpot if isinstance(tpot, (float, int)) and tpot > 0 else None
    slots = state.get("max_total_num_tokens")
    return {
        "decode_tok_s": speed, "kv_slots": slots, "checks": {
            "vela_verify": vela.get("verify_splitkv") is True and (vela.get("verify_splitkv_planned_layers") or 0) > 0,
            "decode_min_45_tok_s": speed is not None and speed >= 45,
            "kv_min_114000_slots": isinstance(slots, int) and slots >= 114000,
        },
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
