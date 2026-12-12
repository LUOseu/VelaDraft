import json

from scripts.velaserve_suite.gates import ARMS, VISUAL, expected_cases, verify_gate


def test_successful_parent_return_cannot_mask_child_gate_failure(tmp_path):
    for name in expected_cases():
        (tmp_path / f"{name}.exit").write_text("0\n")
    (tmp_path / "envelope.exit").write_text("1\n")
    result = verify_gate(tmp_path)
    assert result["status"] == "failed"
    assert result["exit_failures"] == {"envelope": "1"}
    assert not result["missing_exit_files"]


def test_complete_runtime_gate_preserves_independent_performance_target_status(tmp_path):
    def write(name, data):
        (tmp_path / f"{name}.json").write_text(json.dumps(data))

    def video(visual, count):
        return {"status": "complete", "cases": [
            {"summary": {"completed": 1}, "requests": [{
                "video_geometry_matches": True, "native_video": {"video_tokens": visual},
                "num_cached_tokens": 0 if turn == 0 else visual,
            }]} for turn in range(count)
        ]}

    for name in expected_cases():
        (tmp_path / f"{name}.exit").write_text("0\n")
    for name, count in (("kernel-grid", 55), ("kernel-paired", 9)):
        write(name, {"rows": [{"status": "ok", "precision_pass": True}] * count})
    write("envelope", [{"max_abs_error": 0}] * 16)
    for arm in ARMS:
        for visual in VISUAL:
            write(f"{arm}-{visual}", video(visual, 1))
    for arm in ("triton-ar", "triton-vela"):
        write(f"{arm}-radix-32768", video(32768, 4))
    write("video_gate", {"gates": [{"arm": "triton-vela", "status": "fail"}]})
    result = verify_gate(tmp_path)
    assert result["status"] == "complete"
    assert result["performance_targets"][0]["status"] == "fail"
    write("triton-vela-radix-32768", video(32768, 3))
    assert verify_gate(tmp_path)["status"] == "failed"


def test_hotfix_checks_require_real_capacity_speed_and_rerouting():
    from scripts.velaserve_suite.hotfix_checks import radix_dialogue, triton_video

    def case(cached, digest, tpot=20):
        return {"requests": [{"prompt_token_count": 33000, "num_cached_tokens": cached}],
                "summary": {"tpot_ms": {"p50": tpot}, "e2e_ms": {"p50": 3000}},
                "server_info_after": {"max_total_num_tokens": 114064, "scheduler_states": [{"velaserve": {
                    "verify_splitkv": True, "verify_splitkv_planned_layers": 36, "draft_visual_kv_bytes": 0,
                    "visual_route": {"selected_position_digests": [digest]},
                }}]}}

    assert all(triton_video(case(0, "a"))["checks"].values())
    assert not triton_video(case(0, "a", 23))["checks"]["decode_min_45_tok_s"]
    assert all(triton_video(case(0, "a", 24.600834), visual=32768,
                            ar_case=case(0, "ar", 36.189162))["checks"].values())
    assert not triton_video(case(0, "a", 24.600834), visual=32768,
                            ar_case=case(0, "ar", 34))["checks"]["decode_min_1_45x_triton_ar"]
    assert not triton_video(case(0, "a", 26), visual=32768,
                            ar_case=case(0, "ar", 40))["checks"]["decode_min_40_tok_s"]
    assert all(radix_dialogue([case(0, "a"), case(32768, "b"), case(32768, "b"), case(32768, "c")],
                              borrowed=True)["checks"].values())
    stagnant = radix_dialogue([case(0, "a"), case(10, "a"), case(32768, "a"), case(32768, "a")], borrowed=True)
    assert not stagnant["checks"]["dynamic_route"]
    assert not stagnant["checks"]["warm_prefix_approx_99_percent"]


def test_reuse_keeps_old_failure_out_of_new_gate(tmp_path):
    from scripts.velaserve_suite.reuse_gate_controls import PRIOR_REVISION, preserve_controls

    prior = tmp_path / "prior" / "gates"
    prior.mkdir(parents=True)
    (prior.parent / "revision").write_text(PRIOR_REVISION)
    out = tmp_path / "new"
    (prior / "triton-vela-16384.exit").write_text("137")
    (prior / "triton-vela-16384.json").write_text("{}")
    (prior / "kernel-grid.exit").write_text("0")
    (prior / "kernel-grid.json").write_text("{}")
    assert preserve_controls(prior, out) == ["kernel-grid"]
    assert preserve_controls(prior, out) == []
    assert (out / "kernel-grid.json").stat().st_ino == (prior / "kernel-grid.json").stat().st_ino
    assert not (out / "triton-vela-16384.exit").exists()
