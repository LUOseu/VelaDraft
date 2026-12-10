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
