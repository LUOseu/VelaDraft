import json
import subprocess
import sys

import pytest

from scripts.velaserve_suite import a800_kernels


@pytest.mark.parametrize("kind, count", [("sglang", 9), ("vllm", 9), ("envelope", 16)])
def test_cli_plan_is_available_without_gpu_packages(tmp_path, kind, count):
    output = tmp_path / "results"
    result = subprocess.run(
        [sys.executable, "-S", "-m", "scripts.velaserve_suite.a800_kernels",
         "--output-dir", str(output), "--bandwidth", "2039", "--kind", kind, "--plan-only"],
        capture_output=True, text=True, check=True,
    )
    plan = json.loads(result.stdout)
    assert plan["kind"] == kind
    assert plan["bandwidth_gb_s"] == 2039
    assert len(plan["cases"]) == count
    assert not output.exists()
    if kind == "envelope":
        assert {c["layout"] for c in plan["cases"]} == {"hnd", "nhd"}
        assert {c["rows"] for c in plan["cases"]} == {16384, 32771}
    else:
        assert {c["length_prefix"] for c in plan["cases"]} == {32768, 65536, 131072}
        assert {c["batch"] for c in plan["cases"]} == {1, 4, 8}
        assert {c["width"] for c in plan["cases"]} == {8}


def test_attention_payload_accounts_for_kernel_query_width():
    elapsed = [100.0, 105.0, 95.0]
    verify = a800_kernels.attention_timing(elapsed, length=32768, batch=4, width=8, bandwidth=2000)
    decode = a800_kernels.attention_timing(elapsed, length=32768, batch=4, width=1, bandwidth=2000)
    assert verify["payload_bytes"] == 4 * (32768 + 8) * 2 * 8 * 128 * 2
    assert decode["payload_bytes"] == 4 * (32768 + 1) * 2 * 8 * 128 * 2
    assert verify["effective_gb_s"] == pytest.approx(verify["payload_bytes"] / 100_000)
    assert verify["hbm_floor_us"] == pytest.approx(verify["payload_bytes"] / 2_000_000)


def test_resume_retries_failed_rows_and_preserves_completed_rows(tmp_path):
    path = tmp_path / "vllm.json"
    plan = a800_kernels.build_plan("vllm", 2000)
    plan["cases"] = plan["cases"][:2]
    seen = []

    def flaky(case):
        seen.append(case["batch"])
        if case["batch"] == 4:
            raise RuntimeError("native FA2 rejected the page table")
        return {"probe": 1}

    assert a800_kernels.run_cases(path, plan, {"cpu_fixture": "test"}, flaky) == 1
    old = json.loads(path.read_text())
    assert [row["status"] for row in old["rows"]] == ["ok", "error"]
    assert "native FA2 rejected the page table" in old["rows"][1]["error"]
    assert a800_kernels.run_cases(path, plan, {"cpu_fixture": "test"},
                                  lambda c: seen.append(c["batch"]) or {"probe": 2}) == 0
    new = json.loads(path.read_text())
    assert seen == [1, 4, 4]
    assert old["signature"] == new["signature"]
    assert old["rows"][0] == new["rows"][0]
    assert [r["probe"] for r in new["rows"]] == [1, 2]


def test_resume_refuses_incompatible_or_altered_results(tmp_path):
    path = tmp_path / "vllm.json"
    plan = a800_kernels.build_plan("vllm", 2000)
    plan["cases"] = plan["cases"][:1]
    assert a800_kernels.run_cases(path, plan, {"runtime": "same"}, lambda _: {"probe": 1}) == 0
    with pytest.raises(ValueError, match="signature"):
        a800_kernels.run_cases(path, plan, {"runtime": "new"}, pytest.fail)
    report = json.loads(path.read_text())
    report["rows"][0]["probe"] = 2
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="signature"):
        a800_kernels.run_cases(path, plan, {"runtime": "same"}, pytest.fail)
