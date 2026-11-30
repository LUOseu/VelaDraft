import gzip
import json

import pytest

from research.vela_v2_runtime_4090.summarize import _native_vllm


def _write_arm(folder, name, arm, tokens, **custom):
    payload = {
        "arm": arm,
        "vllm": "0.22.1",
        "torch": "fixture",
        "device": "fixture",
        "requests": 2,
        "source_sha256": "prepared",
        "target_config_sha256": "target",
        "session_images": {"a": "sha-a", "b": "sha-b"},
        "configuration": {"target": "fixture", "speculative_config": {"model": arm}},
        "sampling": {"temperature": 0, "max_tokens": 4},
        "measurements": [{"seconds": 2.0, "tokens": tokens, "speculative": {"status": "unavailable"}}],
        "worker": [],
        **custom,
    }
    with gzip.open(folder / (name + ".json.gz"), "wt") as target:
        json.dump(payload, target)


def test_native_summary_recomputes_token_equality_and_rejects_unmatched_runs(tmp_path):
    assert _native_vllm(tmp_path) is None
    reference = {"a": [2, 4, 1], "b": [3]}
    _write_arm(tmp_path, "vllm_ar4", "native_ar", reference)
    assert _native_vllm(tmp_path)["status"] == "incomplete"
    _write_arm(tmp_path, "vllm_projected4", "vela_native_projected", reference)
    _write_arm(tmp_path, "vllm_borrowed4", "vela_native_borrowed", {"a": [2, 5, 1], "b": [3]})
    result = _native_vllm(tmp_path)["arms"]["vela_native_borrowed"]
    assert result["request_runs"] == 2 and result["exact_runs"] == 1
    assert result["failures"] == [{"id": "a", "repeat": 0, "index": 1, "target": 4, "draft": 5}]
    assert result["wall_tokens_per_second"] == 2
    _write_arm(tmp_path, "vllm_borrowed4", "vela_native_borrowed", reference, source_sha256="changed")
    with pytest.raises(AssertionError):
        _native_vllm(tmp_path)
