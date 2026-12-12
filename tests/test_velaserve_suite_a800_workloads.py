from hashlib import sha256
import json

import pytest

from scripts.velaserve_suite import workloads


def inventory(**overrides):
    return {clip: {"frames": count} for clip, count in {
        **dict.fromkeys(workloads.VIDEO_IDS, 1024), "801": 2300, "802": 2048, "803": 2047, **overrides,
    }.items()}


def test_a800_case_checksums_survive_integer_counter_keys():
    counts = {2: 1, 16: 3}
    original = {"server_info_after": {"scheduler_states": [{"velaserve": {
        "proposal_graph": {"replays_by_batch": counts},
        "verify_budget": {"roofline": {"exact_ar_rows_by_batch": counts}},
    }}]}}
    stored = json.loads(json.dumps(original))
    assert workloads.receipt_sha256(original) == workloads.receipt_sha256(stored)
    legacy = sha256(json.dumps(original, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert workloads.legacy_a800_case_sha256(stored) == legacy
    stored["server_info_after"]["scheduler_states"][0]["velaserve"]["proposal_graph"]["replays_by_batch"]["16"] = 4
    assert workloads.legacy_a800_case_sha256(stored) != legacy


@pytest.mark.parametrize("arm", workloads.TABLE_ARMS[2])
def test_a800_table2_keeps_shared_short_panel_and_admits_only_long_sources(arm):
    cases = workloads.a800_cases(2, arm, inventory())
    assert {c.visual_tokens for c in cases} == {16384, 32768, 65536, 131072}
    assert all(c.clip_ids == workloads.VIDEO_IDS for c in cases if c.visual_tokens < 131072)
    long_case, = [c for c in cases if c.visual_tokens == 131072]
    assert long_case.clip_ids == ("801", "802")
    assert long_case.frames == 2048 and long_case.requests == 2


def test_a800_table2_omits_short_128k_sources_without_reducing_standard_panel():
    cases = workloads.a800_cases(2, "triton-ar", inventory(**{"801": 2047, "802": 2047, "403": 900}))
    assert {c.visual_tokens for c in cases} == {16384, 32768}
    assert all(c.clip_ids == workloads.VIDEO_IDS for c in cases)


def test_a800_analytical_media_eligibility_and_capacity_matrix():
    analytical = workloads.a800_cases(5, "vela-static", inventory(**{"555": 900}))
    assert [(c.visual_tokens, c.clip_ids) for c in analytical[::5]] == [
        (16384, ("316",)), (16384, ("555",)), (32768, ("316",)), (32768, ("555",)), (65536, ("316",)),
    ]
    assert workloads.a800_cases(3, "vela-static", inventory()) == workloads.table_cases(3, "vela-static")
    capacity = workloads.a800_cases(4, "vela-no-text-prefill", inventory())
    assert {c.concurrency for c in capacity if c.visual_tokens == 32768} == {4, 8, 12}
    assert all(c.aperture == "text-prefill" for c in capacity)


def test_a800_rejects_inventory_that_cannot_demonstrate_frame_counts():
    with pytest.raises(ValueError, match="316.*frames"):
        workloads.a800_cases(2, "triton-ar", {"316": {"frames": True}})
