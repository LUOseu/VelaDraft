from scripts.velaserve_suite.sprint8 import all_idle, competing_processes, complete_native_timings, replay_manifest


def test_replay_manifest_filters_only_the_preserved_64k_workloads():
    manifest = replay_manifest(96)
    runs = manifest["runs"]
    assert len(runs) == 13
    assert [(r["table"], r["arm"]) for r in runs[:2]] == [(1, "vela-triton"), (2, "triton-ar")]
    video = [r for r in runs if r["table"] == 2]
    assert len(video) == 6
    assert all([c["id"] for c in r["workloads"]] == [
        "video-16384-c1", "video-32768-c1", "video-16384-c2", "video-16384-c4",
    ] for r in video)
    assert sum(len(r["workloads"]) for r in runs) == 150


def test_serial_video_guard_accepts_only_the_leased_process_group():
    devices = [{"index": index, "used_mib": 15, "pids": []} for index in range(4)]
    assert all_idle(devices)
    devices[3]["pids"] = [40, 41]
    assert not all_idle(devices)
    assert competing_processes(devices, 3, 40, lambda pid: 40) == []
    devices[0]["pids"] = [21]
    devices[3]["pids"] += [90]
    assert competing_processes(devices, 3, 40, lambda pid: 40 if pid in (40, 41) else pid) == [
        {"gpu": 0, "pid": 21, "process_group": 21}, {"gpu": 3, "pid": 90, "process_group": 90},
    ]


def test_replay_requires_ordered_native_timing_on_every_measured_request():
    stamp = {"clock": "sglang_scheduler_monotonic", "scheduled_s": 20., "first_token_s": 20.5, "last_token_s": 22.}
    row = {"status": "completed", "native_engine_timing": stamp}
    receipt = {"cases": [{"status": "complete", "workload": {"requests": 1}, "requests": [row]}]}
    assert complete_native_timings(receipt)
    stamp["last_token_s"] = 20.25
    assert not complete_native_timings(receipt)
    row.pop("native_engine_timing")
    assert not complete_native_timings(receipt)
