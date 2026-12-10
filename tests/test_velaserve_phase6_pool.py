from scripts.velaserve_suite.phase6_pool import eligible_jobs, separate_result_root, try_lease
from scripts.velaserve_suite.workloads import manifest


def test_spare_gpu_can_start_controls_before_unified_export(tmp_path):
    plan = manifest()
    controls = eligible_jobs(plan, model_ready=False)
    assert len(controls) == 12
    assert controls[0].table == 2
    assert all(not j.arm.startswith("vela-") for j in controls)
    all_jobs = eligible_jobs(plan, model_ready=True)
    assert len(all_jobs) == 22
    assert separate_result_root(tmp_path, controls[0]).name == "controls"
    assert separate_result_root(tmp_path, next(j for j in all_jobs if j.arm == "vela-static")).name == "unified"
    assert all(separate_result_root(tmp_path, job, primary=True).name == "controls" for job in all_jobs)


def test_leases_prevent_two_workers_from_claiming_the_same_job(tmp_path):
    lease = tmp_path / "shared.lock"
    with try_lease(lease) as first, try_lease(lease) as second:
        assert first and not second
    with try_lease(lease) as third:
        assert third
