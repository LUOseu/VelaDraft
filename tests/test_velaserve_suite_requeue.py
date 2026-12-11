import json

from scripts.velaserve_suite.requeue_occupied import interrupted_profiles, requeue


def test_occupied_profile_is_requeued_with_its_clean_sibling_retained(tmp_path):
    stem = 'table3-vela-static'
    jobs, results = tmp_path / 'jobs', tmp_path / 'controls'
    jobs.mkdir()
    profiles = results / '.profiles' / stem
    for frame in (256, 512):
        (profiles / str(frame)).mkdir(parents=True)
    (profiles / '256' / f'{stem}.json').write_text('{"status":"complete"}')
    (profiles / '512' / f'{stem}.json').write_text('{"status":"failed"}')
    (jobs / f'{stem}.json').write_text('{"status":"failed"}')
    (jobs / f'{stem}.log').write_text('external occupancy')
    report = {'profile_failures': [{'frames': 512, 'error': {'type': 'PhysicalGPUOccupied'}}]}
    (results / f'{stem}.json').write_text(json.dumps(report))
    assert interrupted_profiles({**report, 'profile_failures': [*report['profile_failures'],
                         {'frames': 1024, 'error': {'type': 'OutOfMemoryError'}}]}) == set()
    archive = requeue(tmp_path, stem)
    assert (archive / 'job.log').read_text() == 'external occupancy'
    assert (archive / 'profile-512' / f'{stem}.json').is_file()
    assert (profiles / '256' / f'{stem}.json').is_file()
    assert not (jobs / f'{stem}.json').exists()
    assert requeue(tmp_path, stem) is None


def test_completed_job_is_preserved_when_an_older_occupancy_file_remains(tmp_path):
    stem = 'table1-vllm-ar'
    jobs, controls = tmp_path / 'jobs', tmp_path / 'controls'
    jobs.mkdir()
    controls.mkdir()
    (jobs / f'{stem}.json').write_text('{"status":"complete"}')
    (controls / f'{stem}.json').write_text('{"status":"complete"}')
    (controls / f'{stem}.occupancy.jsonl').write_text('{"gpu":1,"pid":29}\n')
    assert requeue(tmp_path, stem) is None
    assert (controls / f'{stem}.json').is_file()
