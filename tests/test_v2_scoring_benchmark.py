import json

import pytest
import torch

from tests.test_multifidelity_control import _fixture, disk_control


def test_prehead_replay_matches_native_scoring_on_ragged_real_draft_output():
    from scripts.benchmark_v2_scoring import capture_inputs, scorer_window

    module, batch, table = _fixture()
    expected = module(batch['input_ids'], batch['hidden'], batch['loss_mask'],
                      image_mask=batch['image_mask'], multimodal_position_ids=batch['position3'], anchor_table=table)
    saved, layout = capture_inputs(module, batch, table)
    assert saved[0].shape == (2, 16, 64)
    assert layout['kept_blocks'] == 3 and layout['allocated_rows'] == 32
    reference = None
    for arm in ('dense', 'checkpoint', 'precompute', 'inplace'):
        stats, result = scorer_window(module, saved, arm, 3)
        assert stats['loss'] == pytest.approx(float(expected.loss.detach()), rel=1e-5)
        assert result[0].numel() == int(expected.valid_tokens)
        if reference is None:
            reference = result
            assert stats['student_head_rows'] == 32
        else:
            assert torch.equal(result[0], reference[0])
            torch.testing.assert_close(result[1], reference[1], rtol=2e-4, atol=1e-6)
            rows = int(expected.valid_tokens)
            assert stats['scored_rows'] == rows
            assert stats['student_head_rows'] == (rows * 2 if arm == 'checkpoint' else rows)


def test_scoring_cli_emits_counterbalanced_raw_windows_and_numerical_parity(disk_control):
    from scripts.benchmark_v2_scoring import main

    paths, _ = disk_control
    argv = [s for name, path in vars(paths).items() for s in ('--' + name, str(path))]
    main(argv + ['--batches', '1', '--warmup', '0', '--repeats', '2', '--chunk-size', '3'])
    report = json.loads((paths.out / 'result.json').read_text())
    rows = [json.loads(line) for line in (paths.out / 'windows.jsonl').read_text().splitlines()]
    assert len(rows) == 8 and [r['arm'] for r in rows[:4]] != [r['arm'] for r in rows[4:]]
    for row in rows:
        assert row['q_per_sequence'] * row['samples'] == row['allocated_q_rows']
        assert row['supervised_argmax_mismatches'] == 0
        assert row['hidden_gradient_relative_l2'] < 1e-5
        assert row['wall_s'] > 0 and row['peak_above_resident_bytes'] is None  # CPU allocator
    assert len(report['captures'][0]['hidden_sha256']) == 64
    assert report['frozen_head_bytes'] > 0
