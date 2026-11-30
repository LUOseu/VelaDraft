import itertools
import json
import random
from types import SimpleNamespace

import pytest
import torch

from tests.test_trainer_smoke import _tiny_module


def test_quarter_grid_keeps_text_odd_edges_and_each_image_origin():
    from scripts.benchmark_multifidelity_control import quarter_context

    # Two spans with different coordinate origins, an odd 3x3 grid, and a
    # shorter text-only row. The arrays passed to the trainer stay logical.
    image = torch.zeros(2, 18, dtype=torch.bool)
    image[0, 1:10] = True
    image[0, 11:15] = True
    xyz = torch.arange(18).repeat(3, 2, 1)
    xyz[1, 0, 1:10] = 5 + torch.arange(3).repeat_interleave(3)
    xyz[2, 0, 1:10] = 9 + torch.arange(3).repeat(3)
    xyz[1, 0, 11:15] = torch.tensor([19, 19, 20, 20])
    xyz[2, 0, 11:15] = torch.tensor([6, 7, 6, 7])
    actual = quarter_context(image, xyz, torch.tensor([18, 4]))
    assert actual.tolist() == [
        [0, 1, 3, 7, 9, 10, 11, 15, 16, 17],
        [0, 1, 2, 3, -1, -1, -1, -1, -1, -1],
    ]


def test_ht_expectation_accounts_for_ragged_quotas_and_logical_tail():
    from scripts.benchmark_multifidelity_control import draw_corrections

    anchors = torch.tensor([[2, 7, 9], [5, 0, 0], [2, 3, 0], [0, 0, 0]])
    keep = torch.tensor([[1, 1, 1], [1, 0, 0], [1, 1, 0], [0, 0, 0]], dtype=torch.bool)
    image = torch.tensor([True, True, False, True])
    # Derivatives of the per-anchor full−quarter loss numerators; row 2 is
    # text-only so its matched correction is exactly zero.
    delta = [[1., 7., -2.], [4.], [0., 0.], []]
    seen = set()
    expectation = 0.
    for seed in range(500):
        draw = draw_corrections(anchors, keep, image, .5, .5, random.Random(seed))
        assert draw['eligible_rows'] == [0, 1]
        row, = draw['selected']
        assert draw['p_image'] == .5
        assert row['p_anchor'] == (2 / 3 if row['row'] == 0 else 1.)
        assert row['p_joint'] == draw['p_image'] * row['p_anchor']
        assert row['anchors'] == anchors[row['row'], row['slots']].tolist()
        outcome = row['row'], tuple(row['slots'])
        if outcome in seen:
            continue
        seen.add(outcome)
        prob_outcome = .5 / (3 if row['row'] == 0 else 1)
        expectation += prob_outcome * sum(delta[row['row']][j] for j in row['slots']) / row['p_joint']
    assert seen == {(0, pair) for pair in itertools.combinations(range(3), 2)} | {(1, (0,))}
    assert expectation / 17. == pytest.approx(sum(map(sum, delta)) / 17.)
    with pytest.raises(ValueError, match='shape'):
        draw_corrections(anchors, keep[:, :-1], image, .5, .5, random.Random(1))


def _fixture():
    module = _tiny_module(seed=17)
    module.embed_tokens.requires_grad_(False)
    module.lm_head.requires_grad_(False)
    module.draft_model.spatial_rope_enabled = True
    module.draft_model.spatial_rope_mode = "replace"
    module.draft_model.spatial_rope_sections = (3, 3, 2)
    module.draft_model.spatial_rope_interleaved = True
    module.draft_model.spatial_rope_gates = None
    ids = torch.randint(1, 230, (2, 24))
    image = torch.zeros_like(ids, dtype=torch.bool)
    image[:, 2:6] = True
    xyz = torch.arange(24).repeat(3, 2, 1)
    xyz[1, :, 2:6] = torch.tensor([7, 7, 8, 8])
    xyz[2, :, 2:6] = torch.tensor([7, 8, 7, 8])
    mask = torch.zeros_like(ids, dtype=torch.float)
    mask[0, 8:22] = 1.
    mask[1, 6:12] = 1.
    batch = dict(input_ids=ids, hidden=torch.randn(2, 24, 128), image_mask=image, position3=xyz,
                 loss_mask=mask, lengths=torch.tensor([24, 12]))
    table = (torch.tensor([[8, 14], [9, 0]]), torch.tensor([[1, 1], [1, 0]], dtype=torch.bool))
    return module, batch, table


def test_paired_gradient_matches_real_full_execution_and_uses_fixed_tail_mass():
    from scripts.benchmark_multifidelity_control import draw_corrections, run_arm

    module, batch, (anchors, keep) = _fixture()
    ref, full = run_arm(module, batch, (anchors, keep), "full", 1e6)
    cheap, _ = run_arm(module, batch, (anchors, keep), "cheap", 1e6)
    assert not torch.allclose(ref, cheap, rtol=1e-4, atol=1e-6)
    all_rows = draw_corrections(anchors, keep, batch['image_mask'].any(1), 1., 1., random.Random(1))
    both, logged = run_arm(module, batch, (anchors, keep), "ht", 1e6, all_rows)
    torch.testing.assert_close(both, ref, rtol=3e-5, atol=2e-6)
    assert logged['loss'] == pytest.approx(full['loss'], rel=2e-6)
    # One row and one anchor per draw. The short row has two supervised tail
    # labels vs seven per rich-row anchor. Its own subset mean is inappropriate.
    outcomes = {}
    for seed in range(100):
        draw = draw_corrections(anchors, keep, batch['image_mask'].any(1), .5, .5, random.Random(seed))
        row, = draw['selected']
        key = (row['row'], row['slots'][0])
        if key not in outcomes:
            sample, metrics = run_arm(module, batch, (anchors, keep), "ht", 1e6, draw)
            assert metrics['logical_decay_denominator'] == full['logical_decay_denominator']
            outcomes[key] = row['p_joint'] * sample
        if len(outcomes) == 3:
            break
    assert len(outcomes) == 3
    torch.testing.assert_close(sum(outcomes.values()), ref, rtol=5e-5, atol=5e-6)


@pytest.mark.parametrize("backend", ["checkpoint", "inplace"])
def test_merging_cheap_passes_preserves_signed_ht_gradient(backend):
    from scripts.benchmark_multifidelity_control import draw_corrections, run_arm

    module, batch, table = _fixture()
    module.ce_chunk_size = 3
    module.ce_backward = backend
    for image_fraction, anchor_fraction in ((1., 1.), (1., .5), (.5, .5)):
        for seed in (1, 5):
            draw = draw_corrections(*table, batch['image_mask'].any(1), image_fraction,
                                    anchor_fraction, random.Random(seed))
            separate, expected = run_arm(module, batch, table, "ht", 1e6, draw)
            merged, observed = run_arm(module, batch, table, "ht", 1e6, draw, merge_cheap_passes=True)
            torch.testing.assert_close(merged, separate, rtol=5e-5, atol=4e-6)
            assert observed['logical_decay_denominator'] == expected['logical_decay_denominator']
            assert observed['loss'] == pytest.approx(expected['loss'], rel=2e-6, abs=6e-6)
            assert observed['stages'][0]['name'] == 'cheap_all_with_correction'
            assert all(stage['name'] != 'cheap_correction' for stage in observed['stages'])


def test_bias_corrected_postclip_moments_and_denominator_include_epsilon():
    from scripts.benchmark_multifidelity_control import compare_gradients

    full = torch.tensor([1., 0., 0.])
    other = torch.tensor([0., 1., 0.])
    metrics = compare_gradients(full, other, .5, .25, .05 * full, .05 * other, 1)
    assert metrics['preclip_relative_l2'] == pytest.approx(5 ** .5)
    assert metrics['postclip_cosine'] == pytest.approx(0.)
    assert metrics['vhat_relative_l2'] == pytest.approx(2 ** .5)
    assert metrics['adam_denominator_relative_l2'] == pytest.approx(2 ** .5)
    assert metrics['adam_denominator_mean'] == pytest.approx((1 + 3e-8) / 3)


@pytest.fixture
def disk_control(tmp_path):
    from tests.test_online_mode import _stub_contract, _write_tiny_feature_store
    from vlm_dflash.provenance import identity_from_contract

    module, batch, _ = _fixture()
    model_dir = tmp_path / 'target'
    module.draft_model.config.save_pretrained(model_dir)
    contract = _stub_contract(text={'hidden_size': 64}, rope={'sections': [3, 3, 2], 'interleaved': True},
                              tokens={'image_token_id': 254})
    contract['target']['model_path'] = str(model_dir)
    cfg = {'algorithm': 'dflash', 'drafter': {'num_hidden_layers': 2, 'block_size': 8, 'mask_token_id': 255,
                                             'attention_backend': 'sdpa', 'num_anchors': 4,
                                             'ce_chunk_size': 12, 'ce_backward': 'precompute'},
           'train': {'device': 'cpu', 'draft_dtype': 'float32', 'micro_batch_size': 2, 'max_grad_norm': .1}}
    records = []
    for i in range(4):
        ids = batch['input_ids'][i % 2].clone()
        ids[2:6] = 254
        records.append(dict(input_ids=ids, loss_mask=batch['loss_mask'][0], hidden=batch['hidden'][i % 2],
                            position3=batch['position3'][:, i % 2], image_span=(2, 5, 4), sample_id=str(i),
                            n_image_tokens=4, answer_len=16, prompt_len=8))
    paths = SimpleNamespace(features=tmp_path / 'features', contract=tmp_path / 'contract.json',
                            checkpoint=tmp_path / 'ckpt.pt', config=tmp_path / 'cfg.json', out=tmp_path / 'out')
    paths.config.write_text(json.dumps(cfg))
    paths.contract.write_text(json.dumps(contract))
    _write_tiny_feature_store(paths.features, contract, records, module.embed_tokens.weight.detach())
    torch.save(dict(algorithm='dflash', step=75000, identity=identity_from_contract(contract),
                    model=module.draft_model.state_dict()), paths.checkpoint)
    return paths, cfg


def test_disk_control_rejects_different_checkpoint_consumer_routing(disk_control):
    from scripts.benchmark_multifidelity_control import load_sources
    from vlm_dflash.provenance import IdentityMismatchError

    paths, cfg = disk_control
    checkpoint = torch.load(paths.checkpoint, weights_only=False)
    checkpoint['identity']['draft_layer_ids'] = [1, 0]
    torch.save(checkpoint, paths.checkpoint)
    with pytest.raises(IdentityMismatchError, match='draft_layer_ids'):
        load_sources(paths, cfg)


def test_disk_cli_records_paired_draws_and_actual_optimizer_states(disk_control):
    from scripts.benchmark_multifidelity_control import main

    paths, _ = disk_control
    argv = list(itertools.chain.from_iterable(('--' + key, str(path)) for key, path in vars(paths).items()))
    main(argv + ['--warmup', '0', '--updates', '2', '--draw-seeds', '11', '13'])
    rows = [json.loads(line) for line in (paths.out / 'updates.jsonl').read_text().splitlines()]
    assert len(rows) == 2 and rows[0]['sample_ids'] != rows[1]['sample_ids']
    numel = sum(p.numel() for p in _fixture()[0].draft_model.parameters() if p.requires_grad)
    moments = {}
    for row in rows:
        assert set(row['arms']) == {'full', 'cheap', 'ht_11', 'ht_13'}
        assert row['draw_mean']['count'] == 2
        for name, arm in row['arms'].items():
            assert arm['logical_decay_denominator'] == row['arms']['full']['logical_decay_denominator']
            assert arm['vhat_mean'] > 0 and arm['clip_optimizer_wall_s'] > 0
            moments[name] = .95 * moments.get(name, 0.) + .05 * (arm['clip_scale'] * arm['preclip_norm'])**2 / numel
            assert arm['vhat_mean'] == pytest.approx(moments[name] / (1 - .95**row['update']), rel=2e-5)
            if name.startswith('ht_'):
                assert [s['name'] for s in arm['stages']] == ['cheap_all', 'full_correction', 'cheap_correction']
                assert arm['quarter_context_wall_s'] > 0
        assert row['arms']['full']['vhat_relative_l2'] == 0.
    summary = json.loads((paths.out / 'result.json').read_text())
    assert summary['summary']['full']['clip_frequency'] == 1.
    assert summary['summary']['ht_11']['measured_batches'] == 2


def test_learning_arms_share_anchors_and_export_independently_updated_drafts(disk_control):
    from scripts.train_multifidelity_control import main
    from vlm_dflash.dflash.factory import load_checkpoint
    from vlm_dflash.utils import sha256_file

    paths, _ = disk_control
    original = torch.load(paths.checkpoint, weights_only=False)['model']
    common = list(itertools.chain.from_iterable(
        ('--' + key, str(path)) for key, path in vars(paths).items() if key != 'out'
    ))
    checkpoints = {}
    anchors = {}
    for arm in ('full', 'cheap', 'ht'):
        out = paths.out / arm
        main(common + ['--out', str(out), '--arm', arm, '--updates', '3', '--lr', '.001',
                       '--draw-seed', '11', '--host-threads', '2', '--set', 'train.betas=[0.8,0.9]'])
        rows = [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines()]
        assert [row['epoch'] for row in rows] == [1, 1, 2]
        anchors[arm] = [(row['sample_ids'], row['logical_anchors']) for row in rows]
        assert sum(row['update_wall_s'] for row in rows) == pytest.approx(rows[-1]['active_wall_s'])

        _, checkpoint = load_checkpoint(out / 'ckpt_final.pt')
        checkpoints[arm] = checkpoint['model']
        assert checkpoint['step'] == len(rows)
        assert checkpoint['training_control']['parent_step'] == 75000
        assert checkpoint['training_control']['parent_checkpoint_sha256'] == sha256_file(paths.checkpoint)
        assert any(not torch.equal(original[key], value) for key, value in checkpoint['model'].items())

        numel = sum(param.numel() for param in checkpoint['model'].values())
        moment = 0.
        for row in rows:
            assert row['lr'] == .001
            moment = .9 * moment + .1 * (row['clip_scale'] * row['preclip_norm'])**2 / numel
            assert row['vhat_mean'] == pytest.approx(moment / (1 - .9**row['update']), rel=2e-5)
            assert row['mhat_rms'] > 0. and row['adam_denominator_mean'] > 1e-8
            assert row['update_wall_s'] >= row['wall_s'] > 0.
            if arm == 'ht':
                selected, = row['draw']['selected']
                assert selected['p_joint'] == pytest.approx(.25)
                assert [stage['coefficient'] for stage in row['stages']] == [1., 4., -4.]

        result = json.loads((out / 'result.json').read_text())
        assert result['summary']['clip_frequency'] == 1.
        assert result['summary']['updates_completed'] == 3
        assert result['summary']['stop_reason'] == 'updates'
        assert result['checkpoint_sha256'] == sha256_file(out / 'ckpt_final.pt')

    assert anchors['full'] == anchors['cheap'] == anchors['ht']
    assert all(any(not torch.equal(checkpoints[a][key], checkpoints[b][key]) for key in original)
               for a, b in itertools.combinations(checkpoints, 2))


def test_learning_budget_stops_after_completed_update(disk_control):
    from scripts.train_multifidelity_control import main

    paths, _ = disk_control
    argv = list(itertools.chain.from_iterable(('--' + key, str(path)) for key, path in vars(paths).items()))
    main(argv + ['--arm', 'full', '--updates', '3', '--lr', '.001', '--active-seconds', '1e-9'])
    result = json.loads((paths.out / 'result.json').read_text())
    checkpoint = torch.load(paths.out / 'ckpt_final.pt', weights_only=False)
    assert result['summary']['stop_reason'] == 'active_seconds'
    assert result['summary']['updates_completed'] == checkpoint['step'] == 1
    assert result['summary']['active_wall_s'] >= 1e-9


def test_learning_moment_diagnostics_can_sample_a_fixed_cadence(disk_control):
    from scripts.train_multifidelity_control import main

    paths, _ = disk_control
    argv = list(itertools.chain.from_iterable(('--' + key, str(path)) for key, path in vars(paths).items()))
    main(argv + ['--arm', 'full', '--updates', '3', '--lr', '.001', '--moment-every', '2'])
    rows = [json.loads(line) for line in (paths.out / 'updates.jsonl').read_text().splitlines()]
    assert [row['update'] for row in rows if 'vhat_mean' in row] == [2]
    assert all('preclip_norm' in row for row in rows)
    result = json.loads((paths.out / 'result.json').read_text())
    assert result['moment_every'] == 2
    assert result['summary']['moment_samples'] == 1
