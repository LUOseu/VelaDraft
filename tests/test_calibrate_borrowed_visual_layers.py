import torch


def test_candidates_keep_capture_layers_as_control_and_change_one_source():
    from scripts.calibrate_borrowed_visual_layers import candidate_mappings

    baseline = (1, 5, 9)
    mappings = candidate_mappings(baseline, 11)
    assert mappings[0] == baseline
    assert len(mappings) == len(set(mappings))
    assert {(0, 5, 9), (1, 6, 9), (1, 5, 10)} <= set(mappings)
    assert all(0 <= a < b < c < 11 for a, b, c in mappings)
    assert all(sum(a != b for a, b in zip(candidate, baseline)) <= 1 for candidate in mappings)


def test_prefix_rank_counts_only_consecutive_hits_and_prefers_default_in_ties():
    from scripts.calibrate_borrowed_visual_layers import rank_mappings, survival_counts

    baseline, other = (1, 5, 9), (0, 5, 9)
    proposals = torch.tensor([[[10, 21, 12], [10, 11, 30]], [[10, 11, 20], [20, 11, 12]]])
    target = torch.tensor([[10, 11, 12], [10, 11, 12]])
    counts = survival_counts(proposals, target)
    assert counts.tolist() == [[2, 1, 0], [1, 1, 0]]
    assert rank_mappings([other, baseline], [counts[0].tolist()] * 2, baseline) == [baseline, other]
    assert rank_mappings([other, baseline], [[1, 1, 1], [2, 1, 0]], baseline) == [other, baseline]
