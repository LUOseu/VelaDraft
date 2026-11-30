import pytest
import torch

from vlm_dflash.page_summary_route import VisualPageSummary


@pytest.mark.parametrize("page_size", [32, 64])
def test_signed_gqa_page_envelope_uses_visible_non_sink_keys(page_size):
    length = page_size * 2 + 5
    keys = -torch.arange(1, length * 4 + 1, dtype=torch.float32).reshape(length, 2, 2)
    keys[:4] = 10_000
    positions = torch.arange(length) * 3 + 7
    query = torch.tensor([[1., -2.], [-3., 1.], [2., 1.], [-1., 4.]])
    summary = VisualPageSummary.from_keys(keys, positions, page_size=page_size)

    expected = []
    grouped = query.reshape(2, 2, 2)
    for start in range(0, length, page_size):
        page = keys[max(start, 4):start + page_size]
        chosen_bound = torch.where(grouped >= 0, page.amax(0)[:, None], page.amin(0)[:, None])
        bound = (chosen_bound * grouped).sum(-1)
        exact = torch.einsum("ghd,rgd->ghr", grouped, page)
        assert torch.all(bound >= exact.amax(-1))
        expected.append(bound.mean() * 0.5)

    torch.testing.assert_close(summary.page_scores(query, scale=0.5), torch.stack(expected))


def test_hybrid_selection_fills_budget_and_preserves_noncontiguous_positions():
    keys = torch.zeros(96, 1, 1)
    keys[:4] = 99.
    keys[32:64] = -2.
    keys[64:] = 3.
    positions = 10 + 2 * torch.arange(len(keys))
    summary = VisualPageSummary.from_keys(keys, positions, page_size=32)
    selection = summary.prepare_selection(13)

    def expected(salient):
        return positions[sorted(set([0, 1, 2, 3, 19, 50, 80] + list(salient)))]

    torch.testing.assert_close(selection.select(torch.ones(1, 1)), expected(range(64, 70)))
    torch.testing.assert_close(selection.select(-torch.ones(1, 1)), expected(range(32, 38)))
    # Ties prefer the earlier non-sink page and earlier eligible rows.
    torch.testing.assert_close(selection.select(torch.zeros(1, 1)), expected(range(4, 10)))
    torch.testing.assert_close(summary.select(torch.ones(1, 1), 2), positions[:2])
    torch.testing.assert_close(summary.select(torch.ones(1, 1), len(keys) + 1), positions)
    assert summary.select(torch.ones(1, 1), 0).numel() == 0


def test_hybrid_selection_handles_empty_pages_and_a_partial_tail():
    keys = torch.arange(67, dtype=torch.float32).view(-1, 1, 1)
    positions = torch.arange(len(keys)) + 25
    summary = VisualPageSummary.from_keys(keys, positions, page_size=32, sink_tokens=35)
    selected = summary.select(torch.ones(1, 1), 48)
    assert selected[:35].tolist() == positions[:35].tolist()
    assert selected[-3:].tolist() == positions[-3:].tolist()
    assert selected.numel() == selected.unique().numel() == 48

    empty = VisualPageSummary.from_keys(keys[:0], positions[:0])
    assert empty.select(torch.ones(1, 1), 4).numel() == 0


def test_page_entropy_uses_selectable_pages_and_preserves_the_route():
    keys = torch.zeros(96, 1, 1)
    keys[32:64] = -4
    summary = VisualPageSummary.from_keys(keys, torch.arange(96), sink_tokens=32)
    selection = summary.prepare_selection(40)
    query = torch.ones(1, 1)
    rows, entropy = selection.select(query, measure_entropy=True)
    log_prob = torch.tensor([-4., 0.]).log_softmax(0)
    expected = -(log_prob.exp() * log_prob).sum() / torch.tensor(2.).log()
    torch.testing.assert_close(entropy, expected)
    torch.testing.assert_close(rows, selection.select(query))
    torch.testing.assert_close(selection.select(torch.zeros_like(query), measure_entropy=True)[1], torch.tensor(1.))
    assert summary.prepare_selection(32).select(query, measure_entropy=True)[1] is None


def test_causal_prefix_reuses_complete_pages_and_reduces_only_the_visible_tail():
    keys = torch.arange(80, dtype=torch.float32).view(-1, 1, 1)
    positions = 5 + 2 * torch.arange(len(keys))
    shared = VisualPageSummary.from_keys(keys, positions, page_size=32)
    for count in (0, 2, 32, 38, 80):
        prefix = shared.prefix(count, keys)
        expected = VisualPageSummary.from_keys(keys[:count], positions[:count], page_size=32)
        torch.testing.assert_close(prefix.minimum, expected.minimum)
        torch.testing.assert_close(prefix.maximum, expected.maximum)
        torch.testing.assert_close(prefix.select(torch.ones(1, 1), 9), expected.select(torch.ones(1, 1), 9))
