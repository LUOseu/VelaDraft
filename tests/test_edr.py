import math
from itertools import product

import pytest
import torch


def enumerate_paths(a, overlap, terminal):
    """Directly enumerate all accept/reject histories and both rewards."""
    length, cap = a.shape
    last = length if terminal == 'implicit_eos' else max(0, length - 1)
    one = a.new_tensor(1.)
    base = int(terminal == 'implicit_eos' or length > 0)
    outcomes = []
    def visit(anchor, token, probability, costs, starts):
        if token == last:
            outcomes.append((probability, costs, starts))
            return
        depth = token - anchor
        if depth == cap:
            visit(token + 1, token + 1, probability, costs + 1., starts + [token + 1])
            return
        p = a[anchor, depth]
        c = costs + 1. - overlap[anchor, depth]
        visit(anchor, token + 1, probability * p, c, starts)
        visit(token + 1, token + 1, probability * (1. - p), c, starts + [token + 1])
    visit(0, 0, one, one * base, [0] if base else [])
    return (sum(p * c for p, c, _ in outcomes), sum(p * len(s) for p, _, s in outcomes),
            torch.stack([sum((p for p, _, s in outcomes if i in s), start=a.new_zeros(()))
                         for i in range(last + 1)]))


@pytest.mark.parametrize('terminal', ['implicit_eos', 'fixed_horizon'])
def test_markov_cost_and_td_gradient_against_path_enumeration(terminal):
    from vlm_dflash.edr import expected_rounds_objective

    gen = torch.Generator().manual_seed(12)
    a, o = [(torch.rand(6, 2, generator=gen, dtype=torch.float64) * .8 + .05).requires_grad_() for _ in range(2)]
    result = expected_rounds_objective(a, o, terminal=terminal)
    target, rounds, starts = enumerate_paths(a, o, terminal)
    for left, right in ((result.edr, target), (result.expected_rounds, rounds), (result.round_start_occupancy, starts)):
        torch.testing.assert_close(left, right)
    assert not torch.isclose(target, rounds)
    assert result.coverage == pytest.approx(1.)
    target_grad = torch.autograd.grad(target, (a, o))
    for estimate in (result.edr, result.loss):
        for got, ref in zip(torch.autograd.grad(estimate, (a, o), retain_graph=True), target_grad):
            torch.testing.assert_close(got, ref)


def test_pps_inclusions_and_selected_only_ht_gradient_by_exact_random_start_integration():
    from vlm_dflash.edr import expected_rounds_objective, systematic_anchor_sample

    a = torch.full((6, 2), .43, dtype=torch.double, requires_grad=True)
    o = torch.linspace(.1, .94, 12, dtype=torch.double).reshape_as(a).requires_grad_()
    priorities = torch.tensor([100., .6, 1., .9, 3., .1], dtype=torch.double, requires_grad=True)
    exact = expected_rounds_objective(a, o)
    design = systematic_anchor_sample(exact.anchor_occupancy, 3, priorities=priorities, start=.3)
    pi = design.inclusion_probabilities
    assert pi[0] == 1 and pi.sum() == pytest.approx(3.)
    assert torch.all(pi > 0) and not pi.requires_grad
    ends = sorted(set([0., 1.] + pi.cumsum(0).remainder(1.).tolist()))
    marginal, integrated = torch.zeros_like(pi), 0.
    for lo, hi in zip(ends, ends[1:]):
        if hi - lo < 1e-13:
            continue
        plan = expected_rounds_objective(a.detach(), o.detach(), budget=3, priorities=priorities, start=(lo + hi) / 2)
        idx = plan.selected_indices
        assert len(idx.unique()) == 3
        marginal[idx] += hi - lo
        integrated = integrated + (hi - lo) * plan.surrogate(a[idx], o[idx])
    torch.testing.assert_close(marginal, pi)
    grad = torch.autograd.grad(integrated, (a, o, priorities), allow_unused=True)
    for got, ref in zip(grad[:2], torch.autograd.grad(exact.edr, (a, o))):
        torch.testing.assert_close(got, ref)
    assert grad[2] is None


@pytest.mark.parametrize('length,cap', [(0, 0), (1, 1), (2, 8), (7, 0), (8, 2), (9, 2)])
@pytest.mark.parametrize('terminal', ['fixed_horizon', 'implicit_eos'])
def test_end_cost_block_bonus_and_zero_occupancy(length, cap, terminal):
    from vlm_dflash.edr import expected_rounds_objective

    for agreed in (True, False):
        x = torch.full((length, cap), float(agreed), requires_grad=True)
        obj = expected_rounds_objective(x, x, budget=100, terminal=terminal)
        tokens = length + int(terminal == 'implicit_eos')
        rounds = math.ceil(tokens / (cap + 1)) if agreed else tokens
        assert float(obj.expected_rounds.detach()) == pytest.approx(rounds)
        assert float(obj.edr.detach()) == pytest.approx(rounds)
        assert torch.equal(obj.inclusion_probabilities > 0, obj.anchor_occupancy > 0)
        assert obj.denominator == 1
        assert torch.autograd.grad(obj.loss, x)[0].shape == x.shape


def test_row_probabilities_use_conditional_chosen_ratio_and_vocab_cost_with_optional_eos():
    from vlm_dflash.edr import acceptance_and_overlap

    p = torch.tensor([[.6, .2, .2], [.2, .2, .6]], dtype=torch.double)
    q = torch.tensor([[.3, .6, .1], [.1, .4, .5]], dtype=torch.double, requires_grad=True)
    ids = torch.tensor([0, 1])
    a, overlap = acceptance_and_overlap(p, q, ids)
    torch.testing.assert_close(a, p.new_tensor([.5, 1.]))
    torch.testing.assert_close(overlap, p.new_tensor([.6, .8]))
    _, non_eos = acceptance_and_overlap(p, q, ids, eos_token_ids=(2,))
    torch.testing.assert_close(non_eos, p.new_tensor([.5/.8, .3/.4]))
    with pytest.raises(ValueError, match='support'):
        acceptance_and_overlap(torch.tensor([[0., 1.]]), torch.tensor([[.5, .5]]), torch.tensor([0]))
    with pytest.raises(ValueError, match='probabilit'):
        acceptance_and_overlap(torch.tensor([[.2, .2]]), torch.tensor([[.5, .5]]), torch.tensor([0]))


def test_invalid_padding_has_zero_gradient_and_sampling_keeps_small_positive_states():
    from vlm_dflash.edr import expected_rounds_objective, systematic_anchor_sample

    x = torch.tensor([[.5, .8, float('nan')], [.4, float('nan'), float('nan')]], requires_grad=True)
    res = expected_rounds_objective(x, x)
    grad, = torch.autograd.grad(res.loss, x)
    assert torch.isfinite(grad).all() and (grad[x.detach().isnan()] == 0).all()
    mass = torch.tensor([1., 1e-12, 0., .25], dtype=torch.double)
    idx, pi = systematic_anchor_sample(mass, 2, start=.2)
    assert pi[1] > 0 and pi[2] == 0 and len(idx) == 2
    with pytest.raises(ValueError):
        systematic_anchor_sample(mass, 0)
    with pytest.raises(ValueError):
        systematic_anchor_sample(mass, 1, priorities=torch.tensor([1., 0., 1., 1.]))


def test_eos_aware_edr_averages_to_true_rounds_and_gradient_over_all_target_outputs():
    from vlm_dflash.edr import acceptance_and_overlap, expected_rounds_objective

    # Two ordinary symbols and EOS. Force EOS after the third ordinary token.
    p = torch.tensor([[.4, .4, .2], [.3, .4, .3], [.15, .5, .35]], dtype=torch.double)
    raw = torch.tensor([[[.1, .45, .45], [.62, .13, .25]], [[.52, .37, .11], [.21, .19, .60]],
                        [[.12, .6, .28], [.18, .53, .29]]], dtype=torch.double)
    logits = raw.log().requires_grad_()
    weight_sum = 0.
    expected = count = 0.
    for length in range(4):
        for tokens in product((0, 1), repeat=length):
            mass = math.prod(float(p[t, x]) for t, x in enumerate(tokens))
            if length < 3:
                mass *= float(p[length, 2])
            a, o = raw.new_zeros(length, 2), raw.new_zeros(length, 2)
            for n in range(length):
                for j in range(min(2, length - n)):
                    a[n,j], o[n,j] = acceptance_and_overlap(
                        p[n+j], logits[n,j].softmax(-1), torch.tensor(tokens[n+j]), eos_token_ids=(2,))
            obj = expected_rounds_objective(a, o)
            expected = expected + mass * obj.edr
            count = count + mass * obj.expected_rounds
            weight_sum += mass
    assert weight_sum == pytest.approx(1.)
    torch.testing.assert_close(expected, count)
    torch.testing.assert_close(torch.autograd.grad(expected, logits, retain_graph=True)[0],
                               torch.autograd.grad(count, logits)[0])
