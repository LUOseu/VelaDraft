from fractions import Fraction
from itertools import product
import math
import random

import pytest


def brute(rows, capacity, costs):
    choices = []
    for widths in product(*(range(len(row) + 1) for row in rows)):
        total = sum(widths)
        if total > capacity or total not in costs:
            continue
        progress = Fraction(len(rows))
        for row, width in zip(rows, widths):
            survived = Fraction(1)
            for conditional in row[:width]:
                survived *= Fraction(conditional)
                progress += survived
        choices.append((progress / Fraction(costs[total]), -total, widths))
    return max(choices)[-1]


def test_schedule_agrees_with_brute_force_on_ragged_sparse_profiles():
    from vlm_dflash.serving.verify_budget import allocate_verifier_budget

    rng = random.Random(921)
    for _ in range(80):
        rows = tuple(tuple(rng.choice([0., .25, .43, .75, 1.]) for _ in range(rng.randrange(4)))
                     for _ in range(rng.randrange(1, 5)))
        cap = rng.randrange(sum(map(len, rows)) + 2)
        costs = {s: rng.choice([.014, .02, .027, .031]) for s in range(cap + 1) if rng.random() > .4}
        costs[0] = .025
        result = allocate_verifier_budget(rows, cap, costs)
        assert result.widths == brute(rows, cap, costs)
        assert result.drafted_slots == sum(result.widths) <= cap
        assert result.profiled_time_s == costs[result.drafted_slots]
        assert result.expected_tokens_per_second == pytest.approx(result.expected_progress / result.profiled_time_s)


def test_prefix_objective_keeps_conditional_survival_and_mandatory_anchor():
    from vlm_dflash.serving.verify_budget import allocate_verifier_budget

    rows = ((.6, .5, .1), (0., 1.), ())
    plan = allocate_verifier_budget(rows, 2, {2: .5, 5: .01})
    assert plan.widths == (2, 0, 0)
    assert plan.expected_accepted_by_request == pytest.approx((.9, 0., 0.))
    assert plan.expected_accepted_tokens == pytest.approx(.9)
    assert plan.mandatory_anchor_tokens == 3
    assert plan.expected_progress == pytest.approx(3.9)
    assert plan.expected_tokens_per_second == pytest.approx(7.8)
    assert allocate_verifier_budget(((1.,), (1.,)), 0, {0: .1}).widths == (0, 0)
    # Including mandatory work changes the optimal total.
    assert allocate_verifier_budget(((1.,), (1.,)), 2, {0: 1., 2: 3.}).widths == (0, 0)


def test_ties_favor_fewer_slots_then_earlier_request_with_exact_near_ties():
    from vlm_dflash.serving.verify_budget import allocate_verifier_budget

    assert allocate_verifier_budget(((1., 1.), (1.,)), 2, {0: 1., 1: 1.5, 2: 2.}).widths == (0, 0)
    assert allocate_verifier_budget(((.5, 1.), (.5,)), 2, {2: 1.}).widths == (2, 0)
    slightly_faster = math.nextafter(2., 0.)
    assert allocate_verifier_budget(((1.,),), 1, {0: 1., 1: slightly_faster}).widths == (1,)
    assert allocate_verifier_budget(((1.,), (.7,)), 10**10, {1: .1, 9: .001}).drafted_slots == 1


def test_calibration_counts_conditional_risk_sets_and_accepts_external_strata():
    from vlm_dflash.serving.verify_budget import allocate_verifier_budget, estimate_prefix_survival

    cohorts = {'visual-a': [(3, 3), (3, 1), (1, 1), (2, 0), (0, 0)],
               'visual-b': [(4, 0), (2, 0), (1, 0)]}
    fitted = {name: estimate_prefix_survival(history) for name, history in cohorts.items()}
    profile = fitted['visual-a']
    assert profile.at_risk == (4, 2, 1)
    assert profile.successes == (3, 1, 1)
    assert profile.conditional_success == pytest.approx((.75, .5, 1.))
    assert profile.survival == pytest.approx((.75, .375, .375))
    assert fitted['visual-b'].conditional_success == (0.,)
    assert fitted['visual-b'].max_offered_width == 4
    assert allocate_verifier_budget(tuple(p.conditional_success for p in fitted.values()), 3, {3: .1}).widths == (3, 0)
    assert estimate_prefix_survival([]).conditional_success == ()


@pytest.mark.parametrize('rows,cap,cost', [
    (((float('nan'),),), 0, {0: 1.}), (((1.1,),), 1, {0: 1.}), (((-.1,),), 1, {0: 1.}),
    (((),), -1, {0: 1.}), (((),), 1.5, {0: 1.}), (((),), 0, {1: 1.}),
    (((),), 0, {0: 0.}), (((),), 0, {0: float('inf')}), (((),), 0, {0: float('nan')}),
    (((),), 0, {-1: 1., 0: 1.}), (((),), 0, {0: 1., 2.5: .1}),
])
def test_invalid_inputs_and_unmeasured_feasible_region(rows, cap, cost):
    from vlm_dflash.serving.verify_budget import allocate_verifier_budget

    with pytest.raises(ValueError):
        allocate_verifier_budget(rows, cap, cost)


@pytest.mark.parametrize('observation', [(1, 2), (-1, 0), (1, -.1), (2, 1.1)])
def test_invalid_calibration_observations(observation):
    from vlm_dflash.serving.verify_budget import estimate_prefix_survival

    with pytest.raises(ValueError):
        estimate_prefix_survival([observation])


def test_minimum_widths_constrain_profiles_and_include_forced_prefix_progress():
    from vlm_dflash.serving.verify_budget import allocate_verifier_budget

    # The infeasible cheap profile cannot compete with the constrained width.
    plan = allocate_verifier_budget(((0.8, 0.5), (1.0, 1.0)), 3, {1: .001, 2: .5, 3: .625},
                                    minimum_widths=(2, 0))
    assert plan.widths == (2, 1)
    assert plan.expected_progress == pytest.approx(4.2)
    # The third slot cannot replace required width on the first request.
    tied = allocate_verifier_budget(((0.0, 0.0), (1.0, 1.0)), 3, {3: .5}, minimum_widths=(2, 0))
    assert tied.widths == (2, 1)
    with pytest.raises(ValueError, match="minimum"):
        allocate_verifier_budget(((1.0,),), 0, {0: 1.0}, minimum_widths=(1,))
    with pytest.raises(ValueError, match="minimum"):
        allocate_verifier_budget(((1.0,),), 1, {1: 1.0}, minimum_widths=(2,))
