"""Trajectory-conditioned expected decoding rounds (Zhao & Cai, arXiv:2610.10411v1, §§3, C.2).

Row n starts after the known prefix ending at anchor n. Column j verifies x[n+j+1]
(one-based target token, zero-based column). K proposals can be followed by one
target bonus token. A new round begins after a rejected or bonus ordinary token.
The full-trajectory EDR objective assumes target-sampled outputs; on stored
greedy trajectories these same computations describe that empirical trajectory set.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor


def acceptance_and_overlap(target: Tensor, draft: Tensor, token_ids: Tensor, *,
                           eos_token_ids=()) -> tuple[Tensor, Tensor]:
    """Reduce matched categorical probability rows [..., V] to conditional acceptance and overlap.

    By default c=1−sum_v min(p_v,q_v) over the full vocabulary. For natural
    EOS-terminated rollouts, supply the terminal IDs: at ordinary-token positions
    Eq. 8 averages over nonterminal outputs conditional on target nonterminal mass.
    The chosen-token ratio still uses the original (unconditioned) p and q.
    """
    if (target.ndim < 1 or target.shape != draft.shape or target.shape[:-1] != token_ids.shape
            or target.device != draft.device or target.device != token_ids.device
            or not target.is_floating_point() or not draft.is_floating_point()
            or token_ids.dtype != torch.long or target.size(-1) == 0):
        raise ValueError("expected matched floating probability rows [...,V] and long token_ids [...]")
    dtype = torch.float64 if torch.float64 in (target.dtype, draft.dtype) else torch.float32
    p, q = target.detach().to(dtype), draft.to(dtype)
    with torch.no_grad():
        for value, original in ((p, target), (q, draft)):
            tolerance = max(1e-6, torch.finfo(original.dtype).eps)
            normalized = (value.sum(-1) - 1.).abs() <= tolerance
            if not (normalized & (value.amin(-1) >= 0)).all():
                raise ValueError("categorical probability rows must be nonnegative, finite, and sum to one")
    if ((token_ids < 0) | (token_ids >= p.size(-1))).any():
        raise ValueError("retained token ID is outside the vocabulary")
    chosen = token_ids.unsqueeze(-1)
    p_token = p.gather(-1, chosen).squeeze(-1)
    if (p_token <= 0).any():
        raise ValueError("retained token has zero target support")
    accept = (q.gather(-1, chosen).squeeze(-1) / p_token).clamp_max(1.)
    overlap = torch.minimum(p, q)
    if len(eos_token_ids):
        ids = torch.as_tensor(eos_token_ids, dtype=torch.long, device=p.device)
        if ids.ndim != 1 or ((ids < 0) | (ids >= p.size(-1))).any() or torch.isin(token_ids, ids).any():
            raise ValueError("terminal IDs must be valid and retained ordinary tokens must exclude EOS")
        # Summing the non-EOS entries directly also handles tiny nonterminal mass.
        nonterminal = torch.ones(p.size(-1), dtype=torch.bool, device=p.device)
        nonterminal[ids] = False
        return accept, (overlap[..., nonterminal].sum(-1) / p[..., nonterminal].sum(-1)).clamp(max=1.)
    return accept, overlap.sum(-1).clamp(max=1.)


class AnchorSample(NamedTuple):
    indices: Tensor
    inclusion_probabilities: Tensor


@torch.no_grad()
def systematic_anchor_sample(occupancy: Tensor, budget: int | None, *, generator=None, priorities=None,
                             start: float | None = None) -> AnchorSample:
    """Capped PPS marginals and random-start systematic sampling in anchor order (C.2).

    Sampling probabilities are detached. Positive visual priorities multiply the
    occupancy for this sampling design only. `start` supplies the uniform [0,1)
    offset explicitly when integrating or replaying the design.
    """
    if occupancy.ndim != 1 or not torch.isfinite(occupancy).all() or (occupancy < 0).any():
        raise ValueError("occupancy must be a nonnegative finite vector")
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("budget must be a nonnegative integer")
    if start is not None and not 0 <= start < 1:
        raise ValueError("systematic start must lie in [0,1)")
    active = (occupancy > 0).nonzero().flatten()
    pi = torch.zeros_like(occupancy, dtype=torch.float64)
    log_weight = occupancy[active].double().log()
    if priorities is not None:
        prior = torch.as_tensor(priorities, device=occupancy.device, dtype=torch.float64)
        if prior.shape != occupancy.shape or not torch.isfinite(prior[active]).all() or (prior[active] <= 0).any():
            raise ValueError("sampling priorities must be finite and positive on every occupied anchor")
        log_weight = log_weight + prior[active].log()
    size = active.numel() if budget is None else min(budget, active.numel())
    if size == active.numel():
        pi[active] = 1.
        return AnchorSample(active, pi)
    if not size:
        raise ValueError("zero sampling budget cannot cover positive occupancy")

    # For r saturated units the scale is (size-r) / sum of unsaturated weights.
    # Suffix log-sums preserve small weights even when large ones saturate.
    ordered = log_weight.sort(descending=True).values
    tail = torch.logcumsumexp(ordered.flip(0), 0).flip(0)
    remaining = torch.arange(size, 0, -1, dtype=pi.dtype, device=pi.device)
    scales = remaining.log() - tail[:size]
    candidates = (scales + ordered[:size] <= 0).nonzero().flatten()
    r = candidates[0] if candidates.numel() else size - 1
    prob = (log_weight + scales[r]).clamp_max(0).exp()
    if (prob == 0).any():
        raise ValueError("PPS probability underflows float64; reduce the dynamic range of sampling priorities")
    pi[active] = prob
    if start is None:
        rng_device = generator.device if generator is not None else pi.device
        u = torch.rand((), generator=generator, device=rng_device, dtype=pi.dtype).to(pi.device)
    else:
        u = pi.new_tensor(start)
    cumulative = prob.cumsum(0)
    cumulative[-1] = size
    points = torch.arange(size, device=pi.device, dtype=pi.dtype) + u
    points.clamp_max_(torch.nextafter(pi.new_tensor(float(size)), pi.new_zeros(())))
    index = torch.searchsorted(cumulative, points, right=True)
    return AnchorSample(active[index], pi)


@dataclass
class EDRResult:
    edr: Tensor                   # Eq. 10, direct differentiable dense-cost objective
    expected_rounds: Tensor       # Eq. 6, conditional round count given the retained tokens
    loss: Tensor                  # First-order TD surrogate (Eq. 29)
    round_start_occupancy: Tensor # Includes the final possible round at termination
    anchor_occupancy: Tensor      # [L], diagonal occupancy at cost-bearing, modeled anchors
    state_occupancy: Tensor       # [L,K], model states only (forced bonus slots are implicit)
    selected_indices: Tensor
    inclusion_probabilities: Tensor
    cost_weights: Tensor          # [S,K], detached omega / pi
    acceptance_weights: Tensor    # [S,K], detached (omega / pi) * continuation-value gap
    coverage: Tensor              # Selected fraction of active diagonal mass; one for an empty population
    denominator: int = 1          # One trajectory; average over trajectories when batching

    def surrogate(self, accept_selected: Tensor, overlap_selected: Tensor) -> Tensor:
        """Differentiate newly scored local rows, in selected_indices order, with frozen coefficients."""
        return _surrogate(accept_selected, overlap_selected, self.cost_weights, self.acceptance_weights)


def _surrogate(accept, overlap, costs, advantages):
    if accept.shape != costs.shape or overlap.shape != costs.shape:
        raise ValueError("replayed probabilities must have the selected [S,K] shape")
    used = costs > 0
    # Padded and unreachable entries need no score; a caller may fill them with NaN.
    a, o = accept.masked_fill(~used, 0), overlap.masked_fill(~used, 0)
    return ((1. - o.to(costs.dtype)) * costs + a.to(costs.dtype) * advantages).sum()


def expected_rounds_objective(accept: Tensor, overlap: Tensor, *, budget: int | None = None,
                              generator=None, priorities=None, terminal: str = "implicit_eos",
                              start: float | None = None) -> EDRResult:
    """Compute the exact per-trajectory EDR, conditional rounds, and a TD/HT gradient.

    Both [L,K] tensors index anchor n and proposal offset j (token x[n+j+1]).
    `accept` is min(1,q_chosen/p_chosen) on the retained trajectory; `1-overlap`
    is the local distributional failure cost. Their values generally differ.
    With `implicit_eos`, L ordinary tokens precede an implicit terminal EOS,
    as in Eq. 6–14. With `fixed_horizon`, emission of the Lth token ends the
    measurement, so its rejection starts no round and its local cost is zero.
    Unused tail cells may be NaN. K is the proposal count, excluding the bonus.

    For sampled backward execution, build this result on detached full tables
    and call result.surrogate on newly scored selected rows. Values, occupancies
    and sampling coefficients for that derivative remain fixed.
    """
    if (accept.ndim != 2 or accept.shape != overlap.shape or accept.device != overlap.device
            or not accept.is_floating_point() or not overlap.is_floating_point()):
        raise ValueError("accept and overlap must be matching floating [L,K] tensors on one device")
    if terminal not in ("implicit_eos", "fixed_horizon"):
        raise ValueError("terminal must be implicit_eos or fixed_horizon")
    length, cap = accept.shape
    steps = length if terminal == "implicit_eos" else max(0, length - 1)
    dtype = torch.float64 if torch.float64 in (accept.dtype, overlap.dtype) else torch.float32
    a, o = accept.to(dtype), overlap.to(dtype)
    # A graph-connected zero is needed for an immediate EOS or an empty/fixed window.
    zero = a.reshape(-1)[:0].sum() + o.reshape(-1)[:0].sum()
    first = zero + float(terminal == "implicit_eos" or length > 0)
    token = torch.arange(steps, device=a.device)[:, None]
    j = torch.arange(cap, device=a.device)
    owners = (token - j).clamp_min(0)
    valid = token >= j
    # Time-major strips: column j=0..K-1 represents a proposal, j=K its bonus.
    transition = torch.where(valid, a[owners, j], 0.)
    cost = torch.where(valid, 1. - o[owners, j], 0.)
    if (not torch.isfinite(transition).all() or not torch.isfinite(cost).all()
            or ((transition < 0) | (transition > 1) | (cost < 0) | (cost > 1)).any()):
        raise ValueError("modeled probability entries inside the horizon must be finite and in [0,1]")
    transition = torch.cat((transition, a.new_zeros(steps, 1)), 1)
    cost = torch.cat((cost, (token >= cap).to(dtype)), 1)
    state = torch.cat((first[None], a.new_zeros(cap)))
    states, starts = [], [first]
    for at in range(steps):
        states.append(state)
        stay = transition[at]
        reset = (state * (1. - stay)).sum()
        starts.append(reset)
        state = torch.cat((reset[None], state[:-1] * stay[:-1]))
    omega = torch.stack(states) if states else a.new_empty(0, cap + 1)
    rounds = torch.stack(starts)
    edr = first + (omega * cost).sum()
    with torch.no_grad():
        future = a.new_zeros(cap + 1)
        gaps = []
        for at in reversed(range(steps)):
            gap = torch.cat((future[1:], future.new_zeros(1))) - future[0]
            gaps.append(gap)
            future = cost[at] + future[0] + transition[at] * gap
        diagonal = a.new_zeros(length)
        state_occupancy = a.new_zeros(length, cap)
        value_gap = a.new_zeros(length, cap)
        if steps and cap:
            diagonal[:steps] = rounds[:steps]
            slot_time = torch.arange(length, device=a.device)[:, None] + j
            end = slot_time.clamp_max(steps - 1)
            state_occupancy = torch.where(slot_time < steps, omega[end, j], 0.)
            gap_by_time = torch.stack(gaps[::-1])
            value_gap = torch.where(slot_time < steps, gap_by_time[end, j], 0.)
        selected, pi = systematic_anchor_sample(diagonal, budget, priorities=priorities,
                                                generator=generator, start=start)
        weight = (state_occupancy[selected].double() / pi[selected, None]).to(dtype)
        advantage = weight * value_gap[selected]
        total = diagonal.sum()
        coverage = torch.where(total > 0, diagonal[selected].sum() / total, first.new_ones(()))
    loss = _surrogate(accept[selected], overlap[selected], weight, advantage)
    return EDRResult(edr, rounds.sum(), loss, rounds.detach(), diagonal, state_occupancy, selected, pi,
                     weight, advantage, coverage)
