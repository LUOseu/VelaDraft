"""Bounded greedy proposal trees from a single parallel draft forward."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..dflash2.selector import CandidateSelector


@dataclass(frozen=True)
class ProposalTreeConfig:
    """Per-request target row budget, including the known anchor at row zero."""

    max_nodes: int
    branch_factor: int = 2

    def __post_init__(self) -> None:
        for name in ("max_nodes", "branch_factor"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")

    def node_count(self, depth: int) -> int:
        """Physical target rows for a depth, given the configured branch factor."""
        if type(depth) is not int or depth < 0:
            raise ValueError("Tree depth must be a nonnegative integer.")
        horizon = min(depth, self.max_nodes - 1)
        return len(_layout(horizon, self.max_nodes, self.branch_factor)[0])


@dataclass(frozen=True, eq=False)
class ProposalTree:
    """Topologically ordered tokens with the greedy path first in storage."""

    token_ids: torch.Tensor  # [1, nodes]
    parents: tuple[int, ...]
    depths: tuple[int, ...]

    @property
    def depth(self) -> int:
        return max(self.depths)

    def children_by_token(self, tokens: list[int]) -> list[dict[int, int]]:
        children: list[dict[int, int]] = [{} for _ in self.parents]
        for row, parent in enumerate(self.parents[1:], start=1):
            children[parent][tokens[row]] = row
        return children

    def match(self, predictions: torch.Tensor, stop_tokens: set[int]) -> tuple[int, ...]:
        """Follow only edges that agree with the target next-token predictions."""
        tokens, predicted = torch.cat((self.token_ids, predictions), dim=0).tolist()
        children = self.children_by_token(tokens)
        path = [0]
        while tokens[path[-1]] not in stop_tokens:
            child = children[path[-1]].get(predicted[path[-1]])
            if child is None:
                break
            path.append(child)
        return tuple(path)


@lru_cache(maxsize=64)
def _layout(horizon: int, max_nodes: int, branch_factor: int):
    # Reserve the greedy spine before assigning capacity by increasing depth.
    parents = [-1, *range(horizon)]
    depths = list(range(horizon + 1))
    ranks = [0] * (horizon + 1)
    levels = [[node] for node in range(horizon + 1)]
    for depth in range(horizon):
        for rank in range(branch_factor):
            for parent in levels[depth]:
                if len(parents) == max_nodes:
                    return tuple(parents), tuple(depths), tuple(ranks)
                if parent == depth and rank == 0:
                    continue  # This edge was added to the spine.
                levels[depth + 1].append(len(parents))
                parents.append(parent)
                depths.append(depth + 1)
                ranks.append(rank)
    return tuple(parents), tuple(depths), tuple(ranks)


def build_proposal_tree(
    anchor: torch.Tensor,
    unary_logits: torch.Tensor,
    config: ProposalTreeConfig,
    *,
    draft_hidden: torch.Tensor | None = None,
    selector: CandidateSelector | None = None,
) -> ProposalTree:
    """Build a tree from [eligible depth, vocabulary] logits of one draft block.

    DFlash uses the unary ranks. DFlash2 reranks the same unary top-k at each
    parent with the selector's native transition score for that predecessor.
    """
    horizon = min(unary_logits.shape[0], config.max_nodes - 1)
    anchor = anchor.reshape(1, 1)
    if horizon == 0:
        return ProposalTree(anchor, (-1,), (0,))
    candidate_cap = selector.top_k if selector is not None else unary_logits.shape[-1]
    branch_factor = min(config.branch_factor, candidate_cap)
    parents, depths, ranks = _layout(horizon, config.max_nodes, branch_factor)
    logits = unary_logits[:horizon]
    depth_ids = anchor.new_tensor(depths[1:]) - 1
    rank_ids = anchor.new_tensor(ranks[1:])

    if selector is None:
        primary = logits.argmax(dim=-1, keepdim=True)
        ranks_used = max(ranks) + 1
        choices = primary
        if ranks_used > 1:
            top_ids = logits.topk(ranks_used, dim=-1).indices
            # Keep argmax tie-breaking for the spine and exclude its ID from
            # siblings, even when topk chooses a different ordering on ties.
            order = top_ids.eq(primary).long().argsort(dim=-1, stable=True)
            choices = torch.cat((primary, top_ids.gather(-1, order[:, :-1])), dim=-1)
        tokens = torch.cat((anchor, choices[depth_ids, rank_ids][None]), dim=-1)
    else:
        if draft_hidden is None:
            raise ValueError("DFlash2 tree proposals require the draft hidden states.")
        unary_ids = logits.topk(selector.top_k, dim=-1).indices
        tokens = anchor.new_empty((1, len(parents)))
        tokens[:, :1] = anchor
        for depth in range(1, horizon + 1):
            rows = [row for row, value in enumerate(depths) if value == depth]
            # Score each predecessor once, then gather its requested child ranks.
            parent_rows = list(dict.fromkeys(parents[row] for row in rows))
            parent_to_index = {parent: index for index, parent in enumerate(parent_rows)}
            predecessor_ids = tokens[0, anchor.new_tensor(parent_rows)]
            candidate_ids = unary_ids[depth - 1].expand(len(parent_rows), -1)
            scores = selector.score_candidates(
                logits[depth - 1].expand(len(parent_rows), -1),
                draft_hidden[depth - 1].expand(len(parent_rows), -1),
                predecessor_ids,
                candidate_ids,
            )
            order = scores.argsort(dim=-1, descending=True, stable=True)
            indices = anchor.new_tensor([parent_to_index[parents[row]] for row in rows])
            ranked = order[indices, anchor.new_tensor([ranks[row] for row in rows])]
            tokens[0, anchor.new_tensor(rows)] = candidate_ids[indices, ranked]
    return ProposalTree(tokens, parents, depths)
