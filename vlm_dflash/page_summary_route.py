"""Shared logical-page visual routing for frozen target keys and queries."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PageSummaryRoute:
    page_size: int = 32
    refresh_rounds: int = 8
    cosine_threshold: float = 0.8
    sink_tokens: int = 4

    def __post_init__(self):
        if self.page_size not in (32, 64):
            raise ValueError("Visual summary page size must be 32 or 64.")
        if self.refresh_rounds < 1 or not -1 <= self.cosine_threshold <= 1 or self.sink_tokens < 0:
            raise ValueError("Visual summary routing needs a positive interval, cosine in [-1, 1] and nonnegative sinks.")


def _page_bounds(keys, page_size, sinks):
    full_pages, tail = divmod(keys.size(0), page_size)
    split = full_pages * page_size
    if full_pages:
        minimum, maximum = torch.aminmax(keys[:split].unflatten(0, (full_pages, page_size)), dim=1)
    else:
        minimum = maximum = keys[:0]
    if tail:
        lo, hi = torch.aminmax(keys[split:], dim=0, keepdim=True)
        minimum = torch.cat((minimum, lo))
        maximum = torch.cat((maximum, hi))
    if sinks:
        # The sink prefix can cover complete pages and part of the next page.
        sink_pages, offset = divmod(sinks, page_size)
        minimum[:sink_pages].zero_()
        maximum[:sink_pages].zero_()
        if offset:
            candidates = keys[sinks:(sink_pages + 1) * page_size]
            if candidates.size(0):
                minimum[sink_pages], maximum[sink_pages] = torch.aminmax(candidates, dim=0)
            else:
                minimum[sink_pages].zero_()
                maximum[sink_pages].zero_()
    return minimum, maximum


def _page_scores(query, minimum, maximum, scale):
    groups, head_dim = minimum.shape[1:]
    if (query.ndim != 2 or query.size(1) != head_dim or not query.size(0)
            or query.size(0) % groups or query.device != minimum.device):
        raise ValueError("Expected a grouped-attention query shaped [query heads, head dim].")
    grouped = query.float().reshape(groups, -1, head_dim)
    # Aggregate the two signs separately. Averaging the signed queries first
    # would cancel heads that choose different sides of a channel's envelope.
    positive = grouped.clamp_min(0).sum(dim=1).flatten()
    negative = grouped.clamp_max(0).sum(dim=1).flatten()
    high = maximum.flatten(1).float().mv(positive)
    low = minimum.flatten(1).float().mv(negative)
    return (high + low) * (scale / query.size(0))


@dataclass(frozen=True, eq=False)
class VisualPageSummary:
    positions: torch.Tensor
    minimum: torch.Tensor
    maximum: torch.Tensor
    page_size: int
    sink_tokens: int

    @classmethod
    def from_keys(cls, keys, positions, *, page_size=PageSummaryRoute.page_size, sink_tokens=PageSummaryRoute.sink_tokens):
        """Summarize visual keys in increasing original prompt position order."""
        return cls.from_key_chunks((keys,), positions, page_size=page_size, sink_tokens=sink_tokens)

    @classmethod
    @torch.no_grad()
    def from_key_chunks(cls, chunks, positions, *, page_size=PageSummaryRoute.page_size,
                        sink_tokens=PageSummaryRoute.sink_tokens):
        """Reduce [visual rows, KV heads, head dim] chunks with page-aligned boundaries.

        Positions are strictly increasing original prompt indices, with any
        text, unmapped rows and padding already removed. The last logical page
        may contain fewer rows. Sinks count toward their original page's size
        but their keys do not contribute to the page's score.
        """
        if page_size not in (32, 64) or sink_tokens < 0:
            raise ValueError("Use logical pages of 32 or 64 rows and a nonnegative sink count.")
        if positions.ndim != 1 or positions.dtype != torch.long:
            raise ValueError("Visual page summaries require a vector of original integer positions.")
        lows, highs = [], []
        consumed = 0
        for keys in chunks:
            if (keys.ndim != 3 or not all(keys.shape[1:]) or not keys.is_floating_point()
                    or keys.device != positions.device or consumed % page_size != 0):
                raise ValueError("Visual key chunks must be page-aligned [rows, heads, dim] floating tensors.")
            exclude = min(keys.size(0), max(0, sink_tokens - consumed))
            minimum, maximum = _page_bounds(keys, page_size, exclude)
            lows.append(minimum)
            highs.append(maximum)
            consumed += keys.size(0)
        if not lows or consumed != positions.numel():
            raise ValueError("Visual key chunks must cover exactly the supplied positions.")
        minimum = lows[0] if len(lows) == 1 else torch.cat(lows)
        maximum = highs[0] if len(highs) == 1 else torch.cat(highs)
        return cls(positions, minimum, maximum, page_size, sink_tokens)

    @torch.no_grad()
    def prefix(self, length, keys):
        """Take a causal visual prefix, reducing only its possibly incomplete last page."""
        if not 0 <= length <= self.positions.numel() or keys.size(0) != self.positions.numel():
            raise ValueError("A page summary prefix needs the same original visual keys and a valid length.")
        if length == self.positions.numel():
            return self
        completed, tail = divmod(length, self.page_size)
        minimum, maximum = self.minimum[:completed], self.maximum[:completed]
        if tail:
            start = completed * self.page_size
            sinks = min(tail, max(0, self.sink_tokens - start))
            low, high = _page_bounds(keys[start:length], self.page_size, sinks)
            minimum, maximum = torch.cat((minimum, low)), torch.cat((maximum, high))
        return VisualPageSummary(self.positions[:length], minimum, maximum, self.page_size, self.sink_tokens)

    @torch.no_grad()
    def page_scores(self, query, *, scale=1.0):
        """Mean signed query-key upper bound across grouped query heads."""
        return _page_scores(query, self.minimum, self.maximum, scale)

    def prepare_selection(self, budget):
        """Prepare fixed sinks, temporal skeleton and page row ranges once."""
        if budget < 0:
            raise ValueError("Visual routing budget must be nonnegative.")
        length = self.positions.numel()
        budget = min(budget, length)
        sinks = min(self.sink_tokens, budget)
        if budget in (length, sinks):
            fixed = self.positions if budget == length else self.positions[:budget].clone()
            empty = self.positions.new_empty((0,))
            no_bounds = self.minimum.new_empty((0, *self.minimum.shape[1:]))
            return VisualPageSelection(fixed, empty, empty, empty, empty, no_bounds, no_bounds)

        # Midpoints of uniform intervals in the remaining visual timeline.
        skeleton = (budget - sinks) // 3
        times = torch.arange(skeleton, device=self.positions.device)
        if skeleton:
            times = sinks + ((2 * times + 1) * (length - sinks)) // (2 * skeleton)
        fixed = torch.cat((torch.arange(sinks, device=self.positions.device), times))
        available = torch.ones(length, device=self.positions.device, dtype=torch.bool)
        available[fixed] = False
        remaining = torch.arange(length, device=self.positions.device)[available]
        page_counts = torch.bincount(remaining // self.page_size, minlength=self.minimum.size(0))
        page_offsets = page_counts.cumsum(0) - page_counts
        ranks = torch.arange(budget - fixed.numel(), device=self.positions.device)
        return VisualPageSelection(
            self.positions[fixed], self.positions[remaining], page_counts, page_offsets, ranks, self.minimum, self.maximum,
        )

    def select(self, query, budget, *, scale=1.0):
        return self.prepare_selection(budget).select(query, scale=scale)


@dataclass(frozen=True, eq=False)
class VisualPageSelection:
    fixed: torch.Tensor
    remaining: torch.Tensor
    page_counts: torch.Tensor
    page_offsets: torch.Tensor
    ranks: torch.Tensor
    minimum: torch.Tensor
    maximum: torch.Tensor

    @torch.no_grad()
    def select(self, query, *, scale=1.0, measure_entropy=False):
        """Select rows and optionally return normalized entropy over eligible page scores."""
        if not self.ranks.numel():
            return (self.fixed, None) if measure_entropy else self.fixed

        # Stable ties favor earlier logical pages. Within a page the earliest
        # eligible rows win. Fully reserved pages contribute zero candidates.
        scores = _page_scores(query, self.minimum, self.maximum, scale)
        ordered_pages = scores.argsort(descending=True, stable=True)
        counts = self.page_counts[ordered_pages]
        ends = counts.cumsum(0)
        ranked_page = torch.searchsorted(ends, self.ranks, right=True)
        local = self.ranks - (ends - counts)[ranked_page]
        salient = self.remaining[self.page_offsets[ordered_pages[ranked_page]] + local]
        selected = torch.cat((self.fixed, salient)).sort().values
        if not measure_entropy:
            return selected

        eligible = self.page_counts > 0
        log_probs = scores.masked_fill(~eligible, -torch.inf).log_softmax(dim=0)
        entropy = -(log_probs.exp() * log_probs.masked_fill(~eligible, 0)).sum()
        normalizer = eligible.sum(dtype=scores.dtype).clamp_min(2).log()
        return selected, (entropy / normalizer).clamp(0, 1)
