"""Per-run acceptance-metrics reduction for speculative-decoding evaluation.

``spec_generate(..., return_stats=True)`` returns a stats mapping with the
total counters ``accepted_tokens``, ``draft_tokens`` and ``verify_steps`` plus
a per-verify-step ``acceptance_events`` list whose entries carry
``accepted_tokens`` and ``draft_tokens``. That schema is pinned by
``tests/test_acceptance_path_fixtures.py``, which also shows each verify step
advancing the generated sequence by ``accepted + 1`` positions: the accepted
draft tokens plus one target anchor token. This module reduces one such stats
mapping (or an aggregate over many runs) to the quantities used to compare
drafter configurations and serializes the summary as a self-describing JSON
artifact.

JSON schema (``vela-acceptance-metrics-v1``)::

    format: "vela-acceptance-metrics-v1"
    accepted_tokens: int, total accepted draft tokens
    draft_tokens: int, total drafted tokens
    verify_steps: int, number of verify steps
    committed_tokens: int, accepted_tokens + verify_steps (one target anchor
        token is committed per verify step)
    acceptance_rate: accepted_tokens / draft_tokens, or null when no tokens
        were drafted (zero-width drafts are possible under a calibrated
        verification policy)
    mean_accepted_tokens_per_step: accepted_tokens / verify_steps, or null
        when there were no verify steps
    tokens_per_step: committed_tokens / verify_steps, i.e. tokens committed
        per verify step (the speedup factor over plain one-token-per-forward
        decoding), or null when there were no verify steps
    draft_length_histogram: [[width, count], ...] sorted by width, counting
        per-event ``draft_tokens`` values; empty when the input stats do not
        retain per-event rows (e.g. ``vlm_dflash.eval.accept.summarize_samples``
        flattens the events into ``per_slot_acceptance`` and keeps no rows)
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from numbers import Integral
from pathlib import Path

FORMAT_TAG = "vela-acceptance-metrics-v1"

__all__ = [
    "FORMAT_TAG",
    "aggregate_acceptance_stats",
    "export_acceptance_metrics",
    "summarize_acceptance_stats",
]


def _count(value, name: str) -> int:
    # Any integral scalar is accepted (plain int, numpy integer, ...); bools
    # are excluded because True is an int subclass but never a token count.
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer count, got {value!r}")
    count = int(value)
    if count < 0:
        raise ValueError(f"{name} must be nonnegative, got {count}")
    return count


def aggregate_acceptance_stats(runs: Iterable[Mapping]) -> dict:
    """Merge per-run ``spec_generate`` stats mappings into one totals mapping.

    Each input must carry the total counters ``accepted_tokens``,
    ``draft_tokens`` and ``verify_steps``; ``acceptance_events`` may be absent
    (e.g. ``vlm_dflash.eval.accept.summarize_samples`` outputs), in which case
    that run contributes no histogram rows. The result uses the same schema as
    each input run, so it can be fed directly to
    :func:`summarize_acceptance_stats`. Per-event rows are kept verbatim
    (including any extra keys such as ``generated_position`` or
    ``draft_margins``) so the histogram still reflects real offered widths.
    """
    accepted = drafted = steps = 0
    events: list[Mapping] = []
    for index, stats in enumerate(runs):
        accepted += _count(stats["accepted_tokens"], f"run {index} accepted_tokens")
        drafted += _count(stats["draft_tokens"], f"run {index} draft_tokens")
        steps += _count(stats["verify_steps"], f"run {index} verify_steps")
        events.extend(dict(event) for event in stats.get("acceptance_events") or ())
    return {
        "accepted_tokens": accepted,
        "draft_tokens": drafted,
        "verify_steps": steps,
        "acceptance_events": events,
    }


def summarize_acceptance_stats(stats: Mapping) -> dict:
    """Reduce one ``spec_generate`` stats mapping to a comparable summary.

    The input must carry the total counters ``accepted_tokens``,
    ``draft_tokens`` and ``verify_steps``; ``acceptance_events`` may be absent
    or empty. Derived ratios are ``None`` rather than errors when their
    denominator is zero, so runs whose verification policy offered only
    zero-width drafts still reduce cleanly.
    """
    accepted = _count(stats["accepted_tokens"], "accepted_tokens")
    drafted = _count(stats["draft_tokens"], "draft_tokens")
    steps = _count(stats["verify_steps"], "verify_steps")
    histogram: Counter[int] = Counter()
    for event in stats.get("acceptance_events") or ():
        _count(event["accepted_tokens"], "event accepted_tokens")
        histogram[_count(event["draft_tokens"], "event draft_tokens")] += 1
    committed = accepted + steps
    return {
        "format": FORMAT_TAG,
        "accepted_tokens": accepted,
        "draft_tokens": drafted,
        "verify_steps": steps,
        "committed_tokens": committed,
        "acceptance_rate": accepted / drafted if drafted else None,
        "mean_accepted_tokens_per_step": accepted / steps if steps else None,
        "tokens_per_step": committed / steps if steps else None,
        "draft_length_histogram": [[width, histogram[width]] for width in sorted(histogram)],
    }


def export_acceptance_metrics(stats: Mapping, path) -> dict:
    """Write the reduced summary to ``path`` as a ``vela-acceptance-metrics-v1`` JSON file.

    Returns the serialized payload. Parent directories are created so an
    evaluation run can point the flag at a fresh artifacts directory.
    """
    payload = summarize_acceptance_stats(stats)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n")
    return payload
