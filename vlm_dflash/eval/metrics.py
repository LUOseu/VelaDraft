"""Reduce speculative decode counters and export per-checkpoint metrics."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path

FORMAT_TAG = "vela-acceptance-metrics-v1"

__all__ = [
    "FORMAT_TAG",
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


def summarize_acceptance_stats(stats: Mapping) -> dict:
    """Reduce one ``spec_generate`` stats mapping to a comparable summary.

    The input must carry the total counters ``accepted_tokens``,
    ``draft_tokens`` and ``verify_steps``; ``acceptance_events`` may be absent
    or empty. The histogram is null when the input lacks event rows.
    Measured new_tokens takes precedence. Raw stats without new_tokens
    assume one target anchor per verification round plus accepted drafts.
    Ratios with a zero denominator are null. Tokens per round describe
    progress through the sequence.
    """
    accepted = _count(stats["accepted_tokens"], "accepted_tokens")
    drafted = _count(stats["draft_tokens"], "draft_tokens")
    steps = _count(stats["verify_steps"], "verify_steps")
    histogram: Counter[int] = Counter()
    for event in stats.get("acceptance_events") or ():
        _count(event["accepted_tokens"], "event accepted_tokens")
        histogram[_count(event["draft_tokens"], "event draft_tokens")] += 1
    committed = _count(stats.get("new_tokens", accepted + steps), "new_tokens")
    return {
        "accepted_tokens": accepted,
        "draft_tokens": drafted,
        "verify_steps": steps,
        "committed_tokens": committed,
        "acceptance_rate": accepted / drafted if drafted else None,
        "mean_accepted_tokens_per_step": accepted / steps if steps else None,
        "tokens_per_step": committed / steps if steps else None,
        "draft_length_histogram": (
            [[width, histogram[width]] for width in sorted(histogram)]
            if "acceptance_events" in stats and stats["acceptance_events"] is not None
            else None
        ),
    }


def export_acceptance_metrics(runs: Mapping[str, Mapping], path) -> dict:
    """Write the reduced summary to ``path`` as a ``vela-acceptance-metrics-v1`` JSON file.

    Returns the serialized payload. Parent directories are created so an
    evaluation run can point the flag at a fresh artifacts directory.
    """
    payload = {
        "format": FORMAT_TAG,
        "runs": {name: summarize_acceptance_stats(stats) for name, stats in runs.items()},
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n")
    return payload
