"""Text-only capture has the same draft K/V as selecting from full snapshots."""

from types import SimpleNamespace as NS

import torch

from tests.test_sglang_worker import _Draft, _batch, _hidden, _Request, _vision_request
import pytest

from vlm_dflash.serving._sglang_prefill_capture import (
    TEXT_ONLY_PREFILL_ENV, activate_prefill_capture, install_text_only_capture, text_only_prefill_enabled,
)
from vlm_dflash.serving.sglang_worker import _AcceptedTextKV


class _Captures(list):
    def capture(self, hidden, *, owned=False):
        self.append(hidden if owned else hidden.clone())


class _Logits:
    def _get_pruned_states(self, hidden, before_norm, auxiliary, metadata):
        return auxiliary


def test_text_only_prefill_ablation_is_explicit_and_defaults_to_enabled():
    assert text_only_prefill_enabled({})
    assert text_only_prefill_enabled({TEXT_ONLY_PREFILL_ENV: "1"})
    assert not text_only_prefill_enabled({TEXT_ONLY_PREFILL_ENV: "0"})
    with pytest.raises(ValueError, match=TEXT_ONLY_PREFILL_ENV):
        text_only_prefill_enabled({TEXT_ONLY_PREFILL_ENV: "invalid"})


def test_compact_capture_keeps_only_text_rows_without_changing_draft_kv():
    baseline, compact = _AcceptedTextKV(_Draft()), _AcceptedTextKV(_Draft())
    vision, text = _vision_request(3), _Request(1, 2)
    logits = _Logits()
    install_text_only_capture(_Captures, logits)
    assert _Captures().copy() == []

    for batch, values in (
        (_batch([vision, text], [3, 2], prefixes=[0, 0]), [0, 90, 91, 10, 11]),
        (_batch([vision], [6], prefixes=[3]), [3, 4, 5]),
    ):
        hidden = _hidden(values)
        plan = compact.prefill_capture(batch)
        full = _Captures()
        full.capture(hidden)
        assert full[0].shape == hidden.shape
        with activate_prefill_capture(plan):
            captured = _Captures()
            captured.capture(hidden, owned=True)
            assert captured[0].size(0) == plan.text_rows
            assert logits._get_pruned_states(hidden, None, captured, NS()) is None
            compact.prefill(batch, captured[0], len(values), capture=plan)
        assert logits._get_pruned_states(hidden, None, full, NS()) is full
        baseline.prefill(batch, full[0], len(values))

    assert compact.draft.projected_inputs == baseline.draft.projected_inputs == [[0, 10, 11], [3, 4, 5]]
    for req in (vision, text):
        actual, expected = compact.requests[req], baseline.requests[req]
        assert (actual.prefix_len, actual.text_tokens) == (expected.prefix_len, expected.text_tokens)
        assert all(torch.equal(a, b) for a, b in zip(actual.chunks, expected.chunks, strict=True))
