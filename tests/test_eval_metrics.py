"""Hand-computed reductions of speculative-decoding stats mappings.

The stats schema and the ``accepted + 1`` per-verify-step advance are pinned
by ``tests/test_acceptance_path_fixtures.py``. These tests check the reduction
arithmetic, the zero-denominator behavior, run aggregation, and the exported
JSON artifact, then pin the ``--export-metrics`` wiring on the real
``scripts/eval_dflash.py``: with the flag the reduced artifact is written from
the counters ``vlm_dflash.eval.run.evaluate`` already returns, and without it
the script's existing output is unchanged and no file is written.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_dflash.eval.metrics import (
    FORMAT_TAG,
    aggregate_acceptance_stats,
    export_acceptance_metrics,
    summarize_acceptance_stats,
)


def _stats(events):
    """Build a stats mapping with totals consistent with the per-event rows."""
    return {
        "accepted_tokens": sum(event["accepted_tokens"] for event in events),
        "draft_tokens": sum(event["draft_tokens"] for event in events),
        "verify_steps": len(events),
        "acceptance_events": [dict(event) for event in events],
    }


def _load_eval_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "eval_dflash.py"
    spec = importlib.util.spec_from_file_location("vela_eval_dflash_script_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _eval_result():
    """What ``vlm_dflash.eval.run.evaluate`` returns: an equivalence report
    plus one ``vlm_dflash.eval.accept.summarize_samples``-style run per
    evaluated checkpoint. ``ckpt_init.pt`` mirrors summaries that flatten
    ``acceptance_events`` into ``per_slot_acceptance`` and retain no rows."""
    return {
        "equivalence_check": {"token_exact": True},
        "runs": {
            "ckpt_final.pt": {
                "mean_al": 2.0,
                "acceptance_rate": 0.5,
                "accepted_tokens": 7,
                "draft_tokens": 14,
                "verify_steps": 2,
                "acceptance_events": [
                    {"accepted_tokens": 7, "draft_tokens": 7},
                    {"accepted_tokens": 0, "draft_tokens": 7},
                ],
            },
            "ckpt_init.pt": {
                "mean_al": 1.0,
                "acceptance_rate": 0.0,
                "accepted_tokens": 0,
                "draft_tokens": 14,
                "verify_steps": 2,
            },
        },
    }


_BASELINE_LOGS = [
    "eval_dflash done: token_exact=True",
    "  ckpt_final.pt: AL=2.000 accept_rate=0.500",
    "  ckpt_init.pt: AL=1.000 accept_rate=0.000",
]


def _run_main(monkeypatch, tmp_path, extra_args):
    """Execute the real script's ``main`` with the pipeline faked, capturing
    every log line and every argument handed to the existing integration
    points (config load/override, run-dir resolution, config dump, contract,
    ``evaluate``)."""
    module = _load_eval_script()
    logs = []
    captured = {}

    monkeypatch.setattr(module, "load_config", lambda path: {"model": "target"})

    def apply_overrides(cfg, overrides):
        captured["overrides"] = list(overrides)
        return cfg

    def resolve_run_dir(cfg, run_dir):
        captured["run_dir_arg"] = run_dir
        return tmp_path / "run_dir"

    def dump_effective_config(cfg, path):
        captured["dumped_config"] = path

    def evaluate(cfg, run_dir, contract, **kwargs):
        captured["cfg"] = cfg
        captured["evaluate_kwargs"] = kwargs
        return _eval_result()

    monkeypatch.setattr(module, "apply_overrides", apply_overrides)
    monkeypatch.setattr(module, "resolve_run_dir", resolve_run_dir)
    monkeypatch.setattr(module, "dump_effective_config", dump_effective_config)
    monkeypatch.setattr(module, "ensure_contract", lambda cfg, run_dir: object())
    monkeypatch.setattr(module, "evaluate", evaluate)
    monkeypatch.setattr(module, "log", logs.append)
    monkeypatch.setattr(
        sys, "argv", ["eval_dflash.py", "--config", "eval.yaml"] + list(extra_args)
    )
    module.main()
    return logs, captured


def test_full_acceptance_summary():
    summary = summarize_acceptance_stats(_stats([{"accepted_tokens": 7, "draft_tokens": 7}]))
    assert summary["format"] == FORMAT_TAG
    assert summary["accepted_tokens"] == 7
    assert summary["draft_tokens"] == 7
    assert summary["verify_steps"] == 1
    assert summary["committed_tokens"] == 8
    assert summary["acceptance_rate"] == 1.0
    assert summary["mean_accepted_tokens_per_step"] == 7.0
    assert summary["tokens_per_step"] == 8.0
    assert summary["draft_length_histogram"] == [[7, 1]]


def test_reject_all_summary():
    summary = summarize_acceptance_stats(
        _stats([{"accepted_tokens": 0, "draft_tokens": 7}, {"accepted_tokens": 0, "draft_tokens": 7}])
    )
    assert summary["accepted_tokens"] == 0
    assert summary["draft_tokens"] == 14
    assert summary["verify_steps"] == 2
    assert summary["committed_tokens"] == 2
    assert summary["acceptance_rate"] == 0.0
    assert summary["mean_accepted_tokens_per_step"] == 0.0
    # Only the two mandatory anchor tokens were committed.
    assert summary["tokens_per_step"] == 1.0
    assert summary["draft_length_histogram"] == [[7, 2]]


def test_partial_acceptance_summary():
    summary = summarize_acceptance_stats(
        _stats([{"accepted_tokens": 7, "draft_tokens": 7}, {"accepted_tokens": 2, "draft_tokens": 7}])
    )
    assert summary["accepted_tokens"] == 9
    assert summary["draft_tokens"] == 14
    assert summary["verify_steps"] == 2
    assert summary["committed_tokens"] == 11
    assert summary["acceptance_rate"] == 9 / 14
    assert summary["mean_accepted_tokens_per_step"] == 4.5
    assert summary["tokens_per_step"] == 5.5
    assert summary["draft_length_histogram"] == [[7, 2]]


def test_mixed_zero_width_drafts_reduce_without_raising():
    # A calibrated verification policy may offer zero-width drafts; the run
    # still drafted two tokens, so the acceptance rate is a real zero.
    summary = summarize_acceptance_stats(
        _stats([
            {"accepted_tokens": 0, "draft_tokens": 0},
            {"accepted_tokens": 0, "draft_tokens": 2},
            {"accepted_tokens": 0, "draft_tokens": 0},
        ])
    )
    assert summary["accepted_tokens"] == 0
    assert summary["draft_tokens"] == 2
    assert summary["verify_steps"] == 3
    assert summary["committed_tokens"] == 3
    assert summary["acceptance_rate"] == 0.0
    assert summary["mean_accepted_tokens_per_step"] == 0.0
    assert summary["tokens_per_step"] == 1.0
    assert summary["draft_length_histogram"] == [[0, 2], [2, 1]]


def test_all_zero_width_drafts_null_acceptance_rate():
    # Every verify step offered a zero-width draft: no tokens were drafted at
    # all, so the acceptance rate is undefined rather than zero.
    summary = summarize_acceptance_stats(
        _stats([
            {"accepted_tokens": 0, "draft_tokens": 0},
            {"accepted_tokens": 0, "draft_tokens": 0},
            {"accepted_tokens": 0, "draft_tokens": 0},
        ])
    )
    assert summary["accepted_tokens"] == 0
    assert summary["draft_tokens"] == 0
    assert summary["verify_steps"] == 3
    assert summary["committed_tokens"] == 3
    assert summary["acceptance_rate"] is None
    assert summary["mean_accepted_tokens_per_step"] == 0.0
    # Only the three mandatory anchor tokens were committed.
    assert summary["tokens_per_step"] == 1.0
    assert summary["draft_length_histogram"] == [[0, 3]]


def test_zero_verify_steps_summary():
    summary = summarize_acceptance_stats(
        {"accepted_tokens": 0, "draft_tokens": 0, "verify_steps": 0, "acceptance_events": []}
    )
    assert summary["committed_tokens"] == 0
    assert summary["acceptance_rate"] is None
    assert summary["mean_accepted_tokens_per_step"] is None
    assert summary["tokens_per_step"] is None
    assert summary["draft_length_histogram"] == []


def test_boolean_counters_are_rejected():
    with pytest.raises(TypeError):
        summarize_acceptance_stats(
            {"accepted_tokens": True, "draft_tokens": 0, "verify_steps": 0}
        )


def test_aggregate_acceptance_stats_merges_runs():
    first = _stats([{"accepted_tokens": 7, "draft_tokens": 7}])
    second = _stats([{"accepted_tokens": 0, "draft_tokens": 7}])
    totals = aggregate_acceptance_stats([first, second])
    assert totals["accepted_tokens"] == 7
    assert totals["draft_tokens"] == 14
    assert totals["verify_steps"] == 2
    assert [event["draft_tokens"] for event in totals["acceptance_events"]] == [7, 7]
    summary = summarize_acceptance_stats(totals)
    assert summary["acceptance_rate"] == 0.5
    assert summary["committed_tokens"] == 9
    assert summary["tokens_per_step"] == 4.5


def test_export_writes_self_describing_json(tmp_path):
    stats = _stats([{"accepted_tokens": 7, "draft_tokens": 7}, {"accepted_tokens": 0, "draft_tokens": 7}])
    destination = tmp_path / "artifacts" / "run_metrics.json"
    payload = export_acceptance_metrics(stats, destination)
    on_disk = json.loads(destination.read_text())
    assert on_disk == payload
    assert on_disk["format"] == "vela-acceptance-metrics-v1"
    assert on_disk["accepted_tokens"] == 7
    assert on_disk["draft_tokens"] == 14
    assert on_disk["verify_steps"] == 2
    assert on_disk["committed_tokens"] == 9
    assert on_disk["acceptance_rate"] == 0.5
    assert on_disk["mean_accepted_tokens_per_step"] == 3.5
    assert on_disk["tokens_per_step"] == 4.5
    assert on_disk["draft_length_histogram"] == [[7, 2]]


def test_without_flag_existing_output_is_unchanged(monkeypatch, tmp_path):
    logs, _ = _run_main(monkeypatch, tmp_path, [])
    assert logs == _BASELINE_LOGS
    assert not list(tmp_path.rglob("*.json"))


def test_export_metrics_flag_writes_reduced_artifact(monkeypatch, tmp_path):
    destination = tmp_path / "artifacts" / "run_metrics.json"
    logs, _ = _run_main(monkeypatch, tmp_path, ["--export-metrics", str(destination)])
    assert logs[:3] == _BASELINE_LOGS
    assert logs[3] == f"wrote {FORMAT_TAG} metrics to {destination}"
    on_disk = json.loads(destination.read_text())
    assert on_disk["format"] == FORMAT_TAG
    # Both checkpoints' counters aggregated: 7 + 0 accepted, 14 + 14 drafted,
    # 2 + 2 verify steps; only ckpt_final.pt retained per-event rows.
    assert on_disk["accepted_tokens"] == 7
    assert on_disk["draft_tokens"] == 28
    assert on_disk["verify_steps"] == 4
    assert on_disk["committed_tokens"] == 11
    assert on_disk["acceptance_rate"] == pytest.approx(0.25)
    assert on_disk["mean_accepted_tokens_per_step"] == pytest.approx(1.75)
    assert on_disk["tokens_per_step"] == pytest.approx(2.75)
    assert on_disk["draft_length_histogram"] == [[7, 2]]


def test_original_cli_surface_is_preserved(monkeypatch, tmp_path):
    extra = [
        "--run-dir", str(tmp_path / "rd"),
        "--num-prompts", "3",
        "--max-new-tokens", "5",
        "--verification", "sequential",
        "--strict-margin", "0.25",
        "--tag", "nightly",
        "--prompt-source-split", "test.jsonl",
        "--set", "eval.max_new_tokens=5",
    ]
    logs, captured = _run_main(monkeypatch, tmp_path, extra)
    assert logs == _BASELINE_LOGS
    assert captured["run_dir_arg"] == str(tmp_path / "rd")
    assert captured["overrides"] == ["eval.max_new_tokens=5"]
    assert captured["dumped_config"] == tmp_path / "run_dir" / "config.json"
    assert captured["cfg"]["eval"]["verification"] == "sequential"
    assert captured["cfg"]["eval"]["strict_parallel_margin"] == 0.25
    assert captured["evaluate_kwargs"] == {
        "num_prompts": 3,
        "max_new_tokens": 5,
        "tag": "nightly",
        "prompt_source": {"type": "run_val", "split": "test.jsonl"},
    }


def test_script_uses_shared_metrics_module():
    module = _load_eval_script()
    # The flag must serialize through the shared metrics module, not a copy.
    assert module.export_acceptance_metrics is export_acceptance_metrics
    assert module.aggregate_acceptance_stats is aggregate_acceptance_stats
