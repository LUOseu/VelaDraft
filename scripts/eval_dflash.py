#!/usr/bin/env python3
"""Stage 3: HF checkpoint acceptance/token diagnostics.

For native vLLM request E2E use `vlm-dflash native-eval`; this stage keeps
its existing HF/NPU verification semantics and preprocessed-input timer.

``--export-metrics <path>`` additionally reduces the acceptance counters this
stage already collects (the per-checkpoint ``accepted_tokens`` /
``draft_tokens`` / ``verify_steps`` summaries returned by
``vlm_dflash.eval.run.evaluate``) into a self-describing
``vela-acceptance-metrics-v1`` JSON artifact via ``vlm_dflash.eval.metrics``.
Without the flag the script's behavior and output are unchanged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_dflash.config import apply_overrides, dump_effective_config, load_config, resolve_run_dir
from vlm_dflash.contract import ensure_contract
from vlm_dflash.eval.metrics import aggregate_acceptance_stats, export_acceptance_metrics
from vlm_dflash.eval.run import evaluate
from vlm_dflash.utils import log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--num-prompts", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--verification", default=None, choices=["sequential", "parallel", "strict_parallel"])
    parser.add_argument("--strict-margin", type=float, default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument(
        "--prompt-source-split",
        default=None,
        help="evaluate a different split of the run's data dir (e.g. test.jsonl) instead of val.jsonl",
    )
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument(
        "--export-metrics",
        metavar="PATH",
        default=None,
        help="additionally write the reduced vela-acceptance-metrics-v1 summary to this JSON path",
    )
    args = parser.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    run_dir = resolve_run_dir(cfg, args.run_dir)
    dump_effective_config(cfg, run_dir / "config.json")
    if args.verification is not None:
        cfg.setdefault("eval", {})["verification"] = args.verification
    if args.strict_margin is not None:
        cfg.setdefault("eval", {})["strict_parallel_margin"] = float(args.strict_margin)
    contract = ensure_contract(cfg, run_dir)
    prompt_source = (
        {"type": "run_val", "split": args.prompt_source_split}
        if args.prompt_source_split
        else None
    )
    result = evaluate(
        cfg,
        run_dir,
        contract,
        num_prompts=args.num_prompts,
        max_new_tokens=args.max_new_tokens,
        tag=args.tag,
        prompt_source=prompt_source,
    )
    equivalence = result["equivalence_check"]
    log(f"eval_dflash done: token_exact={equivalence['token_exact']}")
    for name, run in result["runs"].items():
        log(f"  {name}: AL={run['mean_al']:.3f} accept_rate={run['acceptance_rate']:.3f}")
    if args.export_metrics is not None:
        # Reduce the speculative counters this stage already collected across
        # the evaluated checkpoints. A run summary that carries the counters
        # but no per-event rows (vlm_dflash.eval.accept.summarize_samples
        # flattens acceptance_events into per_slot_acceptance) contributes no
        # histogram widths.
        speculative = [
            run
            for run in result["runs"].values()
            if all(key in run for key in ("accepted_tokens", "draft_tokens", "verify_steps"))
        ]
        payload = export_acceptance_metrics(
            aggregate_acceptance_stats(speculative), args.export_metrics
        )
        log(f"wrote {payload['format']} metrics to {args.export_metrics}")


if __name__ == "__main__":
    main()
