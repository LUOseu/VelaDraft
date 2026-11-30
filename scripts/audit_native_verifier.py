#!/usr/bin/env python3
"""Collect native AR/DFlash audit lanes or compare exact frozen-panel transcripts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vlm_dflash.eval.native_forensic_runtime import collect
from vlm_dflash.eval.native_forensics import (
    ARM_FORMAT,
    MODE_ENGINE,
    attach_replay,
    audit,
    read_artifact,
)
from vlm_dflash.utils import sha256_file, write_json


def _assignments(values, parser, label, cast):
    result = {}
    for value in values:
        key, separator, raw = value.partition("=")
        if not separator or not key or not raw or key in result:
            parser.error(f"{label} expects unique NAME=VALUE entries.")
        try:
            result[key] = cast(raw)
        except ValueError as error:
            parser.error(f"{label}: {error}")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("collect", help="Run one fresh engine process.")
    capture.add_argument("--mode", choices=tuple(MODE_ENGINE), required=True)
    capture.add_argument("--arm", default="ar", help="Stable label across precision modes.")
    capture.add_argument("--draft", type=Path)
    capture.add_argument("--target", type=Path, help="Override the frozen target directory after relocation.")
    capture.add_argument("--images-dir", type=Path, help="Relocated image directory. Bytes must match the frozen SHA-256.")
    capture.add_argument("--draft-format", choices=("vllm", "sglang"), default="vllm")
    capture.add_argument("--visual-target-layers", help="SGLang borrowed draft mapping for an already converted draft.")
    capture.add_argument("--sample-id", action="append", default=[], help="Restrict a smoke or targeted replay. Repeatable.")
    capture.add_argument("--trace-top-k", type=int, default=0, help="Replay stock generation with native top-token scores.")
    capture.add_argument("--trace-id", action="append", default=[], help="Collect scores only for these request IDs.")
    capture.add_argument("--state-at", action="append", default=[], metavar="ID=OFFSET",
                         help="Re-run a vLLM request and snapshot M-RoPE and target KV at the zero-based output offset.")
    compare = commands.add_parser("compare", help="Pair independent native receipts by exact prompt and sample ID.")
    compare.add_argument("--ar", type=Path, required=True, help="Original BF16 AR receipt.")
    compare.add_argument("--spec", action="append", required=True, metavar="ARM=PATH")
    compare.add_argument("--ar-replay", type=Path, help="Attach matched native AR scores to an archived receipt.")
    compare.add_argument("--spec-replay", action="append", default=[], metavar="ARM=PATH")
    compare.add_argument("--strict-ar", type=Path)
    compare.add_argument("--strict-spec", action="append", default=[], metavar="ARM=PATH")
    compare.add_argument("--strict-ar-replay", type=Path, help="Attach M-RoPE and KV evidence to the strict AR receipt.")
    compare.add_argument("--strict-spec-replay", action="append", default=[], metavar="ARM=PATH")
    compare.add_argument("--expect-rows", type=int, default=32)
    compare.add_argument("--require-strict", action="store_true", help="Return a failing exit code unless strict parity passes.")
    for command in (capture, compare):
        command.add_argument("--input", type=Path, required=True, help="Frozen P0 native inputs JSON or JSON.gz.")
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "collect":
        args.state_at = _assignments(args.state_at, parser, "--state-at", int)
        if (args.arm == "ar") != (args.draft is None):
            parser.error("Use --arm ar without --draft or a named speculative --arm with --draft.")
        if (args.trace_top_k != 0 and not 2 <= args.trace_top_k <= 20) or (args.trace_id and not args.trace_top_k):
            parser.error("--trace-top-k must be 0 or between 2 and 20. --trace-id requires score tracing.")
        if args.state_at and (args.mode == "sglang-deterministic" or min(args.state_at.values()) < 0):
            parser.error("--state-at requires vLLM and nonnegative offsets.")
        if args.draft_format == "sglang" and args.mode != "sglang-deterministic":
            parser.error("SGLang drafts require --mode sglang-deterministic.")
        if args.visual_target_layers and (args.draft is None or args.draft_format != "sglang"):
            parser.error("--visual-target-layers requires a converted SGLang draft.")
    else:
        args.spec = _assignments(args.spec, parser, "--spec", Path)
        args.strict_spec = _assignments(args.strict_spec, parser, "--strict-spec", Path)
        args.spec_replay = _assignments(args.spec_replay, parser, "--spec-replay", Path)
        args.strict_spec_replay = _assignments(args.strict_spec_replay, parser, "--strict-spec-replay", Path)
        if args.spec_replay.keys() - args.spec.keys() or "ar" in args.spec or "ar" in args.strict_spec:
            parser.error("Use distinct speculative arm names and declare every speculative replay with --spec.")
        if args.strict_spec_replay.keys() - args.strict_spec.keys() or args.strict_ar_replay and not args.strict_ar:
            parser.error("Declare the strict primary receipt for every strict replay.")
    return args


def _write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    value = read_artifact(args.input)
    artifacts = {}

    def load(label, path):
        if path is None:
            return None
        available = path.is_file()
        artifacts[label] = {"path": str(path), "sha256": sha256_file(path) if available else None}
        return read_artifact(path) if available else None

    source = {"path": str(args.input), "sha256": sha256_file(args.input)}
    if args.command == "collect":
        report = {"format": ARM_FORMAT, "mode": args.mode, "arm": args.arm, "source": source,
                  "status": "running", "harness_sha256": sha256_file(__file__)}
        _write_new(args.output, report)
        try:
            collect(args, value, report)
        except (Exception, KeyboardInterrupt) as error:
            report.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(args.output, report)
            raise
        write_json(args.output, report)
        print(f"{args.mode} {args.arm}: collected {len(report['samples'])} native continuations")
        return 0

    original_ar = load("bf16_ar", args.ar)
    bf16_ar = attach_replay(value, original_ar, load("bf16_ar_replay", args.ar_replay), "ar")
    bf16 = {arm: attach_replay(value, load(f"bf16_spec/{arm}", path),
                              load(f"bf16_spec_replay/{arm}", args.spec_replay.get(arm)), arm)
            for arm, path in args.spec.items()}
    strict_ar = attach_replay(value, load("strict_ar", args.strict_ar),
                              load("strict_ar_replay", args.strict_ar_replay), "ar", strict=True)
    strict = {arm: attach_replay(value, load(f"strict_spec/{arm}", path),
                                 load(f"strict_spec_replay/{arm}", args.strict_spec_replay.get(arm)), arm, strict=True)
              for arm, path in args.strict_spec.items()}
    result = audit(value, bf16_ar, bf16, strict_ar=strict_ar, strict_specs=strict, expected_rows=args.expect_rows)
    result.update(source=source, artifacts=artifacts)
    _write_new(args.output, result)
    for phase in ("bf16", "strict"):
        for arm, pair in result[phase]["arms"].items():
            summary = pair.get("summary")
            if summary:
                print(f"{phase} {arm}: {summary['exact']}/{summary['expected']} exact, "
                      f"{summary['disagreements']} disagreements, {summary['reference_margins_observed']} observed margins")
            else:
                print(f"{phase} {arm}: {pair['spec_error'] or pair['ar_error']}")
    print(f"Strict panel status: {result['strict']['status']}")
    return int(args.require_strict and result["strict"]["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
