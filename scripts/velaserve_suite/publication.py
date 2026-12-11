"""Render a final suite audit and hash every supplied raw JSON receipt."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def _bytes(path):
    blob = path.read_bytes()
    return blob, {"path": str(path), "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}


def precision_sources(inputs, destination):
    """Trace every supplied receipt, including failed runs and diagnostics."""
    paths = defaultdict(set)
    for role, source in inputs:
        source = source.resolve(strict=True)
        if source.is_dir():
            for found in source.rglob("*.json"):
                if found.is_file():
                    paths[found.resolve()].add(role)
        elif source.suffix == ".json":
            paths[source].add(role)
        else:
            raise ValueError(f"Expected a raw JSON file or directory at {source}.")
    paths.pop(destination.resolve(), None)
    records = []
    for path, roles in sorted(paths.items()):
        blob, receipt = _bytes(path)
        receipt["roles"] = sorted(roles)
        try:
            payload = json.loads(blob)
        except (UnicodeDecodeError, json.JSONDecodeError):
            receipt["parse_status"] = "invalid_json"
        else:
            receipt["parse_status"] = "available"
            if isinstance(payload, dict):
                for key in ("format", "table", "arm", "status"):
                    if key in payload and isinstance(payload[key], (str, int)):
                        receipt[key] = payload[key]
                if isinstance(payload.get("cases"), list):
                    receipt["case_count"] = len(payload["cases"])
                    receipt["case_status_counts"] = dict(Counter(
                        str(case.get("status") or "unspecified")
                        for case in payload["cases"] if isinstance(case, dict)
                    ))
        records.append(receipt)
    return records


def _validate_sources(audit, records):
    sources = audit.get("sources") or []
    if audit["rows"] and not sources:
        raise ValueError("A populated audit must identify the raw receipts it used.")
    indexed = {(Path(record["path"]).name, record["sha256"]) for record in records
               if record["parse_status"] == "available"}
    for source in sources:
        if (Path(source["path"]).name, source["sha256"]) not in indexed:
            raise ValueError(f"Missing or changed audit receipt {source['variant']}/{source['path']}.")


def publish(audit_path, out, *, controls=None, unified=None, raw=(), kernel_csv=None):
    from .plots import ANALYTICAL_FIGURE, FIGURE_NAMES, render

    audit_blob, audit_receipt = _bytes(audit_path.resolve(strict=True))
    audit = json.loads(audit_blob)
    if audit.get("format") != "velaserve-suite-audit-v1" or not isinstance(audit.get("rows"), list):
        raise ValueError("Expected a suite audit from aggregate.py.")
    inputs = [("raw", source) for source in raw]
    inputs.extend((role, path) for role, path in (("controls", controls), ("unified", unified)) if path is not None)
    ledger = out / "precision_ledger.json"
    records = precision_sources(inputs, ledger)
    _validate_sources(audit, records)

    figures = out / "figures"
    rows = [row for row in audit["rows"] if row["variant"] == "baseline"]
    kernel = kernel_csv.resolve(strict=True) if kernel_csv is not None else None
    paths = render(rows, figures, kernel_csv=kernel, stage_waterfall=False)
    current = set(paths)
    artifacts = {}
    names = (*FIGURE_NAMES, ANALYTICAL_FIGURE) if any(row["table"] == 5 for row in rows) else FIGURE_NAMES
    for stem in names:
        pair = [f"figures/{stem}.{suffix}" for suffix in ("svg", "png")]
        rendered = [path for path in pair if path in current]
        if rendered:
            artifacts[stem] = {"status": "rendered",
                               "files": [{**_bytes(out / path)[1], "path": path} for path in rendered]}
        else:
            artifacts[stem] = {"status": "unavailable"}
    out.mkdir(parents=True, exist_ok=True)
    data = {
        "format": "velaserve-publication-precision-ledger-v1",
        "audit": audit_receipt,
        "raw_json": records,
        "kernel_csv": _bytes(kernel)[1] if kernel is not None else None,
        "figure_inputs": ("Frozen controls and case-level Sprint 8 replacements"
                          if audit.get("coverage", {}).get("scope") == "phase6_with_phase8_replacements"
                          else "Primary weights and controls in the baseline audit variant"),
        "figures": artifacts,
    }
    ledger.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--unified", type=Path)
    parser.add_argument("--raw", type=Path, action="append", default=[])
    parser.add_argument("--kernel-csv", type=Path)
    args = parser.parse_args()
    data = publish(args.audit, args.out, controls=args.controls, unified=args.unified, raw=args.raw,
                   kernel_csv=args.kernel_csv)
    print(json.dumps({name: result["status"] for name, result in data["figures"].items()}, sort_keys=True))


if __name__ == "__main__":
    main()
