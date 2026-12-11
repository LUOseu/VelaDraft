import csv
import json
import math

import pytest

matplotlib = pytest.importorskip("matplotlib")

from scripts.velaserve_suite.aggregate import aggregate
from scripts.velaserve_suite.plots import FIGURE_NAMES, _line_panel, kernel_points, plt
from scripts.velaserve_suite.publication import precision_sources, publish


def receipt(root, arm, table, work, *, failure=False):
    path = root / f"table{table}-{arm}.json"
    row = {
        "status": "completed", "tokens": [1, 2, 3],
        "offered_s": 0.0, "submit_s": 0.0, "terminal_s": 2.0,
        "chunks": [{"received_s": 1.0, "token_count": 1}],
        "native_engine_timing": {"clock": "sglang_scheduler_monotonic", "scheduled_s": 7.0,
                                 "first_token_s": 7.5, "last_token_s": 8.0},
        "workload_evidence": {"prompt_sha256": "same", "media_identity": "same"},
    }
    path.write_text(json.dumps({
        "format": "velaserve-suite-v1", "table": table, "arm": arm,
        "status": "failed" if failure else "complete",
        "cases": [{
            "status": "failed" if failure else "complete", "workload": work,
            "requests": [row], "kv_pool_slots": 987,
        }],
        "sampling": {"ignore_eos": False, "stop_token_ids": [9]},
    }))
    return path


def kernel_csv(path):
    fields = ("length_prefix", "batch", "width", "widths", "payload_bytes", "layout", "status", "median_us",
              "triton_extend_us", "precision_pass", "max_abs_diff")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerow([32768, 1, 8, "[8]", 4_000_000, "nhd", "ok", 10, 20, True, 0.0001])
        writer.writerow([65536, 1, 8, "[8]", 8_000_000, "nhd", "failed", 999, 999, True, 0.0001])
        writer.writerow([131072, 1, 8, "[8]", 16_000_000, "nhd", "ok", 20, 20, False, 0.01])
        writer.writerow([16384, 4, 8, "[8, 4, 2, 1]", 2_000_000, "nhd", "ok", 5, 6, True, 0.0001])
        writer.writerow([8192, 1, 8, "[8]", 1_000_000, "nhd", "ok", 4, 6, True, 0.004])
    return path


def test_kernel_filter_preserves_only_rectangular_precision_pass(tmp_path):
    path = kernel_csv(tmp_path / "grid.csv")
    points = kernel_points(path)
    assert points == {1: {"VelaVerify": {32: 400.0}, "SGLang Triton extend": {32: 200.0}}}


def test_line_grid_contains_gap_for_failed_point():
    fig, ax = plt.subplots()
    _line_panel(ax, {("triton-ar", "baseline"): {1: [3], 8: [7]}}, [1, 4, 8], "x", "y")
    values = ax.lines[0].get_ydata()
    assert values[0] == 3 and math.isnan(values[1]) and values[2] == 7
    plt.close(fig)


def test_publication_renders_five_figures_and_hashes_all_raw_receipts(tmp_path):
    controls, other = tmp_path / "controls", tmp_path / "diagnostic"
    controls.mkdir()
    nested = other / "isolate"
    nested.mkdir(parents=True)
    work = (
        {"id": "i", "concurrency": 1},
        {"id": "v", "concurrency": 1, "visual_tokens": 16384},
        {"id": "r", "concurrency": 1, "visual_tokens": 32768, "clip_ids": ["316"], "turn": 1},
        {"id": "a", "concurrency": 4, "visual_tokens": 8192},
    )
    expected = {receipt(controls, "triton-ar", table, case).resolve() for table, case in enumerate(work, 1)}
    expected.add(receipt(controls, "failed-data", 1, work[0], failure=True).resolve())
    expected.add(receipt(nested, "diagnostic-data", 1, work[0]).resolve())
    corrupted = other / "invalid.json"
    corrupted.write_text("{no")
    expected.add(corrupted.resolve())
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(aggregate(controls)))
    out = tmp_path / "publication"
    ledger = publish(audit, out, controls=controls, raw=[other, controls],
                     kernel_csv=kernel_csv(tmp_path / "grid.csv"))
    assert set(ledger["figures"]) == set(FIGURE_NAMES)
    assert {record["status"] for record in ledger["figures"].values()} == {"rendered"}
    assert {str(path) for path in expected} == {record["path"] for record in ledger["raw_json"]}
    assert next(record["parse_status"] for record in ledger["raw_json"] if record["path"] == str(corrupted.resolve())) == "invalid_json"
    for stem in FIGURE_NAMES:
        svg = out / "figures" / f"{stem}.svg"
        png = out / "figures" / f"{stem}.png"
        assert svg.is_file()
        assert png.read_bytes().startswith(b"\x89PNG")
        assert "failed-data" not in svg.read_text() and "diagnostic-data" not in svg.read_text()
    radix = (out / "figures" / "fig3_radix_multiturn.svg").read_text()
    assert "Client end-to-end p50 (s)" in radix and "Engine service p50 (s)" in radix
    video = (out / "figures" / "fig2_video_scaling.svg").read_text()
    assert "Native decode p50 (tokens/s)" in video and "Client output throughput (tokens/s)" in video
    assert "Visual context (Ki tokens), C=1" in video
    assert json.loads((out / "precision_ledger.json").read_text()) == ledger


def test_unavailable_figures_stay_unavailable_and_changed_receipt_is_rejected(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    case = receipt(raw, "triton-ar", 1, {"id": "i", "concurrency": 1}, failure=True)
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(aggregate(raw)))
    out = tmp_path / "report"
    result = publish(audit, out, controls=raw)
    assert {record["status"] for record in result["figures"].values()} == {"unavailable"}
    assert not (out / "figures").exists()
    case.write_text("{}")
    with pytest.raises(ValueError, match="Missing or changed audit receipt"):
        publish(audit, out, controls=raw)


def test_precision_sources_deduplicates_roles_and_excludes_its_own_receipt(tmp_path):
    raw = tmp_path / "data.json"
    raw.write_text("{}")
    dest = tmp_path / "precision_ledger.json"
    dest.write_text("{}")
    records = precision_sources([("controls", tmp_path), ("raw", raw)], dest)
    assert len(records) == 1
    assert records[0]["roles"] == ["controls", "raw"]
    assert records[0]["path"] == str(raw.resolve())
