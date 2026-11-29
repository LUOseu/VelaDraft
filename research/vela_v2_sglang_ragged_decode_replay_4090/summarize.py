"""Reconcile compact native rows and deterministic greedy output against AR."""

import gzip
import json
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from research.vela_v2_sglang_production_decode_replay_4090.summarize import (
    CONTROLS, PROTOTYPE, count_matches, read_json, requests,
)


POLICY = "25000:7:1"
WIDTH_BY_VIDEO_TOKENS = {18816: 8, 37632: 2}


def summarize(raw):
    ar = read_json(PROTOTYPE, "reference-ar")
    ar_rows = requests(ar)
    arms, reports = {}, {}
    for name in ("full", "compact"):
        report = read_json(raw, name)
        reports[name] = report
        actual = requests(report)
        if any(report[key] != ar[key] for key in CONTROLS):
            raise ValueError(f"The original deterministic AR workload changed for {name}.")
        with gzip.open(raw / f"{name}.exit.gz", "rt") as outcome:
            exit_code = int(outcome.read())
        config, effective, env = (report[key] for key in ("configuration", "effective_configuration", "environment"))
        case, = report["cases"]
        state, = case["server_info_after"]["scheduler_states"]
        vela = state["velaserve"]
        replay, budget = vela["verify_decode_replay"], vela["verify_budget"]
        summary = case["summary"]
        spec = summary["speculative"]
        if (exit_code or config.get("speculative_dflash_block_size") != 8
                or effective.get("speculative_num_draft_tokens") != 8
                or effective.get("attention_backend") != "triton" or not effective.get("enable_deterministic_inference")
                or env.get("VELA_SGLANG_VERIFY_DECODE_REPLAY") != "1"
                or env.get("VELA_SGLANG_VERIFY_WIDTH_BY_VISUAL") != (POLICY if name == "compact" else None)
                or spec["status"] != "complete" or vela["live_requests"]
                or not vela["borrowed_pages_alias_target_storage"] or vela["stock_draft_kv_pool_bytes"]
                or set(replay["batches_by_request_count"]) != {"1", "2"}
                or sum(replay["batches_by_request_count"].values()) != replay["batches"]
                or sum(int(k) * n for k, n in replay["batches_by_request_count"].items()) != spec["rounds"]):
            raise ValueError(f"Unexpected native runtime or replay statistics for {name}.")

        widths = Counter()
        expected_rows = compact_rows = 0
        by_session = {}
        for session, row in actual.items():
            meta = row["native_meta"]
            visual = row["native_video"]["video_tokens"]
            rounds = meta["spec_verify_ct"]
            width = 8 if name == "full" else WIDTH_BY_VIDEO_TOKENS[visual]
            if name == "compact":
                caps = meta["spec_cap_lens_histogram"]
                if not width < len(caps) <= 9 or caps[width] != rounds or sum(caps) != rounds:
                    raise ValueError(f"Unexpected per-request width for {name}/{session}.")
            expected_rows += width * rounds
            compact_rows += width * rounds if width < 8 else 0
            widths[str(width - 1)] += rounds
            by_session[session] = {"visual_tokens": visual, "width": width, "verify_rounds": rounds}
        rectangle = spec["rounds"] * 8
        if expected_rows != replay["rows"]:
            raise ValueError("The physical decode rails did not cover every verifier query.")
        if name == "compact" and (budget["target_rows"] != replay["rows"] or budget["rectangular_rows"] != rectangle
                                  or budget["fallback_batches"] or budget["compact_target_graph"] is not None
                                  or budget["draft_width_histogram"] != dict(widths)
                                  or budget["compacted_batches"] != replay["compact_batches"]
                                  or budget["mixed_batches"] != replay["mixed_width_batches"]
                                  or not replay["mixed_width_batches"]):
            raise ValueError("Width selection, compact verification, and decode replay counts disagree.")
        if name == "compact":
            mixed_full_rows = 8 * replay["mixed_width_batches"]
            if compact_rows + mixed_full_rows != replay["compact_rows"]:
                raise ValueError("Compact decode rails do not cover the mixed and short batches.")
        if name == "full" and (budget is not None or "compact_rows" in replay):
            raise ValueError("The full-width control used compact verification.")
        arms[name] = {
            "vs_deterministic_ar": count_matches(ar_rows, actual), "replay": replay, "budget": budget,
            "rectangular_rows_at_realized_rounds": rectangle, "rows_saved": rectangle - replay["rows"],
            "output_tokens_per_second": summary["output_tokens_per_second"], "tpot_p50_ms": summary["tpot_ms"]["p50"],
            "requests": by_session,
        }
    for key in ("draft_config_sha256", "draft_checkpoint_sha256", "borrowed_runtime_sources_sha256"):
        if reports["full"][key] != reports["compact"][key]:
            raise ValueError("The matching verifier arms used different draft weights or serving code.")
    return {"arms": arms, "compact_vs_full": count_matches(requests(reports["full"]), requests(reports["compact"])),
            "deterministic_ar_tokens_per_second": ar["cases"][0]["summary"]["output_tokens_per_second"]}


if __name__ == "__main__":
    print(json.dumps(summarize(ROOT / "raw"), indent=2, sort_keys=True, allow_nan=False))
