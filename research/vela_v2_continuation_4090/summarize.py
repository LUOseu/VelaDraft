"""Recompute the VelaDraft continuation pilot from archived data."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from statistics import median
from xml.etree import ElementTree


def _read(folder, name):
    with gzip.open(folder / f"{name}.json.gz", "rt") as file:
        return json.load(file)


def _jsonl(folder, name):
    with gzip.open(folder / f"{name}.jsonl.gz", "rt") as file:
        return [json.loads(line) for line in file if line.strip()]


def _junit(folder, name):
    with gzip.open(folder / f"{name}.xml.gz", "rb") as file:
        suite = ElementTree.parse(file).find("testsuite")
    totals = {k: int(suite.attrib[k]) for k in ("tests", "errors", "failures", "skipped")}
    return {**totals, "passed": totals["tests"] - totals["errors"] - totals["failures"] - totals["skipped"]}


def _training_readout(folder):
    arms = {
        "initial": "ckpt_init.pt",
        "on_policy_tv": "ckpt_final.pt",
        "off_policy_tv": "ckpt_off_policy_tv.pt",
        "edr": "ckpt_edr.pt",
        "edr_visual": "ckpt_edr_visual.pt",
    }
    results, reference_order = {}, {}
    source = _read(folder, "continuation_provenance")["matched_update_64_inputs"]
    for arm in list(arms)[1:]:
        name = "readout-" + arm
        result = _read(folder, name + "_train_summary")
        identity = result["run"]
        assert identity["draft_checkpoint_sha256"] == source["checkpoint_sha256"]
        assert identity["config_sha256"] == source["resolved_config_payload_sha256"][name]
        assert identity["dataset_sha256"] == source["dataset_identity_sha256"][name]
        updates = _jsonl(folder, name + "_train_log")
        rows = [row for update in updates for row in update["micro_batches"]]
        trained = sum(row["anchor_count"] for row in rows)
        available = sum(row["available_anchors"] for row in rows)
        reference_order[arm] = [row["id"] for row in rows]
        results[arm] = {
            "updates": len(updates),
            "completed_update_wall_seconds": result["completed_update_wall_seconds"],
            "peak_allocated_gib": result["peak_allocated_bytes"] / 2**30,
            "available_anchors": available,
            "backward_anchors": trained,
            "backward_anchor_fraction": trained / available,
            "teacher_branch_count": sum(row["branch_rows"] for row in rows),
        }
        if arm.startswith("edr"):
            results[arm]["mean_sampling_coverage"] = sum(row["sampling_coverage"] for row in rows) / len(rows)
    out = {"training": results, "same_training_order": len({tuple(ids) for ids in reference_order.values()}) == 1}
    records = _jsonl(folder, "eval_samples_readout64")
    rows_by_checkpoint = {
        name: {row["id"]: row for row in records if row["checkpoint"] == name} for name in arms.values()
    }
    baseline = rows_by_checkpoint[arms["initial"]]
    out["evaluation"] = {}
    for arm, name in arms.items():
        rows = rows_by_checkpoint[name]
        assert rows.keys() == baseline.keys()
        steps = sum(row["verify_steps"] for row in rows.values())
        tokens = sum(row["new_tokens"] for row in rows.values())
        out["evaluation"][arm] = {
            "images": len(rows),
            "new_tokens": tokens,
            "verify_steps": steps,
            "mean_al": tokens / steps,
            "accepted_tokens": sum(row["accepted_tokens"] for row in rows.values()),
            "token_exact_images": sum(row["equivalent"] for row in rows.values()),
            "prompts_with_fewer_rounds_than_initial": sum(row["verify_steps"] < baseline[key]["verify_steps"]
                                                          for key, row in rows.items()),
            "prompts_with_more_rounds_than_initial": sum(row["verify_steps"] > baseline[key]["verify_steps"]
                                                         for key, row in rows.items()),
        }
    validation_ids = set(baseline)
    routing = _read(folder, "visual_routing_readout")
    assert routing["complete"]
    routing_ids = {row["sample_id"] for row in routing["samples"]}
    out["validation_panels"] = {
        "evaluation_images": len(validation_ids),
        "routing_images": len(routing_ids),
        "routing_images_used_by_evaluation": len(routing_ids & validation_ids),
        "validation_training_overlap": len(validation_ids & set(reference_order["edr"])),
        "routing_training_overlap": len(routing_ids & set(reference_order["edr"])),
    }
    return out, _routing_readout(routing)


def _routing_readout(routing):
    summary = routing["summary"]
    for width, pair in summary["paired"].items():
        proxy, uniform = f"proxy_k{width}", f"uniform_k{width}"
        differences = []
        for sample in routing["samples"]:
            arms = sample["arms"]
            if proxy in arms and uniform in arms:
                differences.append(arms[proxy]["metrics"]["prefix_draft_sum"] - arms[uniform]["metrics"]["prefix_draft_sum"])
        pair["images_with_more_prefix_matches_than_uniform"] = sum(delta > 0 for delta in differences)
        pair["images_with_fewer_prefix_matches_than_uniform"] = sum(delta < 0 for delta in differences)
    return summary


def _sharding_readout(folder):
    probe = _read(folder, "visual_sharding_gloo")
    cases = []
    for case in probe["cases"]:
        arms = {}
        for name, arm in case["arms"].items():
            arms[name] = {
                "forward_backward_ms": median(w["forward_ms"] + w["backward_ms"] for w in arm["critical_windows"]),
                "max_rank_submitted_bytes": max(sum(rank["observed_input_bytes"]) for rank in arm["ranks"]),
                "max_rank_peak_rss_mib": max(phase["sampled_peak_bytes"] for rank in arm["ranks"]
                                             for phase in rank["rss"].values()) / 2**20,
            }
        cases.append({
            "visual_rows": case["visual_rows"],
            "max_output_abs": max(row["output"]["max_abs"] for row in case["parity"]),
            "max_grad_abs": max(delta["max_abs"] for row in case["parity"] for k, delta in row.items()
                                if k != "output"),
            "arms": arms,
        })
    return cases


def summarize(folder):
    out = {"teacher": {}, "hybrid": {}}
    for name in ("real_branch_teacher", "fp32_branch_teacher"):
        probe = _read(folder, name)
        serial, tree = (probe["summary"][n] for n in ("serial", "tree"))
        out["teacher"][name] = {
            "images": probe["images"],
            "passed": probe["passed"],
            "serial": serial,
            "tree": tree,
            "suffix_speedup": serial["score_s"] / tree["score_s"],
            "combined_speedup": serial["combined_s"] / tree["combined_s"],
            "tree_nodes": sum(row["tree_nodes"] for row in probe["samples"]),
            "unshared_suffix_tokens": sum(row["unshared_suffix_tokens"] for row in probe["samples"]),
        }
    for name in ("real_gdn_replay", "fp32_gdn_replay"):
        probe = _read(folder, name)
        serial, indexed = (probe["summary"][n] for n in ("serial", "indexed"))
        out["hybrid"][name] = {
            "images": len(probe["samples"]),
            "passed": probe["passed"],
            "serial": serial,
            "indexed": indexed,
            "suffix_speedup": serial["seconds"] / indexed["seconds"],
            "capture_s": sum(row["capture_s"] for row in probe["samples"]),
        }
    out["train"] = {}
    for name in ("on_policy_tv", "off_policy_tv", "edr", "edr-priority-smoke"):
        record = _read(folder, name + "_train_summary")
        out["train"][name] = {k: record[k] for k in ("updates", "completed_update_wall_seconds", "end")}
    e = _read(folder, "eval_result_opd_matched")
    out["eval"] = {
        "n": e["equivalence_check"]["num_prompts"],
        "all_token_exact": e["equivalence_check"]["token_exact"],
        "runs": {
            name: {k: item[k] for k in ("new_tokens", "mean_al", "accepted_tokens", "draft_tokens")}
            for name, item in e["runs"].items()
        },
    }
    out["adaptive"] = _read(folder, "heldout_adaptive_parity")["summary"]
    out["opd_resume"] = _read(folder, "opd_resume_equivalence")
    proposer = _read(folder, "real_shared_visual_proposer")
    out["hf_kv"] = {
        "images": len(proposer["samples"]),
        "passed": proposer["passed"],
        "all_aliases_preserved": all(s["target_cache_pointers_preserved"] for s in proposer["samples"]),
        "argmax_equal": sum(s["parity"]["equal_greedy_slots"] for s in proposer["samples"]),
        "head_slots": sum(s["parity"]["compared_proposal_slots"] for s in proposer["samples"]),
        "median_proposal_latency_ms": {
            arm: median(s["median_ms"][arm] for s in proposer["samples"]) for arm in ("borrowed", "gathered_sdpa")
        },
    }
    arms = out["graph_kv"] = []
    for prefix in ("paged_flash", "paged_visual"):
        for batch in (1, 8, 16, 32, 64):
            p = _read(folder, f"{prefix}_b{batch}")
            baseline, borrowing = (p["arms"][a] for a in ("materialized", "borrowed"))
            assert p["parity"]["passed"] and p["native_kv_storage_shared"]
            arms.append(
                {
                    "batch": batch,
                    "comparator": prefix,
                    "baseline_ms": baseline["median_ms"],
                    "borrowed_ms": borrowing["median_ms"],
                    "speedup": baseline["median_ms"] / borrowing["median_ms"],
                    "peak_delta_mib": (baseline["peak_allocated_bytes"] - borrowing["peak_allocated_bytes"])
                    / 2**20,
                }
            )
    out["qa"] = {a: _junit(folder, a) for a in ("cpu_qa", "continuation_cuda_qa")}
    out["matched_update_64"], out["visual_routing"] = _training_readout(folder)
    out["visual_sharding"] = _sharding_readout(folder)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.write_text(json.dumps(summarize(args.raw), allow_nan=False, indent=2) + "\n")
