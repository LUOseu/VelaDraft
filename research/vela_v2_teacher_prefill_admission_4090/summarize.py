"""Recompute the measured low-budget native video cache comparison."""

import gzip
import hashlib
import json
import math
from pathlib import Path


ARMS = {
    "off": (0, 0, [None] * 4, 0),
    "lru-small": (6200, 0, ["stored"] * 4, 3),
    "lookahead-small": (6200, 4, ["stored", "protected", "hit", "no_reuse"], 0),
    "lru-large": (11000, 0, ["stored", "stored", "hit", "hit"], 0),
}
IDS = ["sav16", "625-32", "sav16", "625-32"]


def read(raw, name):
    return gzip.decompress((raw / f"{name}.gz").read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def summarize(raw):
    panel = read(raw, "panel.jsonl")
    if [json.loads(row)["id"] for row in panel.splitlines()] != IDS[:2]:
        raise ValueError("Unexpected reference panel.")
    captures, sources = {}, []
    for name, tokens in zip(IDS[:2], (16896, 33792)):
        data = read(raw, f"{name}-capture.json")
        capture = json.loads(data)
        if capture["video_tokens"] != tokens:
            raise ValueError(f"Unexpected visual length in {name}.")
        captures[name] = capture
        sources.append({"id": name, "capture_sha256": digest(data),
                        "media_sha256": digest(read(raw, f"{name}-media.json"))})
    identity = digest(json.dumps({"panel_sha256": digest(panel), "sources": sources},
                                 ensure_ascii=False, sort_keys=True).encode())
    result = {}
    controls = None
    baseline_journal, baseline_weights = None, None
    for arm, (budget, lookahead, actions, evictions) in ARMS.items():
        report = json.loads(read(raw, f"{arm}/train_summary.json"))
        journal = [json.loads(row) for row in read(raw, f"{arm}/train_log.jsonl").splitlines()]
        output = json.loads(read(raw, f"{arm}/weights.json"))
        run = report["run"]
        opts = dict(run["options"])
        stats = report.get("teacher_prefill_cache", {})
        peak = stats.get("peak_tensor_bytes", 0)
        if (int(read(raw, f"{arm}/train.exit")) or report["stop_reason"] != "steps"
                or not report["stopped_at"] == output["step"] == len(journal) == 4
                or run["dataset_sha256"] != identity
                or opts.pop("teacher_prefill_cache_mib", 0) != budget
                or opts.pop("teacher_prefill_cache_lookahead", 0) != lookahead
                or (budget and (not 0 < peak <= budget * 2**20 or stats["evictions"] != evictions))
                or (not budget and stats) or report["backend"] != "vela_attn"
                or not output["elements_changed_vs_initial"] > 0
                or report["references_per_update"] != 1):
            raise ValueError(f"Training, cache or checkpoint settings changed in {arm}.")
        current = {**run, "options": opts}
        if controls is None:
            controls = current
            baseline_journal, baseline_weights = journal, output
        if (controls != current or output["initial_sha256"] != baseline_weights["initial_sha256"]
                or output["tensor_sha256"].keys() != baseline_weights["tensor_sha256"].keys()):
            raise ValueError(f"Matched arms used a different training plan in {arm}.")
        for step, (row, name, action) in enumerate(zip(journal, IDS, actions), start=1):
            batch, = row["micro_batches"]
            capture = captures[name]
            if (row["step"] != step or row["cursor"] != step or batch["id"] != name
                    or batch.get("teacher_prefill_cache") != action
                    or batch["video_tokens"] != capture["video_tokens"]
                    or batch["reference_length"] != capture["sequence_tokens"]
                    or (batch["anchor_count"], batch["branch_rows"], batch["student_proposal_slots"]) != (4, 8, 28)
                    or not 0 < row["wall_seconds"] < math.inf or not math.isfinite(batch["loss"])
                    or not 0 < row["grad_norm"] < math.inf):
                raise ValueError(f"Invalid cache action or useful work in {arm} at step {step}.")
        elapsed = sum(x["wall_seconds"] for x in journal)
        if not math.isclose(elapsed, report["completed_update_wall_seconds"]):
            raise ValueError(f"Incorrect synchronized update timing in {arm}.")
        result[arm] = {
            "budget_mib": budget, "lookahead": lookahead, "cache_actions": actions, "hits": actions.count("hit"),
            "evictions": evictions, "peak_host_tensor_gib": peak / 2**30,
            "peak_gpu_allocated_gib": max(r["peak_allocated_bytes"] for r in journal) / 2**30,
            "update_s": elapsed, "per_step_s": [r["wall_seconds"] for r in journal],
            "max_loss_delta_vs_off": max(abs(a["micro_batches"][0]["loss"] - b["micro_batches"][0]["loss"])
                                         for a, b in zip(journal, baseline_journal)),
            "max_grad_norm_delta_vs_off": max(abs(a["grad_norm"] - b["grad_norm"])
                                              for a, b in zip(journal, baseline_journal)),
            "equal_final_tensors_vs_off": sum(d == baseline_weights["tensor_sha256"][k]
                                             for k, d in output["tensor_sha256"].items()),
            "total_final_tensors": len(output["tensor_sha256"]),
        }
    return {"control": controls, "video_order": IDS, "arms": result}


if __name__ == "__main__":
    data = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
