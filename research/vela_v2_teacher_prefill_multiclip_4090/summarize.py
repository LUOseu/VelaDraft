"""Audit cache telemetry and optimizer parity across three four-video epochs."""

from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


IDS = ("sav16", "625-32", "163", "355")
MODES = {"off": (0, 0), "lru": (9200, 0), "lookahead": (9200, 8)}
STEPS = 12
GIB = 2**30


def read(raw, name):
    return gzip.decompress((raw / f"{name}.gz").read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def panel(raw):
    data = read(raw, "panel.jsonl")
    rows = [json.loads(line) for line in data.splitlines()]
    if [r["id"] for r in rows] != list(IDS):
        raise ValueError("Unexpected native reference panel.")
    captures, sources = {}, []
    for name, length in zip(IDS, (16896, 33792, 16896, 16896)):
        capture, media = read(raw, f"{name}-capture.json"), read(raw, f"{name}-media.json")
        captures[name] = json.loads(capture)
        if (captures[name]["video_tokens"] != length or len(captures[name]["answer_ids"]) != 48
                or captures[name]["source"]["video_sha256"] != json.loads(media)["video_sha256"]):
            raise ValueError(f"Unexpected source or reference shape for {name}.")
        sources.append({"id": name, "capture_sha256": digest(capture), "media_sha256": digest(media)})
    if len({row["source"]["video_sha256"] for row in captures.values()}) != len(IDS):
        raise ValueError("Expected four distinct native source videos.")
    fingerprint = {"panel_sha256": digest(data), "sources": sources}
    return captures, digest(json.dumps(fingerprint, sort_keys=True, ensure_ascii=False).encode())


def summarize(raw):
    captures, identity = panel(raw)
    baseline = None
    modes = {}
    for mode, (budget, lookahead) in MODES.items():
        report = json.loads(read(raw, f"{mode}/train_summary.json"))
        journal = [json.loads(line) for line in read(raw, f"{mode}/train_log.jsonl").splitlines()]
        weights = json.loads(read(raw, f"{mode}/weights.json"))
        run = report["run"]
        opts = dict(run["options"])
        if (int(read(raw, f"{mode}/train.exit")) or report["stop_reason"] != "steps"
                or not report["stopped_at"] == report["updates"] == len(journal) == weights["step"] == STEPS
                or run["dataset_sha256"] != identity or report["backend"] != "vela_attn"
                or opts.pop("teacher_prefill_cache_mib", 0) != budget
                or opts.pop("teacher_prefill_cache_lookahead", 0) != lookahead
                or opts["teacher_mode"] != "tree" or opts["teacher_hidden_capture"] != "selected"
                or opts["objective"] != "on_policy_tv" or opts["reference_source"] != "native_video"
                or report["references_per_update"] != 1 or not weights["elements_changed_vs_initial"] > 0):
            raise ValueError(f"Unexpected execution plan in {mode}.")
        steps = []
        for step, row in enumerate(journal, start=1):
            batch, = row["micro_batches"]
            name = batch["id"]
            capture = captures[name]
            action = batch.get("teacher_prefill_cache")
            size = batch.get("teacher_prefill_cache_tensor_bytes", 0)
            evictions = batch.get("teacher_prefill_cache_evictions", 0)
            if (row["step"] != step or row["cursor"] != step
                    or not 0 < row["wall_seconds"] < math.inf or not 0 < row["grad_norm"] < math.inf
                    or not math.isfinite(batch["loss"]) or batch["video_tokens"] != capture["video_tokens"]
                    or batch["reference_length"] != capture["sequence_tokens"]
                    or (batch["anchor_count"], batch["branch_rows"], batch["student_proposal_slots"]) != (4, 8, 28)
                    or not 0 <= size <= budget * 2**20 or evictions < 0
                    or (action != "stored" and evictions) or bool(action) != bool(budget)):
                raise ValueError(f"Invalid measured work or cache state in {mode} step {step}.")
            steps.append({"id": name, "action": action, "s": row["wall_seconds"], "resident_gib": size / GIB,
                          "evictions": evictions, "loss": batch["loss"], "grad_norm": row["grad_norm"]})
        order = [r["id"] for r in steps]
        if any(set(order[i:i + 4]) != set(IDS) for i in range(0, STEPS, 4)):
            raise ValueError(f"The measure in {mode} did not cover all four videos each epoch.")
        actions = Counter(r["action"] for r in steps if r["action"] is not None)
        peak = max(r["resident_gib"] for r in steps)
        evictions = sum(r["evictions"] for r in steps)
        stats = report.get("teacher_prefill_cache")
        if budget:
            if stats != {"actions": dict(actions), "hit_rate": actions["hit"] / STEPS, "peak_tensor_bytes": peak * GIB,
                         "evictions": evictions, "residency_reference_count": STEPS}:
                raise ValueError(f"The cache summary in {mode} does not reconcile with committed updates.")
        elif stats is not None:
            raise ValueError("Unexpected cache metrics in disabled mode.")
        elapsed = sum(r["s"] for r in steps)
        if not math.isclose(elapsed, report["completed_update_wall_seconds"]):
            raise ValueError(f"Elapsed time scope changed in {mode}.")
        controls = ({**run, "options": opts}, weights["initial_sha256"], order)
        if baseline is None:
            baseline = controls, steps, weights["tensor_sha256"]
        reference, base_steps, base_weights = baseline
        observed_weights = weights["tensor_sha256"]
        if controls != reference or observed_weights.keys() != base_weights.keys():
            raise ValueError(f"Matched controls or sample order changed in {mode}.")
        modes[mode] = {
            "budget_mib": budget, "lookahead": lookahead, "actions": dict(actions), "hit_rate": actions["hit"] / STEPS,
            "evictions": evictions, "peak_host_tensor_gib": peak, "seconds": elapsed,
            "epoch_seconds": [sum(r["s"] for r in steps[i:i + 4]) for i in range(0, STEPS, 4)],
            "mean_hit_s": mean(r["s"] for r in steps if r["action"] == "hit") if actions["hit"] else None,
            "peak_gpu_allocated_gib": max(r["peak_allocated_bytes"] for r in journal) / GIB,
            "equal_final_tensors_vs_off": sum(value == base_weights[name] for name, value in observed_weights.items()),
            "total_final_tensors": len(observed_weights),
            "max_loss_delta_vs_off": max(abs(a["loss"] - b["loss"]) for a, b in zip(steps, base_steps)),
            "max_grad_norm_delta_vs_off": max(abs(a["grad_norm"] - b["grad_norm"]) for a, b in zip(steps, base_steps)),
            "steps": steps,
        }
    return {"sample_order": baseline[0][-1], "control": baseline[0][0], "arms": modes}


if __name__ == "__main__":
    result = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
