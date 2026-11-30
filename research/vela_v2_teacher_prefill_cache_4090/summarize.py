"""Reconcile byte-budgeted teacher cache hits, update costs and trained weights."""

import gzip
import hashlib
import json
import math
from pathlib import Path


GIB = 2**30
CASES = {"mixed": (("sav16", "625-32"), 4, 11000), "long": (("625-64",), 2, 13000)}


def read(raw, path):
    return gzip.decompress((raw / f"{path}.gz").read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dataset_digest(raw, group, ids):
    panel = read(raw, f"{group}.jsonl")
    rows = [json.loads(line) for line in panel.splitlines()]
    if [row["id"] for row in rows] != list(ids):
        raise ValueError(f"Unexpected panel membership in {group}.")
    sources = []
    for name in ids:
        sources.append({
            "id": name, "media_sha256": digest(read(raw, f"{name}-media.json")),
            "capture_sha256": digest(read(raw, f"{name}-capture.json")),
        })
    value = {"panel_sha256": digest(panel), "sources": sources}
    return digest(json.dumps(value, ensure_ascii=False, sort_keys=True).encode())


def load(raw, group, label, steps, cache_mib, prepared):
    name = f"{group}-{label}"
    train = json.loads(read(raw, f"{name}/train_summary.json"))
    updates = [json.loads(line) for line in read(raw, f"{name}/train_log.jsonl").splitlines()]
    weights = json.loads(read(raw, f"{name}/weights.json"))
    plan = train["run"]
    opts = plan["options"]
    actual = opts.get("teacher_prefill_cache_mib", 0)
    peak = train.get("teacher_prefill_cache", {}).get("peak_tensor_bytes", 0)
    if (int(read(raw, f"{name}/train.exit")) or train["stop_reason"] != "steps"
            or not steps == train["stopped_at"] == len(updates) == weights["step"]
            or actual != (cache_mib if label == "cache" else 0)
            or plan["dataset_sha256"] != dataset_digest(raw, group, tuple(prepared))
            or train["references_per_update"] != 1 or train["backend"] != "vela_attn"
            or opts["teacher_mode"] != "tree" or opts["teacher_hidden_capture"] != "selected"
            or opts["objective"] != "on_policy_tv" or opts["reference_source"] != "native_video"
            or (actual and (not 0 < peak <= actual * 2**20 or train["teacher_prefill_cache"]["evictions"] != 0))
            or (not actual and "teacher_prefill_cache" in train)
            or not 0 < weights["elements_changed_vs_initial"] <= weights["total_elements"]):
        raise ValueError(f"Invalid execution, cache budget or result in {name}.")
    seen = set()
    for step, update in enumerate(updates, start=1):
        batch, = update["micro_batches"]
        source = batch["id"]
        status = batch.get("teacher_prefill_cache")
        capture = prepared[source]
        if (update["step"] != step or update["cursor"] != step
                or batch["video_tokens"] != capture["video_tokens"]
                or batch["reference_length"] != capture["sequence_tokens"] or batch["branch_rows"] != 8
                or (batch["anchor_count"], batch["student_proposal_slots"]) != (4, 28)
                or not 0 < update["wall_seconds"] < math.inf or not math.isfinite(batch["loss"])
                or not 0 < update["grad_norm"] < math.inf
                or status != (("hit" if source in seen else "stored") if actual else None)):
            raise ValueError(f"Unexpected cache action or optimizer work in {name}/{step}.")
        seen.add(source)
    if seen != set(prepared):
        raise ValueError(f"Some expected training references were skipped in {name}.")
    return train, updates, weights


def summarize(raw):
    result = {}
    for group, (ids, steps, cache_mib) in CASES.items():
        prepared = {name: json.loads(read(raw, f"{name}-capture.json")) for name in ids}
        base, base_updates, base_weights = load(raw, group, "base", steps, cache_mib, prepared)
        cache, cache_updates, cache_weights = load(raw, group, "cache", steps, cache_mib, prepared)
        expected = base["run"]
        opts = {**expected["options"], "teacher_prefill_cache_mib": cache_mib}
        if (cache["run"] != {**expected, "options": opts}
                or base_weights["initial_sha256"] != cache_weights["initial_sha256"]
                or base_weights["tensor_sha256"].keys() != cache_weights["tensor_sha256"].keys()
                or any(a["micro_batches"][0]["id"] != b["micro_batches"][0]["id"]
                       for a, b in zip(base_updates, cache_updates))):
            raise ValueError(f"Matched arms changed inputs or optimizer plan in {group}.")
        origins = [row["micro_batches"][0]["teacher_prefill_cache"] for row in cache_updates]
        base_s = [row["wall_seconds"] for row in base_updates]
        cache_s = [row["wall_seconds"] for row in cache_updates]
        cold = [i for i, origin in enumerate(origins) if origin == "stored"]
        warm = [i for i, origin in enumerate(origins) if origin == "hit"]
        result[group] = {
            "ids": [row["micro_batches"][0]["id"] for row in cache_updates],
            "steps": steps, "cache_actions": origins, "cache_budget_mib": cache_mib,
            "host_cache_peak_gib": cache["teacher_prefill_cache"]["peak_tensor_bytes"] / GIB,
            "per_step_seconds": {"base": base_s, "cache": cache_s},
            "total_update_s": {"base": sum(base_s), "cache": sum(cache_s)},
            "speedup": sum(base_s) / sum(cache_s),
            "cold_update_seconds": {"base": sum(base_s[i] for i in cold), "cache": sum(cache_s[i] for i in cold)},
            "hit_update_seconds": {"base": sum(base_s[i] for i in warm), "cache": sum(cache_s[i] for i in warm)},
            "peak_gpu_gib": {mode: max(row["peak_allocated_bytes"] for row in updates) / GIB
                             for mode, updates in (("base", base_updates), ("cache", cache_updates))},
            "per_step_gpu_gib": {mode: [row["peak_allocated_bytes"] / GIB for row in updates]
                                 for mode, updates in (("base", base_updates), ("cache", cache_updates))},
            "max_loss_delta": max(abs(a["micro_batches"][0]["loss"] - b["micro_batches"][0]["loss"])
                                  for a, b in zip(base_updates, cache_updates)),
            "max_grad_norm_delta": max(abs(a["grad_norm"] - b["grad_norm"])
                                       for a, b in zip(base_updates, cache_updates)),
            "equal_final_tensors": sum(value == cache_weights["tensor_sha256"][name]
                                       for name, value in base_weights["tensor_sha256"].items()),
            "total_final_tensors": len(base_weights["tensor_sha256"]),
        }
    return result


if __name__ == "__main__":
    data = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
