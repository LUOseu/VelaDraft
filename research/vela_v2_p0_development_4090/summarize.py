"""Audit the 4090 development comparison using common random initialization."""

import gzip
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from research.vela_v2_borrowed_budget_4090.summarize import CONTROLS, contrast, metrics


ARMS = ("projected", "borrowed")
EVAL_BACKENDS = {"projected_budget": "sdpa", "borrowed_sdpa": "gathered_sdpa", "borrowed_kv": "shared_visual_triton"}


def read(raw, name):
    with gzip.open(raw / f"{name}.gz", "rt") as stream:
        return stream.read()


def audit_rollout(raw, filename, key, checkpoint_sha):
    evaluated = json.loads(read(raw, filename))
    if (not evaluated["passed"] or not evaluated["complete"] or len(evaluated["samples"]) != 16
            or evaluated["checkpoint"]["sha256"] != checkpoint_sha or evaluated["checkpoint"]["step"] != 1024
            or evaluated["borrowed_visual_limit"] != 128 or evaluated["native_kv_target_layer_ids"] != [24, 28, 33]
            or evaluated["max_new_tokens"] != 64 or evaluated["measured_pairs_per_prompt"] != 1
            or evaluated["arms"] != [key]):
        raise ValueError(f"Wrong development checkpoint or rollout settings for {key}.")
    prompts, result = [], []
    for row in evaluated["samples"]:
        pair, = row["pairs"]
        item = pair[key]
        retained = min(128, row["prompt_visual_tokens"])
        text_rows = row["prompt_tokens"] - row["prompt_visual_tokens"]
        local_visual_rows = retained if key == "projected_budget" else 0
        events = item["acceptance_events"]
        if (item["tokens"] != row["target_tokens"] or not item["cache_geometry_verified"]
                or item["new_tokens"] != len(row["target_tokens"]) or item["verify_steps"] != len(events)
                or row["borrowed_visual_tokens"] != retained
                or item["first_draft_cache_rows"] != [text_rows + local_visual_rows + evaluated["block_size"]] * 3
                or item["draft_attention_backends"] != [EVAL_BACKENDS[key]] * 3):
            raise ValueError(f"The {key} rollout differs from AR, its visual budget or its planned attention backend.")
        counts = [(sum(event["accepted_tokens"] >= k for event in events),
                   sum(event["draft_tokens"] >= k for event in events)) for k in range(1, 8)]
        result.append((item["new_tokens"], len(events), counts))
        prompts.append((row["id"], row["images"], row["prompt_tokens"], row["target_tokens"]))
    return tuple(evaluated[key] for key in CONTROLS), prompts, result


def summarize(raw):
    init = read(raw, "init.sha256").split()[0]
    data = json.loads(read(raw, "data-audit.json"))
    if (data["regenerated_validation_image_overlap"] or data["train_validation_image_overlap"]
            or data["regenerated_rows"] != 64 or data["selected_image_count"] != 16):
        raise ValueError("The training and held-out development image content must be disjoint.")
    records, scores = {}, {}
    train_signature = None
    for arm in ARMS:
        report = json.loads(read(raw, f"{arm}.train.json"))
        journal = [json.loads(row) for row in read(raw, f"{arm}.updates.jsonl").splitlines()]
        run, options = report["run"], report["run"]["options"]
        borrowed = options.get("borrowed_visual_kv")
        if (int(read(raw, f"{arm}.train.exit")) or run["draft_checkpoint_sha256"] != init
                or report["stopped_at"] != 1024 or report["stop_reason"] != "steps" or report["objective"] != "reference_ce"
                or options["teacher_hidden_capture"] != "selected"
                or [x["step"] for x in journal] != list(range(1, 1025))
                or any(len(x["micro_batches"]) != 1 or not math.isfinite(x["grad_norm"]) for x in journal)):
            raise ValueError(f"The development training control changed for {arm}.")
        if arm == "projected" and (borrowed is not None or options.get("projected_visual_budget") != 128):
            raise ValueError("The projected development arm exceeded its visual budget.")
        if arm == "borrowed" and (not borrowed or borrowed["target_layer_ids"] != [24, 28, 33]
                                   or borrowed["visual_budget"] != 128 or borrowed["anchor_execution"] != "packed"):
            raise ValueError("The borrowed development arm used the wrong visual layers or budget.")
        micro = [r["micro_batches"][0] for r in journal]
        matched = (run["dataset_sha256"], run["config_sha256"], [tuple(row[k] for k in
                   ("id", "anchor_count", "available_anchors", "supervised_reference_slots")) for row in micro])
        if train_signature is not None and train_signature != matched:
            raise ValueError("Development arms must use the same references and supervised slots.")
        train_signature = matched
        records[arm] = {"unique_train_rows": len({x["id"] for x in micro}), "updates": len(journal),
                        "supervised_reference_slots": sum(x["supervised_reference_slots"] for x in micro),
                        "first_64_ce": mean(x["loss"] for x in micro[:64]), "last_64_ce": mean(x["loss"] for x in micro[-64:]),
                        "update_seconds": report["completed_update_wall_seconds"],
                        "peak_allocated_gib": report["peak_allocated_bytes"] / 2**30}
    signature = None
    for arm, key, filename in (("projected", "projected_budget", "projected.rollout.json"),
                               ("borrowed", "borrowed_kv", "borrowed.rollout.json"),
                               ("borrowed", "borrowed_sdpa", "borrowed.sdpa.rollout.json")):
        controls, prompts, result = audit_rollout(raw, filename, key, read(raw, f"{arm}.weights.sha256").split()[0])
        if signature is not None and signature != (controls, prompts):
            raise ValueError("The development holdout is not matched between the two arms.")
        signature = (controls, prompts)
        scores[key] = result
    return {"scope": "4090 development pilot with one training seed and 16 held-out images", "initial_sha256": init,
            "training": records, "rollout": {key: metrics(rows) for key, rows in scores.items()},
            "projected_minus_borrowed_sdpa": contrast([scores["projected_budget"]], [scores["borrowed_sdpa"]]),
            "borrowed_triton_minus_sdpa": contrast([scores["borrowed_kv"]], [scores["borrowed_sdpa"]])}


if __name__ == "__main__":
    print(json.dumps(summarize(ROOT / "raw"), sort_keys=True, indent=2, allow_nan=False))
