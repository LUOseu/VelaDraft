"""Verify native OPD controls, optimizer work, and trained weight receipts."""

import gzip
import hashlib
import json
import math
from pathlib import Path


ARMS = (("32k-serial", 33792, 2, "serial"), ("32k-tree", 33792, 2, "tree"),
        ("64k-tree", 67584, 1, "tree"), ("64k-steady", 67584, 2, "tree"),
        ("64k-chunk", 67584, 2, "tree"), ("32k-chunk", 33792, 2, "tree"))


def read(raw, arm, name):
    return gzip.decompress((raw / arm / f"{name}.gz").read_bytes())


def summary(raw):
    evidence, shapes = {}, {}
    reference_identity = None
    for arm, video_tokens, steps, teacher_mode in ARMS:
        capture = json.loads(read(raw, arm, "capture.json"))
        meta = read(raw, arm, "media.json")
        panel = read(raw, arm, "panel.jsonl")
        panel_row = json.loads(panel)
        updates = [json.loads(row) for row in read(raw, arm, "train_log.jsonl").splitlines()]
        exit_code = int(read(raw, arm, "train.exit"))
        if arm == "64k-steady" and exit_code:
            failure = read(raw, arm, "train.log")
            if (b"torch.OutOfMemoryError" not in failure or [r["step"] for r in updates] != [1]
                    or panel != read(raw, "64k-tree", "panel.jsonl")
                    or capture != json.loads(read(raw, "64k-tree", "capture.json"))):
                raise ValueError("The steady-state capacity attempt failed unexpectedly.")
            r = updates[0]
            evidence[arm] = {
                "status": "oom_after_first_update", "updates": 1, "wall_s_by_step": [r["wall_seconds"]],
                "peak_gib_by_step": [r["peak_allocated_bytes"] / 2**30],
                "loss": [r["micro_batches"][0]["loss"]], "grad_norm": [r["grad_norm"]],
            }
            continue
        result = json.loads(read(raw, arm, "train_summary.json"))
        weights = json.loads(read(raw, arm, "weights.json"))
        identity = result["run"]
        options = identity["options"]
        training = weights["on_policy_training"]
        expected_source = {
            "panel_sha256": hashlib.sha256(panel).hexdigest(),
            "sources": [{
                "id": panel_row["id"], "media_sha256": hashlib.sha256(meta).hexdigest(),
                "capture_sha256": hashlib.sha256(read(raw, arm, "capture.json")).hexdigest(),
            }],
        }
        source_bytes = json.dumps(expected_source, ensure_ascii=False, sort_keys=True).encode()
        if (exit_code or result["stop_reason"] != "steps"
                or not result["stopped_at"] == result["updates"] == weights["step"] == steps
                or identity["dataset_sha256"] != hashlib.sha256(source_bytes).hexdigest()
                or result["references_per_update"] != 1 or result["backend"] != "vela_attn"
                or result["draft_device"] != "cuda:0" or result["target_device"] != "cuda:0"
                or result["checkpoint_policy"] != "weights_only" or result["checkpoint_bytes"]["resume_state"] != 0
                or options["teacher_mode"] != teacher_mode or options["teacher_hidden_capture"] != "selected"
                or options["reference_source"] != "native_video" or options["objective"] != "on_policy_tv"
                or options["video_rope_chunk_rows"] != (32768 if video_tokens == 67584 else 0)
                or options.get("teacher_mlp_chunk_rows", 0) != (8192 if arm.endswith("-chunk") else 0)
                or identity["target_identity"]["model_fingerprint"] != capture["model_fingerprint"]
                or training["digest"] != weights["training_plan_digest"]
                or any(training[key] != value for key, value in options.items())
                or not 0 < weights["elements_changed_vs_initial"] <= weights["total_elements"]
                or [r["step"] for r in updates] != list(range(1, steps + 1))):
            raise ValueError(f"Inconsistent input, training settings or checkpoint in {arm}.")
        for index, record in enumerate(updates, start=1):
            batches = record["micro_batches"]
            if (len(batches) != 1 or record["cursor"] != index or not 0 < record["wall_seconds"]
                    or not 0 < record["grad_norm"] < math.inf or not 0 < record["peak_allocated_bytes"]):
                raise ValueError(f"Invalid optimizer update {index} in {arm}.")
            row = batches[0]
            if (row["id"] != panel_row["id"] or row["video_tokens"] != video_tokens
                    or row["reference_length"] != capture["sequence_tokens"] or row["branch_rows"] != 8
                    or row["anchor_count"] != 4 or row["student_proposal_slots"] != 28
                    or not math.isfinite(row["loss"])):
                raise ValueError(f"Unexpected work or loss at update {index} in {arm}.")
        if not math.isclose(sum(row["wall_seconds"] for row in updates), result["completed_update_wall_seconds"]):
            raise ValueError(f"Unexpected update timing scope in {arm}.")
        shared = {key: identity[key] for key in ("config_sha256", "draft_checkpoint_sha256", "target_identity")}
        if reference_identity is None:
            reference_identity = shared
        if shared != reference_identity:
            raise ValueError(f"Target, drafter, or base config changed in {arm}.")
        evidence[arm] = {
            "status": "completed", "updates": steps, "loss": [r["micro_batches"][0]["loss"] for r in updates],
            "grad_norm": [r["grad_norm"] for r in updates],
            "wall_s_by_step": [r["wall_seconds"] for r in updates],
            "total_update_s": result["completed_update_wall_seconds"],
            "peak_gib_by_step": [r["peak_allocated_bytes"] / 2**30 for r in updates],
            "changed_weight_elements": weights["elements_changed_vs_initial"],
        }
        shapes[arm] = (identity, weights["tensor_sha256"])
    left, left_weights = shapes["32k-serial"]
    right, right_weights = shapes["32k-tree"]
    if (left["dataset_sha256"] != right["dataset_sha256"]
            or left["options"] != {**right["options"], "teacher_mode": "serial"}
            or left_weights.keys() != right_weights.keys()):
        raise ValueError("The two 32K teacher arms changed the common input or recipe.")
    chunked, chunked_weights = shapes["32k-chunk"]
    if (right["dataset_sha256"] != chunked["dataset_sha256"]
            or chunked["options"] != {**right["options"], "teacher_mlp_chunk_rows": 8192}
            or right_weights.keys() != chunked_weights.keys()):
        raise ValueError("The 32K MLP chunk comparison changed the common input or recipe.")
    if shapes["64k-tree"][0]["dataset_sha256"] != shapes["64k-chunk"][0]["dataset_sha256"]:
        raise ValueError("The 64K MLP chunk run changed the native video input.")
    return {
        "runs": evidence,
        "32k_tree_update_speedup": evidence["32k-serial"]["total_update_s"] / evidence["32k-tree"]["total_update_s"],
        "32k_equal_final_parameter_tensors": sum(left_weights[k] == right_weights[k] for k in left_weights),
        "32k_total_final_parameter_tensors": len(left_weights),
        "32k_mlp_equal_final_parameter_tensors": sum(right_weights[k] == chunked_weights[k] for k in right_weights),
        "controls": reference_identity,
    }


if __name__ == "__main__":
    result = summary(Path(__file__).with_name("raw"))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
