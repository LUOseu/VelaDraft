"""Recompute held-out acceptance and reconcile it with actual native OPD updates."""

import gzip
import hashlib
import json
import math
from pathlib import Path


ARMS = ("published", "serial32", "tree32", "tree64")
IDS = ("sav", "163", "355")


def read(raw, name):
    return gzip.decompress((raw / f"{name}.gz").read_bytes())


def digest(raw, name):
    return hashlib.sha256(read(raw, name)).hexdigest()


def dataset_digest(raw, size):
    panel = json.loads(read(raw, f"train-{size}.jsonl"))
    content = {
        "panel_sha256": digest(raw, f"train-{size}.jsonl"),
        "sources": [{
            "id": panel["id"], "media_sha256": digest(raw, f"train-{size}-media.json"),
            "capture_sha256": digest(raw, f"train-{size}-capture.json"),
        }],
    }
    return hashlib.sha256(json.dumps(content, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def training_readout(raw, arm, eval_report, initial):
    train = json.loads(read(raw, f"{arm}/train_summary.json"))
    journal = [json.loads(line) for line in read(raw, f"{arm}/train_log.jsonl").splitlines()]
    weights = json.loads(read(raw, f"{arm}/weights.json"))
    peer = train["run"]
    options = peer["options"]
    long = arm.endswith("64")
    steps = train["stopped_at"]
    ran_s = sum(row["wall_seconds"] for row in journal)
    continuation = eval_report["continuation"]
    if (int(read(raw, f"{arm}/train.exit")) or eval_report["checkpoint_sha256"] != weights["final_sha256"]
            or not steps == weights["step"] == eval_report["checkpoint_step"] == len(journal)
            or peer["draft_checkpoint_sha256"] != initial
            or peer["dataset_sha256"] != eval_report["training_panel_digest"]
            or weights["on_policy_training"] != continuation
            or continuation["digest"] != weights["training_plan_digest"]
            or not math.isclose(ran_s, train["completed_update_wall_seconds"])
            or train["backend"] != "vela_attn" or train["references_per_update"] != 1
            or options["teacher_mode"] != ("serial" if arm.startswith("serial") else "tree")
            or options["teacher_hidden_capture"] != "selected" or options["objective"] != "on_policy_tv"
            or options["reference_source"] != "native_video" or not weights["elements_changed_vs_initial"] > 0
            or [row["step"] for row in journal] != list(range(1, steps + 1))):
        raise ValueError(f"Training and evaluated checkpoint do not match in {arm}.")
    if long:
        if (steps != 2 or train["stop_reason"] != "steps" or options["steps"] != 2
                or options["teacher_mlp_chunk_rows"] != 8192 or options["video_rope_chunk_rows"] != 32768):
            raise ValueError("The 64K capacity arm changed its training settings.")
    elif (train["time_budget_seconds"] != 27 or train["stop_reason"] != "time_budget" or options["steps"] != 8
          or not ran_s - journal[-1]["wall_seconds"] < 27 <= ran_s):
        raise ValueError(f"{arm} did not first cross the common 27-second update budget.")
    for row in journal:
        batch, = row["micro_batches"]
        if (not 0 < row["grad_norm"] < math.inf or not math.isfinite(batch["loss"])
                or batch["video_tokens"] != (67584 if long else 33792)
                or (batch["anchor_count"], batch["branch_rows"], batch["student_proposal_slots"]) != (4, 8, 28)):
            raise ValueError(f"{arm} changed the measured optimizer work.")
    timing = {
        "updates": steps, "training_update_s": ran_s, "time_budget_s": train["time_budget_seconds"],
        "budget_overshoot_s": train["time_budget_overshoot_seconds"],
        "video_tokens": journal[0]["micro_batches"][0]["video_tokens"],
        "peak_allocated_gib": max(r["peak_allocated_bytes"] for r in journal) / 2**30,
    }
    return timing, {**peer, "options": {**options, "teacher_mode": "paired"}}


def summarize(raw):
    panel_hash = digest(raw, "eval.jsonl")
    by_arm, reference, training_32 = {}, None, None
    initial = None
    sources = [json.loads(read(raw, f"train-{size}-capture.json"))["source"] for size in (32, 64)]
    train_video = sources[0]["video_sha256"]
    train_frames = {row["frames_sha256"] for row in sources}
    if sources[1]["video_sha256"] != train_video:
        raise ValueError("The two training lengths use different source videos.")
    for arm in ARMS:
        name = f"{arm}/eval.json"
        report = json.loads(read(raw, name))
        if (int(read(raw, f"{arm}/eval.exit")) or not report["complete"]
                or report["heldout_panel_sha256"] != panel_hash
                or report["training_panel_digest"] != dataset_digest(raw, 64 if arm.endswith("64") else 32)
                or report["max_new_tokens"] != 32 or report["block_size"] != 8
                or report["verification"] != "hf_greedy_sequential" or report["draft_dtype"] != "torch.bfloat16"
                or report["target_attention_backend"] != "sdpa" or report["training_video_sha256"] != [train_video]
                or [row["id"] for row in report["samples"]] != list(IDS)):
            raise ValueError(f"Evaluation controls changed in {arm}.")
        if arm == "published":
            initial = report["checkpoint_sha256"]
            if report["continuation"] is not None:
                raise ValueError("The published arm already contains continuation metadata.")
        results, source_hashes, frame_hashes, panel = {}, set(), set(), {}
        rejected, opportunities, accepted_by_slot = [0] * 7, [0] * 7, [0] * 7
        rounds, tokens, accepted, exact = 0, 0, 0, 0
        for row in report["samples"]:
            label = row["id"]
            metadata = json.loads(read(raw, f"{label}-media.json"))
            source = row["video_sha256"]
            frames = row["frames_sha256"]
            ar = row["ar_tokens"]
            out = row["tokens"]
            if (source != metadata["video_sha256"] or frames != metadata["frames_sha256"]
                    or source in source_hashes or source == train_video or row["video_tokens"] != 16896
                    or frames in train_frames or frames in frame_hashes
                    or row["token_exact"] != (ar == out) or len(out) != row["new_tokens"]
                    or not 0 < len(ar) <= 32 or not 0 < len(out) <= 32 or not row["cache_geometry_verified"]):
                raise ValueError(f"Bad source-disjoint or greedy rollout data in {arm}/{label}.")
            source_hashes.add(source)
            frame_hashes.add(frames)
            panel[label] = (source, row["prompt_ids_sha256"], ar)
            events = row["acceptance_events"]
            if (not len(events) == row["verify_steps"] > 0
                    or sum(e["accepted_tokens"] for e in events) != row["accepted_tokens"]
                    or sum(e["draft_tokens"] for e in events) != row["draft_tokens"]):
                raise ValueError(f"Inconsistent verification events in {arm}/{label}.")
            for event in events:
                seen, hit = event["draft_tokens"], event["accepted_tokens"]
                if not 0 <= hit <= seen <= 7:
                    raise ValueError(f"Impossible per-round acceptance in {arm}/{label}.")
                for slot in range(seen):
                    opportunities[slot] += 1
                    accepted_by_slot[slot] += int(slot < hit)
                if hit < seen:
                    rejected[hit] += 1
            rounds += len(events)
            tokens += len(out)
            accepted += row["accepted_tokens"]
            exact += int(ar == out)
            results[label] = {"verify_rounds": len(events), "new_tokens": len(out), "token_exact": ar == out,
                              "progress_tokens_per_round": len(out) / len(events)}
        controls = (report["target_identity"], report["torch"], report["device"], panel)
        if reference is None:
            reference = controls
        if controls != reference:
            raise ValueError(f"Reference prompt, AR output or target changed in {arm}.")
        stated = report["summary"]
        per_slot = [hits / seen if seen else None for hits, seen in zip(accepted_by_slot, opportunities)]
        if (stated["al_progress_tokens_per_round"] != tokens / rounds
                or stated["al_draft_tokens_per_round"] != accepted / rounds
                or stated["per_slot_acceptance"] != per_slot
                or stated["first_rejections_per_slot"] != rejected or stated["token_exact_samples"] != exact):
            raise ValueError(f"Acceptance summary diverged from events in {arm}.")
        by_arm[arm] = {
            "verify_rounds": rounds, "new_tokens": tokens, "al": tokens / rounds,
            "accepted_draft_tokens_per_round": accepted / rounds,
            "first_slot_rejections": rejected[0], "first_slot_opportunities": opportunities[0],
            "first_rejections_by_slot": rejected, "opportunities_by_slot": opportunities,
            "exact_prompts": exact, "prompts": len(results), "per_video": results,
        }
        if arm != "published":
            timing, plan = training_readout(raw, arm, report, initial)
            by_arm[arm]["training"] = timing
            if arm == "serial32":
                training_32 = plan
            elif arm == "tree32" and plan != training_32:
                raise ValueError("The two 32K arms changed a shared training setting.")
    return {"arms": by_arm, "heldout_video_sha256": {label: row[0] for label, row in reference[-1].items()}}


if __name__ == "__main__":
    result = summarize(Path(__file__).with_name("raw"))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
