import pytest

from scripts import run_p0_competitors as competitors


def test_mmflash_preparation_requires_both_visual_kl_teacher_passes():
    result = {"visual_kl": {"with_image_rows": 3, "without_image_rows": 3, "scored_response_tokens": 12}}
    competitors.verify_preparation("specforge_mmflash", result, train_count=3)
    result["visual_kl"]["without_image_rows"] = 2
    with pytest.raises(ValueError, match="both Visual-KL passes"):
        competitors.verify_preparation("specforge_mmflash", result, train_count=3)


def test_eval_reports_must_match_processed_prompts_and_ar_tokens():
    native = {"id": "example", "images": [{"sha256": "a" * 64}], "prompt_tokens": 5,
              "prompt_token_ids_sha256": "a" * 64, "target_tokens": [1, 2]}
    candidate = {**native, "output_tokens": [1, 2], "verify_steps": 1}
    assert competitors.verify_sample(candidate, native) == (2, 1)
    for field, value in (("output_tokens", [1, 8]), ("prompt_token_ids_sha256", "b" * 64)):
        with pytest.raises(ValueError, match="prompt or greedy target tokens"):
            competitors.verify_sample({**candidate, field: value}, native)


def test_native_comparison_requires_matching_ids_and_real_rounds():
    from scripts import p0_competitor_native as native

    original = {"prompt_ids": [4, 5], "tokens": [6, 7], "rounds": 0}
    speculative = {**original, "rounds": 1}
    sample = native.matched_sample("example", [], [4, 5], original, speculative)
    assert sample["output_tokens"] == [6, 7]
    assert sample["verify_steps"] == 1
    with pytest.raises(ValueError, match="prompt token IDs"):
        native.matched_sample("example", [], [4, 5], original, {**speculative, "prompt_ids": [4, 9]})
    with pytest.raises(ValueError, match="greedy token IDs"):
        native.matched_sample("example", [], [4, 5], original, {**speculative, "tokens": [6, 9]})
    with pytest.raises(ValueError, match="verification rounds"):
        native.matched_sample("example", [], [4, 5], original, {**speculative, "rounds": 0})


def test_native_audit_reports_every_mismatch_and_keeps_valid_rows():
    from scripts.p0_competitor_native import audit_native_outputs

    items = [{"id": name, "reported_images": [], "expected_prompt_ids": [4]} for name in ("ok", "bad_output", "bad_ids")]
    ar = {"prompt_ids": [4], "tokens": [6], "rounds": 1}
    displaced = {**ar, "tokens": [7]}
    reprocessed = {**ar, "prompt_ids": [5]}
    samples, audit = audit_native_outputs(items, [ar, ar, ar], [ar, displaced, reprocessed])
    assert len(samples) == audit["passed"] == 1
    assert audit["failed"] == 2
    assert [(x["id"], x["prompt_exact"], x["output_exact"]) for x in audit["failures"]] == [
        ("bad_output", True, False), ("bad_ids", False, True),
    ]


def test_native_dflash_config_round_trips_capture_layer_indexing():
    from scripts import p0_competitor_native as native

    sglang = {"model_type": "qwen3", "architectures": ["DFlashDraftModel"], "block_size": 8,
              "hidden_size": 32, "vocab_size": 64, "num_hidden_layers": 2,
              "dflash_config": {"mask_token_id": 60, "target_layer_ids": [0, 11]}}
    vllm = native.engine_draft_config(sglang, "sglang", "vllm", target="/target", block=8)
    assert vllm["aux_hidden_state_layer_ids"] == [1, 12]
    assert vllm["speculators_config"]["proposal_methods"][0]["speculative_tokens"] == 7
    adapted = native.engine_draft_config(vllm, "vllm", "sglang", target="/target", block=8)
    assert adapted["dflash_config"] == sglang["dflash_config"]
    assert adapted["architectures"] == ["DFlashDraftModel"]
    with pytest.raises(ValueError, match="fixed-anchor"):
        native.engine_draft_config({**vllm, "sample_from_anchor": True}, "vllm", "sglang",
                                   target="/target", block=8)


def test_development_summary_reports_evaluation_only_after_audited_result(tmp_path, monkeypatch):
    from vlm_dflash.utils import write_json, write_jsonl

    ids = [f"r{index}" for index in range(32)]
    plan = {"eligible_train_ids": ids, "steps": 4, "panel_size": 1,
            "validation": {"dev": {"provenance": {"split": "heldout"}}}}
    marker = {"step": 4, "target_identity": {"target": "frozen"}}
    scored = {"checkpoint_digest": "hash", "target_identity": marker["target_identity"],
              "dataset": plan["validation"]["dev"]["provenance"], "native_engine": "vllm",
              "native_engine_version": "0.22.1",
              "samples": [{"output_tokens": [1, 2], "target_tokens": [1, 2], "verify_steps": 1}]}
    write_jsonl(tmp_path / "training_rows.jsonl", [{"id": name, "step": index // 8 + 1}
                                                for index, name in enumerate(ids)])
    monkeypatch.setattr(competitors, "_shared_competitor_preparation", lambda *_: (0, None))
    monkeypatch.setattr(competitors, "_verify_marker", lambda *_: None)
    monkeypatch.setattr(competitors, "_checkpoints", lambda *_: "hash")
    monkeypatch.setattr(competitors.ttq, "gpu_seconds", lambda value: value)
    monkeypatch.setattr(competitors, "_verified_output", lambda _d, stage, *_: (
        (marker, 5.0) if stage == "train" else (scored, 2.0)
    ))
    assert competitors.summarize_smoke(tmp_path, "dflash_edr", {}, plan, "plan")["stage"] == "train"
    write_json(tmp_path / "eval-dev-final.json", scored)
    result = competitors.summarize_smoke(tmp_path, "dflash_edr", {}, plan, "plan")
    assert result["stage"] == "eval-dev-final" and result["mean_al"] == 2.0
    scored["samples"][0]["target_tokens"] = [1, 3]
    with pytest.raises(ValueError, match="greedy AR"):
        competitors.summarize_smoke(tmp_path, "dflash_edr", {}, plan, "plan")
