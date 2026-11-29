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
