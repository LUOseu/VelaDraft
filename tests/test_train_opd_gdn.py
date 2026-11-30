"""Exercise the multimodal OPD entry point with small, locally saved HF models."""

import math

import pytest
import torch

from tests.test_branch_scoring_gdn import _hybrid_model


@pytest.fixture
def hybrid_inputs(tmp_path, moe, monkeypatch):
    monkeypatch.setenv("VLM_DFLASH_QWEN35_TORCH_REFERENCE", "1")
    if moe:
        # Torch 2.8 CUDA builds do not provide grouped_mm for CPU weights.
        from transformers.integrations import moe as hf_moe

        monkeypatch.setattr(hf_moe, "_can_use_grouped_mm", lambda *args: False)
    target = _hybrid_model(moe, layer_types=["linear_attention", "full_attention"] * 2,
                           partial_rotary_factor=0.5, vocab_size=65)
    return _write_opd_inputs(tmp_path, target)


def _write_opd_inputs(tmp_path, target, *, dtype="float32", draft_layers=1):
    from PIL import Image
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor

    from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
    from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
    from vlm_dflash.dflash.factory import build_draft_config
    from vlm_dflash.provenance import identity_from_contract
    from vlm_dflash.target.prompts import encode_prompt
    from vlm_dflash.utils import append_jsonl, write_json

    model_dir = tmp_path / "target"
    target.save_pretrained(model_dir)
    vocab = {f"word{i}": i for i in range(57)}
    specials = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|image_pad|>",
                "<|vision_start|>", "<|vision_end|>", "<|video_pad|>")
    vocab.update({word: i for i, word in enumerate(specials, 57)})
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="word0"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(patch_size=4, min_pixels=256, max_pixels=256),
        tokenizer=PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="word0",
                                          extra_special_tokens=list(specials)),
        video_processor=Qwen3VLVideoProcessor(),
        chat_template="<|vision_start|> <|image_pad|> <|vision_end|> {{ messages[0].content[1].text }}",
    )
    processor.save_pretrained(model_dir)

    config = {
        "target": {"model": str(model_dir), "device": "cpu", "dtype": dtype},
        "drafter": {"num_hidden_layers": draft_layers, "block_size": 4, "mask_token_id": 64,
                    "attention_backend": "sdpa", "intermediate_size": 48},
        "train": {"device": "cpu", "draft_dtype": dtype, "grad_accumulation_steps": 2},
    }
    config_path = tmp_path / "config.json"
    write_json(config_path, config)
    source = tmp_path / "source"
    image = Image.new("RGB", (16, 16), (200, 51, 7))
    media = source / "media"
    media.mkdir(parents=True)
    image.save(media / "test.png")
    (source / "data").mkdir()
    (source / "regen").mkdir()
    write_json(source / "data" / "meta.json", {"media_dir": "../media"})
    for index in range(2):
        question = f"word{index + 6}"
        encoded = encode_prompt(processor, question, image)
        assert encoded["mm_token_type_ids"].sum() == 4
        append_jsonl(source / "regen" / "target_data.jsonl", {
            "id": f"reference-{index}", "images": ["test.png"],
            "conversations": [{"from": "human", "value": question}, {"from": "gpt", "value": "answer"}],
            "regen": {"prompt_ids": encoded["input_ids"][0].tolist(),
                      "answer_ids": [10 + index, 11, 12, 13, 14, 15]},
        })

    contract = resolve_contract(str(model_dir), contract_defaults_from_config(config))
    draft = Qwen3DFlashDraftModel(build_draft_config(contract, config))
    checkpoint = tmp_path / "base.pt"
    torch.save({
        "format": "vlm-dflash-ckpt-v1", "algorithm": "dflash", "model": draft.state_dict(),
        "draft_config": draft.config.to_dict(), "step": 10, "block_size": 4, "mask_token_id": 64,
        "identity": identity_from_contract(contract), "attention_backend": "sdpa",
        "target_layer_ids": contract["layers"]["draft_layer_ids"],
    }, checkpoint)
    return ["train-opd", "--config", str(config_path), "--dataset-run", str(source), "--checkpoint", str(checkpoint),
            "--anchors", "2", "--branches", "2", "--horizon", "3", "--steps", "2"]


@pytest.mark.parametrize(("moe", "objective", "requested", "effective"), [
    (False, "on_policy_tv", "tree", "indexed"),
    (True, "on_policy_tv", "serial", "serial"),
    (False, "off_policy_tv", "tree", None),
    (True, "edr", "tree", None),
])
def test_hybrid_continuation_uses_the_correct_native_teacher(hybrid_inputs, tmp_path, moe, objective, requested, effective):
    from vlm_dflash.cli import main
    from vlm_dflash.utils import read_json

    run_dir = tmp_path / "out"
    assert main(hybrid_inputs + ["--run-dir", str(run_dir), "--objective", objective,
                                 "--teacher-mode", requested, "--stop-after", "1"]) == 0
    output = run_dir / "train"
    summary = read_json(output / "train_summary.json")
    teacher = summary["teacher"]
    assert teacher["model_type"] == ("qwen3_5_moe" if moe else "qwen3_5")
    assert teacher["mode"] == effective
    assert teacher["linear_layer_ids"] == [0, 2]
    assert teacher["full_attention_layer_ids"] == [1, 3]
    assert teacher["gdn_chunk"].endswith(".torch_chunk_gated_delta_rule")
    assert summary["end"]["grad_norm"] > 0 and math.isfinite(summary["end"]["grad_norm"])
    for row in summary["end"]["micro_batches"]:
        assert row["available_anchors"] > row["anchor_count"] == 2
        assert row["branch_rows"] == (4 if effective else 0)
        replay = row["teacher_replay"]
        assert replay["vision_calls"] == 1
        assert replay["snapshot_count"] == (2 if effective else 0)
        assert replay["reference_segments"] == (3 if effective else 1)
        assert (replay["snapshot_bytes"] > 0) == (effective is not None)
        assert (replay["full_kv_bytes"] > 0) == (effective is not None)
    final = torch.load(output / "ckpt_final.pt", weights_only=True)
    assert final["on_policy_training"]["teacher"] == teacher
    initial = torch.load(output / "ckpt_init.pt", weights_only=True)
    assert initial["identity"] == final["identity"]
    assert any(not torch.equal(final["model"][key], value) for key, value in initial["model"].items())


@pytest.mark.parametrize("moe", [False])
def test_indexed_hybrid_resume_preserves_weights_and_rejects_teacher_changes(hybrid_inputs, tmp_path):
    from vlm_dflash.cli import main
    from vlm_dflash.utils import read_jsonl

    continuous = hybrid_inputs + ["--run-dir", str(tmp_path / "continuous")]
    split = hybrid_inputs + ["--run-dir", str(tmp_path / "split")]
    assert main(continuous) == 0
    assert main(split + ["--stop-after", "1", "--teacher-mode", "indexed"]) == 0
    with pytest.raises(ValueError, match="OPD resume requires"):
        main(split + ["--resume", "--teacher-mode", "serial"])
    progress = tmp_path / "split" / "train" / "opd_last.pt"
    saved = torch.load(progress, weights_only=True)
    torch.save({**saved, "teacher": {**saved["teacher"], "gdn_chunk": "different.gdn_chunk"}}, progress)
    with pytest.raises(ValueError, match="native GDN decoder and kernels"):
        main(split + ["--resume"])
    torch.save(saved, progress)
    assert main(split + ["--resume"]) == 0
    output = [tmp_path / run / "train" for run in ("continuous", "split")]
    a, b = [torch.load(path / "ckpt_final.pt", weights_only=True) for path in output]
    assert a["on_policy_training"] == b["on_policy_training"]
    assert all(torch.equal(value, b["model"][key]) for key, value in a["model"].items())
    full, resumed = [read_jsonl(path / "train_log.jsonl") for path in output]
    assert [r["cursor"] for r in full] == [r["cursor"] for r in resumed] == [2, 4]
    assert [r["micro_batches"] for r in full] == [r["micro_batches"] for r in resumed]


@pytest.mark.parametrize("moe", [False, True])
def test_hybrid_edr_uses_measured_visual_priorities_in_one_reference_pass(hybrid_inputs, tmp_path, monkeypatch):
    from vlm_dflash.cli import main
    from vlm_dflash import edr
    from vlm_dflash.utils import read_json

    objective = edr.expected_rounds_objective
    priorities = []

    def record_priorities(*args, **kwargs):
        priorities.append(kwargs["priorities"])
        return objective(*args, **kwargs)

    monkeypatch.setattr(edr, "expected_rounds_objective", record_priorities)
    run_dir = tmp_path / "visual"
    assert main(hybrid_inputs + [
        "--run-dir", str(run_dir), "--objective", "edr", "--stop-after", "1", "--edr-visual-priority", "0.5",
        "--set", "capture.visual_probe.layer_ids=[1,3]", "--set", "capture.visual_probe.entropy_chunk_size=3",
    ]) == 0
    result = read_json(run_dir / "train" / "train_summary.json")
    assert result["teacher"]["visual_probe"]["layer_ids"] == [1, 3]
    assert result["teacher"]["visual_probe"]["entropy_chunk_size"] == 3
    assert result["end"]["grad_norm"] > 0
    assert len(priorities) == len(result["end"]["micro_batches"]) == 2
    for values, row in zip(priorities, result["end"]["micro_batches"], strict=True):
        assert torch.isfinite(values).all() and (values > 1).all() and values.max() > values.min()
        assert row["teacher_replay"]["vision_calls"] == row["teacher_replay"]["reference_segments"] == 1
        assert row["teacher_replay"]["snapshot_count"] == row["teacher_replay"]["full_kv_bytes"] == 0
