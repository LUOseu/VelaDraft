"""Exercise a dense DeepStack teacher with independent input and output tables."""

import math
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

from scripts.diag_peagle_slots import diagnose
from tests.test_single_pass_visual_probe import _tiny_model
from tests.test_train_opd_gdn import _write_opd_inputs
from vlm_dflash.algorithms import get_algorithm
from vlm_dflash.cli import build_parser, build_train_config, main
from vlm_dflash.contract import contract_defaults_from_config
from vlm_dflash.export.hf import export_run, load_export
from vlm_dflash.utils import read_json, write_jsonl


RECIPE = Path(__file__).resolve().parents[1] / "configs" / "smoke_peagle_qwen3_vl_8b.yaml"


def test_qwen3_vl_8b_draft_shape_without_allocating_weights():
    cfg = build_train_config(build_parser().parse_args(["train", "--config", str(RECIPE)]))
    defaults = contract_defaults_from_config(cfg)
    assert defaults["capture_layer_ids"] == defaults["algorithm_context_layer_ids"] == [1, 17, 33]
    assert (defaults["image_min_pixels"], defaults["image_max_pixels"]) == (4 * 32**2, 128 * 32**2)
    contract = {
        "target": {"model_type": "qwen3_vl"},
        "text": {"hidden_size": 4096, "vocab_size": 151936},
        "layers": {"capture_layer_ids": defaults["capture_layer_ids"]},
        "head": {"tie_word_embeddings": False},
    }
    algorithm = get_algorithm(cfg["algorithm"])
    config = algorithm.build_draft_config(contract, cfg)
    assert (config.num_attention_heads, config.head_dim) == (32, 128)
    with torch.device("meta"):
        draft = algorithm.build_inference_module(config.to_dict(), "sdpa")
        states = draft(torch.empty(1, 9, 4096), torch.empty(1, 9, 3 * 4096), config.block_size - 1)
        assert states.shape == (1, 4, 4096)


def test_qwen3_vl_offline_capture_train_and_export(tmp_path):
    config = _tiny_model().config
    config.text_config.num_hidden_layers = 4
    config.text_config.vocab_size = 65
    torch.manual_seed(17)
    target = Qwen3VLForConditionalGeneration(config).eval()
    # Keep the random teacher from generating visual placeholders or stopping early.
    target.generation_config.suppress_tokens = list(range(57, 65))
    _write_opd_inputs(tmp_path, target)  # Save the local target, processor and first image.
    tokenizer = AutoTokenizer.from_pretrained(tmp_path / "target")
    tokenizer.pad_token = "<|endoftext|>"
    tokenizer.save_pretrained(tmp_path / "target")
    images = tmp_path / "source" / "media"
    Image.new("RGB", (16, 16), "white").save(images / "swap.png")
    data = tmp_path / "rows.jsonl"
    write_jsonl(data, [
        {"image": name, "question": "word6", "answer": "word7", "split": "train"}
        for name in ("test.png", "swap.png")
    ])

    run = tmp_path / "run"
    assert main([
        "train", "--config", str(RECIPE), "--target", str(tmp_path / "target"),
        "--dataset", str(data), "--images-dir", str(images), "--run-dir", str(run), "--steps", "2",
        "--set", "target.device=cpu", "--set", "target.dtype=float32", "--set", "train.device=cpu",
        "--set", "target.image_min_pixels=256", "--set", "target.image_max_pixels=256",
        "--set", "drafter.mask_token_id=64", "--set", "drafter.capture_layer_ids=[0,1,2]",
        "--set", "algorithm.peagle.context_layer_ids=[0,1,2]", "--set", "algorithm.peagle.num_attention_heads=4",
        "--set", "regen.max_new_tokens=20",
    ]) == 0
    manifest = read_json(run / "features" / "manifest.json")
    assert manifest["num_samples"] == 2 and manifest["num_truncated"] == 0
    assert manifest["stores_final_hidden"] and manifest["lm_head_saved"]
    assert read_json(run / "capture" / "visual_path_check.json")["passed"]
    tables = torch.load(run / "features" / "target_head.pt", weights_only=True)
    assert torch.equal(tables["embed_tokens"], target.get_input_embeddings().weight.bfloat16())
    assert torch.equal(tables["lm_head"], target.get_output_embeddings().weight.bfloat16())

    summary = read_json(run / "train" / "train_summary.json")
    assert summary["steps"] == 2 and math.isfinite(summary["final_loss"])
    assert summary["visual_dependence"]["passed"]
    assert read_json(run / "train" / "gradient_coverage.json")["fraction_with_grad"] == 1
    initial = torch.load(run / "train" / "ckpt_init.pt", weights_only=True)["model"]
    draft, final = get_algorithm("peagle").load_decoder(run / "train" / "ckpt_final.pt")
    assert any(not torch.equal(initial[key], value) for key, value in final["model"].items())
    reloaded, metadata = load_export(export_run(run))
    assert metadata["adapter"] == "qwen3_vl" and metadata["method"] == "peagle"
    assert metadata["target"]["head"] == {"trained_with": "target_lm_head", "tie_word_embeddings": False}
    torch.testing.assert_close(reloaded.state_dict(), draft.state_dict(), rtol=0, atol=0)

    # The diagnostic must reconstruct the teacher with the independent vocabulary head.
    report = diagnose(run, device="cpu")
    assert report["selected_prefixes"] == 8 and report["skipped_short_samples"] == 0
    for phase in ("before", "after"):
        assert math.isfinite(report[phase]["mean_kl"])
        assert [s["position"] for s in report[phase]["slots"]] == [1, 2, 3, 4]
        assert all(s["count"] == 8 for s in report[phase]["slots"])
