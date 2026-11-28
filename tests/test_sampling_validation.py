"""Cross-check stochastic verification with real tiny HF Qwen3-VL forwards."""

from __future__ import annotations

import json

import pytest
import torch

from tests.test_branch_scoring import _two_image_trunk
from tests.test_proposal_tree import _tiny_draft
from tests.test_single_pass_visual_probe import _tiny_model
from vlm_dflash.dflash.draft_model import sample, verify_sdpa_backend_parity


def test_bf16_sampling_matches_hf_fp32_softmax():
    logits = torch.linspace(-2, 1, 32, dtype=torch.bfloat16).expand(1, 8192, -1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        expected = torch.multinomial(logits[0].float().softmax(dim=-1), 1).T
        torch.manual_seed(43)
        actual = sample(logits, temperature=1.0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("temperature", (0.0, 1.0))
@pytest.mark.parametrize("eos_is_mask", (True, False))
@torch.inference_mode()
def test_linear_verifier_retains_literal_mask_emitted_by_target(temperature, eos_is_mask):
    model, inputs = _tiny_model(), _two_image_trunk()
    mask = 59
    draft = _tiny_draft(mask_token_id=mask)
    prompt = inputs["input_ids"]
    prompt[0, 0] = mask
    # Make the target emit 4, 5, 59 and then 6. The real target/draft caches
    # and text/vision forwards still run at every step.
    successors = {11: 4, 4: 5, 5: mask, mask: 6, 6: 7}

    def control_target_scores(_module, args, kwargs, outputs):
        last = (args[0] if args else kwargs["input_ids"])[0, -1].item()
        outputs.logits.fill_(-torch.inf)
        outputs.logits[..., successors.get(last, 7)] = 0.0

    handle = model.register_forward_hook(control_target_scores, with_kwargs=True)
    try:
        stops = [mask] if eos_is_mask else [58]
        with verify_sdpa_backend_parity():
            actual, _ = draft.spec_generate(
                model, prompt, 4, stops, temperature,
                target_kwargs={key: value for key, value in inputs.items() if key != "input_ids"},
                sequential_target_verification=True, return_stats=True,
            )
        expected = prompt[0].tolist() + [4, 5, mask] + ([] if eos_is_mask else [6])
        assert actual[0].tolist() == expected
    finally:
        handle.remove()


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@torch.inference_mode()
def test_seed_matched_rollouts_ignore_checkpoint_generation_filters(dtype):
    from vlm_dflash.eval.sampling import run_pair

    model = _tiny_model().to(dtype=dtype)
    draft = _tiny_draft().to(dtype=dtype)
    inputs = _two_image_trunk()
    model.generation_config.do_sample = True
    model.generation_config.top_k = 1
    model.generation_config.min_p = 0.9
    model.generation_config.suppress_tokens = list(range(63))
    model.generation_config.forced_eos_token_id = 63
    generation_config = model.generation_config
    rng_before = torch.random.get_rng_state()
    stop_ids = [58]
    pairs = [
        run_pair(model, draft, inputs, temperature=temperature, seed=seed,
                 max_new_tokens=6, stop_ids=stop_ids, target_first=seed % 2 == 1)
        for temperature in (0.0, 1.0) for seed in (11, 32, 43)
    ]
    assert all(pair["token_exact"] for pair in pairs)
    assert len({tuple(pair["target_only"]["tokens"]) for pair in pairs[3:]}) > 1
    assert all(any(token != 63 for token in pair["target_only"]["tokens"]) for pair in pairs)
    assert model.generation_config is generation_config
    assert model.generation_config.forced_eos_token_id == 63
    torch.testing.assert_close(torch.random.get_rng_state(), rng_before, rtol=0, atol=0)
    for pair in pairs:
        assert pair["target_only"]["target_forward_calls"] == pair["target_only"]["new_tokens"]
        assert pair["drafter"]["target_forward_calls"] > pair["drafter"]["verify_steps"]


@torch.inference_mode()
def test_t1_partial_match_then_fully_accepted_block_commits_target_draws():
    from vlm_dflash.eval.sampling import run_pair

    model, draft, inputs = _tiny_model(), _tiny_draft(), _two_image_trunk()
    prompt_len = inputs["input_ids"].shape[1]
    target_tokens = [4, 5, 9, 5, 6, 7, 8]

    def proposals(_module, _args, logits):
        # Only the drafter projects the three suffix rows together.
        if logits.shape[1] == 3:
            logits.fill_(-torch.inf)
            logits[0, (0, 1, 2), (5, 6, 7)] = 0.0

    def target_scores(_module, _args, kwargs, output):
        position = kwargs["past_key_values"].get_seq_length() - prompt_len
        output.logits.fill_(-torch.inf)
        output.logits[..., target_tokens[position]] = 0.0

    proposal_hook = model.lm_head.register_forward_hook(proposals)
    target_hook = model.register_forward_hook(target_scores, with_kwargs=True)
    try:
        pair = run_pair(model, draft, inputs, temperature=1.0, seed=42, max_new_tokens=8,
                        stop_ids=[8], target_first=True)
    finally:
        proposal_hook.remove()
        target_hook.remove()
    assert pair["token_exact"] and pair["drafter"]["tokens"] == target_tokens
    assert pair["drafter"]["acceptance_events"] == [
        {"generated_position": 1, "draft_tokens": 3, "accepted_tokens": 1},
        {"generated_position": 3, "draft_tokens": 3, "accepted_tokens": 3},
    ]
    assert pair["drafter"]["target_forward_calls"] == len(target_tokens)


def test_reference_scores_preserve_request_seed_pairs_and_report_uncertainty():
    from vlm_dflash.eval.sampling import Reference, score_pair, summarize_references

    gold = {
        "a": Reference("caption", ("Blue whale",)),
        "b": Reference("caption", ("blue whale",)),
    }
    records = []
    for request_id, seed, target, draft in (
        ("a", 1, "BLUE\u00a0WHALE", "green"), ("a", 2, "green", "blue whale"),
        ("b", 1, "blue whale", "green"), ("b", 2, "blue whale", "green"),
    ):
        pair = {"seed": seed, "target_only": {"text": target}, "drafter": {"text": draft}}
        score_pair(pair, gold[request_id])
        records.append({"id": request_id, **pair})

    scores = summarize_references(records, bootstrap_resamples=300, bootstrap_seed=17)["caption"]
    assert scores["requests"] == 2 and scores["pairs"] == 4
    assert scores["target_only_mean"] == 0.75 and scores["drafter_mean"] == 0.25
    assert scores["drafter_minus_target"] == -0.5
    assert scores["paired_request_bootstrap_95ci"] == [-1.0, 0.0]
    assert records[0]["target_only"]["reference_score"] == 1


def test_cli_replays_prepared_image_requests_on_local_hf_checkpoint(tmp_path):
    import yaml
    from PIL import Image
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3VLForConditionalGeneration,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    from scripts.benchmark_sampling import main
    from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
    from vlm_dflash.provenance import identity_from_contract
    from vlm_dflash.utils import write_json, write_jsonl

    target_path = tmp_path / "target"
    target_config = _tiny_model().config
    target_config.text_config.num_hidden_layers = 4
    model = Qwen3VLForConditionalGeneration(target_config)
    model.resize_token_embeddings(65, mean_resizing=False)
    model.generation_config.eos_token_id = 58
    model.generation_config.pad_token_id = 57
    model.save_pretrained(target_path)

    named_tokens = {
        1: "<unk>", 7: "question", 55: "<|im_start|>", 56: "<|im_end|>", 57: "<pad>",
        58: "<|endoftext|>", 60: "<|image_pad|>", 61: "<|vision_start|>",
        62: "<|vision_end|>", 63: "<|video_pad|>",
    }
    vocab = {named_tokens.get(index, f"token{index}"): index for index in range(64)}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>", eos_token="<|endoftext|>",
        additional_special_tokens=list(named_tokens.values())[2:],
    )
    template = (
        "{%- for message in messages %}{% for item in message.content %}"
        "{% if item.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|> "
        "{% else %}{{ item.text }} {% endif %}{% endfor %}{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>{% endif %}"
    )
    processor = Qwen3VLProcessor(
        Qwen2VLImageProcessor(patch_size=4, merge_size=2, temporal_patch_size=2, min_pixels=64, max_pixels=256),
        tokenizer, Qwen3VLVideoProcessor(), chat_template=template,
    )
    processor.save_pretrained(target_path)

    config_path = tmp_path / "config.yaml"
    cfg = {
        "algorithm": "dflash", "target": {"model": str(target_path), "dtype": "float32"},
        "drafter": {"num_hidden_layers": 1, "block_size": 4, "mask_token_id": 64},
    }
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    identity = identity_from_contract(resolve_contract(target_path, contract_defaults_from_config(cfg)))
    draft = _tiny_draft(mask_token_id=64)
    draft.config.vocab_size = 65
    draft.config.num_target_layers = 4
    checkpoint_path = tmp_path / "drafter.pt"
    torch.save({
        "format": "vlm-dflash-ckpt-v1", "draft_config": draft.config.to_dict(), "identity": identity,
        "model": draft.state_dict(), "head": "target_lm_head", "attention_backend": "sdpa",
    }, checkpoint_path)

    dataset = tmp_path / "prepared"
    data = dataset / "data"
    data.mkdir(parents=True)
    write_json(data / "meta.json", {"media_dir": "."})
    rows = []
    for index in range(3):
        name = f"image{index}.png"
        Image.new("RGB", (16, 16 if index < 2 else 8), (index * 100, 50, 255)).save(data / name)
        rows.append({
            "id": f"request-{index}", "images": [name],
            "conversations": [{"from": "human", "value": "<image> question"}, {"from": "gpt", "value": "answer"}],
        })
    write_jsonl(data / "data.jsonl", rows[:1])
    write_jsonl(data / "val.jsonl", rows[1:])
    references = tmp_path / "references.jsonl"
    write_jsonl(references, [{"id": row["id"], "task": "tiny", "answers": ["blue whale"]} for row in rows[1:]])
    output = tmp_path / "sampling.json"
    assert main([
        "--config", str(config_path), "--dataset-run", str(dataset), "--checkpoint", str(checkpoint_path),
        "--output", str(output), "--device", "cpu", "--limit", "2", "--new-tokens", "4", "--seeds", "11", "32", "43",
        "--references", str(references),
    ]) == 0

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["complete"] and report["all_observed_pairs_token_exact"]
    assert report["summary"]["1"]["all_seeds"]["token_exact_pairs"] == 6
    assert report["summary"]["1"]["scores_by_task"]["tiny"]["paired_request_bootstrap_95ci"] == [0.0, 0.0]
    assert all("pixel_values" in request["prepared_inputs"] for request in report["requests"])
    for request in report["requests"]:
        stochastic = [pair for pair in request["pairs"] if pair["temperature"] == 1]
        assert [pair["seed"] for pair in stochastic] == [11, 32, 43]
        assert len({tuple(pair["target_only"]["tokens"]) for pair in stochastic}) > 1
