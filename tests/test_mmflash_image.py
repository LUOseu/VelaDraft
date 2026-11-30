import math
from types import SimpleNamespace

import torch


def test_exact_kl_direction_and_image_entropy():
    from vlm_dflash.dflash.mmflash_image import paired_kl_entropy

    image = torch.tensor([[0.8, 0.2], [0.5, 0.5]], dtype=torch.float64)
    text = torch.tensor([[0.3, 0.7], [0.5, 0.5]], dtype=torch.float64)
    kl, entropy = paired_kl_entropy(image.log(), text.log())

    torch.testing.assert_close(kl, torch.tensor([.8 * math.log(.8 / .3) + .2 * math.log(.2 / .7), 0.],
                                               dtype=torch.float64))
    torch.testing.assert_close(entropy, -(image * image.log()).sum(-1))


def test_grounding_uses_global_right_rank_cdf_and_entropy_confidence():
    from vlm_dflash.dflash.mmflash_image import visual_grounding

    divergences = torch.tensor([2.0, 0.0, 2.0, 1.0])
    entropy = torch.tensor([0.0, math.log(2), math.log(4), 0.0])
    torch.testing.assert_close(visual_grounding(divergences, entropy), torch.tensor([1.0, 0.125, 0.25, 0.5]))


def test_mmflash_block_sum_and_detached_chain_and_visual_weights():
    from vlm_dflash.dflash.mmflash_image import block_loss

    probability = torch.tensor([[0.5, 0.25], [0.75, 0.5]], dtype=torch.float64)
    grounding = torch.tensor([[0.6, 1.0], [0.2, 0.75]], dtype=torch.float64, requires_grad=True)
    nll = (-probability.log()).requires_grad_()
    weights = torch.tensor([[0.75 * 1.3, 0.75 * 0.625 * 1.75],
                            [0.875 * 1.05, 0.875 * 0.75 * 1.375]], dtype=torch.float64)

    loss = block_loss(nll, grounding)
    torch.testing.assert_close(loss, (nll.detach() * weights).sum(-1).mean())
    loss.backward()
    torch.testing.assert_close(nll.grad, weights / 2)
    assert grounding.grad is None

    torch.testing.assert_close(block_loss(nll, grounding, alpha=0),
                               (nll * (0.5 * probability + 0.5).cumprod(-1)).sum(-1).mean())
    torch.testing.assert_close(block_loss(nll, grounding, alpha=0, smoothing=1), nll.sum(-1).mean())


def test_same_forced_answer_ids_and_masked_slots_skip_the_known_anchor():
    from vlm_dflash.dflash.mmflash_image import masked_targets, paired_answer_positions

    prepared = {
        "full_ids": torch.tensor([60, 60, 4, 5, 11, 22, 11, 30, 40]),
        "meta": {
            "prompt_len": 4,
            "answer_len": 5,
            "loss_mask": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.bool),
        },
    }
    text_ids, image_queries, text_queries = paired_answer_positions(prepared, torch.tensor([4, 5]))
    assert text_ids.tolist() == [4, 5, 11, 22, 11, 30, 40]
    assert image_queries.tolist() == [3, 4, 5, 6, 7]
    assert text_queries.tolist() == [1, 2, 3, 4, 5]
    assert torch.equal(prepared["full_ids"][image_queries + 1], text_ids[text_queries + 1])

    scores = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    labels, grounding = masked_targets(prepared["full_ids"], torch.tensor([4, 6]), scores, prompt_length=4, horizon=2)
    assert labels.tolist() == [[22, 11], [30, 40]]
    torch.testing.assert_close(grounding, torch.tensor([[0.2, 0.3], [0.4, 0.5]]))


def test_paired_cache_uses_real_capture_and_scores_all_response_tokens(tmp_path):
    from PIL import Image

    from scripts.train_mmflash_image import prepare_teacher_cache
    from tests.test_single_pass_visual_probe import _prepared, _tiny_model

    prefix = [4, 61, 60, 60, 60, 60, 62, 5]
    text_prompt = [4, 5]
    first_answer = [11, 22, 11, 30, 40]
    short_answer = [23]
    image_inputs = _prepared(prefix, first_answer)["inputs"]
    seen_templates = []

    def template(messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        content = messages[0]["content"]
        seen_templates.append(content)
        return "with-image" if content[0]["type"] == "image" else "without-image"

    class Processor:
        tokenizer = SimpleNamespace()
        apply_chat_template = staticmethod(template)

        def __call__(self, *, text, return_tensors, images=None):
            assert return_tensors == "pt"
            if images is None:
                assert text == ["without-image"]
                return {"input_ids": torch.tensor([text_prompt])}
            assert text == ["with-image"] and len(images) == 1
            return image_inputs

    image_file = tmp_path / "image.png"
    Image.new("RGB", (4, 4)).save(image_file)
    rows = [
        {"id": name, "images": [image_file.name], "conversations": [{"value": "<image>\nRead it."}],
         "regen": {"prompt_ids": prefix, "answer_ids": answer}}
        for name, answer in (("eligible", first_answer), ("short", short_answer))
    ]
    model = _tiny_model()
    forwards = []
    hook = model.model.register_forward_pre_hook(lambda module, args, kwargs: forwards.append(kwargs), with_kwargs=True)
    try:
        cached, logs, timing = prepare_teacher_cache(
            model, Processor(), rows, tmp_path, seq_length=16, layer_ids=[0, 1], merge_size=2,
            device=torch.device("cpu"), chunk_rows=2, horizon=2,
        )
    finally:
        hook.remove()

    assert len(forwards) == 4
    for with_image, text_only, answer in zip(forwards[::2], forwards[1::2], [first_answer, short_answer], strict=True):
        assert with_image["pixel_values"] is not None
        assert text_only.get("pixel_values") is None
        assert with_image["input_ids"][0].tolist() == prefix + answer
        assert text_only["input_ids"][0].tolist() == text_prompt + answer
    assert seen_templates[1] == [{"type": "text", "text": "Read it."}]
    assert [row["available_anchors"] for row in logs] == [3, 0]
    assert timing["scored_response_tokens"] == 6
    assert timing["image_forward_calls"] == timing["text_forward_calls"] == 2

    paired_scores = []
    with torch.inference_mode():
        for arm, row in zip(forwards[::2], forwards[1::2], strict=True):
            image = model.lm_head(model.model(**arm).last_hidden_state).double().log_softmax(-1)
            text = model.lm_head(model.model(**row).last_hidden_state).double().log_softmax(-1)
            image = image[0, len(prefix) - 1:-1]
            text = text[0, len(text_prompt) - 1:-1]
            paired_scores.append(((image.exp() * (image - text)).sum(-1), -(image.exp() * image).sum(-1)))
    for measurement, (kl, entropy) in zip(logs, paired_scores, strict=True):
        torch.testing.assert_close(torch.tensor(measurement["kl_image_to_text"]).double(), kl, atol=1e-6, rtol=1e-4)
        torch.testing.assert_close(torch.tensor(measurement["image_entropy"]).double(), entropy, atol=1e-6, rtol=1e-4)
    kl = torch.tensor([value for row in logs for value in row["kl_image_to_text"]])
    entropy = torch.tensor([value for row in logs for value in row["image_entropy"]])
    expected = (kl[:, None] >= kl[None, :]).float().mean(1) * (-entropy).exp()
    torch.testing.assert_close(cached[0]["grounding"], expected[:len(first_answer)])
