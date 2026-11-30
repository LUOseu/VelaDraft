"""Dense attention and vocabulary oracles for the optional single-pass probe."""

import copy
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch

from vlm_dflash.dflash.features import FeatureDataset, collate_features
from vlm_dflash.target import sample_capture, visual_probe
from vlm_dflash.target.online import OnlineFeatureDataset
from vlm_dflash.utils import read_json, write_json, write_jsonl


def test_selected_rows_match_dense_gqa_with_padding_future_images_and_ties():
    torch.manual_seed(17)
    positions = torch.tensor([1, 4, 6, 8])
    image_positions = torch.tensor([0, 3, 5, 7])
    valid_keys = torch.tensor([False, True, True, True, True, True, True, True, True])
    layers, oracle = [], []
    for heads, kv_heads in ((4, 2), (6, 2)):
        q = torch.randn(heads, 9, 4)
        k = torch.randn(kv_heads, 9, 4)
        q[:, 8].zero_()  # A tie must pick the earliest visible original positions.
        layers.append((q[:, positions], k, 0.43))
        full = (q @ k.repeat_interleave(heads // kv_heads, 0).transpose(-1, -2)) * 0.43
        causal = torch.ones(9, 9, dtype=torch.bool).tril() & valid_keys
        probs = full.masked_fill(~causal, -torch.inf).softmax(-1)
        oracle.append(probs[:, positions].mean(0))
    dense = torch.stack(oracle).mean(0)[:, image_positions]
    got = visual_probe.summarize_visual_attention(
        layers, positions, image_positions, valid_keys, top_k=2, query_chunk_size=1,
    )
    torch.testing.assert_close(got["visual_mass"], dense.sum(-1))
    for row, p in enumerate(positions):
        visible = (image_positions <= p) & valid_keys[image_positions]
        order = torch.argsort(dense[row, visible], descending=True, stable=True)[:2]
        indices = image_positions[visible][order]
        torch.testing.assert_close(got["visual_topk_indices"][row, :len(indices)].long(), indices)
        torch.testing.assert_close(got["visual_topk_scores"][row, :len(indices)], dense[row, visible][order])
        assert (got["visual_topk_indices"][row, len(indices):] == -1).all()
        assert (got["visual_topk_scores"][row, len(indices):] == 0).all()


def _tiny_model():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig, Qwen3VLVisionConfig

    torch.manual_seed(713)
    text = Qwen3VLTextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1]},
    )
    vision = Qwen3VLVisionConfig(
        depth=2, hidden_size=16, intermediate_size=24, num_heads=2, patch_size=4,
        spatial_merge_size=2, temporal_patch_size=2, out_hidden_size=32, deepstack_visual_indexes=[0],
        num_position_embeddings=16,
    )
    config = Qwen3VLConfig(
        text_config=text, vision_config=vision, image_token_id=60, video_token_id=63,
        vision_start_token_id=61, vision_end_token_id=62, tie_word_embeddings=False,
    )
    config._attn_implementation = "sdpa"
    return Qwen3VLForConditionalGeneration(config).eval().requires_grad_(False)


def _prepared(prefix, answer):
    ids = torch.tensor(prefix + answer)
    prompt = torch.tensor([prefix])
    return {
        "inputs": {
            "input_ids": prompt,
            "mm_token_type_ids": prompt.eq(60).long(),
            "image_grid_thw": torch.tensor([[1, 4, 4]]),
            "pixel_values": torch.linspace(-0.3, 0.7, steps=16 * 96).reshape(16, 96),
        },
        "full_ids": ids, "allow_multi_span": False, "sample_id": str(answer[-1]),
        "meta": {
            "loss_mask": torch.arange(len(ids)) >= len(prefix),
            "sample_id": str(answer[-1]), "answer_len": len(answer), "prompt_len": len(prefix),
        },
    }


def _finalize(model, samples, probe=None):
    return sample_capture.finalize_prepared_records(
        model, samples, layer_ids=[0, 1], image_token_id=60, merge_size=2, dtype=torch.float32,
        store_final_hidden=False, **({"visual_probe": probe} if probe else {}),
    )


@torch.inference_mode()
@pytest.mark.parametrize(("entropy_chunk_size", "expected_head_rows"), [(None, [2, 2, 2]), (3, [3, 1, 2])])
def test_qwen3vl_probe_matches_eager_multimodal_oracle_and_uses_one_target_forward(
    entropy_chunk_size, expected_head_rows,
):
    model = _tiny_model()
    reference = copy.deepcopy(model)
    reference.set_attn_implementation("eager")
    probe = visual_probe.VisualProbeConfig(
        layer_ids=(0, 2), top_k=6, query_chunk_size=2, entropy_chunk_size=entropy_chunk_size,
    )
    rows = [_prepared([61, 60, 60, 60, 60, 62, 5], [9, 10, 11, 12]),
            _prepared([4, 61, 60, 60, 60, 60, 62, 3, 5], [13, 14])]
    baseline = _finalize(model, rows)
    assert not any("visual_mass" in row for row in baseline)
    seen = []
    model_handle = model.register_forward_pre_hook(lambda m, args, kw: seen.append(kw), with_kwargs=True)
    head_calls = []
    head_handle = model.lm_head.register_forward_pre_hook(lambda m, args: head_calls.append(args[0].shape))
    try:
        records = _finalize(model, rows, probe)
    finally:
        model_handle.remove()
        head_handle.remove()
    assert len(seen) == 1 and seen[0]["logits_to_keep"] == 1 and not seen[0].get("output_attentions")
    assert [shape[-2] for shape in head_calls if len(shape) == 2] == expected_head_rows
    oracle_args = {**seen[0], "logits_to_keep": 0, "output_attentions": True}
    reference_output = reference(**oracle_args)
    assert len(reference_output.attentions) == 3
    for i, (prepared, record) in enumerate(zip(rows, records)):
        torch.testing.assert_close(record["hidden"], baseline[i]["hidden"], rtol=0, atol=0)
        positions = prepared["meta"]["loss_mask"].nonzero().flatten() - 1
        torch.testing.assert_close(record["probe_positions"].long(), positions)
        image = prepared["full_ids"].eq(60).nonzero().flatten()
        probs = torch.stack([reference_output.attentions[layer][i].mean(0) for layer in (0, 2)]).mean(0)
        scores = probs[positions][:, image]
        order = scores.argsort(descending=True, stable=True)
        torch.testing.assert_close(record["visual_mass"], scores.sum(-1), rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(record["visual_topk_indices"][:, :4].long(), image[order])
        torch.testing.assert_close(record["visual_topk_scores"][:, :4], scores.gather(1, order))
        assert (record["visual_topk_indices"][:, 4:] == -1).all()
        logits = reference_output.logits[i, positions].float()
        torch.testing.assert_close(record["target_entropy"], torch.distributions.Categorical(logits=logits).entropy())
        assert record["visual_probe_fingerprint"] == probe.manifest()["fingerprint"]
    assert "final_hidden" not in records[0]
    assert all(layer.self_attn.config is model.config.text_config for layer in model.model.language_model.layers)

    changed = _prepared([61, 60, 60, 60, 60, 62, 5], [21, 22, 23])
    alternative = _finalize(model, [changed], probe)[0]
    for name in ("visual_mass", "target_entropy", "visual_topk_indices", "visual_topk_scores"):
        torch.testing.assert_close(records[0][name][0], alternative[name][0])


def test_manifest_fingerprint_and_staged_online_collation(tmp_path):
    cfg = {"capture": {"visual_probe": {"layer_ids": [0, 2], "top_k": 5}}}
    contract = {"target": {"model_type": "qwen3_vl", "model_fingerprint": "weights",
                           "processor_fingerprint": "processor"}, "text": {"num_target_layers": 3}}
    config = visual_probe.visual_probe_from_config(cfg, contract)
    manifest = config.manifest()
    assert manifest["layer_ids"] == [0, 2] and manifest["top_k"] == 5
    assert manifest["fingerprint"] == "35a71353941b17ca2c5488f922037e3dc4ec6cdcf02a887a75cebb3a187d22d7"
    assert "entropy_chunk_size" not in manifest
    raw = cfg["capture"]["visual_probe"]
    same = {"capture": {"visual_probe": {**raw, "entropy_chunk_size": 8}}}
    assert visual_probe.visual_probe_from_config(same, contract).manifest() == manifest
    larger = {"capture": {"visual_probe": {**raw, "entropy_chunk_size": 32}}}
    larger_manifest = visual_probe.visual_probe_from_config(larger, contract).manifest()
    assert larger_manifest["entropy_chunk_size"] == 32
    assert larger_manifest["fingerprint"] != manifest["fingerprint"]
    for invalid in (0, -1, True, 1.5, "32"):
        modified = {"capture": {"visual_probe": {**raw, "entropy_chunk_size": invalid}}}
        with pytest.raises(ValueError, match=r"visual_probe\.entropy_chunk_size must be a positive integer"):
            visual_probe.visual_probe_from_config(modified, contract)
    assert visual_probe.visual_probe_from_config({}, contract) is None
    for update in ({"layer_ids": [1, 2]}, {"top_k": 1}):
        modified = {"capture": {"visual_probe": {**cfg["capture"]["visual_probe"], **update}}}
        assert visual_probe.visual_probe_from_config(modified, contract).manifest()["fingerprint"] != manifest["fingerprint"]
    other = {**contract, "target": {**contract["target"], "model_fingerprint": "other"}}
    assert visual_probe.visual_probe_from_config(cfg, other).manifest()["fingerprint"] != manifest["fingerprint"]
    for invalid in ([0, 0], [-1], [3], []):
        with pytest.raises(ValueError, match="layer"):
            visual_probe.visual_probe_from_config({"capture": {"visual_probe": {"layer_ids": invalid}}}, contract)
    rows = [_prepared([61, 60, 60, 60, 60, 62, 3], [11, 12]),
            _prepared([61, 60, 60, 60, 60, 62, 3], [11])]
    records = _finalize(_tiny_model(), rows, config)
    torch.save({"samples": records}, tmp_path / "shard_000.pt")
    write_json(tmp_path / "manifest.json", {"visual_probe": manifest})
    write_jsonl(tmp_path / "index.jsonl", [{"shard": "shard_000.pt", "shard_index": i} for i in range(2)])
    store = FeatureDataset(tmp_path)
    offline = collate_features([store[i] for i in range(2)], 60)
    online = collate_features([OnlineFeatureDataset._normalize(row) for row in records], 60)
    for name in ("probe_positions", "visual_mass", "target_entropy", "visual_topk_indices", "visual_topk_scores"):
        torch.testing.assert_close(offline[name], online[name])
    assert online["probe_positions"].tolist() == [[6, 7], [6, -1]]
    assert (online["visual_topk_indices"][1, 1] == -1).all() and online["target_entropy"][1, 1] == 0
    assert online["visual_probe_fingerprint"] == manifest["fingerprint"]
    with pytest.raises(ValueError, match="fingerprint"):
        collate_features([store[0], {**store[1], "visual_probe_fingerprint": "other"}], 60)


@torch.inference_mode()
def test_incremental_verifier_uses_real_cached_positions_and_rejects_old_queries():
    model = _tiny_model()
    prefix = [61, 60, 60, 60, 60, 62, 5]
    answer = [12, 14, 16]
    prepared = _prepared(prefix, answer)
    cfg = visual_probe.VisualProbeConfig((0, 2), top_k=4)
    full = _finalize(model, [prepared], cfg)[0]
    prefill = model(**prepared["inputs"], use_cache=True, logits_to_keep=1)
    positions = torch.tensor([len(prefix), len(prefix) + 1])
    mask = torch.ones(len(prefix) + len(answer), dtype=torch.bool)
    args = dict(input_ids=torch.tensor([answer]), attention_mask=mask[None],
                position_ids=full["position3"][:, None, len(prefix):].long(), use_cache=True,
                past_key_values=prefill.past_key_values, output_hidden_states=True, logits_to_keep=1)
    probe = visual_probe.SinglePassVisualProbe(cfg, [positions], [torch.arange(1, 5)], [mask])
    with probe.observe(model):
        output = model(**args)
    cached = probe.records(model, output.hidden_states[-1])[0]
    for name in visual_probe.PROBE_TENSORS:
        torch.testing.assert_close(cached[name], full[name][1:])
    bad = visual_probe.SinglePassVisualProbe(cfg, [torch.tensor([1])], [torch.arange(1, 5)], [mask])
    with pytest.raises(ValueError, match="current verifier forward"):
        bad._observe_layer(0, torch.zeros(1, 4, len(answer), 8), torch.zeros(1, 2, len(mask), 8), 0.3)


def _text_probe(ids):
    return visual_probe.SinglePassVisualProbe(
        visual_probe.VisualProbeConfig((0, 2), top_k=2),
        [torch.tensor([len(ids) - 1])], [torch.arange(2)], [torch.ones(len(ids), dtype=torch.bool)],
    )


@torch.inference_mode()
def _text_forward(model, ids):
    return model.model.language_model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state


def test_concurrent_probes_and_ordinary_forward_use_their_own_context():
    from transformers.models.qwen3_vl import modeling_qwen3_vl as hf

    model = _tiny_model()
    original_registry = hf.ALL_ATTENTION_FUNCTIONS
    ids_a, ids_b, plain = [1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12]
    plain_expected = _text_forward(model, plain)
    expected = []
    for ids in (ids_a, ids_b):
        probe = _text_probe(ids)
        with probe.observe(model):
            hidden = _text_forward(model, ids)
        expected.append(probe.records(model, hidden)[0])

    def observe(ids, entered, run, finished=None):
        probe = _text_probe(ids)
        try:
            with probe.observe(model):
                entered.set()
                assert run.wait(10)
                hidden = _text_forward(model, ids)
        finally:
            if finished is not None:
                finished.set()
        return probe.records(model, hidden)[0]

    a_ready, b_ready, run_a, a_finished = (Event() for _ in range(4))
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(observe, ids_a, a_ready, run_a, a_finished)
        assert a_ready.wait(10)
        b = pool.submit(observe, ids_b, b_ready, a_finished)
        try:
            assert b_ready.wait(10)
            # A and B are both armed. The unobserved caller has a different KV length.
            torch.testing.assert_close(_text_forward(model, plain), plain_expected, rtol=0, atol=0)
        finally:
            run_a.set()
        actual = [a.result(timeout=10), b.result(timeout=10)]
    for result, reference in zip(actual, expected):
        for key in visual_probe.PROBE_TENSORS:
            torch.testing.assert_close(result[key], reference[key], rtol=0, atol=0)
    torch.testing.assert_close(_text_forward(model, plain), plain_expected, rtol=0, atol=0)
    assert hf.ALL_ATTENTION_FUNCTIONS is original_registry
    assert all(layer.self_attn.config is model.config.text_config for layer in model.model.language_model.layers)


def test_failed_observed_forward_releases_partial_layers_and_allows_retry():
    from transformers.models.qwen3_vl import modeling_qwen3_vl as hf

    model = _tiny_model()
    original_registry = hf.ALL_ATTENTION_FUNCTIONS
    ids = [1, 2, 3, 4]
    expected = _text_forward(model, ids)
    probe = _text_probe(ids)

    def fail_after_first_layer(module, args):
        assert 0 in probe.layers
        raise ValueError("interrupted verifier forward")

    handle = model.model.language_model.layers[1].register_forward_pre_hook(fail_after_first_layer)
    try:
        with pytest.raises(ValueError, match="interrupted verifier forward"):
            with probe.observe(model):
                _text_forward(model, ids)
    finally:
        handle.remove()
    assert probe.layers == {} and probe.query_offset is None
    assert hf.ALL_ATTENTION_FUNCTIONS is original_registry
    torch.testing.assert_close(_text_forward(model, ids), expected, rtol=0, atol=0)
    with probe.observe(model):
        hidden = _text_forward(model, ids)
    assert probe.records(model, hidden)[0]["probe_positions"].tolist() == [3]


def test_failed_record_finalization_releases_observed_kv():
    model = _tiny_model()
    ids = [1, 2, 3, 4]
    probe = _text_probe(ids)
    with probe.observe(model):
        hidden = _text_forward(model, ids)
    # The attention summaries succeed, then the entropy head lacks the selected row.
    with pytest.raises((IndexError, RuntimeError), match="index"):
        probe.records(model, hidden[:, :0])
    assert probe.layers == {} and probe.query_offset is None


def test_benchmark_cli_paired_forward_counts_answer_alignment_and_dense_kl(tmp_path, monkeypatch):
    from PIL import Image
    from scripts import benchmark_visual_probe as bench

    class Processor:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            parts = messages[0]["content"]
            assert parts[-1] == {"type": "text", "text": "Which shape?"}
            return "with image" if any(part["type"] == "image" for part in parts) else "text"

        def __call__(self, text, return_tensors, images=None):
            assert return_tensors == "pt"
            if text == ["with image"]:
                assert images and len(images) == 1
                return _prepared([61, 60, 60, 60, 60, 62, 5], [8])["inputs"]
            assert text == ["text"] and images is None
            return {"input_ids": torch.tensor([[7, 5]])}

    model, processor = _tiny_model(), Processor()
    path = tmp_path / "img.png"
    Image.new("RGB", (16, 16)).save(path)
    row = {"id": "one", "image": path.name, "question": "<image> Which shape?",
           "answer_ids": [21, 12, 19], "stratum": "shapes"}
    input_path = tmp_path / "rows.jsonl"
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "report.json"
    write_jsonl(input_path, [row])
    config_path.write_text("{}")
    contract = {"target": {"model_type": "qwen3_vl", "model_fingerprint": "weights",
                           "processor_fingerprint": "processor"}, "text": {"num_target_layers": 3}}
    monkeypatch.setattr(bench, "resolve_contract", lambda *args, **kwargs: contract)
    monkeypatch.setattr(bench, "load_target", lambda *args: (model, processor))
    monkeypatch.setattr("sys.argv", [
        "benchmark_visual_probe.py", "--model-dir", str(tmp_path), "--input", str(input_path),
        "--output", str(output_path), "--config", str(config_path), "--device", "cpu",
        "--layers", "0,2", "--top-k", "2", "--query-chunk-size", "1", "--entropy-chunk-size", "2",
        "--max-answer-tokens", "2", "--warmup", "1", "--repeats", "2",
    ])
    seen = []
    handle = model.register_forward_pre_hook(lambda m, args, kwargs: seen.append(kwargs["input_ids"]), with_kwargs=True)
    try:
        bench.main()
    finally:
        handle.remove()
    report = read_json(output_path)
    result = report["samples"][0]
    assert report["visual_probe"]["query_chunk_size"] == 1
    assert report["visual_probe"]["entropy_chunk_size"] == 2
    assert len(seen) == 7
    assert all(ids[0, -2:].tolist() == [21, 12] for ids in seen)
    assert [pair["order"] for pair in result["timings"]] == [["off", "on"], ["on", "off"]]
    assert result["target_forwards"] == {"off": 2, "on": 2, "warmup_off": 1, "warmup_on": 1, "text_reference": 1}
    assert [token["answer_id"] for token in result["tokens"]] == [21, 12]
    image = _prepared([61, 60, 60, 60, 60, 62, 5], [21, 12])
    with torch.inference_mode():
        image_args = {**image["inputs"], "input_ids": image["full_ids"][None],
                      "mm_token_type_ids": image["full_ids"][None].eq(60).long()}
        p = model(**image_args).logits[0, 6:8].float().log_softmax(-1)
        q = model(input_ids=torch.tensor([[7, 5, 21, 12]])).logits[0, 1:3].float().log_softmax(-1)
        kl = (p.exp() * (p - q)).sum(-1)
    torch.testing.assert_close(torch.tensor([t["kl_image_to_text"] for t in result["tokens"]]), kl)
    assert all(t["proxy"] == pytest.approx(t["visual_mass"] * t["target_entropy"] / __import__("math").log(64))
               for t in result["tokens"])
    summary = report["summary"]
    assert summary["token_count"] == 2 and summary["by_stratum"]["shapes"]["sample_count"] == 1
    measured = sum(pair["on_seconds"] for pair in result["timings"]) / sum(pair["off_seconds"] for pair in result["timings"])
    assert summary["probe_overhead_percent"] == pytest.approx(100 * (measured - 1))
    assert bench.spearman([0, 0, 1], [3, 3, 1]) == pytest.approx(-1)
    assert bench.spearman([1, 1], [0, 1]) is None
