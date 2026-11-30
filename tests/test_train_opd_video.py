"""Exercise native video input through the actual continuation CLI and AdamW."""

import torch
import pytest

from tests.test_capture_video_features_cli import write_frames
from tests.test_single_pass_visual_probe import _tiny_model
from tests.test_train_opd_gdn import _write_opd_inputs
from tests.test_video_feature_capture import _video_row
from vlm_dflash.cli import main
from vlm_dflash.utils import read_json, sha256_file, sha256_json, write_json, write_jsonl


@pytest.mark.parametrize("borrowed", (False, True))
def test_native_video_opd_updates_resumes_and_validates_source(tmp_path, monkeypatch, borrowed):
    from transformers import Qwen3VLForConditionalGeneration

    from vlm_dflash.provenance import identity_from_contract
    from vlm_dflash.contract import contract_defaults_from_config, resolve_contract

    config = _tiny_model().config
    config.text_config.num_hidden_layers = 5
    config.text_config.vocab_size = 65
    config.text_config.rope_parameters["mrope_interleaved"] = True
    target = Qwen3VLForConditionalGeneration(config).eval()
    target.generation_config.eos_token_id = 64
    target.generation_config.pad_token_id = 0
    args = _write_opd_inputs(tmp_path, target, dtype="bfloat16")
    old_source = args.index("--dataset-run")
    del args[old_source:old_source + 2]
    cfg = read_json(tmp_path / "config.json")
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    frames, media = write_frames(tmp_path, [0.1, 0.7, 1.7, 2.4])
    video = _video_row(2, answer=(8, 9, 10, 11, 12, 13))
    prompt = video["inputs"]["input_ids"][0]
    capture = tmp_path / "capture.json"
    ref = {
        "model_fingerprint": identity_from_contract(contract)["model_fingerprint"], "question": "Describe the video",
        "source": {**read_json(media), "frames_sha256": sha256_file(frames), "selected_frames": 4},
        "prompt_ids_sha256": sha256_json(prompt.tolist()), "prompt_tokens": prompt.numel(), "video_tokens": 8,
        "video_grid_thw": [[2, 4, 4]], "sequence_tokens": video["full_ids"].numel(),
        "answer_ids": video["full_ids"][prompt.numel():].tolist(),
    }
    write_json(capture, ref)
    panel = tmp_path / "video.jsonl"
    write_jsonl(panel, [{"id": "train-video", "frames": frames.name, "media_metadata": media.name,
                        "capture_summary": capture.name}])
    run = tmp_path / "run"
    args += ["--video-panel", str(panel), "--run-dir", str(run), "--teacher-hidden-capture", "selected",
             "--video-rope-chunk-rows", "4", "--set", "train.grad_accumulation_steps=1"]
    if borrowed:
        seed_checkpoint = tmp_path / args[args.index("--checkpoint") + 1]
        payload = torch.load(seed_checkpoint, weights_only=True)
        payload["head"] = "target_lm_head"
        torch.save(payload, seed_checkpoint)
        args += ["--borrowed-visual-layers", "2", "--borrowed-visual-budget", "4",
                 "--borrowed-anchor-execution", "packed"]
    from vlm_dflash.target import video_inputs

    monkeypatch.setattr(video_inputs, "encode_video", lambda *args: video["inputs"])
    assert main(args + ["--stop-after", "1"]) == 0
    write_json(capture, {**ref, "question": "Changed"})
    with pytest.raises(ValueError, match="OPD resume requires"):
        main(args + ["--resume"])
    write_json(capture, ref)
    assert main(args + ["--resume"]) == 0
    summary = read_json(run / "train" / "train_summary.json")
    assert summary["stopped_at"] == 2
    assert summary["run"]["options"]["reference_source"] == "native_video"
    if borrowed:
        assert summary["run"]["options"]["borrowed_visual_kv"] == {
            "target_layer_ids": [2], "visual_budget": 4, "selection": "first_prefix_visual_rows",
            "anchor_execution": "packed",
        }
    assert summary["end"]["micro_batches"][0]["video_tokens"] == 8
    assert summary["end"]["grad_norm"] > 0
    base, final = [torch.load(run / "train" / name, weights_only=True)["model"]
                   for name in ("ckpt_init.pt", "ckpt_final.pt")]
    assert any(not torch.equal(final[name], base[name].to(final[name].dtype)) for name in final)

    from vlm_dflash.dflash import train_opd
    from vlm_dflash.utils import read_jsonl

    original_prefill = train_opd.prefill_branch_teacher
    prefills = []

    def counted(*args, **kwargs):
        prefills.append(1)
        return original_prefill(*args, **kwargs)

    monkeypatch.setattr(train_opd, "prefill_branch_teacher", counted)
    cached = tmp_path / "cached"
    argv = list(args)
    argv[argv.index("--run-dir") + 1] = str(cached)
    assert main(argv + ["--teacher-prefill-cache-mib", "1"]) == 0
    assert len(prefills) == 1
    actual = torch.load(cached / "train" / "ckpt_final.pt", weights_only=True)["model"]
    assert all(torch.equal(final[name], actual[name]) for name in final)
    logs = read_jsonl(cached / "train" / "train_log.jsonl")
    assert [row["micro_batches"][0]["teacher_prefill_cache"] for row in logs] == ["stored", "hit"]
    stats = read_json(cached / "train" / "train_summary.json")["teacher_prefill_cache"]
    assert stats["actions"] == {"stored": 1, "hit": 1} and stats["hit_rate"] == 0.5
    assert stats["residency_reference_count"] == 2 and stats["peak_tensor_bytes"] > 0

    cold_resume = tmp_path / "cache-resumed"
    argv[argv.index("--run-dir") + 1] = str(cold_resume)
    argv += ["--teacher-prefill-cache-mib", "1"]
    assert main(argv + ["--stop-after", "1"]) == 0
    assert main(argv + ["--resume"]) == 0
    restored = torch.load(cold_resume / "train" / "ckpt_final.pt", weights_only=True)["model"]
    assert all(torch.equal(actual[name], restored[name]) for name in actual)
    logs = read_jsonl(cold_resume / "train" / "train_log.jsonl")
    assert [row["micro_batches"][0]["teacher_prefill_cache"] for row in logs] == ["stored", "stored"]
    resumed_stats = read_json(cold_resume / "train" / "train_summary.json")["teacher_prefill_cache"]
    assert resumed_stats["actions"] == {"stored": 2} and resumed_stats["hit_rate"] == 0.0
    assert resumed_stats["residency_reference_count"] == 2

    if borrowed:
        from types import SimpleNamespace
        from scripts import benchmark_native_video_acceptance as bench

        heldout = tmp_path / "heldout.jsonl"
        heldout_media = tmp_path / "heldout-media.json"
        fingerprint = {"video_sha256": "d" * 64, "frames_sha256": "a" * 64, "sample_id": "heldout"}
        write_json(heldout_media, fingerprint)
        write_jsonl(heldout, [{"id": "test-video", "frame_count": 4, "frames": frames.name,
                              "media_metadata": heldout_media.name, "question": "Describe the video."}])
        config_path = tmp_path / "contract.json"
        write_json(config_path, contract)
        monkeypatch.setattr(bench, "read_sampled_video", lambda *args: (None, None, fingerprint))
        monkeypatch.setattr(bench, "encode_video", lambda *args: video["inputs"])
        reference = bench.measure_rollout

        def verify_borrowed(*args, **kwargs):
            assert kwargs["borrowed_layers"] == (2,)
            assert kwargs["borrowed_positions"].tolist() == torch.where(prompt == target.config.video_token_id)[0][:4].tolist()
            return reference(*args, **kwargs)

        monkeypatch.setattr(bench, "measure_rollout", verify_borrowed)
        output = tmp_path / "heldout-result.json"
        assert bench.run(SimpleNamespace(config=tmp_path / "config.json", contract=config_path, checkpoint=run / "train" / "ckpt_final.pt",
                                         training_panel=panel, video_panel=heldout, output=output, device="cpu", new_tokens=4))
        readout = read_json(output)
        assert readout["borrowed_visual_kv"]["visual_budget"] == 4
        assert readout["samples"][0]["cache_geometry_verified"]


def test_native_prefill_cache_evicts_lru_and_rejects_mutated_media(tmp_path):
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher
    from vlm_dflash.target.teacher_prefill_cache import VideoTeacherPrefillCache, video_file_stamp

    model = _tiny_model()
    request = _video_row(2)["inputs"]
    state = prefill_branch_teacher(model, request, hidden_layer_ids=(1,))
    ids = request["input_ids"][0]
    files = {key: tmp_path / key for key in ("frames", "media_metadata", "capture_summary")}
    for path in files.values():
        path.write_bytes(b"original")
    prepared = {"cache_source_stamp": video_file_stamp(files), "full_ids": ids,
                "meta": {"video_tokens": 8, "loss_mask": torch.ones_like(ids, dtype=torch.bool)}}
    a, b, c = (dict(files, id=name) for name in "abc")
    measuring = VideoTeacherPrefillCache(1 << 20)
    assert measuring.save(a, prepared, state, None) == "stored"
    size = measuring.peak_bytes
    too_small = VideoTeacherPrefillCache(size - 1)
    assert too_small.save(a, prepared, state, None) == "oversize"
    assert too_small.peak_bytes == 0 and too_small.get(a) is None
    cache = VideoTeacherPrefillCache(2 * size)
    cache.save(a, prepared, state, None)
    cache.save(b, prepared, state, None)
    assert cache.get(a) is not None
    cache.save(c, prepared, state, None)
    assert cache.get(b) is None
    assert cache.evictions == 1 and cache.used_bytes == cache.peak_bytes == 2 * size
    files["frames"].write_bytes(b"new frame bytes")
    with pytest.raises(ValueError, match="files changed"):
        cache.get(a)
    with pytest.raises(ValueError, match="changed during prefill"):
        cache.save(b, prepared, state, None)


def test_prefill_lookahead_keeps_the_earlier_reuse_and_skips_one_shot_writes(tmp_path):
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher
    from vlm_dflash.target.teacher_prefill_cache import VideoTeacherPrefillCache, video_file_stamp

    model = _tiny_model()
    request = _video_row(2)["inputs"]
    state = prefill_branch_teacher(model, request, hidden_layer_ids=(1,))
    ids = request["input_ids"][0]
    paths = {key: tmp_path / key for key in ("frames", "media_metadata", "capture_summary")}
    for path in paths.values():
        path.write_bytes(b"input")
    prepared = {"cache_source_stamp": video_file_stamp(paths), "full_ids": ids,
                "meta": {"loss_mask": torch.ones_like(ids, dtype=torch.bool)}}
    a, b = (dict(paths, id=name) for name in "ab")
    measured = VideoTeacherPrefillCache(1 << 20)
    measured.save(a, prepared, state, None)
    cache = VideoTeacherPrefillCache(measured.peak_bytes)
    assert cache.save(a, prepared, state, None, future_uses={"a": 1}) == "stored"
    assert cache.save(b, prepared, state, None, future_uses={"a": 0, "b": 1}) == "protected"
    assert cache.get(a) is not None and cache.evictions == 0
    assert cache.save(b, prepared, state, None, future_uses={}) == "no_reuse"
    assert cache.save(b, prepared, state, None, future_uses={"b": 0}) == "stored"
    assert cache.get(a) is None and cache.get(b) is not None and cache.evictions == 1


def test_prefill_lookahead_follows_shuffled_eligible_rows_across_epochs():
    from vlm_dflash.dflash.train_opd import next_training_row, video_next_uses

    rows = [{"id": name, "reference": {"answer_ids": [0] * answers}}
            for name, answers in (("a", 8), ("skip", 1), ("b", 9))]
    raw = [rows[next_training_row(cursor, len(rows), 42)]["id"] for cursor in range(2, 13)]
    valid = [name for name in raw if name != "skip"][:4]
    assert video_next_uses(rows, 2, 42, "on_policy_tv", 7, 4) == {
        name: valid.index(name) for name in set(valid)
    }
    assert video_next_uses(rows, 2, 42, "on_policy_tv", 7, 0) == {}
