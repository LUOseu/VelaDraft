from types import SimpleNamespace

import pytest
import torch

from tests.test_branch_scoring import _tiny_model, _two_image_trunk
from tests.test_shared_visual_proposer import tiny_draft


def _save_reference(directory, state, loss_mask, layers, identity):
    from vlm_dflash.target.teacher_prefill_cache import ReferencePrefillCache

    store = ReferencePrefillCache(directory, identity, create=True)
    store.save("reference", {"meta": {"loss_mask": loss_mask}}, state, (0, 2), hidden_layer_ids=layers)
    store.commit(0.)
    return ReferencePrefillCache(directory, identity).get("reference"), store.bytes_written


@pytest.mark.parametrize("layers", [(0, 1), (0, 2)])
def test_compact_reference_drops_visual_rows_and_preserves_kl_predecessors(tmp_path, layers):
    from vlm_dflash.dflash.train_opd import _objective, _select_anchors
    from vlm_dflash.target.branch_scoring import prefill_prompt_route

    model, trunk = _tiny_model(), _two_image_trunk()
    ids = trunk["input_ids"]
    loss_mask = torch.arange(ids.size(1)) > 8
    state = prefill_prompt_route(model, trunk, 8, (0, 2), hidden_layer_ids=layers)
    identity = {"include_final_hidden": True}
    full, full_bytes = _save_reference(tmp_path / "full", state, loss_mask, layers, identity)
    compact, compact_bytes = _save_reference(
        tmp_path / "compact", state, loss_mask, layers,
        {**identity, "visual_compaction": {"selection": "topk_attn", "budget": 2}},
    )

    restored, _ = compact.restore(model, ids.device)
    torch.testing.assert_close(restored.position_ids, state.position_ids, atol=0, rtol=0)
    torch.testing.assert_close(restored.text_mask, state.text_mask, atol=0, rtol=0)
    torch.testing.assert_close(restored.input_ids, ids, atol=0, rtol=0)
    torch.testing.assert_close(restored.visual_ranking, state.visual_ranking, atol=0, rtol=0)
    picked = state.visual_ranking[:2].sort().values
    for i, (key, value) in restored.native_visual_kv.items():
        native = state.past_key_values.layers[i]
        for actual, original in zip((key, value), (native.keys, native.values), strict=True):
            torch.testing.assert_close(actual, original.index_select(2, picked).transpose(1, 2), atol=0, rtol=0)

    tapped = state.text_mask.clone()
    tapped[picked] = True
    final = tapped.clone() if 2 in layers else state.text_mask.clone()
    # This deliberately interleaves supervision and visual rows. KL can read
    # the hidden state of a visual predecessor that is outside the route.
    final[:-1] |= loss_mask[1:]
    assert (final & ~tapped).any()
    for layer, original in enumerate(state.hidden_states):
        actual = compact.tensors["hidden"][layer]
        if layer == len(state.hidden_states) - 1:
            keep = final
        elif layer - 1 in layers:
            keep = tapped
        else:
            assert actual is None
            continue
        torch.testing.assert_close(actual, original[:, keep], atol=0, rtol=0)
        assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()
    assert compact_bytes < full_bytes

    candidates = _select_anchors(compact.prepared(), "reference_ce", 3)
    args = SimpleNamespace(
        objective="reference_ce", anchors=candidates.numel(), horizon=3, chunk_rows=2, visual_selection="topk_attn",
        projected_visual_budget=2, reference_kl_weight=0.3,
    )
    values = []
    for entry in (full, compact):
        draft = tiny_draft().train()
        draft.target_layer_ids = layers
        loss, counts = _objective(
            model, draft, {"input_ids": ids}, candidates, args, torch.Generator().manual_seed(74), None, "tree", "sdpa",
            "atomic", cached_prefill=entry, reference_loss_mask=loss_mask,
        )
        assert counts["teacher_prefill_cache"] == "hit"
        loss.backward()
        values.append((loss.detach(), {name: param.grad for name, param in draft.named_parameters()}))
    torch.testing.assert_close(*values, atol=0, rtol=0)


def test_g0_compact_reference_matches_full_cache_through_all_training_stages(tmp_path):
    from transformers import Qwen3VLForConditionalGeneration

    from scripts.run_pavb_campaign import ARMS, build_stages
    from tests.test_train_opd_gdn import _write_opd_inputs
    from vlm_dflash.cli import main
    from vlm_dflash.utils import read_json, read_jsonl, sha256_file

    config = _tiny_model().config
    config.text_config.num_hidden_layers = 5
    config.text_config.vocab_size = 65
    _write_opd_inputs(tmp_path, Qwen3VLForConditionalGeneration(config).eval(), draft_layers=2)

    def train_campaign(name, compact):
        work, cache = tmp_path / name, tmp_path / name / "cache"
        stages = build_stages(
            work=work, config=tmp_path / "config.json", train=tmp_path / "source", checkpoint=tmp_path / "base.pt",
            panels={}, layers=(2, 4), steps=1, distill_steps=1, anchors=2, accumulation=1, seed=42, kl_weight=0.3,
            visual_budget=1, panel_sizes={}, max_new_tokens=3, reference_cache=cache, compact_reference_cache=compact,
        )
        manifest = cache / "manifest.json"
        batches, weights = {}, {}
        for stage in stages.values():
            cmd = [arg.replace("=cuda:0", "=cpu") for arg in stage["command"][2:]]
            assert main(cmd) == 0
        for arm in (*ARMS, "calibrate"):
            artifact = work / arm / "train" / "ckpt_final.pt"
            summary = read_json(artifact.with_name("train_summary.json"))
            assert summary["run"]["options"]["reference_prefill_cache_sha256"] == sha256_file(manifest)
            micro, = read_jsonl(artifact.with_name("train_log.jsonl"))[0]["micro_batches"]
            assert micro["teacher_prefill_cache"] == "hit"
            if arm == "calibrate":
                assert micro["pavb_visual_mse"] > 0
            batches[arm] = micro
            weights[arm] = torch.load(artifact, weights_only=True)["model"]
        return stages, read_json(manifest), batches, weights

    _, full, reference_stats, reference_weights = train_campaign("full", False)
    stages, compact, stats, weights = train_campaign("compact", True)
    assert "visual_compaction" not in full["identity"]
    assert compact["identity"]["visual_compaction"] == {"selection": "topk_attn", "budget": 1}
    assert compact["identity"]["include_final_hidden"]
    assert compact["format"] != full["format"]
    assert compact["bytes"] < full["bytes"]
    assert stats == reference_stats
    torch.testing.assert_close(weights, reference_weights, atol=0, rtol=0)

    cmd = [arg.replace("=cuda:0", "=cpu") for arg in stages["projected_topk"]["command"][2:]]
    cmd[cmd.index("--run-dir") + 1] = str(tmp_path / "mismatch")
    cmd[cmd.index("--projected-visual-budget") + 1] = "2"
    with pytest.raises(ValueError, match="compaction.*does not match"):
        main(cmd)
    with pytest.raises(ValueError, match="compaction.*does not match"):
        main([arg for arg in cmd if arg != "--reference-cache-compact-topk"])
    for unsupported in ("prefix", "full", "page_summary"):
        cmd[cmd.index("--visual-selection") + 1] = unsupported
        with pytest.raises(ValueError, match="--reference-cache-compact-topk requires.*Top-K"):
            main(cmd)
