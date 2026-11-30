"""Check sampled DSpark histories, bounded full-vocabulary scoring and continuation."""

import pytest
import torch
from transformers import Qwen3VLForConditionalGeneration

from tests.test_single_pass_visual_probe import _tiny_model
from tests.test_train_opd_gdn import _write_opd_inputs
from vlm_dflash.dspark.heads import ConfidenceHead, build_markov_head


def _dense_logits(markov, base, hidden, previous):
    """Independent reference for the deployed Markov recurrence on given IDs."""
    embeddings = markov.get_prev_embeddings(previous)
    if markov.markov_head_type == "gated":
        gate = markov.gate_proj(torch.cat((hidden, embeddings), dim=-1)).sigmoid()
        embeddings = embeddings * gate
    elif markov.markov_head_type == "rnn":
        state = torch.zeros_like(embeddings[..., 0, :])
        latents = []
        for slot in range(previous.size(-1)):
            inputs = torch.cat((state, embeddings[..., slot, :], hidden[..., slot, :]), dim=-1)
            gate, candidate, output = markov.joint_proj(inputs).chunk(3, dim=-1)
            gate = gate.sigmoid()
            state = gate * state + (1 - gate) * candidate.tanh()
            latents.append(output.tanh())
        embeddings = torch.stack(latents, dim=-2)
    return base + markov.project_bias(embeddings)


@pytest.mark.parametrize("kind", ["vanilla", "gated", "rnn"])
def test_markov_branch_loss_and_auxiliary_match_dense_history_replay(kind):
    from vlm_dflash.dflash.on_policy import prefix_overlap_loss
    from vlm_dflash.dspark.on_policy import MarkovDraftBlock

    torch.manual_seed(71)
    markov = build_markov_head(vocab_size=13, markov_rank=4, markov_head_type=kind, hidden_size=5).double()
    confidence = ConfidenceHead(9).double()
    head = torch.nn.Linear(5, 13, dtype=torch.float64).requires_grad_(False)
    student = torch.randn(2, 3, 5, dtype=torch.float64).requires_grad_()
    teacher = torch.randn(2, 4, 3, 5, dtype=torch.float64).requires_grad_()
    anchors = torch.tensor([9, 0])
    t, alpha = 0.7, 0.4

    def confidence_logits(hidden, previous_embeddings):
        return confidence(torch.cat((hidden, previous_embeddings), dim=-1))

    seen = []
    with head.register_forward_pre_hook(lambda _, args: seen.append(args[0].numel() // args[0].size(-1))):
        block = MarkovDraftBlock(head, markov, confidence_logits, student, t, 2, alpha)
        paths = block.sample(anchors, branches=4, generator=torch.Generator().manual_seed(114))
        repeated = block.sample(anchors, branches=4, generator=torch.Generator().manual_seed(114))
        assert torch.equal(paths, repeated) and paths.shape == (2, 4, 3)
        loss, accepted, metrics = block.branch_objective(teacher, anchors, paths)
        ratio, overlap, _ = block.reference_stats(teacher[:, 0], anchors, paths[:, 0])
        parameters = (student, *markov.parameters(), *confidence.parameters())
        actual = torch.autograd.grad(loss, parameters)
    assert max(seen) <= 2

    previous = torch.cat((anchors[:, None, None].expand(-1, 4, 1), paths[..., :-1]), dim=-1)
    hidden = student[:, None].expand(-1, 4, -1, -1)
    q = (_dense_logits(markov, head(student)[:, None], hidden, previous) / t).softmax(-1)
    p = (head(teacher.detach()) / t).softmax(-1)
    dense_overlap = torch.minimum(p, q).sum(-1)
    surrogate, expected_accepted = prefix_overlap_loss(dense_overlap)
    aux = torch.nn.functional.binary_cross_entropy_with_logits(
        confidence_logits(hidden, markov.get_prev_embeddings(previous)), dense_overlap.detach(),
    )
    expected = torch.autograd.grad(surrogate + alpha * aux, parameters)
    torch.testing.assert_close(loss, surrogate + alpha * aux)
    torch.testing.assert_close(accepted, expected_accepted)
    torch.testing.assert_close(overlap, dense_overlap[:, 0])
    scores = paths[:, 0, :, None]
    torch.testing.assert_close(ratio, (q[:, 0].gather(-1, scores) / p[:, 0].gather(-1, scores)).squeeze(-1).clamp(max=1))
    assert metrics["confidence_bce"] == pytest.approx(float(aux.detach()))
    for grad, expected_grad in zip(actual, expected, strict=True):
        torch.testing.assert_close(grad, expected_grad)
        assert grad.abs().sum() > 0
    assert teacher.grad is None and all(parameter.grad is None for parameter in head.parameters())


def test_markov_sampling_consumes_each_branches_own_predecessor():
    from vlm_dflash.dspark.on_policy import MarkovDraftBlock

    head = torch.nn.Identity()
    markov = build_markov_head(vocab_size=4, markov_rank=4, markov_head_type="vanilla", hidden_size=4)
    with torch.no_grad():
        markov.markov_w1.weight.copy_(torch.eye(4))
        markov.markov_w2.weight.copy_(100 * torch.roll(torch.eye(4), shifts=1, dims=0))
    block = MarkovDraftBlock(head, markov, None, torch.zeros(2, 3, 4), 1.0, 2, 0.0)
    paths = block.sample(torch.tensor([0, 2]), branches=3, generator=torch.Generator().manual_seed(71))
    assert paths.tolist() == [[[1, 2, 3]] * 3, [[3, 0, 1]] * 3]


@pytest.mark.parametrize("sample_from_anchor", [False, True])
def test_dspark_continuation_updates_the_real_heads_and_uses_checkpoint_width(tmp_path, sample_from_anchor):
    from vlm_dflash.algorithms import get_algorithm
    from vlm_dflash.cli import main
    from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
    from vlm_dflash.export.hf import load_export
    from vlm_dflash.provenance import identity_from_contract
    from vlm_dflash.utils import read_json, read_jsonl, sha256_file, write_json

    torch.manual_seed(148)
    config = _tiny_model().config
    config.text_config.num_hidden_layers = 4
    config.text_config.vocab_size = 65
    argv = _write_opd_inputs(tmp_path, Qwen3VLForConditionalGeneration(config).eval())
    del argv[argv.index("--horizon") : argv.index("--horizon") + 2]
    cfg_path = tmp_path / "config.json"
    cfg = read_json(cfg_path)
    cfg["algorithm"] = {
        "name": "dspark",
        "dspark": {"markov_rank": 8, "sample_from_anchor": sample_from_anchor, "confidence_head_alpha": 0.5},
    }
    write_json(cfg_path, cfg)
    contract = resolve_contract(cfg["target"]["model"], contract_defaults_from_config(cfg))
    algorithm = get_algorithm("dspark")
    draft_config = algorithm.build_draft_config(contract, cfg)
    draft = algorithm.build_inference_module(draft_config.to_dict(), "sdpa")
    parent = tmp_path / "base.pt"
    checkpoint = {
        **algorithm.checkpoint_metadata(contract, cfg, draft_config),
        "format": "vlm-dflash-ckpt-v1", "algorithm": "dspark", "model": draft.state_dict(),
        "step": 5, "identity": identity_from_contract(contract),
    }
    torch.save(checkpoint, parent)
    expected_horizon = 4 if sample_from_anchor else 3
    stage1 = tmp_path / "stage1"
    stage2 = tmp_path / "stage2"
    edr = tmp_path / "edr"
    for out, initial, objective in [(stage1, parent, "off_policy_tv"),
                                     (stage2, stage1 / "train" / "ckpt_final.pt", "on_policy_tv"),
                                     (edr, parent, "edr")]:
        argv[argv.index("--checkpoint") + 1] = str(initial)
        assert main(argv + ["--run-dir", str(out), "--objective", objective]) == 0
        after = torch.load(out / "train" / "ckpt_final.pt", weights_only=True)
        before = torch.load(initial, weights_only=True)
        assert after["base_checkpoint"]["sha256"] == sha256_file(initial)
        assert after["on_policy_training"]["horizon"] == expected_horizon
        assert after["dspark"]["sample_from_anchor"] == sample_from_anchor
        policy = after["on_policy_training"]["proposal_policy"]
        assert policy["name"] == "dspark_markov" and policy["confidence_coef"] == 0.5
        assert policy["proposal_slots"] == expected_horizon
        for prefix in ("markov_head.markov_w1.", "markov_head.markov_w2.", "confidence_head.", "layers."):
            assert any(not torch.equal(t, before["model"][name]) for name, t in after["model"].items()
                       if name.startswith(prefix))
        updates = read_jsonl(out / "train" / "train_log.jsonl")
        expected_paths = 4 if objective == "on_policy_tv" else 0
        assert all(batch["branch_rows"] == expected_paths and batch["confidence_bce"] > 0
                   for row in updates for batch in row["micro_batches"])
    export = tmp_path / "export"
    assert main(["export", str(stage2), "--out-dir", str(export)]) == 0
    rebuilt, metadata = load_export(export)
    assert rebuilt.sample_from_anchor == sample_from_anchor and rebuilt.confidence_head is not None
    assert metadata["proposal_policy"]["name"] == "dspark_markov"
    if sample_from_anchor:
        from types import SimpleNamespace

        from scripts.benchmark_branch_teacher import run as benchmark_teacher

        output = tmp_path / "teacher.json"
        bench = SimpleNamespace(config=str(cfg_path), dataset_run=tmp_path / "source",
                                checkpoint=parent, output=output, device="cpu", limit=1, anchors=2, branches=2,
                                horizon=4, seed=43, warmup=0, repeats=1, set=[], include_repeated_prefill=True)
        assert benchmark_teacher(bench) == 0
        report = read_json(output)
        assert report["proposal_rule"] == "dspark_markov"
        modes = report["summary"]
        assert modes["literal"]["vision_forward_calls"] == 4
        assert modes["serial"]["vision_forward_calls"] == modes["tree"]["vision_forward_calls"] == 1
