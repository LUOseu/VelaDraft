"""DFlash2 continuation must follow the deployed selector's support and histories."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3VLForConditionalGeneration

from tests.test_single_pass_visual_probe import _tiny_model
from tests.test_train_opd_gdn import _write_opd_inputs
from vlm_dflash.dflash2.selector import CandidateSelector


def test_selector_tv_and_edr_match_dense_conditional_probabilities_and_gradients():
    from vlm_dflash.dflash.on_policy import SelectorDraftBlock, prefix_overlap_loss

    torch.manual_seed(73)
    selector = CandidateSelector(vocab_size=8, hidden_size=5, rank=3, top_k=3).double()
    with torch.no_grad():
        for parameter in selector.parameters():
            parameter.normal_(std=0.7)
    head = torch.nn.Linear(5, 8).double().requires_grad_(False)
    draft = torch.randn(2, 3, 5, dtype=torch.float64).requires_grad_()
    teacher = torch.randn(2, 4, 3, 5, dtype=torch.float64).requires_grad_()
    anchor = torch.tensor([7, 3])
    histories = torch.randint(8, (2, 4, 3))
    temperature = 0.8
    block = SelectorDraftBlock.project(head, selector, draft, chunk_rows=2, temperature=temperature)
    unary = head(draft)
    support = unary.topk(3, dim=-1).indices
    predecessor = torch.cat((anchor[:, None, None].expand(-1, 4, 1), histories[:, :, :-1]), dim=-1)
    scores = selector.score_candidates(
        unary[:, None].expand(-1, 4, -1, -1), draft[:, None].expand(-1, 4, -1, -1),
        predecessor, support[:, None].expand(-1, 4, -1, -1),
    )
    q = torch.zeros(2, 4, 3, 8, dtype=torch.float64).scatter(
        -1, support[:, None].expand(-1, 4, -1, -1), (scores / temperature).softmax(-1),
    )
    p = (head(teacher.detach()) / temperature).softmax(-1)
    dense_overlap = torch.minimum(p, q).sum(-1)
    expected, expected_accepted = prefix_overlap_loss(dense_overlap)
    actual, accepted, diagnostics = block.branch_objective(teacher, anchor, histories)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(accepted, expected_accepted)
    assert diagnostics["selector_rows"] == histories.numel()
    assert diagnostics["selector_saturated_rows"] == int(
        (q.gather(-1, support[:, None].expand(-1, 4, -1, -1))
         > p.gather(-1, support[:, None].expand(-1, 4, -1, -1))).all(-1).sum()
    )
    parameters = (draft, *selector.parameters())
    grads = torch.autograd.grad(actual, parameters, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, parameters, retain_graph=True)
    for grad, expected_grad in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, expected_grad)
        assert grad.abs().sum() > 0
    labels = histories[:, 0]
    ratio, overlap = block.reference_stats(teacher[:, 0], anchor, labels)
    expected_ratio = (q[:, 0].gather(-1, labels[..., None]) / p[:, 0].gather(-1, labels[..., None]))
    torch.testing.assert_close(ratio, expected_ratio.squeeze(-1).clamp(max=1))
    torch.testing.assert_close(overlap, dense_overlap[:, 0])
    absent = ~(support == labels[..., None]).any(-1)
    assert absent.any() and ratio[absent].eq(0).all()
    assert teacher.grad is None and all(parameter.grad is None for parameter in head.parameters())


def test_selector_sampler_walk_uses_its_own_previous_token():
    from vlm_dflash.dflash.on_policy import SelectorDraftBlock

    selector = CandidateSelector(vocab_size=6, hidden_size=6, rank=1, top_k=2).double()
    with torch.no_grad():
        selector.hidden_projection.weight.zero_()
        selector.hidden_projection.weight[0, [0, 2]] = torch.tensor([1., 2.], dtype=torch.float64)
        selector.predecessor_codebook[:, 0] = torch.tensor([1, -1, 1, -1, 1, -1])
        selector.successor_codebook[:, 0] = torch.tensor([3, -3, 3, -3, 3, -3])
    first = torch.tensor([4., 3., 0., -1., -5., -6.], dtype=torch.float64)
    second = torch.tensor([-5., -6., 4., 3., 0., -1.], dtype=torch.float64)
    draft = torch.stack((first, second)).expand(2, -1, -1)
    head = torch.nn.Identity()
    block = SelectorDraftBlock.project(head, selector, draft, chunk_rows=1, temperature=0.1)
    args = dict(branches=3, generator=torch.Generator().manual_seed(88))
    proposals = block.sample(torch.tensor([4, 5]), **args)
    assert proposals.tolist() == [[[0, 2]] * 3, [[1, 3]] * 3]


def test_dflash2_cli_updates_convolutions_and_served_selector_from_one_parent(tmp_path):
    from scripts.benchmark_branch_teacher import run as benchmark_teacher
    from vlm_dflash.algorithms import get_algorithm
    from vlm_dflash.cli import main
    from vlm_dflash.contract import contract_defaults_from_config, resolve_contract
    from vlm_dflash.export.hf import load_export
    from vlm_dflash.provenance import identity_from_contract
    from vlm_dflash.utils import read_json, read_jsonl, sha256_file, write_json

    torch.manual_seed(211)
    config = _tiny_model().config
    config.text_config.num_hidden_layers = 4
    config.text_config.vocab_size = 65
    target = Qwen3VLForConditionalGeneration(config).eval()
    # A near-uniform tiny teacher puts all supported p below q, where TV is
    # locally flat. Use sharper distributions to exercise nonzero updates.
    with torch.no_grad():
        target.lm_head.weight.mul_(16)
    argv = _write_opd_inputs(tmp_path, target)
    config_path = tmp_path / "config.json"
    config = read_json(config_path)
    config["capture"] = {"store_final_hidden": True, "seq_length": 256}
    config["algorithm"] = {"name": "dflash2", "dflash2": {"selector_rank": 8, "selector_top_k": 16}}
    write_json(config_path, config)
    contract = resolve_contract(config["target"]["model"], contract_defaults_from_config(config))
    algorithm = get_algorithm("dflash2")
    draft_config = algorithm.build_draft_config(contract, config)
    draft = algorithm.build_inference_module(draft_config.to_dict(), "sdpa")
    initial = tmp_path / "base.pt"
    original = {
        **algorithm.checkpoint_metadata(contract, config, draft_config),
        "format": "vlm-dflash-ckpt-v1", "algorithm": "dflash2", "step": 10, "model": draft.state_dict(),
        "identity": identity_from_contract(contract),
    }
    torch.save(original, initial)
    selector_key = "candidate_selector.hidden_projection.weight"

    for name, parent, objective, branch_rows in (
        ("stage1", initial, "off_policy_tv", 0),
        ("off_control", tmp_path / "stage1" / "train" / "ckpt_final.pt", "off_policy_tv", 0),
        ("stage2", tmp_path / "stage1" / "train" / "ckpt_final.pt", "on_policy_tv", 4),
        ("edr", initial, "edr", 0),
    ):
        argv[argv.index("--checkpoint") + 1] = str(parent)
        run = tmp_path / name
        assert main(argv + ["--run-dir", str(run), "--objective", objective]) == 0
        final_path = run / "train" / "ckpt_final.pt"
        final = torch.load(final_path, weights_only=True)
        prior = torch.load(parent, weights_only=True)
        assert final["algorithm"] == "dflash2" and final["dflash2"] == draft_config.dflash_config["dflash2"]
        assert final["base_checkpoint"]["sha256"] == sha256_file(parent)
        assert final["on_policy_training"]["proposal_policy"]["candidate_top_k"] == 16
        assert final["on_policy_training"]["proposal_policy"]["predecessors"] == (
            "draft_sampled" if objective == "on_policy_tv" else "reference"
        )
        conv_key = next(key for key in final["model"] if "attention_conv" in key)
        assert not torch.equal(final["model"][selector_key], prior["model"][selector_key])
        assert not torch.equal(final["model"][conv_key], prior["model"][conv_key])
        log = read_jsonl(run / "train" / "train_log.jsonl")
        assert all(batch["branch_rows"] == branch_rows for row in log for batch in row["micro_batches"])
        reloaded, _ = algorithm.load_decoder(final_path)
        assert reloaded.candidate_selector.top_k == 16

    off = torch.load(tmp_path / "off_control" / "train" / "ckpt_final.pt", weights_only=True)["model"]
    on = torch.load(tmp_path / "stage2" / "train" / "ckpt_final.pt", weights_only=True)["model"]
    assert not torch.equal(off["candidate_selector.hidden_projection.weight"],
                           on["candidate_selector.hidden_projection.weight"])
    exported = tmp_path / "export"
    assert main(["export", str(tmp_path / "stage2"), "--out-dir", str(exported)]) == 0
    restored, config = load_export(exported)
    assert torch.equal(restored.candidate_selector.hidden_projection.weight, on[selector_key])
    assert config["objective_profile"] == "on_policy_tv"
    assert config["proposal_policy"]["predecessors"] == "draft_sampled"
    assert config["base_checkpoint_sha256"] == sha256_file(tmp_path / "stage1" / "train" / "ckpt_final.pt")
    assert read_json(exported / "algorithm.json")["proposal_policy"] == config["proposal_policy"]
    assert read_json(exported / "training_manifest.json")["proposal_policy"] == config["proposal_policy"]
    model_card = (exported / "model_card.md").read_text(encoding="utf-8")
    assert "on_policy_tv" in model_card and "experimental split objective" not in model_card

    output = tmp_path / "teacher.json"
    bench = SimpleNamespace(config=str(config_path), dataset_run=tmp_path / "source",
                            checkpoint=tmp_path / "stage1" / "train" / "ckpt_final.pt",
                            output=output, device="cpu", limit=1, anchors=2, branches=2,
                            horizon=3, seed=43, warmup=0, repeats=1, set=[], include_repeated_prefill=True)
    assert benchmark_teacher(bench) == 0
    report = read_json(output)
    assert report["proposal_rule"] == "dflash2_candidate_selector"
    assert report["summary"]["literal"]["vision_forward_calls"] == 4
    assert report["summary"]["serial"]["vision_forward_calls"] == report["summary"]["tree"]["vision_forward_calls"] == 1

    original["draft_config"]["dflash_config"]["dflash2"]["selector_top_k"] = 1
    singleton = tmp_path / "singleton.pt"
    torch.save(original, singleton)
    argv[argv.index("--checkpoint") + 1] = str(singleton)
    with pytest.raises(ValueError, match="requires at least two candidates"):
        main(argv + ["--run-dir", str(tmp_path / "singleton"), "--objective", "on_policy_tv"])
