import pytest
import torch
from torch import nn

from vlm_dflash.serving.shared_visual_kv import shared_visual_kv_attention


@pytest.mark.parametrize("mode", ["per_head", "cross_head"])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
@torch.inference_mode()
def test_post_attention_bridge_matches_preprojected_values(mode, device):
    from vlm_dflash.dflash.post_attention_value_bridge import PostAttentionValueBridge

    dtype = torch.float64 if device == "cpu" else torch.float32
    torch.manual_seed(787)

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=dtype)

    heads, dim = 4, 8
    q, q_visual = rand(2, heads, 3, dim), rand(2, heads, 3, dim)
    key_pages, value_pages = rand(3, 2, 2, dim), rand(3, 2, 2, dim)
    slots = torch.tensor([[1, -1, 5], [-1, -1, -1]], device=device)
    local_keys, local_values = rand(2, 1, 4, dim), rand(2, 1, 4, dim)
    local_mask = torch.tensor([
        [[True, False, True, False], [True, True, False, True], [False] * 4],
        [[True, True, True, False], [False] * 4, [True] * 4],
    ], device=device)
    layer_out = nn.Linear(heads * dim, 13, device=device, dtype=dtype)
    bridge = PostAttentionValueBridge(mode, heads, dim, 13).to(device=device, dtype=dtype)
    if mode == "per_head":
        bridge.head_matrix.copy_(rand(heads, dim, dim))
    else:
        bridge.output_projection.weight.copy_(rand(13, heads * dim))

    local, visual = shared_visual_kv_attention(
        q, key_pages, value_pages, slots, local_keys, local_values,
        local_visibility=local_mask, visual_logit_bias=0.7, visual_query=q_visual, return_components=True,
    )
    actual = bridge.combine(local, visual, layer_out)
    safe_slots = slots.clamp_min(0)
    keys = key_pages[safe_slots // 2, safe_slots % 2].repeat_interleave(2, dim=2)
    values = value_pages[safe_slots // 2, safe_slots % 2].repeat_interleave(2, dim=2)
    scores_visual = torch.einsum("bhqd,bkhd->bhqk", q_visual, keys) / dim**0.5 + 0.7
    scores_local = torch.einsum("bhqd,bjkd->bhqk", q, local_keys) / dim**0.5
    scores_visual = scores_visual.masked_fill((slots < 0)[:, None, None], -torch.inf)
    scores_local = scores_local.masked_fill(~local_mask[:, None], -torch.inf)
    p_vis, p_local = torch.cat((scores_visual, scores_local), -1).softmax(-1).nan_to_num().split((3, 4), -1)
    local_matrix = layer_out.weight.view(13, heads, dim).permute(1, 2, 0)
    visual_matrix = (bridge.head_matrix @ local_matrix if mode == "per_head" else
                     bridge.output_projection.weight.view(13, heads, dim).permute(1, 2, 0))
    mapped_visual_values = torch.einsum("bkhd,hdm->bkhm", values, visual_matrix)
    mapped_local_values = torch.einsum("bjkd,hdm->bkhm", local_values, local_matrix)
    expected = (torch.einsum("bhqk,bkhm->bqm", p_vis, mapped_visual_values)
                + torch.einsum("bhqk,bkhm->bqm", p_local, mapped_local_values) + layer_out.bias)
    tol = 2e-12 if device == "cpu" else 2e-4
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    assert torch.count_nonzero(visual[1]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Graph")
@pytest.mark.parametrize(
    ("dtype", "heads", "visual_heads", "local_heads", "head_dim", "atol", "rtol"),
    [
        (torch.float32, 4, 2, 1, 32, 3e-4, 3e-4),
        (torch.bfloat16, 32, 8, 8, 128, 7e-3, 1e-2),
    ],
    ids=("fp32", "qwen3-vl-bf16"),
)
def test_split_paged_pavb_graph_replays_updated_visual_queries(
    monkeypatch, dtype, heads, visual_heads, local_heads, head_dim, atol, rtol,
):
    pytest.importorskip("triton")
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires native BF16")
    from vlm_dflash.serving import _shared_visual_kv_triton

    monkeypatch.setattr(_shared_visual_kv_triton, "_configured_launch", lambda: (4, 2))
    generator = torch.Generator(device="cuda").manual_seed(607)

    def make(*shape):
        return torch.randn(shape, generator=generator, device="cuda", dtype=dtype)

    q, q_vis = [make(2, heads, 5, head_dim) for _ in range(2)]
    key, value = [make(4, 32, visual_heads, head_dim) for _ in range(2)]
    local_key, local_value = [make(2, local_heads, 63, head_dim) for _ in range(2)]
    slots = torch.arange(72, device="cuda")[None].repeat(2, 1)
    mask = torch.arange(63, device="cuda")[None, None] < torch.tensor(
        [[13, 21, 53, 61, 63], [0, 0, 19, 35, 63]], device="cuda",
    )[..., None]
    with torch.inference_mode():
        inputs = (q, key, value, slots, local_key, local_value)
        head_bias = make(heads).float()
        settings = dict(visual_query=q_vis, return_components=True, local_visibility=mask,
                        visual_logit_bias=0.65, visual_lse_bias=head_bias)
        shared_visual_kv_attention(*inputs, **settings)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = shared_visual_kv_attention(*inputs, **settings)
        q_vis.add_(make(*q_vis.shape))
        head_bias.mul_(-0.85)
        slots[1, :64] = -1
        graph.replay()
        cpu = shared_visual_kv_attention(
            *(tensor.cpu() for tensor in inputs), visual_query=q_vis.cpu(), local_visibility=mask.cpu(),
            return_components=True, visual_logit_bias=0.65, visual_lse_bias=head_bias.cpu(),
        )
        torch.testing.assert_close(tuple(t.cpu() for t in captured), cpu, rtol=rtol, atol=atol)


@pytest.mark.parametrize("mode,score_extensions", [
    ("per_head", False), ("cross_head", False), ("per_head", True), ("cross_head", True),
])
def test_pavb_hf_borrowing_is_trainable_and_checkpointable(mode, score_extensions):
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    from tests.test_branch_scoring import _tiny_model, _two_image_trunk
    from tests.test_shared_visual_proposer import tiny_draft
    from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
    from vlm_dflash.dflash.post_attention_value_bridge import configure_pavb, enable_pavb_score_extensions
    from vlm_dflash.dflash.train_opd import _borrowed_anchor_states
    from vlm_dflash.serving.shared_visual_proposer import draft_with_borrowed_visual_kv
    from vlm_dflash.target.branch_scoring import prefill_branch_teacher

    target, draft, request = _tiny_model(), tiny_draft(), _two_image_trunk()
    mapping = (2, 1)
    donor = target if mode == "cross_head" else None
    configure_pavb(draft, mode, mapping, target=donor)
    if score_extensions:
        enable_pavb_score_extensions(draft, visual_lse_bias=True, key_bridge=True)
        with torch.no_grad():
            for layer in draft.layers:
                layer.self_attn.pavb.visual_lse_bias.add_(0.8)
                layer.self_attn.pavb.key_bridge[..., 1].add_(0.4)
    state = prefill_branch_teacher(target, request)
    ids = request["input_ids"]
    anchor = 8
    expected = draft_with_borrowed_visual_kv(draft, target, state, ids, anchor, mapping,
                                            materialize_reference=True)
    paged = draft_with_borrowed_visual_kv(draft, target, state, ids, anchor, mapping)
    torch.testing.assert_close(paged, expected, rtol=2e-5, atol=2e-5)
    if donor is not None:
        source = donor.model.language_model.layers[mapping[0]].self_attn
        attention = draft.layers[0].self_attn
        torch.testing.assert_close(attention.pavb_query.weight, source.q_proj.weight)
        torch.testing.assert_close(attention.pavb.output_projection.weight, source.o_proj.weight)
        assert attention.pavb_query.weight.data_ptr() != source.q_proj.weight.data_ptr()

    draft.train()
    trained = _borrowed_anchor_states(
        draft, target, state, ids, torch.tensor([anchor]), horizon=2,
        options={"target_layer_ids": mapping, "visual_selection": "full", "visual_budget": 0,
                 "anchor_execution": "packed", "frozen_visual_backward": True},
    )
    torch.testing.assert_close(trained, expected[:, 1:3], rtol=2e-5, atol=2e-5)
    trained[..., :7].square().mean().backward()
    for layer in draft.layers:
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.self_attn.pavb.parameters())
    assert all(p.grad is None for p in target.parameters())

    config = Qwen3Config.from_dict(draft.config.to_dict())
    config._attn_implementation = "sdpa"
    reloaded = Qwen3DFlashDraftModel(config).eval()
    reloaded.load_state_dict(draft.state_dict())
    torch.testing.assert_close(
        draft_with_borrowed_visual_kv(reloaded, target, state, ids, anchor, mapping), paged
    )
    with pytest.raises(ValueError, match="PAVB.*mapping"):
        draft_with_borrowed_visual_kv(reloaded, target, state, ids, anchor, mapping[::-1])


@pytest.mark.parametrize("spatial_draft", [False, True])
def test_target_initialized_pavb_greedy_rollout_keeps_text_only_cache(spatial_draft, monkeypatch):
    from scripts.benchmark_shared_visual_generate import measure_rollout
    from tests.test_branch_scoring import _tiny_model, _two_image_trunk
    from tests.test_shared_visual_proposer import tiny_draft
    from vlm_dflash.adapters import adapter_for_model
    from vlm_dflash.dflash import draft_model
    from vlm_dflash.dflash.post_attention_value_bridge import configure_pavb

    target, draft, inputs = _tiny_model(), tiny_draft(), _two_image_trunk()
    monkeypatch.setattr(draft_model, "_VERIFY_SDPA_BACKEND_SWITCH", False)
    draft.spatial_rope_enabled = spatial_draft
    configure_pavb(draft, "cross_head", (2, 0), target=target)
    ids = inputs["input_ids"]
    prompt_len = ids.size(1)
    visual_slots = ids[0].eq(target.config.image_token_id).nonzero().flatten()
    with torch.inference_mode():
        tokens = target.generate(**inputs, max_new_tokens=7, do_sample=False)[0, prompt_len:].tolist()
    prompt = {"inputs": inputs, "prompt_len": prompt_len, "tokens": tokens}
    args = dict(max_new_tokens=7, stop_ids=[], visual_tokens=visual_slots.numel(),
                borrowed_layers=(2, 0), borrowed_positions=visual_slots[:3])
    for reference in (False, True):
        rollout = measure_rollout(target, draft, adapter_for_model(target), prompt,
                                  borrowed_reference=reference, **args)
        assert rollout["token_exact"] and rollout["cache_geometry_verified"]
        assert rollout["verify_steps"] > 1
        assert rollout["first_draft_cache_rows"] == [
            prompt_len - visual_slots.numel() + draft.block_size
        ] * len(draft.layers)
    auto = measure_rollout(target, draft, adapter_for_model(target), prompt,
                           max_new_tokens=7, stop_ids=[], visual_tokens=visual_slots.numel())
    assert auto["token_exact"] and auto["cache_geometry_verified"]
    assert auto["first_draft_cache_rows"] == [
        prompt_len - visual_slots.numel() + draft.block_size
    ] * len(draft.layers)


@pytest.mark.parametrize("score_during_distillation", [False, True])
def test_pavb_cli_distills_visual_output_then_unfreezes_backbone(tmp_path, score_during_distillation):
    from transformers import Qwen3VLForConditionalGeneration

    from tests.test_branch_scoring import _tiny_model
    from tests.test_train_opd_gdn import _write_opd_inputs
    from vlm_dflash.cli import main
    from vlm_dflash.utils import read_jsonl

    config = _tiny_model().config
    config.text_config.num_hidden_layers = 5
    config.text_config.vocab_size = 65
    args = _write_opd_inputs(tmp_path, Qwen3VLForConditionalGeneration(config).eval(),
                            dtype="float32", draft_layers=2)
    source = torch.load(args[args.index("--checkpoint") + 1], weights_only=True)
    mapping = [2, 4]
    base = args + [
        "--objective", "reference_ce", "--set", "drafter.attention_backend=sdpa",
        "--teacher-hidden-capture", "selected", "--borrowed-visual-layers", *map(str, mapping),
        "--borrowed-visual-budget", "2", "--borrowed-anchor-execution", "packed",
        "--save-weights-only",
        "--reference-prefill-cache", str(tmp_path / "reference-cache"), "--reference-cache-final-hidden",
        "--visual-route-layers", "2", "4",
    ]
    assert main(base + ["--run-dir", str(tmp_path / "extract"), "--prepare-reference-prefill-cache"]) == 0
    distill = tmp_path / "bridge-distill"
    mode = "cross_head" if score_during_distillation else "per_head"
    score_flags = ["--pavb-visual-lse-bias", "--pavb-key-bridge"]
    assert main(base + ["--run-dir", str(distill), "--pavb-mode", mode,
                        "--pavb-trainable", "bridge", "--pavb-distill"] + (score_flags if score_during_distillation else [])) == 0
    checkpoint = distill / "train" / "ckpt_final.pt"
    payload = torch.load(checkpoint, weights_only=True)
    assert payload["draft_config"]["dflash_config"]["pavb"]["target_layer_ids"] == mapping
    assert payload["on_policy_training"]["pavb"]["distill"]
    for name, weight in source["model"].items():
        torch.testing.assert_close(payload["model"][name], weight, rtol=0, atol=0)
    if score_during_distillation:
        prefix = "layers.1.self_attn.pavb."
        assert {name[len(prefix):] for name in payload["model"] if name.startswith(prefix)} == {
            "output_projection.weight", "visual_lse_bias", "key_bridge",
        }
        assert torch.count_nonzero(payload["model"][prefix + "visual_lse_bias"]) > 0
        assert torch.count_nonzero(payload["model"][prefix + "key_bridge"][..., 1]) > 0
    else:
        assert any(not torch.equal(weight, torch.eye(weight.size(-1)).expand_as(weight))
                   for name, weight in payload["model"].items() if name.endswith(".pavb.head_matrix"))
    journal = read_jsonl(distill / "train" / "train_log.jsonl")
    assert all(row["pavb_visual_mse"] > 0 for update in journal for row in update["micro_batches"])

    finetune = tmp_path / "bridge-ce"
    base[base.index("--checkpoint") + 1] = str(checkpoint)
    assert main(base + ["--run-dir", str(finetune), "--reference-kl-weight", "0.3"]
                + ([] if score_during_distillation else score_flags)) == 0
    final = torch.load(finetune / "train" / "ckpt_final.pt", weights_only=True)
    assert final["on_policy_training"]["pavb"]["trainable"] == "all"
    assert final["draft_config"]["dflash_config"]["pavb"]["visual_lse_bias"]
    assert final["draft_config"]["dflash_config"]["pavb"]["key_bridge"]
    assert final["on_policy_training"]["reference_kl_weight"] == 0.3
    assert any(not torch.equal(final["model"][name], payload["model"][name]) for name in source["model"])


def test_chunked_reference_ce_and_kl_matches_dense_loss_and_gradient():
    from torch.nn import functional as F

    from vlm_dflash.dflash.on_policy import reference_ce_objective

    torch.manual_seed(372)
    head = nn.Linear(8, 21, bias=False).requires_grad_(False)
    student = torch.randn(7, 8, requires_grad=True)
    teacher = torch.randn_like(student, requires_grad=True)
    labels = torch.arange(7)
    actual = reference_ce_objective(head, student, labels, chunk_rows=3, teacher_states=teacher, kl_weight=0.3)
    logits = head(student)
    expected = F.cross_entropy(logits, labels) + 0.3 * F.kl_div(
        logits.log_softmax(-1), head(teacher.detach()).log_softmax(-1), reduction="batchmean", log_target=True,
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, student)[0], torch.autograd.grad(expected, student)[0],
    )
    assert teacher.grad is None
