from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.test_shared_visual_proposer import tiny_draft


def _metadata(table, seq_lens, row_starts):
    starts = torch.tensor(row_starts, dtype=torch.int32)
    return SimpleNamespace(
        num_reqs=len(seq_lens), num_actual_tokens=row_starts[-1],
        query_start_loc_cpu=starts, seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=table.device),
        block_table_tensor=table,
    )


def _owner(table):
    return SimpleNamespace(
        block_size=16, blocks_per_kv_block=1, pcp_world_size=1, dcp_world_size=1,
        get_device_tensor=lambda count: table[:count],
    )


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_worker_compacts_text_and_uses_only_committed_rows_across_batch_reorder(device):
    from vlm_dflash.serving.vllm_visual_worker import CompactTextDraft

    draft = tiny_draft().to(device).eval()
    embedding = nn.Embedding(draft.config.vocab_size, draft.config.hidden_size, device=device)
    head = nn.Linear(draft.config.hidden_size, draft.config.vocab_size, device=device)
    core = CompactTextDraft(draft, embedding, head, image_token_id=5, visual_budget=2)
    table = torch.tensor([[2], [3]], dtype=torch.int32, device=device)
    pools = [torch.randn(2, 4, 16, 2, 8, device=device) for _ in draft.layers]
    prompt_a, prompt_b = [1, 5, 5, 2], [3, 5, 4]
    prompts = {"a": prompt_a, "b": prompt_b}
    hidden = torch.randn(7, draft.fc.in_features, device=device)
    mrope = torch.tensor([0, 2, 4, 5, 0, 1, 2], device=device).expand(3, -1)
    result = core.propose(
        ["a", "b"], prompts, [6, 7],
        _metadata(table, [4, 3], [0, 4, 7]), _owner(table), pools, mrope, hidden,
    )
    assert result.shape == (2, draft.block_size - 1)
    assert core.cache_lengths() == {"a": 2, "b": 2}

    # b accepts only its anchor and a accepts its anchor and its first draft.
    # Rejected features must never enter compact text K/V.
    table.copy_(table.flip(0))
    suffix = torch.randn(6, draft.fc.in_features, device=device)
    suffix[1:3] = torch.nan
    suffix[5] = torch.nan
    result = core.propose(
        ["b", "a"], {"a": prompt_a, "b": prompt_b}, [8, 9],
        _metadata(table, [6, 7], [0, 3, 6]), _owner(table), pools,
        torch.tensor([3, 4, 5, 6, 7, 8], device=device).expand(3, -1), suffix,
        num_rejected_tokens=torch.tensor([2, 1]),
    )
    assert core.cache_lengths() == {"a": 4, "b": 3}

    # The same committed prefixes, replayed from scratch in the new request
    # order, should produce the same proposals as the compact cached variant.
    reference = CompactTextDraft(draft, embedding, head, image_token_id=5, visual_budget=2)
    expected = reference.propose(
        ["b", "a"], prompts, [8, 9], _metadata(table, [4, 6], [0, 4, 10]),
        _owner(table), pools,
        torch.tensor([0, 1, 2, 3, 0, 2, 4, 5, 6, 7], device=device).expand(3, -1),
        torch.cat((hidden[4:], suffix[:1], hidden[:4], suffix[3:5])),
    )
    assert torch.equal(result, expected)
    assert core.cache_stats()["peak_private_text_rows_at_proposal_boundary"] == 7
    core.release(["a"])
    assert core.cache_lengths() == {"b": 3}


def test_worker_detects_missing_prefix_and_handles_reprefill_from_zero():
    from vlm_dflash.serving.vllm_visual_worker import CompactTextDraft

    draft = tiny_draft().eval()
    embedding = nn.Embedding(draft.config.vocab_size, draft.config.hidden_size)
    head = nn.Linear(draft.config.hidden_size, draft.config.vocab_size)
    core = CompactTextDraft(draft, embedding, head, image_token_id=5, visual_budget=1)
    table = torch.tensor([[2]], dtype=torch.int32)
    pools = [torch.randn(2, 3, 16, 2, 8) for _ in draft.layers]
    positions = torch.arange(4).expand(3, -1)
    hidden = torch.randn(4, draft.fc.in_features)
    with pytest.raises(ValueError, match="missing"):
        core.propose(
            ["a"], {"a": [1, 5, 2, 3]}, [6],
            _metadata(table, [4], [0, 2]), _owner(table), pools, positions[:, 2:], hidden[2:],
        )
    core.propose(
        ["a"], {"a": [1, 5, 2, 3]}, [6],
        _metadata(table, [4], [0, 4]), _owner(table), pools, positions, hidden,
    )
    assert core.cache_lengths() == {"a": 3}
    core.propose(
        ["b"], {"b": [5, 2]}, [6],
        _metadata(table, [2], [0, 2]), _owner(table), pools, positions[:, :2], hidden[:2],
    )
    assert core.cache_lengths() == {"b": 1}


def test_worker_releases_empty_prefill_storage_and_resumes_chunked_video_prompt():
    from vlm_dflash.serving.vllm_visual_worker import CompactTextDraft

    draft = tiny_draft().eval()
    embedding = nn.Embedding(draft.config.vocab_size, draft.config.hidden_size)
    head = nn.Linear(draft.config.hidden_size, draft.config.vocab_size)
    core = CompactTextDraft(draft, embedding, head, image_token_id=5, video_token_id=6, visual_budget=2)
    table = torch.tensor([[2]], dtype=torch.int32)
    pools = [torch.randn(2, 3, 16, 2, 8) for _ in draft.layers]
    prompt = {"a": [5, 6, 6, 7]}
    positions = torch.arange(4).expand(3, -1)
    hidden = torch.randn(4, draft.fc.in_features)
    core.propose(["a"], prompt, [7], _metadata(table, [3], [0, 3]), _owner(table), pools,
                 positions[:, :3], hidden[:3])
    assert core.cache_stats()["private_kv_storage_bytes"] == 0
    proposals = core.propose(["a"], prompt, [8], _metadata(table, [4], [0, 1]), _owner(table), pools,
                             positions[:, 3:], hidden[3:])
    expected = CompactTextDraft(draft, embedding, head, image_token_id=5, video_token_id=6, visual_budget=2)
    assert torch.equal(proposals, expected.propose(
        ["a"], prompt, [8], _metadata(table, [4], [0, 4]), _owner(table), pools, positions, hidden,
    ))
    assert core.cache_lengths() == {"a": 1}
    assert core.cache_stats()["committed_visual_rows"] == 3


def test_native_dispatch_manifest_seals_checkpoint_without_rewriting_weights(tmp_path, monkeypatch):
    from vlm_dflash.serving.vllm_visual_worker import prepare, register
    from vlm_dflash.utils import read_json, sha256_file

    monkeypatch.delenv("VELADRAFT_VLLM_VISUAL", raising=False)
    register()
    original = tmp_path / "original.pt"
    draft = tiny_draft()
    torch.save({
        "format": "vlm-dflash-ckpt-v1", "algorithm": "dflash", "draft_config": draft.config.to_dict(),
        "model": draft.state_dict(),
    }, original)
    checksum = sha256_file(original)
    dispatch = tmp_path / "dispatch"
    prepare(original, dispatch, [2, 0], 12)
    parsed = read_json(dispatch / "config.json")
    assert parsed["architectures"] == ["DFlashDraftModel"]
    assert parsed["dflash_config"]["vela_native_visual"] == {
        "checkpoint": str(original.resolve()), "checkpoint_sha256": checksum,
        "target_layers": [2, 0], "visual_budget": 12, "representation": "borrowed",
    }
    assert sha256_file(original) == checksum


def test_worker_degrades_only_the_request_missing_a_prefix():
    from vlm_dflash.serving.vllm_visual_worker import CompactTextDraft

    draft = tiny_draft().eval()
    embedding = nn.Embedding(draft.config.vocab_size, draft.config.hidden_size)
    head = nn.Linear(draft.config.hidden_size, draft.config.vocab_size)
    core = CompactTextDraft(draft, embedding, head, image_token_id=5, visual_budget=1)
    table = torch.tensor([[2], [3]], dtype=torch.int32)
    pools = [torch.randn(2, 4, 16, 2, 8) for _ in draft.layers]
    output = core.propose(
        ["skipped", "fresh"], {"skipped": [1, 5, 2, 3], "fresh": [3, 5, 1]}, [7, 8],
        _metadata(table, [5, 3], [0, 1, 4]), _owner(table), pools,
        torch.arange(4).expand(3, -1), torch.randn(4, draft.fc.in_features),
        skip_missing_prefix=True,
    )
    assert output[0] == [] and len(output[1]) == draft.block_size - 1
    assert core.cache_lengths() == {"fresh": 2}
    assert core.cache_stats()["skipped_missing_prefix"] == 1


def test_native_media_ranges_and_rope_delta_take_precedence_over_token_values():
    from vlm_dflash.serving.vllm_visual_worker import CompactTextDraft, _visual_rows_from_prompt

    draft = tiny_draft().eval()
    embedding = nn.Embedding(draft.config.vocab_size, draft.config.hidden_size)
    head = nn.Linear(draft.config.hidden_size, draft.config.vocab_size)
    core = CompactTextDraft(draft, embedding, head, image_token_id=5, visual_budget=2)
    feature = SimpleNamespace(mm_position=SimpleNamespace(extract_embeds_range=lambda: [(2, 2)]))
    prompt = SimpleNamespace(mm_features=[feature], prompt_token_ids=[5, 1, 5, 2])
    visual = _visual_rows_from_prompt(prompt)
    assert visual == (2,)
    table = torch.tensor([[2]], dtype=torch.int32)
    pools = [torch.randn(2, 3, 16, 2, 8) for _ in draft.layers]
    positions = torch.arange(4).repeat(3, 1)
    received = []

    def capture(module, inputs, kwargs):
        received.append(kwargs["multimodal_position_ids"])

    hook = draft.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        core.propose(
            ["a"], {"a": prompt.prompt_token_ids}, [7], _metadata(table, [4], [0, 4]), _owner(table), pools,
            positions, torch.randn(4, draft.fc.in_features), visual_rows={"a": visual}, mrope_deltas={"a": 3},
        )
    finally:
        hook.remove()
    assert core.cache_lengths() == {"a": 3}
    assert core.cache_stats()["committed_visual_rows"] == 1
    assert torch.equal(received[0][:, 0, -4:], torch.arange(7, 11).expand(3, -1))


def test_projected_native_ablation_uses_the_same_dflash_with_private_visual_rows():
    from vlm_dflash.serving.vllm_visual_worker import CompactTextDraft

    draft = tiny_draft().eval()
    embedding = nn.Embedding(draft.config.vocab_size, draft.config.hidden_size)
    head = nn.Linear(draft.config.hidden_size, draft.config.vocab_size)
    core = CompactTextDraft(draft, embedding, head, image_token_id=5, visual_budget=2, borrow_visual=False)
    table = torch.tensor([[2]], dtype=torch.int32)
    context = torch.randn(4, draft.fc.in_features)
    output = core.propose(
        ["a"], {"a": [1, 5, 5, 2]}, [7], _metadata(table, [4], [0, 4]), _owner(table), [],
        torch.arange(4).expand(3, -1), context,
    )
    positions = torch.arange(4 + draft.block_size).unsqueeze(0)
    noise = torch.full((1, draft.block_size), draft.mask_token_id)
    noise[0, 0] = 7
    with torch.inference_mode():
        expected = draft(
            position_ids=positions, multimodal_position_ids=positions.unsqueeze(0).expand(3, -1, -1),
            noise_embedding=embedding(noise), target_hidden=context.unsqueeze(0),
        )
        expected = head(expected[:, 1:]).argmax(-1)
    assert torch.equal(output, expected)
    assert core.cache_lengths() == {"a": 4}
    assert core.cache_stats()["private_visual_kv_bytes"] > 0
