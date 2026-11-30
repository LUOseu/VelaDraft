"""Representative native cache layouts, without importing either GPU runtime."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F


def _vllm_batch(table, lengths):
    metadata = SimpleNamespace(block_table=table, seq_lens=lengths)
    owner = SimpleNamespace(
        block_size=16,
        blocks_per_kv_block=2,
        pcp_world_size=1,
        dcp_world_size=1,
        get_device_tensor=lambda count: table[:count],
    )
    return metadata, owner


def _sglang_batch(table, request_rows, lengths, storage, layout):
    calls = []

    def get_kv_buffer(layer_id):
        calls.append(layer_id)
        return storage[layer_id - 7]

    req_pool = SimpleNamespace(req_to_token=table)
    translator = SimpleNamespace(req_to_token=table, needs_read_translate=False)
    target_runner = SimpleNamespace(
        is_draft_worker=False,
        req_to_token_pool=req_pool,
        kv_index_translator=translator,
        token_to_kv_pool=SimpleNamespace(
            page_size=4,
            size=20,
            start_layer=7,
            layer_num=len(storage),
            dtype=torch.float64,
            store_dtype=torch.float64,
            kv_cache_layout=layout,
            is_quantized_kv_cache=False,
            get_kv_buffer=get_kv_buffer,
        ),
    )
    return (
        target_runner,
        SimpleNamespace(req_pool_indices=request_rows, seq_lens=lengths),
        calls,
    )


def _compare_with_gathered(round_cache, expected_slots):
    batch = expected_slots.shape[0]
    assert torch.equal(round_cache.slots, expected_slots)
    rng = torch.Generator().manual_seed(109)
    query = torch.randn((batch, 4, 2, 4), generator=rng, dtype=torch.float64)
    local_k = torch.randn((batch, 1, 2, 4), generator=rng, dtype=query.dtype)
    local_v = torch.randn(local_k.shape, generator=rng, dtype=query.dtype)
    mask = torch.tensor([[True, False], [True, True]]).expand(batch, -1, -1)
    for layer_idx, (key, value) in enumerate(round_cache.pages):
        result = round_cache.attend(
            layer_idx, query, local_k, local_v, 0.43, local_visibility=mask
        )
        expected = []
        for row, slots in enumerate(expected_slots):
            slots = slots[slots >= 0]
            page, offset = slots // key.size(1), slots % key.size(1)
            k = torch.cat(
                (
                    key[page, offset].transpose(0, 1).repeat_interleave(2, dim=0),
                    local_k[row].repeat_interleave(4, dim=0),
                ),
                dim=1,
            )
            v = torch.cat(
                (
                    value[page, offset].transpose(0, 1).repeat_interleave(2, dim=0),
                    local_v[row].repeat_interleave(4, dim=0),
                ),
                dim=1,
            )
            visible = torch.cat(
                (torch.ones(2, len(slots), dtype=torch.bool), mask[row]), dim=1
            )
            expected.append(
                F.scaled_dot_product_attention(
                    query[row], k, v, attn_mask=visible, scale=0.43
                )
            )
        torch.testing.assert_close(
            result, torch.stack(expected), rtol=1e-12, atol=1e-12
        )


def test_resolved_round_keeps_slot_order_without_layer_validation(monkeypatch):
    from vlm_dflash.serving.native_visual_kv import borrow_sglang_visual_round
    from vlm_dflash.serving import shared_visual_kv

    layers = tuple((torch.randn(24, 2, 4, dtype=torch.float64),) * 2 for _ in range(2))
    table = torch.tensor([[0, 0, 0, 0], [9, 5, 9, 20]])
    lengths = torch.tensor([4])
    runner, batch, _ = _sglang_batch(table, torch.tensor([1]), lengths, layers, "nhd")
    bound = borrow_sglang_visual_round(
        runner, batch, (7, 8), torch.tensor([[2, 1, 0, 3]]),
        committed_lens=lengths, anchor_positions=lengths,
    )

    def unexpected_validation(*_args):
        pytest.fail("resolved slots were validated in a draft attention layer")

    monkeypatch.setattr(shared_visual_kv, "_valid_requests", unexpected_validation)
    _compare_with_gathered(bound, torch.tensor([[9, 5, -1, 20]]))


def test_visual_proposer_retains_runner_when_upstream_only_accepts_it():
    from vlm_dflash.serving.vllm_visual_worker import _MARKER, _VisualDFlashMixin

    class Upstream:
        def __init__(self, config, device, runner=None):
            self.compilation_config = config.compilation_config

    class Proposer(_VisualDFlashMixin, Upstream):
        pass

    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(dflash_config={_MARKER: {}})),
            disable_padded_drafter_batch=False,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
                                        use_ubatching=False),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_vl"), quantization=None),
        compilation_config=SimpleNamespace(static_forward_context={"target": SimpleNamespace(kv_cache="pages")}),
    )
    request = SimpleNamespace(prompt_token_ids=[1, 2], mm_features=[], mrope_position_delta=0)
    runner = SimpleNamespace(input_batch=SimpleNamespace(req_ids=["live"], block_table=["owner"]),
                             requests={"live": request})
    proposer = Proposer(config, torch.device("cuda"), runner=runner)
    proposer.kv_cache_gid = 0
    proposer._visual_layer_names = ["target"]
    proposer._visual_draft = SimpleNamespace(propose=lambda *args, **kwargs: (args[0], args[4], args[5]))
    observed = proposer.propose(None, None, None, None, None, None, SimpleNamespace(all_greedy=True))
    assert observed == (["live"], "owner", ["pages"])


@pytest.mark.parametrize("borrow_visual", [False, True])
@pytest.mark.parametrize("forward_width", [1, 2, 3])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_vllm_draft_batches_keep_native_order_and_empty_rows(borrow_visual, forward_width, device):
    from tests.test_shared_visual_proposer import tiny_draft
    from tests.test_vllm_visual_worker import _metadata, _owner
    from vlm_dflash.serving.vllm_visual_worker import CompactTextDraft

    draft = tiny_draft().to(device)
    embed = torch.nn.Embedding(draft.config.vocab_size, draft.config.hidden_size).to(device)
    head = torch.nn.Linear(draft.config.hidden_size, draft.config.vocab_size).to(device)
    # Let the request context distinguish the scores in this untrained fixture.
    with torch.no_grad():
        embed.weight[draft.mask_token_id].zero_()
    calls = []
    scored = []
    reference_scored = []

    def score(hidden):
        calls.append(hidden.size(0))
        scored.append(hidden)
        return head(hidden)

    def reference_score(hidden):
        reference_scored.append(hidden)
        return head(hidden)

    options = {"image_token_id": 5, "visual_budget": 2, "borrow_visual": borrow_visual}
    single = CompactTextDraft(draft, embed, reference_score, **options)
    batched = CompactTextDraft(
        draft, embed, score, draft_head_batch_size=2, draft_forward_batch_size=forward_width,
        max_model_len=11, **options,
    )
    prompts = {"a": [1, 5, 2], "b": [3, 5, 4, 8], "c": [5, 9], "missing": [4, 5, 2], "empty": [6]}
    pages = {req: idx for idx, req in enumerate(prompts, start=2)}
    pools = [torch.randn(2, 7, 16, 2, 8).to(device) for _ in draft.layers]
    group_rows = {1: [1, 1, 1], 2: [2, 1], 3: [3]}[forward_width]
    # The projected prefill's three-way padding would require 12 rows.
    initial_groups = [2, 1] if forward_width == 3 and not borrow_visual else group_rows

    def compare(order, lengths, starts, positions, anchors, rejected=None, *, expected_groups=group_rows):
        table = torch.tensor([[pages[req]] for req in order], dtype=torch.int32, device=device)
        positions = torch.tensor(positions).repeat(3, 1) + torch.arange(3)[:, None]
        hidden = torch.randn(starts[-1], draft.fc.in_features)
        if rejected is not None:
            for stop, count in zip(starts[1:], rejected.tolist(), strict=True):
                hidden[stop - count:stop] = torch.nan
        args = (
            order, prompts, anchors, _metadata(table, lengths, starts), _owner(table), pools,
            positions.to(device), hidden.to(device),
        )
        kwargs = {
            "num_rejected_tokens": rejected, "skip_missing_prefix": True,
            "mrope_deltas": {"a": None, "b": 1, "c": -1, "missing": None, "empty": None},
        }
        expected = single.propose(*args, **kwargs)
        forward_rows = []
        hook = draft.register_forward_pre_hook(
            lambda module, args, kwargs: forward_rows.append(kwargs["noise_embedding"].size(0)), with_kwargs=True,
        )
        try:
            actual = batched.propose(*args, **kwargs)
        finally:
            hook.remove()
        if isinstance(expected, torch.Tensor):
            assert torch.equal(actual, expected)
        else:
            assert actual == expected
        assert forward_rows == expected_groups
        torch.testing.assert_close(torch.cat(scored), torch.cat(reference_scored), rtol=2e-5, atol=2e-6)
        scored.clear()
        reference_scored.clear()
        assert batched.cache_lengths() == single.cache_lengths()
        for req in single._states:
            expected_state, actual_state = single._states[req], batched._states[req]
            assert actual_state.prefix == expected_state.prefix
            for left, right in zip(actual_state.cache.layers, expected_state.cache.layers, strict=True):
                torch.testing.assert_close(left.keys, right.keys, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(left.values, right.values, rtol=1e-5, atol=1e-6)
        return actual

    compare(
        ["a", "b", "c"], [3, 4, 2], [0, 3, 7, 9],
        [0, 1, 2, 0, 1, 2, 3, 0, 1], [6, 7, 8],
        expected_groups=initial_groups,
    )
    result = compare(
        ["c", "missing", "a", "empty", "b"], [4, 4, 5, 1, 5], [0, 2, 3, 5, 6, 7],
        [2, 3, 3, 3, 4, 0, 4], [9, 10, 11, -1, 12], torch.tensor([1, 0, 0, 1, 0]),
    )
    assert result[1] == result[3] == []
    assert len({tuple(result[i]) for i in (0, 2, 4)}) == 3
    # Re-prefill c with only a borrowed visual row while b rolls back its cache.
    compare(["c", "b", "a"], [1, 5, 7], [0, 1, 3, 5], [0, 3, 4, 5, 6], [8, 12, 11], torch.tensor([0, 1, 1]))
    assert batched.cache_lengths() == ({"a": 5, "b": 3, "c": 0, "empty": 0} if borrow_visual
                                       else {"a": 6, "b": 4, "c": 1, "empty": 0})
    rows = draft.block_size - 1
    assert calls == [2 * rows, rows] * 3
    stats = batched.cache_stats()
    assert stats["skipped_missing_prefix"] == 1
    assert stats["proposal_requests"] == 9
    assert stats["draft_head_batch_size"] == 2
    assert stats["draft_head_calls"] == 6
    assert stats["draft_head_max_rows_per_call"] == 2 * rows
    assert stats["draft_forward_batch_size"] == forward_width
    assert stats["draft_forward_calls"] == len(initial_groups) + 2 * len(group_rows)
    assert stats["draft_forward_max_rows_per_call"] == forward_width
    assert single.cache_stats()["draft_head_calls"] == 9
    assert single.cache_stats()["draft_head_max_rows_per_call"] == rows


def test_vllm_flash_layout_uses_current_group_rows_and_reserved_kernel_pages():
    from vlm_dflash.serving.native_visual_kv import borrow_vllm_v1_visual_round

    rng = torch.Generator().manual_seed(234)
    # A vLLM FlashAttention HND allocation retains its logical [2,P,page,H,D] tensor.
    cache = torch.randn((2, 9, 2, 16, 4), generator=rng, dtype=torch.float64).transpose(
        2, 3
    )
    table = torch.tensor([[4, 1, 6, 4, 7], [4, 5, 8, 0, 99]], dtype=torch.int32)
    metadata, owner = _vllm_batch(table, torch.tensor([69, 34], dtype=torch.int32))
    selections = torch.tensor(
        [
            [0, 3, 0, 16, 31, 32, 33, 48, 51, 64, -1, 999],
            [0, 16, 17, 31, 32, 33, 34, 47, 48, 64, -1, 999],
        ]
    )
    committed_lens = torch.tensor([67, 61], dtype=torch.int32)
    anchors = torch.tensor([52, 70])
    expected = torch.tensor(
        [
            [64, 67, -1, -1, -1, 96, 97, -1, -1, -1, -1, -1],
            [64, 80, 81, 95, 128, 129, -1, -1, -1, -1, -1, -1],
        ]
    )
    before = cache.clone(), table.clone()
    round_cache = borrow_vllm_v1_visual_round(
        [cache],
        metadata,
        owner,
        selections,
        committed_lens=committed_lens,
        anchor_positions=anchors,
    )
    for index, page_view in enumerate(round_cache.pages[0]):
        native = cache[index]
        assert (
            page_view.data_ptr() == native.data_ptr()
            and page_view.stride() == native.stride()
        )
    _compare_with_gathered(round_cache, expected)
    assert torch.equal(cache, before[0]) and torch.equal(table, before[1])

    # The next schedule reorders active rows in the same live table allocation.
    table.copy_(table.flip(0))
    metadata.seq_lens.copy_(metadata.seq_lens.flip(0))
    reordered = borrow_vllm_v1_visual_round(
        [cache],
        metadata,
        owner,
        selections.flip(0),
        committed_lens=committed_lens.flip(0),
        anchor_positions=anchors.flip(0),
    )
    _compare_with_gathered(reordered, expected.flip(0))
    # Only the request authorized for page 8 observes this verifier write.
    query = torch.zeros((2, 4, 1, 4), dtype=cache.dtype)
    empty = query[:, :1, :0]
    attended = reordered.attend(0, query, empty, empty)
    cache[1, 8].add_(30.0)
    updated = reordered.attend(0, query, empty, empty)
    assert (updated[0] > attended[0]).all()
    torch.testing.assert_close(updated[1], attended[1])


def test_vllm_rejects_foreign_group_and_context_parallel_table():
    from vlm_dflash.serving.native_visual_kv import borrow_vllm_v1_visual_round

    cache = torch.zeros((2, 3, 16, 2, 4))
    table = torch.tensor([[2]], dtype=torch.int32)
    metadata, owner = _vllm_batch(table, torch.tensor([1]))
    lengths = {"committed_lens": torch.tensor([1]), "anchor_positions": torch.tensor([1])}
    metadata.block_table = table.clone()
    with pytest.raises(ValueError, match="cache group"):
        borrow_vllm_v1_visual_round(
            [cache], metadata, owner, torch.tensor([[0]]), **lengths
        )
    metadata.block_table = table
    owner.dcp_world_size = 2
    with pytest.raises(ValueError, match="context parallel"):
        borrow_vllm_v1_visual_round(
            [cache], metadata, owner, torch.tensor([[0]]), **lengths
        )


@pytest.mark.parametrize("layout", ["nhd", "hnd"])
def test_sglang_direct_pool_preserves_token_aliases_and_request_lifetimes(layout):
    from vlm_dflash.serving.native_visual_kv import borrow_sglang_visual_round

    rng = torch.Generator().manual_seed(332)
    base = torch.randn((2, 2, 24, 2, 4), generator=rng, dtype=torch.float64)
    storage = (
        base
        if layout == "nhd"
        else base.view(2, 2, 6, 4, 2, 4).transpose(3, 4).contiguous()
    )
    # Real page zero and request row zero are reserved, even if populated.
    table = torch.tensor(
        [
            [12] * 9,
            [21] * 9,
            [8, 9, 9, 1, 0, 12, 13, 24, 18],
            [8, 16, 17, 5, 25, 7, 8, 15, 18],
        ],
        dtype=torch.int32,
    )
    req_rows = torch.tensor([3, 2, 0, -1, 4])
    batch_lens = torch.full((5,), 9, dtype=torch.int32)
    runner, batch, calls = _sglang_batch(table, req_rows, batch_lens, storage, layout)
    selections = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, -1, 2**40]]).repeat(5, 1)
    committed_lens = torch.tensor([7, 6, 9, 9, 9])
    anchors = torch.tensor([9, 5, 9, 9, 9])
    kwargs = {"committed_lens": committed_lens, "anchor_positions": anchors}
    expected = torch.tensor(
        [
            [8, 16, 17, 5, -1, 7, -1, -1, -1, -1, -1],
            [8, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            *[[-1] * 11] * 3,
        ]
    )
    before = storage.clone(), table.clone()
    round_cache = borrow_sglang_visual_round(
        runner, batch, [8, 7], selections, **kwargs
    )
    assert calls == [8, 7]
    for layer, (kp, vp) in zip((1, 0), round_cache.pages, strict=True):
        native_k, native_v = storage[layer]
        assert (
            kp.data_ptr() == native_k.data_ptr()
            and vp.data_ptr() == native_v.data_ptr()
        )
    _compare_with_gathered(round_cache, expected)
    assert torch.equal(storage, before[0]) and torch.equal(table, before[1])

    batch.req_pool_indices = req_rows.flip(0)
    permuted = borrow_sglang_visual_round(
        runner,
        batch,
        [8, 7],
        selections.flip(0),
        committed_lens=committed_lens.flip(0),
        anchor_positions=anchors.flip(0),
    )
    _compare_with_gathered(permuted, expected.flip(0))


def test_sglang_rejects_translated_or_quantized_kv_before_reading_layers():
    from vlm_dflash.serving.native_visual_kv import borrow_sglang_visual_round

    table = torch.zeros((2, 2), dtype=torch.int32)
    lens = torch.tensor([1])
    storage = torch.zeros((1, 2, 24, 2, 4), dtype=torch.float64)
    runner, batch, calls = _sglang_batch(table, torch.tensor([1]), lens, storage, "nhd")
    kwargs = {"committed_lens": lens, "anchor_positions": lens}
    runner.kv_index_translator.needs_read_translate = True
    with pytest.raises(ValueError, match="direct"):
        borrow_sglang_visual_round(runner, batch, [7], torch.tensor([[0]]), **kwargs)
    runner.kv_index_translator.needs_read_translate = False
    runner.token_to_kv_pool.is_quantized_kv_cache = True
    with pytest.raises(ValueError, match="dense"):
        borrow_sglang_visual_round(runner, batch, [7], torch.tensor([[0]]), **kwargs)
    assert not calls


def test_native_round_drives_the_existing_dflash_attention_hook():
    from transformers import Qwen3Config

    from vlm_dflash.dflash.draft_model import Qwen3DFlashDraftModel
    from vlm_dflash.serving.native_visual_kv import borrow_vllm_v1_visual_round

    config = Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        num_target_layers=1,
        block_size=3,
        dflash_config={"target_layer_ids": [0], "mask_token_id": 7},
    )
    config._attn_implementation = "sdpa"
    draft = Qwen3DFlashDraftModel(config).eval()
    cache = torch.ones((2, 3, 16, 2, 4))
    metadata, owner = _vllm_batch(
        torch.tensor([[2]], dtype=torch.int32), torch.tensor([2])
    )
    bound = borrow_vllm_v1_visual_round(
        [cache],
        metadata,
        owner,
        torch.tensor([[0]]),
        committed_lens=torch.tensor([2]),
        anchor_positions=torch.tensor([2]),
    )
    inputs = {
        "position_ids": torch.arange(5).unsqueeze(0),
        "noise_embedding": torch.randn(1, 3, 16),
        "target_hidden": torch.randn(1, 2, 16),
    }
    with torch.inference_mode():
        before = draft(**inputs, borrowed_visual_kv=bound)
        cache[1, 2, 0].fill_(10.0)
        after = draft(**inputs, borrowed_visual_kv=bound)
    assert before.shape == (1, 3, 16) and torch.isfinite(after).all()
    assert not torch.allclose(before, after)
    diagnostics = draft.layers[0].self_attn.last_attention_backend_info
    assert diagnostics["effective_backend"] == "shared_visual_cpu"


@pytest.mark.parametrize("runtime", ["vllm", "sglang"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Graph")
def test_native_bindings_replay_new_rows_and_cutoffs_in_cuda_graph(runtime):
    from vlm_dflash.serving.native_visual_kv import borrow_sglang_visual_round, borrow_vllm_v1_visual_round

    query = torch.zeros(2, 4, 2, 32, device="cuda")
    local = torch.zeros(2, 2, 1, 32, device="cuda")
    selections = torch.tensor([[0, 1], [0, 1]], device="cuda")
    lengths = torch.full((2,), 2, device="cuda")
    anchors = lengths.clone()
    if runtime == "vllm":
        cache = torch.zeros(2, 4, 16, 2, 32, device="cuda")
        cache[1, 2].fill_(2)
        cache[1, 3].fill_(4)
        table = torch.tensor([[2], [3]], dtype=torch.int32, device="cuda")
        metadata, owner = _vllm_batch(table, lengths)

        def bind():
            return borrow_vllm_v1_visual_round(
                [cache], metadata, owner, selections, committed_lens=lengths, anchor_positions=anchors,
            )

        def reorder():
            table.copy_(table.flip(0))
    else:
        storage = torch.zeros(1, 2, 24, 2, 32, device="cuda")
        storage[0, 1, 8:12].fill_(2)
        storage[0, 1, 12:16].fill_(4)
        table = torch.tensor([[0, 0], [8, 9], [12, 13]], dtype=torch.int32, device="cuda")
        request_ids = torch.tensor([1, 2], device="cuda")
        target, batch, _ = _sglang_batch(table, request_ids, lengths, storage, "nhd")
        target.token_to_kv_pool.dtype = target.token_to_kv_pool.store_dtype = storage.dtype

        def bind():
            return borrow_sglang_visual_round(
                target, batch, [7], selections, committed_lens=lengths, anchor_positions=anchors,
            )

        def reorder():
            request_ids.copy_(request_ids.flip(0))

    with torch.inference_mode():
        def run():
            return bind().attend(0, query, local, local)

        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = run()
        graph.replay()
        torch.testing.assert_close(result, torch.tensor([4/3, 8/3], device="cuda")[:, None, None, None].expand_as(result))
        reorder()
        anchors.copy_(torch.tensor([1, 0], device="cuda"))
        graph.replay()
        torch.testing.assert_close(result, torch.tensor([2., 0.], device="cuda")[:, None, None, None].expand_as(result))


def test_native_round_draft_with_ragged_text_matches_unpadded_requests():
    from tests.test_shared_visual_proposer import tiny_draft
    from vlm_dflash.serving.native_visual_kv import borrow_vllm_v1_visual_round

    draft = tiny_draft()
    cache = torch.randn(2, 4, 16, 2, 8)
    context = torch.randn(2, 3, draft.fc.in_features)
    noise = torch.randn(2, draft.block_size, draft.config.hidden_size)
    positions = torch.tensor([[0, 1, 2, 3, 4, 5, 6], [0, 0, 0, 1, 2, 3, 4]])
    table = torch.tensor([[2], [3]], dtype=torch.int32)
    lengths = torch.tensor([3, 1])
    metadata, owner = _vllm_batch(table, lengths)

    def run(target_hidden, noise_embedding, position_ids, bound):
        return draft(
            target_hidden=target_hidden, noise_embedding=noise_embedding, position_ids=position_ids,
            multimodal_position_ids=position_ids.unsqueeze(0).expand(3, -1, -1), borrowed_visual_kv=bound,
        )

    visibility = torch.ones((2, draft.block_size, context.size(1) + draft.block_size), dtype=torch.bool)
    visibility[1, :, 1:3] = False
    with torch.inference_mode():
        bound = borrow_vllm_v1_visual_round(
            [cache]*len(draft.layers), metadata, owner, torch.zeros((2, 1), dtype=torch.long),
            committed_lens=lengths, anchor_positions=lengths, local_visibility=visibility,
        )
        batched = run(context, noise, positions, bound)
        for i, length in enumerate(lengths.tolist()):
            solo_metadata, solo_owner = _vllm_batch(table[i:i+1], lengths[i:i+1])
            solo = borrow_vllm_v1_visual_round(
                [cache]*len(draft.layers), solo_metadata, solo_owner, torch.zeros((1, 1), dtype=torch.long),
                committed_lens=lengths[i:i+1], anchor_positions=lengths[i:i+1],
            )
            solo_positions = torch.cat((positions[i:i+1, :length], positions[i:i+1, -draft.block_size:]), dim=1)
            expected = run(context[i:i+1, :length], noise[i:i+1], solo_positions, solo)
            torch.testing.assert_close(batched[i:i+1], expected, rtol=1e-5, atol=1e-6)
