"""Exercise multimodal prefix reuse without requiring a serving engine."""

from types import SimpleNamespace as NS

import torch
import pytest

from tests.test_sglang_worker import _Draft, _Request, _batch, _hidden, _target_runner
from vlm_dflash.serving._sglang_prefix_cache import _VelaPrefixCache, prepare_prefix_match, retain_admitted_prefix
from vlm_dflash.serving._sglang_visual_route import NativeVisualRouter, VisualRoute
from vlm_dflash.serving.sglang_worker import _AcceptedTextKV


def _request(row, suffix, *, label=b"x" * 32, salt="reader"):
    request = _Request(row, 32769 + len(suffix))
    request.origin_input_ids = [2] + [-42] * 32768 + suffix
    request.output_ids = []
    request.cache_salt = salt
    request.extra_key = None
    span = NS(is_image=lambda: False, is_video=lambda: True, offsets=[(1, 32768)], identity=label)
    text_pos = torch.arange(len(request.origin_input_ids))
    request.multimodal_inputs = NS(
        mm_items=[span], mrope_positions=text_pos.repeat(3, 1), mrope_position_delta=torch.tensor([[-4]]),
    )
    return request


@pytest.mark.parametrize("static", [False, True])
@pytest.mark.parametrize("shared", [32768, 32770])
def test_shared_video_prefix_restores_leased_text_and_reroutes_new_question(static, shared):
    cache = _AcceptedTextKV(
        _Draft(), prefix_cache=_VelaPrefixCache(4, 2**24, static_route=static), pool_capacity=32,
    )
    first = _request(1, [7, 8, 9])
    second = _request(2, [7, 18, 19, 20])
    for request in (first, second):
        assert cache.prefix_cache.prepare_request(request)
    route = VisualRoute.parse("page-summary:16:0:32:8:0.8")
    router = NativeVisualRouter(route, 0, static_route=static)
    router.scale = 1.0
    runner = _target_runner()
    size = 32784
    keys = torch.zeros(size + 1, 1, 2, dtype=torch.float64)
    keys[3:16387, 0, 0] = 1
    keys[16387:32771, 0, 0] = -1
    pool = runner.token_to_kv_pool
    pool.page_size, pool.size = 1, size
    pool.get_kv_buffer = lambda layer: (keys, keys)
    table = torch.arange(2, size + 2).repeat(4, 1)
    runner.req_to_token_pool.req_to_token = table

    original = _batch([first], [len(first.origin_input_ids)], prefixes=[0])
    plan = cache.prefill_capture(original)
    cache.prefill(original, _hidden([1, 7, 8, 9]), plan.native_rows, capture=plan)
    first_entry = cache.requests[first]
    router.prefill_page_summaries(runner, original, [first_entry], [torch.tensor([[1.0, 0.0]])])
    first_route = first_entry.page_route
    cache.remember_prefix(first, first_entry)
    if static:
        router.commit_page_queries([first_entry], torch.tensor([[[-1.0, 0.0]]]), [1])
    old_chunk = first_entry.chunks[0]
    cache.release_finished(first.rid)
    assert cache.prefix_cache.match(second, shared, page_size=1)[0] == shared

    warm = _batch([second], [len(second.origin_input_ids)], prefixes=[shared])
    suffix_text = [7, 18, 19, 20] if shared == 32768 else [18, 19, 20]
    retained_rows = 1 if shared == 32768 else 2
    plan = cache.prefill_capture(warm)
    cache.prefill(warm, _hidden(suffix_text), plan.native_rows, capture=plan)
    restored = cache.requests[second]
    assert restored.visual_positions is first_entry.visual_positions and restored.rope_delta == -4
    assert torch.equal(restored.chunks[0], old_chunk[:, :, :retained_rows])
    assert restored.lease_owners[0] is old_chunk
    assert cache.pool.slot_ids(restored.chunks, lease_owners=restored.lease_owners)[:retained_rows] == list(range(retained_rows))
    with pytest.raises(ValueError, match="live parent"):
        cache.pool.slot_ids(restored.chunks)
    assert restored.page_route.selection is first_route.selection
    assert restored.page_route is not first_route
    assert cache.draft.projected_inputs == [[1, 7, 8, 9], suffix_text]
    router.prefill_page_summaries(runner, warm, [restored], [torch.tensor([[-1.0, 0.0]])])
    assert router.summary_builds == 1
    selected = router.select_batch(runner, warm, [restored])[0]
    assert not restored.page_route.needs_prefill_query
    if static:
        assert torch.equal(selected, first_route.selected)
        assert router.calls == 1
    else:
        assert not torch.equal(selected, first_route.selected)
        assert torch.equal(restored.page_route.reference_query, torch.tensor([[-1.0, 0.0]]))


def test_mismatched_media_and_namespace_fail_closed_without_allocating_draft_rows():
    cache = _AcceptedTextKV(_Draft(), prefix_cache=_VelaPrefixCache(1, 2**24))
    first = _request(1, [7, 8, 9])
    assert cache.prefix_cache.prepare_request(first)
    batch = _batch([first], [len(first.origin_input_ids)], prefixes=[0])
    plan = cache.prefill_capture(batch)
    cache.prefill(batch, _hidden([1, 7, 8, 9]), plan.native_rows, capture=plan)
    cache.remember_prefix(first, cache.requests[first])
    shifted = _request(4, [7, 18])
    shifted.multimodal_inputs.mrope_position_delta = torch.tensor([[-5]])
    for other in (_request(2, [7, 18], label=b"y" * 32), _request(3, [7, 18], salt="other"), shifted):
        assert cache.prefix_cache.prepare_request(other)
        assert cache.prefix_cache.match(other, 32770, page_size=1) == (0, None)
        assert other not in cache.requests


def test_native_skip_insert_cannot_overwrite_shared_draft_prefix():
    accepted = _AcceptedTextKV(_Draft(), prefix_cache=_VelaPrefixCache(2, 2**24))
    first, overridden = _request(1, [7, 8, 9]), _request(2, [7, 8, 9])
    for request, hidden in ((first, [1, 7, 8, 9]), (overridden, [2, 6, 7, 8])):
        batch = _batch([request], [len(request.origin_input_ids)], prefixes=[0])
        plan = accepted.prefill_capture(batch)
        accepted.prefill(batch, _hidden(hidden), plan.native_rows, capture=plan)
        accepted.prefix_cache.prepare_request(request)
        if request is overridden:
            # Native allocators can set this after the first side-cache probe.
            request.skip_radix_cache_insert = True
        accepted.remember_prefix(request, accepted.requests[request])
    length, remembered = accepted.prefix_cache.match(first, 32770, page_size=1)
    assert length == 32770
    assert remembered.chunks[0] is accepted.requests[first].chunks[0]
    assert accepted.prefix_cache.match(overridden, 32770, page_size=1) == (0, None)


def _native_prefix(length):
    def plan(request, tree):
        request.prefix_len = length
        request.full_untruncated_fill_ids = request.origin_input_ids
        request.kv.cache_protected_len = length

    return plan


def _admit(adder, request, *, accepted):
    if accepted:
        adder.can_run_list.append(request)
    return accepted


def _rematch(request, tree, tokens, *, max_prefix_len):
    assert tokens is request.full_untruncated_fill_ids
    request.prefix_len = max_prefix_len


def test_cache_miss_is_rematched_before_admission_and_prefills_cold():
    cache = _AcceptedTextKV(_Draft(), prefix_cache=_VelaPrefixCache(2, 2**24))
    request = _request(1, [7, 8, 9])
    tree = NS(page_size=16)
    prepare_prefix_match(cache.prefix_cache, _native_prefix(32768), request, tree, (), {}, _rematch)
    assert request.prefix_len == request.kv.cache_protected_len == 0
    assert request._vela_prefix_restore is None
    batch = _batch([request], [len(request.origin_input_ids)], prefixes=[request.prefix_len])
    plan = cache.prefill_capture(batch)
    cache.prefill(batch, _hidden([1, 7, 8, 9]), plan.native_rows, capture=plan)
    assert cache.requests[request].text_tokens == 4
    assert cache.prefix_cache.stats()["prefix_cache_misses"] == 1


def test_sibling_questions_can_restore_the_common_page_aligned_video_prefix():
    cache = _AcceptedTextKV(_Draft(), prefix_cache=_VelaPrefixCache(1, 2**24))
    first = _request(1, [7] * 16 + [8] * 31)
    other = _request(2, [7] * 16 + [9] * 47)
    original = _batch([first], [len(first.origin_input_ids)], prefixes=[0])
    plan = cache.prefill_capture(original)
    cache.prefill(original, _hidden([2, *first.origin_input_ids[32769:]]), plan.native_rows, capture=plan)
    cache.remember_prefix(first, cache.requests[first])
    saved_chunk, = cache.requests[first].chunks
    cache.release_finished(first.rid)

    tree = NS(page_size=16)
    prepare_prefix_match(cache.prefix_cache, _native_prefix(32800), other, tree, (), {}, _rematch)
    assert other.prefix_len == other.kv.cache_protected_len == 32784
    assert retain_admitted_prefix(_admit, NS(can_run_list=[]), other, accepted=True)
    warm = _batch([other], [len(other.origin_input_ids)], prefixes=[other.prefix_len])
    suffix = other.origin_input_ids[other.prefix_len:]
    cache.prefill(warm, _hidden(suffix), len(suffix))
    assert torch.equal(cache.requests[other].chunks[0], saved_chunk[:, :, :16])
    assert cache.prefix_cache.hits == 1

    changed_video_token = _request(3, [7] * 16 + [9] * 47)
    changed_video_token.origin_input_ids[32000] = -43
    assert cache.prefix_cache.match(changed_video_token, 32800, page_size=16) == (0, None)


def test_admitted_ticket_survives_eviction_and_rejected_ticket_releases_probe():
    cache = _AcceptedTextKV(_Draft(), prefix_cache=_VelaPrefixCache(1, 2**24))
    first = _request(1, [7, 8, 9])
    batch = _batch([first], [len(first.origin_input_ids)], prefixes=[0])
    plan = cache.prefill_capture(batch)
    cache.prefill(batch, _hidden([1, 7, 8, 9]), plan.native_rows, capture=plan)
    cache.remember_prefix(first, cache.requests[first])
    current, rejected = _request(2, [7, 19]), _request(3, [8, 20])
    tree = NS(page_size=1)
    adder = NS(can_run_list=[])
    for request, accepted in ((current, True), (rejected, False)):
        prepare_prefix_match(cache.prefix_cache, _native_prefix(32769), request, tree, (), {}, _rematch)
        assert retain_admitted_prefix(_admit, adder, request, accepted=accepted) is accepted
        assert request._vela_prefix_restore is None
        assert (request._vela_adopted_prefix is not None) is accepted
    cache.prefix_cache.clear()
    assert cache.prefix_cache.stats()["prefix_cache_entries"] == 0
    warm = _batch([current], [len(current.origin_input_ids)], prefixes=[32769])
    cache.prefill(warm, _hidden([7, 19]), 2)
    assert cache.requests[current].text_tokens == 3
    assert current._vela_adopted_prefix is None
