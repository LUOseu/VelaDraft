"""Native lifecycle fixtures for tokenizer-owned certificates."""

import asyncio
from hashlib import sha256
import pickle
import sys
import threading
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vlm_dflash.serving import _sglang_mm_identity as identity


def media(pixel=1, *, width=32, rope_shift=0, tail=3):
    positions = torch.arange(20 + tail, dtype=torch.long).expand(3, -1).clone()
    positions[0, 8] += rope_shift
    item = NS(
        feature=torch.full((4, 3), pixel, dtype=torch.uint8), precomputed_embeddings=None,
        identity=b"caller identity shared by all".ljust(32, b"0"), hash=12, pad_value=-42,
        modality="VIDEO", format="NORMAL", offsets=[(1, 19)],
        model_specific_data={"video_grid_thw": torch.tensor([[2, 16, width]]),
                             identity.MM_IDENTITY_KEY: b"\0\0\0\1" + b"F" * 32},
        is_image=lambda: False, is_video=lambda: True,
    )
    return NS(mm_items=[item], mrope_positions=positions, mrope_position_delta=torch.tensor([[-4]]))


async def tokenize(value, *, packaged=False, use_worker=False, observed=True, replacement=None):
    def native_prepack(_processor, items):
        if packaged or replacement is not None:
            for item in items:
                item.feature = Proxy() if packaged else replacement
        return items

    def run():
        if observed:
            identity.capture_before_mm_transport(native_prepack, None, value.mm_items)
        else:
            native_prepack(None, value.mm_items)

    async def executor_run(_executor, work):
        return await asyncio.get_running_loop().run_in_executor(None, work)

    async def native_tokenize(_manager, request):
        if use_worker:
            await identity.preserve_mm_executor_context(executor_run, None, run)
        else:
            run()
        return NS(mm_inputs=request)

    return await identity.certify_tokenizer_media(native_tokenize, NS(), value)


class Proxy:
    """The prepack capture must survive a replaced native feature reference."""

    def __getattr__(self, attr):
        raise AssertionError(f"Transport proxy was unexpectedly accessed: {attr}")


def test_same_caller_hash_tokens_and_offsets_cannot_alias_different_visual_bytes():
    async def run():
        return [await tokenize(item) for item in (media(pixel=1), media(pixel=2), media(pixel=1, tail=6))]

    first, other, sibling = asyncio.run(run())
    digest = identity.verified_mm_identity(first.mm_inputs)
    assert digest and digest != identity.verified_mm_identity(other.mm_inputs)
    assert digest == identity.verified_mm_identity(sibling.mm_inputs)
    first_item = first.mm_inputs.mm_items[0]
    other_item = other.mm_inputs.mm_items[0]
    assert first_item.identity == other_item.identity and first_item.pad_value == other_item.pad_value


def test_geometry_and_rotary_prefix_change_certificates():
    async def run():
        return [await tokenize(item) for item in (media(), media(width=36), media(rope_shift=2))]

    values = asyncio.run(run())
    assert len({identity.verified_mm_identity(value.mm_inputs) for value in values}) == 3


def test_prepack_snapshot_survives_native_thread_and_proxy_replacement(monkeypatch):
    loop_thread = threading.get_ident()
    thread_ids = []
    original_digest = identity._digest

    def observe(*args):
        thread_ids.append(threading.get_ident())
        return original_digest(*args)

    monkeypatch.setattr(identity, "_digest", observe)

    async def run():
        return await tokenize(media()), await tokenize(media(), packaged=True, use_worker=True)

    first, proxied = asyncio.run(run())
    assert len(thread_ids) == 2 and all(thread != loop_thread for thread in thread_ids)
    assert isinstance(proxied.mm_inputs.mm_items[0].feature, Proxy)
    assert identity.verified_mm_identity(first.mm_inputs) == identity.verified_mm_identity(proxied.mm_inputs)


def test_caller_marker_is_scrubbed_if_actual_processor_data_is_unavailable():
    result = asyncio.run(tokenize(media(), packaged=True, observed=False))
    assert identity.verified_mm_identity(result.mm_inputs) is None
    assert identity.MM_IDENTITY_KEY not in result.mm_inputs.mm_items[0].model_specific_data


def test_transport_metadata_bytes_survive_native_container_copy_without_proxies():
    packet = asyncio.run(tokenize(media(), packaged=True))
    # Native MsgPack Struct stores model_specific_data as a typed dict; the
    # bytes marker only needs ordinary container transport, not tensor IPC.
    metadata = packet.mm_inputs.mm_items[0].model_specific_data
    moved = pickle.loads(pickle.dumps({identity.MM_IDENTITY_KEY: metadata[identity.MM_IDENTITY_KEY]}))
    scheduler = NS(mm_items=[NS(model_specific_data=moved)])
    assert identity.verified_mm_identity(scheduler) == identity.verified_mm_identity(packet.mm_inputs)
    # Removing an item from a two-item receipt after transfer fails closed.
    assert identity.verified_mm_identity(NS(mm_items=[scheduler.mm_items[0], scheduler.mm_items[0]])) is None



class NativePadItem(NS):
    def set_hash(self, value):
        self.hash = value
        self.identity = None
        self.pad_values = native_cpu_pads(value)
        self.pad_value = self.pad_values[0]


def native_cpu_pads(native_hash):
    # Independent oracle from SGLang 0.5.23 schedule_batch.py.
    digest = sha256(b"sglang-mm-wide-pad-v1" + native_hash.to_bytes(8, "big")).digest()
    return tuple(1_000_000 + (int.from_bytes(chunk, "big") & ((1 << 62) - 1))
                 for chunk in (digest[i:i + 8] for i in range(0, 32, 8)))


def native_cpu_hash(value):
    # SGLang's CPU hash_feature uses contiguous tensor bytes and hashes an ndarray's
    # contiguous buffer directly. Neither includes dtype, shape, or rotary metadata.
    if isinstance(value, torch.Tensor):
        buffer = value.flatten().detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    else:
        buffer = np.ascontiguousarray(value).tobytes()
    return int.from_bytes(sha256(buffer).digest()[:8], "big")


def install_native_env(monkeypatch, *, skip=False, buffer=0, transport="cpu"):
    env = ModuleType("sglang.srt.environ")
    env.envs = NS(SGLANG_MM_SKIP_COMPUTE_HASH=NS(get=lambda: skip),
                  SGLANG_MM_BUFFER_SIZE_MB=NS(get=lambda: buffer))
    runtime = ModuleType("sglang.srt.runtime_context")
    runtime.get_mm = lambda: NS(mm_feature_transport=transport)
    monkeypatch.setitem(sys.modules, env.__name__, env)
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)


def native_media(value, *, embeddings=False):
    result = media()
    item = NativePadItem(**vars(result.mm_items[0]))
    item.feature = None if embeddings else value
    item.precomputed_embeddings = value if embeddings else None
    item.hash = item.identity = item.pad_value = item.pad_values = None
    result.mm_items = [item]
    return result


@pytest.mark.parametrize("value", [
    torch.arange(12, dtype=torch.bfloat16).reshape(4, 3).T,
    np.arange(12, dtype=">u2").reshape(4, 3).T,
])
@pytest.mark.parametrize("embeddings", [False, True])
def test_plain_cpu_media_reuses_certification_digest_for_exact_native_pads(monkeypatch, value, embeddings):
    install_native_env(monkeypatch)
    data = native_media(value, embeddings=embeddings)
    packet = asyncio.run(tokenize(data, use_worker=True))
    item = packet.mm_inputs.mm_items[0]
    expected = native_cpu_hash(value)
    assert item.hash == expected
    assert item.identity is None
    assert item.pad_values == native_cpu_pads(expected)
    assert item.pad_value == item.pad_values[0]
    assert identity.verified_mm_identity(packet.mm_inputs)
    transported = pickle.loads(pickle.dumps((item.hash, item.pad_value, item.pad_values, item.model_specific_data)))
    assert transported[:3] == (expected, item.pad_value, item.pad_values)
    assert transported[-1][identity.MM_IDENTITY_KEY] == identity.verified_mm_identity(packet.mm_inputs)


@pytest.mark.parametrize("skip,buffer,transport", [
    (True, 0, "cpu"), (False, 128, "cpu"), (False, 0, "cuda_vmm"),
])
def test_native_hash_modes_keep_existing_scheduler_path(monkeypatch, skip, buffer, transport):
    install_native_env(monkeypatch, skip=skip, buffer=buffer, transport=transport)
    packet = asyncio.run(tokenize(native_media(torch.ones(2))))
    item = packet.mm_inputs.mm_items[0]
    assert item.hash is None and item.pad_value is None
    assert identity.verified_mm_identity(packet.mm_inputs)


@pytest.mark.parametrize("mode", ["list", "proxy", "replaced", "hash", "identity", "pad_value", "pad_values"])
def test_unsupported_transport_and_native_metadata_keep_existing_scheduler_path(monkeypatch, mode):
    install_native_env(monkeypatch)
    tensor = torch.ones(2)
    data = native_media([tensor] if mode == "list" else tensor)
    item = data.mm_items[0]
    existing = {"hash": 42, "identity": b"native", "pad_value": 123, "pad_values": (12, 34)}
    if mode in existing:
        setattr(item, mode, existing[mode])
    original = (item.hash, item.identity, item.pad_value, item.pad_values)
    packet = asyncio.run(tokenize(data, packaged=mode == "proxy",
                                  replacement=tensor.clone() if mode == "replaced" else None))
    assert (item.hash, item.identity, item.pad_value, item.pad_values) == original
    assert identity.verified_mm_identity(packet.mm_inputs)
