import gc
from types import SimpleNamespace as NS

import pytest
import torch

from vlm_dflash.serving._sglang_text_kv_pool import (
    TextKVPool, copy_text_chunks, install_text_kv_pool_sizing, parse_text_kv_pool_tokens,
)


def _write(pool, values):
    reference = torch.empty((), dtype=torch.float64)
    with pool.allocations((len(values),), like=reference) as (chunks,):
        data = reference.new_tensor(values).view(1, 1, -1, 1, 1)
        offset = 0
        for chunk in chunks:
            width = chunk.size(2)
            chunk.copy_(data[:, :, offset:offset + width])
            offset += width
    return chunks


def _read(chunks):
    out = torch.empty((2, 2, sum(chunk.size(2) for chunk in chunks), 1, 1), dtype=torch.float64)
    copy_text_chunks(chunks, out)
    copy = torch.empty_like(out[1])
    copy_text_chunks(chunks, copy, layer_index=1)
    assert torch.equal(copy, out[1])
    return out[0, 0, :, 0, 0].tolist()


def test_text_cache_capacity_is_explicit():
    assert parse_text_kv_pool_tokens(None) is None
    assert parse_text_kv_pool_tokens("16384") == 16384
    for invalid in ("", "0", "-1", "16K", "1.5"):
        with pytest.raises(ValueError, match="VELA_SGLANG_TEXT_KV_POOL_TOKENS"):
            parse_text_kv_pool_tokens(invalid)


def test_pool_wrap_and_host_recovery_keep_original_order():
    pool = TextKVPool(5, layers=2, heads=1, head_dim=1)
    old = _write(pool, [1, 2, 3])
    keep = _write(pool, [4, 5])
    spill = _write(pool, [6, 7])
    assert pool.stats() == {
        "text_kv_pool_capacity": 5, "text_kv_pool_bytes": 5 * 2 * 2 * 8,
        "text_kv_resident_tokens": 5, "text_kv_spill_tokens": 2,
        "text_kv_spill_bytes": 2 * 2 * 2 * 8,
        "text_kv_spilled_tokens_total": 2, "text_kv_recovered_tokens_total": 0,
    }
    assert _read(spill) == [6, 7]
    old.clear()
    pool.recover(spill)
    assert pool.stats()["text_kv_spill_tokens"] == 0
    assert pool.stats()["text_kv_recovered_tokens_total"] == 2
    keep.clear()
    wrapped = _write(pool, [8, 9, 10, 11])
    assert [chunk.storage_offset() for chunk in wrapped] == [2, 0]
    assert _read(wrapped) == [8, 9, 10, 11]
    assert _read(spill) == [6, 7]
    assert pool.stats()["text_kv_resident_tokens"] == 5
    assert pool.stats()["text_kv_spill_tokens"] == 1


def test_fragmented_ranges_can_fill_one_append_without_overwriting_live_text():
    pool = TextKVPool(8, layers=2, heads=1, head_dim=1)
    left = _write(pool, [1, 2])
    keep = _write(pool, [3, 4])
    right = _write(pool, [5, 6])
    tail = _write(pool, [7, 8])
    right.clear()
    left.clear()
    new = _write(pool, [9, 10, 11, 12])
    assert [chunk.storage_offset() for chunk in new] == [4, 0]
    assert _read(new) == [9, 10, 11, 12]
    assert _read(keep) == [3, 4] and _read(tail) == [7, 8]
    assert pool.stats()["text_kv_spill_tokens"] == 0


def test_failed_batch_write_recycles_slots_before_retry():
    pool = TextKVPool(4, layers=2, heads=1, head_dim=1)
    reference = torch.empty((), dtype=torch.float64)
    with pytest.raises(RuntimeError, match="projection failed"):
        with pool.allocations((3, 3), like=reference) as groups:
            groups[0][0].zero_()
            raise RuntimeError("projection failed")
    assert pool.stats()["text_kv_resident_tokens"] == 0
    assert pool.stats()["text_kv_spill_tokens"] == 0
    assert pool.stats()["text_kv_spilled_tokens_total"] == 0
    retried = _write(pool, [12, 13, 14, 15])
    assert _read(retried) == [12, 13, 14, 15]
    del retried
    gc.collect()
    assert pool.stats()["text_kv_resident_tokens"] == 0


def test_target_sizing_charges_real_pool_and_removes_only_stock_kv_surcharge():
    class Runner:
        spec_aux_config = NS(dflash_draft_num_layers=5, dflash_target_layer_ids=[1, 2, 3, 4, 5])

        def init_kv_cache_configurator(self, layout):
            self.kv_cache_configurator = NS(
                spec_aux_config=self.spec_aux_config, dflash_draft_cell_size_per_token=32,
                is_draft_worker=False, is_hybrid_swa=False, use_mla_backend=False,
                mambaish_config=None, kv_shard_spec=None,
            )
            self.layout = layout

        def allocate_target(self):
            self.init_kv_cache_configurator("draft layout")
            remaining = 704 - pool.stats()["text_kv_pool_bytes"]
            target_cell = 64
            aux = self.kv_cache_configurator.spec_aux_config
            if aux.dflash_draft_num_layers:
                target_cell += self.kv_cache_configurator.dflash_draft_cell_size_per_token
            return remaining // target_cell

    runner = Runner()
    pool = TextKVPool(3, layers=2, heads=1, head_dim=1)
    assert runner.allocate_target() == 7
    install_text_kv_pool_sizing(runner, pool, device="cpu", dtype=torch.float64)
    assert runner.allocate_target() == 9  # (704 - 96 actual pool bytes) // 64
    pointer = pool.storage.data_ptr()
    assert runner.allocate_target() == 9 and pool.storage.data_ptr() == pointer
    assert runner.layout == "draft layout"
    assert runner.spec_aux_config.dflash_draft_num_layers == 5
    assert runner.kv_cache_configurator.spec_aux_config.dflash_draft_num_layers is None
    assert runner.kv_cache_configurator.spec_aux_config.dflash_target_layer_ids == [1, 2, 3, 4, 5]
    assert runner.kv_cache_configurator.dflash_draft_cell_size_per_token is None


def test_pool_slot_ids_follow_fragmented_leases_in_text_order():
    pool = TextKVPool(8, layers=2, heads=2, head_dim=3)
    left = _write(pool, [1, 2])
    keep = _write(pool, [3, 4])
    right = _write(pool, [5, 6])
    tail = _write(pool, [7, 8])
    right.clear()
    left.clear()
    wrapped = _write(pool, [9, 10, 11, 12])
    assert pool.slot_ids(wrapped) == [4, 5, 0, 1]
    assert pool.slot_ids(keep + tail) == [2, 3, 6, 7]
    assert pool.slot_ids([]) == []
    with pytest.raises(ValueError, match="resident"):
        pool.slot_ids(_write(pool, [13]))


def test_target_sizing_removes_phantom_stock_cache_without_text_pool():
    class Runner:
        spec_aux_config = NS(dflash_draft_num_layers=3, dflash_target_layer_ids=[1, 17, 33])

        def init_kv_cache_configurator(self):
            self.kv_cache_configurator = NS(
                spec_aux_config=self.spec_aux_config, dflash_draft_cell_size_per_token=32,
                is_draft_worker=False, is_hybrid_swa=False, use_mla_backend=False,
                mambaish_config=None, kv_shard_spec=None,
            )

    runner = Runner()
    install_text_kv_pool_sizing(runner, None, device="cpu", dtype=torch.float64)
    runner.init_kv_cache_configurator()
    assert runner.spec_aux_config.dflash_draft_num_layers == 3
    assert runner.kv_cache_configurator.spec_aux_config.dflash_draft_num_layers is None
    assert runner.kv_cache_configurator.spec_aux_config.dflash_target_layer_ids == [1, 17, 33]
    assert runner.kv_cache_configurator.dflash_draft_cell_size_per_token is None


def test_borrowed_target_only_cell_sizing_reclaims_qwen3_vl_page_aligned_capacity():
    layers, draft_layers, heads, head_dim, item_size, page = 36, 3, 8, 128, 2, 16
    layer_cell = 2 * heads * head_dim * item_size
    projected_budget = 106768 * (layers + draft_layers) * layer_cell

    class Runner:
        def init_kv_cache_configurator(self):
            self.kv_cache_configurator = NS(
                spec_aux_config=NS(dflash_draft_num_layers=draft_layers),
                dflash_draft_cell_size_per_token=draft_layers * layer_cell,
                is_draft_worker=False, is_hybrid_swa=False, use_mla_backend=False,
                mambaish_config=None, kv_shard_spec=None,
            )

        def max_total_num_tokens(self):
            self.init_kv_cache_configurator()
            aux = self.kv_cache_configurator.dflash_draft_cell_size_per_token or 0
            return projected_budget // ((layers * layer_cell + aux) * page) * page

    projected = Runner()
    borrowed = Runner()
    install_text_kv_pool_sizing(borrowed, None, device="cpu", dtype=torch.bfloat16)

    target_only = projected_budget // (layers * layer_cell * page) * page
    assert projected.max_total_num_tokens() == 106768
    assert borrowed.max_total_num_tokens() == target_only
    assert target_only > projected.max_total_num_tokens()
