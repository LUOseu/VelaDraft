import json

import pytest
import torch.distributed as dist


def test_known_collective_input_bytes_for_two_rank_gloo():
    from scripts.benchmark_visual_sharding import expected_bytes

    assert expected_bytes("gather_kv", 17, 4, 4, 2, 8, 4, 2) == (1232, 2304)
    assert expected_bytes("shard_visual", 17, 4, 4, 2, 8, 4, 2) == (1840, 2176)


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_real_gloo_replay_reports_raw_collectives_and_all_owned_gradients(tmp_path):
    from scripts.benchmark_visual_sharding import main

    path = tmp_path / "measured.json"
    main(["--out", str(path), "--lengths", "17", "--query-rows", "4", "3", "--heads", "4",
          "--kv-heads", "2", "--dim", "8", "--block-size", "2", "--chunk-size", "5",
          "--warmup", "0", "--repeats", "1"])
    case, = json.loads(path.read_text())["cases"]
    assert case["visual_rows"] == 17
    assert set(case["parity"][0]) == {"output", "query", "visual_key", "visual_value", "local_key", "local_value"}
    for arm in case["arms"].values():
        assert arm["median_critical_forward_ms"] > 0 and arm["median_critical_backward_ms"] > 0
        for rank in arm["ranks"]:
            assert rank["observed_input_bytes"] == rank["expected_input_bytes"]
            assert sum(e["input_bytes"] for e in rank["collectives"] if e["phase"] == "forward") == rank["observed_input_bytes"][0]
            assert rank["rss"]["forward"]["process_high_water_bytes"] > 0
